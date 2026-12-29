import argparse
import json
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from .anchor import compiled_sweeps, components, sample
from .anchor_fit import checkpoint, optimizer_step, restore
from .dev_bank import curve, original_grid
from .dev_control import settings, training_work
from .dev_stream import loss_gradient, stream_path
from .molecular_run import _write_json
from .pilot_train import ORDER, load_params, save_params
from .schedule import validate_ladder
NAMES = {'P': 'AP', 'K': 'AK'}
HISTORY = ('P', 'K', 'PK', 'KP')
TIMES = (256, 512, 1024)

def folder(out, edges, depth, base):
    return out / f'j{edges}-k{depth}-b{base}'

def seed_for(edges, depth, base):
    if base not in range(1, 10):
        raise ValueError('order bases must keep the depth seed ranges disjoint')
    return 9800000 + edges * 100000 + depth * 10000 + base * 1000

def transitions(name):
    for seq in HISTORY:
        if name == 'ALDP' or name in [NAMES[i] for i in seq]:
            yield (seq, seq[:-1] or 'root')

def tag(seq, step):
    return seq if step == 1024 else f'{seq}-{step}'

def targets(name):
    keys = {'root': None}
    for seq, before in transitions(name):
        keys[before] = None
        for n in TIMES:
            keys[tag(seq, n)] = None
    return tuple(keys)

def old_tasks(seq):
    return ['ALDP'] + ([NAMES[seq[0]]] if len(seq) == 2 else [])

def common_args():
    ap = argparse.ArgumentParser()
    for arg in ('pilot', 'prior', 'data-dir', 'out'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--edges', type=int, choices=(3, 6), required=True)
    ap.add_argument('--depth', type=int, choices=(1, 2), required=True)
    ap.add_argument('--base', type=int, choices=range(1, 10), required=True)
    return ap

def experiment(pilot, prior, edges, depth):
    model = stream_path(prior, edges, depth) / 'ALDP'
    ref = json.loads((model / 'run.json').read_text())
    cfg = settings(pilot, depth)
    if (ref['name'], ref['edges'], ref['depth'], ref['sigma_nm'], ref['status'], ref['rule']) != ('ALDP', edges, depth, cfg['sigma_nm'], 'completed', 'cmcd_control'):
        raise ValueError('incompatible reference grid or network')
    train = {name: original_grid(pilot, name, edges) for name in ORDER}
    evaluate = dict(train, ALDP=validate_ladder(ref['admission']['grid']))
    return (model, train, evaluate, cfg['sigma_nm'])

def plain_draws(s, scan, grid, h, seed, steps):
    a, b = jax.random.split(jax.random.PRNGKey(seed))
    _, warm = sample(scan, None, grid, h, s.initial_pool(grid), a, 1024, chunk=512)
    _, (x, _, _, accept) = sample(scan, None, grid, h, warm[0][-1], b, steps, chunk=512)
    if not np.isfinite(x).all() or min(accept.mean(axis=0, dtype=float)) < 0.7:
        raise ValueError('plain grid failed the frozen local acceptance check')
    return (x, accept.mean(axis=0, dtype=float))

def pools(pilot, prior, data_dir, out, edges, depth, base):
    t = time.monotonic()
    root = folder(out, edges, depth, base)
    dest = root / 'pools'
    dest.mkdir(parents=True, exist_ok=False)
    _, train, evaluate, sigma = experiment(pilot, prior, edges, depth)
    seed = seed_for(edges, depth, base)
    meta = dict(stage='order_pools', seed=seed, device=jax.devices()[0].device_kind, train=train, evaluate=evaluate, sigma_nm=sigma, status='started', records={})
    _write_json(dest / 'run.json', meta)
    for i, name in enumerate(ORDER):
        h = curve(prior, name)
        _, s = components(data_dir, depth, 'shared', name, sigma_nm=sigma)
        scan = compiled_sweeps(s, False)
        for k, (phase, n) in enumerate((('train', 8192), ('direction', 1024), ('metric', 8192))):
            if name == 'ALDP' and phase == 'train' and (base == 1):
                continue
            g = train[name] if phase == 'train' else evaluate[name]
            sub = seed + 10 * i + k
            start = time.monotonic()
            x, rate = plain_draws(s, scan, g, h(g), sub, n)
            filename = f'{name}-{phase}'
            np.save(dest / f'{filename}.npy', x)
            meta['records'][filename] = dict(grid=g, h=h(g), seed=sub, steps=n, warm=1024, potential=(n + 1024) * (6 * (edges + 1) + edges), mean_acceptance=rate, seconds=time.monotonic() - start)
            _write_json(dest / 'run.json', meta)
            print(filename, round(rate.min(), 3), round(time.monotonic() - t, 2), flush=True)
    meta.update(status='completed', seconds=time.monotonic() - t)
    _write_json(dest / 'run.json', meta)

def pool(root, name, phase, grid, s, seed):
    d = root / 'pools'
    meta = json.loads((d / 'run.json').read_text())
    label = f'{name}-{phase}'
    r = meta['records'][label]
    if meta['status'] != 'completed' or meta['seed'] != seed or (not np.array_equal(grid, r['grid'])):
        raise ValueError('pool mismatch')
    x = np.load(d / f'{label}.npy', allow_pickle=False)
    n = 1024 if phase == 'direction' else 8192
    if x.shape != (n, len(grid), *s.initial.shape) or not np.isfinite(x).all():
        raise ValueError('incomplete pool')
    return x

def gradient(p, fn, x, grid, key):
    accum = None
    for j, (u, v) in enumerate(zip(grid[:-1], grid[1:], strict=True)):
        keys = jax.random.split(jax.random.fold_in(key, j), len(x))
        for start in range(0, len(x), 32):
            sub = slice(start, start + 32)
            _, grad = fn(p, keys[sub], x[sub, j], x[sub, j + 1], np.full(32, u, 'f'), np.full(32, v, 'f'))
            if accum is None:
                accum = grad
            else:
                accum = jax.tree_util.tree_map(jnp.add, accum, grad)
    g = np.concatenate([np.asarray(a, dtype=float).ravel() for a in jax.tree_util.tree_leaves(accum)])
    g /= len(x) * (len(grid) - 1) // 32
    if not np.isfinite(g).all():
        raise FloatingPointError('nonfinite prospective gradient')
    return g

def cosine(a, b):
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(denominator):
        raise FloatingPointError('nonfinite alignment')
    return float(np.dot(a, b) / denominator) if denominator > 0 else None

def fit(pilot, prior, data_dir, out, edges, depth, base, *, resume=False):
    start = time.monotonic()
    root = folder(out, edges, depth, base)
    dest = root / 'fit'
    dest.mkdir(exist_ok=resume)
    ref, train, evaluate, sigma = experiment(pilot, prior, edges, depth)
    seed = seed_for(edges, depth, base)
    samplers = {n: components(data_dir, depth, 'shared', n, sigma_nm=sigma)[1] for n in ORDER}
    meta = dict(stage='order_fit', seed=seed, edges=edges, depth=depth, base=base, sigma_nm=sigma, device=jax.devices()[0].device_kind, status='started', updates={}, forecast={})
    if resume and (dest / 'run.json').exists():
        saved = json.loads((dest / 'run.json').read_text())
        if any((saved[key] != meta[key] for key in ('stage', 'seed', 'edges', 'depth', 'base', 'sigma_nm', 'device'))):
            raise ValueError('cannot resume an incompatible order fit')
        meta = saved
    _write_json(dest / 'run.json', meta)
    functions = {n: loss_gradient(s) for n, s in samplers.items()}
    direction = {n: pool(root, n, 'direction', evaluate[n], s, seed) for n, s in samplers.items()}
    banks = {n: jnp.asarray(pool(root, n, 'train', train[n], s, seed)) for n, s in samplers.items() if n != 'ALDP' or base > 1}
    optimizers = {n: optimizer_step(samplers[n], 64 if n == 'ALDP' else 32, 512 if n == 'ALDP' else 64) for n in banks}

    def update(seq, name, p):
        slot = seed + 100 + ORDER.index(name)
        key = jax.random.PRNGKey(slot)
        opt, step = optimizers[name]
        state = opt.init(p)
        grid = jnp.asarray(train[name], dtype=jnp.float32)
        count, batch, saves = (4000, 512, (1000, 4000)) if name == 'ALDP' else (1024, 64, TIMES)
        losses, prior_seconds = ([], 0.0)
        fields = dict(seed=slot, seq=seq, batch=batch, task=name)
        recovery = dest / ('resume-' + seq)
        if resume:
            if seq in meta['updates']:
                return load_params(dest, seq, samplers[name])
            recovery.mkdir(exist_ok=True)
            if (recovery / 'checkpoint.npz').exists():
                p, state, current = restore(recovery, p, state, fields)
                losses = current['losses']
                first, prior_seconds = (current['first'], current['seconds'])
                if len(losses) != current['step'] or len(losses) > count:
                    raise ValueError('inconsistent resume step')
        t = time.monotonic()
        for i in range(len(losses) + 1, count + 1):
            p, state, obj, norm = step(p, state, jax.random.fold_in(key, i), banks[name], grid)
            losses.append((float(obj), float(norm)))
            if not np.isfinite(losses[-1]).all():
                raise FloatingPointError(f'nonfinite {seq} update {i}')
            if i == 1:
                first = time.monotonic() - t
            if i in saves:
                label = seq if i == count else tag(seq, i)
                loc = dest / label
                loc.mkdir(exist_ok=resume)
                checkpoint(loc, p, state, dict(seed=slot, seq=seq, step=i, batch=batch, task=name))
                save_params(dest, label, p)
                print(seq, i, round(time.monotonic() - t, 1), flush=True)
            if resume and (i % 256 == 0 or i in saves):
                checkpoint(recovery, p, state, dict(**fields, step=i, first=first, losses=losses, seconds=prior_seconds + time.monotonic() - t))
        np.save(dest / f'{seq}-loss.npy', np.asarray(losses))
        meta['updates'][seq] = dict(task=name, seed=slot, count=count, batch=batch, first_seconds=first, seconds=prior_seconds + time.monotonic() - t, work=training_work(depth, count * batch))
        _write_json(dest / 'run.json', meta)
        return p
    a = samplers['ALDP']
    if base == 1:
        start_p = load_params(ref, 'final', a)
        save_params(dest, 'root', start_p)
        meta['anchor_source'] = 'paired_4000'
    else:
        start_p = a.model.init(jax.random.PRNGKey(seed + 99), a.graph, a.initial)
        start_p = update('root', 'ALDP', start_p)
        meta['anchor_source'] = 'independent_4000'
    weights = {'root': start_p}
    for stage, parents in enumerate((('root',), ('P', 'K'))):
        if resume and str(stage + 1) in meta['forecast']:
            forecasts = meta['forecast'][str(stage + 1)]['predictions']
            for seq in forecasts:
                weights[seq] = update(seq, NAMES[seq[-1]], weights[seq[:-1] or 'root'])
            continue
        forecasts = {}
        t = time.monotonic()
        for parent in parents:
            grads = {}
            for i, n in enumerate(ORDER):
                grads[n] = gradient(weights[parent], functions[n], direction[n], evaluate[n], jax.random.PRNGKey(seed + 200 + i))
            np.savez_compressed(dest / f'grad-{parent}.npz', **grads)
            for seq in HISTORY:
                if (seq[:-1] or 'root') != parent:
                    continue
                incoming = NAMES[seq[-1]]
                forecasts[seq] = {old: cosine(grads[old], grads[incoming]) for old in old_tasks(seq)}
        step = dict(predictions=forecasts, work=training_work(depth, len(parents) * 3 * 1024 * edges), seconds=time.monotonic() - t)
        _write_json(dest / f'predictions-{stage + 1}.json', step)
        meta['forecast'][str(stage + 1)] = step
        for seq in forecasts:
            weights[seq] = update(seq, NAMES[seq[-1]], weights[seq[:-1] or 'root'])
    meta.update(status='completed', seconds=time.monotonic() - start)
    _write_json(dest / 'run.json', meta)
if __name__ == '__main__':
    parser = common_args()
    parser.add_argument('phase', choices=('pools', 'fit'))
    params = vars(parser.parse_args())
    entry = params.pop('phase')
    (pools if entry == 'pools' else fit)(**params)

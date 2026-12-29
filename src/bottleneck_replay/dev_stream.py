import argparse
import json
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.special import logsumexp
from .anchor import components, compiled_sweeps, sample
from .anchor_fit import checkpoint, optimizer_step, restore
from .dev_bank import curve, original_grid
from .dev_control import settings, training_work
from .dev_measure import forecast
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_stability import paired_prefixes
from .pilot_train import ORDER, load_params, save_params
from .protocol import Deployment, StreamState
from .replay import ReplayBuffer
from .schedule import tune_schedule
from .transport import swap_work
CAP = 272000

def stream_path(root, edges, depth):
    return root / 'stream' / f'j{edges}-k{depth}'

def task_id(name):
    return tuple(TASKS).index(name)

def read_history(base, index, seed, *, cap=CAP):
    state = StreamState(None)
    for task in ORDER[:index]:
        rec = json.loads((base / task / 'run.json').read_text())
        if rec['status'] != 'completed' or rec['name'] != task or rec['stream_seed'] != seed:
            raise ValueError('incompatible preceding checkpoint')
        a = rec['admission']
        state.deployments[task_id(task)] = Deployment(tuple(a['grid']), tuple(a['h']), tuple(a['mask']), a['log_eta_star'])
    if index:
        prev = base / ORDER[index - 1]
        if (prev / 'deployment.bin').read_bytes() != state.deployment_bytes():
            raise ValueError('mismatched deployment state')
        memory = ReplayBuffer.from_bytes((prev / 'memory.bin').read_bytes())
    else:
        memory = ReplayBuffer(cap - len(state.deployment_bytes()), seed=seed + 1)
    if memory.budget_bytes + len(state.deployment_bytes()) != cap:
        raise ValueError('unexpected storage cap')
    return (state, memory)

def swap_read(s):

    def score(p, key, a, b, u, v):

        def one(active):
            return jnp.minimum(s._swap(p, key, a, b, u, v, accelerated=active).log_ratio, 0.0)
        return jnp.stack((one(False), one(True)))
    return jax.jit(jax.vmap(score, in_axes=(None, 0, 0, 0, None, None)))

def common_read(read, p, grid, x, key):
    m = len(x) // 2
    if len(x) % 256:
        raise ValueError('probe length must be a multiple of 256')
    logs = np.empty((m, len(grid) - 1, 2), dtype=np.float32)
    for j in range(len(grid) - 1):
        keys = jax.random.split(jax.random.fold_in(key, j), m)
        states = x[j % 2::2]
        for i in range(0, m, 128):
            block = states[i:i + 128]
            logs[i:i + 128, j] = read(p, keys[i:i + 128], block[:, j], block[:, j + 1], grid[j], grid[j + 1])
    if not np.isfinite(logs).all():
        raise FloatingPointError('nonfinite common probe')
    return logs

def admit(out, name, s, p, g, h, seed, state, memory, *, cap=CAP, mode='improvement', fixed_q=None, selection_seed=None):
    if mode not in {'improvement', 'uniform', 'random'}:
        raise ValueError('unknown admission mode')
    if mode == 'random' and (not fixed_q or selection_seed is None):
        raise ValueError('random admission needs reference count and selection key')
    start = time.monotonic()
    j = len(g) - 1
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 10))
    assisted = compiled_sweeps(s, True)
    plain = compiled_sweeps(s, False)

    def collect(scan, params, burn, n):
        a, b = jax.random.split(next(keys))
        _, warm = sample(scan, params, g, h(g), s.initial_pool(g), a, burn, chunk=512)
        return sample(scan, params, g, h(g), warm[0][-1], b, n, chunk=512)[1]
    history = []
    for _ in range(3):
        pred = forecast(collect(assisted, p, 512, 1024)[1])
        history.append(dict(grid=g, prediction=pred))
        g = tune_schedule(g, pred['rejection'])
    read = swap_read(s)
    logs = np.stack([common_read(read, p, g, collect(plain, None, 1024, 16384)[0], next(keys)) for _ in range(2)])
    np.savez_compressed(out / 'admission.npz', grid=g, logs=logs)
    prefixes = paired_prefixes(logs.astype(float))
    policy = prefixes['16384']
    ell = np.minimum(logsumexp(logs[0].astype(float), axis=0) - np.log(8192), 0.0)
    mask = ell[:, 1] > ell[:, 0]
    ref_scan = assisted if mask.all() else plain if not mask.any() else compiled_sweeps(s, mask)
    ref = collect(ref_scan, p if mask.any() else None, 512, 2048)[1]
    np.savez_compressed(out / 'reference.npz', grid=g, logs=ref, mask=mask)
    ref_cost = 6 * (j + 1) + j + s.model.steps * int(mask.sum())
    log_eta = forecast(ref)['log_rate'] - np.log(ref_cost)
    tid = task_id(name)
    state.deployments[tid] = Deployment(tuple(g), tuple(h(g)), tuple(mask), log_eta)
    deployment = state.deployment_bytes()
    memory.set_budget(cap - len(deployment))
    chosen = memory.register(tid, TASKS[name].atoms, g, ell[:, 0], ell[:, 1], gamma=0.5, log_inputs=True, stability_ok=bool(policy['stability']['stable']), mode=mode, fixed_q=fixed_q, rng=np.random.default_rng(selection_seed) if mode == 'random' else None)
    if mode == 'random' and len(chosen.edges) != fixed_q:
        raise ValueError('unexpected truncation of matched random admission')
    if mode == 'uniform' and len(chosen.edges) != j:
        raise ValueError('unexpected truncation of uniform admission')
    if mode == 'improvement' and set(chosen.edges) != set(policy['selected']):
        raise ValueError('unexpected truncation of development admission')
    states = collect(plain, None, 512, 2048)[0]
    for row in states:
        for edge in chosen.edges:
            memory.offer(tid, edge, row[edge], row[edge + 1])
    memory.require_coverage()
    blob = memory.to_bytes()
    if len(blob) != memory.nbytes or len(blob) + len(deployment) > cap:
        raise ValueError('storage cap exceeded')
    (out / 'memory.bin').write_bytes(blob)
    (out / 'deployment.bin').write_bytes(deployment)
    pair_work = 2 * 8192 * j * (2 + swap_work(s.model.steps).potential)
    cost = 3 * 1536 * (6 * (j + 1) + j * (s.model.steps + 1)) + (2 * 17408 + 2560) * (6 * (j + 1) + j) + pair_work + 2560 * ref_cost
    return dict(seed=seed, history=history, grid=g, h=h(g), mask=mask, log_eta_star=log_eta, prefixes=prefixes, chosen=chosen.edges, bytes=len(blob) + len(deployment), pairs=len(memory), potential=cost, seconds=time.monotonic() - start)

def loss_gradient(sampler):

    def group(p, keys, x, y, u, v):

        def loss(k, a, b, lo, hi):
            return sampler.model.symmetric_kl(p, k, sampler.graph, sampler.energy, a, b, lo, hi)
        return jax.vmap(loss)(keys, x, y, u, v).mean()
    return jax.jit(jax.value_and_grad(group))

def mix_update(opt):

    @jax.jit
    def combine(p, st, first, second):
        grad = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), first, second)
        delta, st = opt.update(grad, st, p)
        return (optax.apply_updates(p, delta), st, optax.global_norm(grad))
    return combine

def mix_segment(p, st, bank, grid, key, fresh, old, opt, memory):
    combine = mix_update(opt)
    old_names = list(old)
    if len(old_names) not in (1, 2):
        raise ValueError('expected one or two old tasks')
    metrics = []
    for step in range(513, 1025):
        edge_key, idx_key, noise_key = jax.random.split(jax.random.fold_in(key, step), 3)
        edge = jax.random.randint(edge_key, (), 0, len(grid) - 1)
        ix = jax.random.randint(idx_key, (64,), 0, len(bank))[:32]
        keys = jax.random.split(noise_key, 64)
        u, v = (jnp.full(32, grid[edge + i]) for i in (0, 1))
        la, ga = fresh(p, keys[:32], bank[ix, edge], bank[ix, edge + 1], u, v)
        name = old_names[(step - 513) * len(old_names) // 512]
        pairs = memory.sample_task(task_id(name), 32)
        replay = tuple((np.asarray([getattr(r, f) for r in pairs], dtype=np.float32) for f in ('left', 'right', 'lower', 'upper')))
        lb, gb = old[name](p, keys[32:], *replay)
        p, st, norm = combine(p, st, ga, gb)
        metrics.append((float((la + lb) * 0.5), float(norm)))
        if not np.isfinite(metrics[-1]).all():
            raise FloatingPointError(f'nonfinite mixed step {step}')
    return (p, st, metrics)

def run(pilot, root, data_dir, name, depth, edges):
    start = time.monotonic()
    base = stream_path(root, edges, depth)
    index = ORDER.index(name)
    stream_seed = 9510000 + 1000 * edges + 100 * depth
    seed = stream_seed + 10 * (index + 1)
    cfg = settings(pilot, depth)
    sigma = cfg['sigma_nm']
    state, memory = read_history(base, index, stream_seed)
    h = curve(root, name)
    g = original_grid(pilot, name, edges)

    def sampler(t):
        return components(data_dir, depth, 'shared', t, sigma_nm=sigma)[1]
    s = sampler(name)
    x = np.load(root / 'steps' / name / f'j{edges}-train.npy', allow_pickle=False)
    if x.shape != (8192, edges + 1, *s.initial.shape) or not np.isfinite(x).all():
        raise ValueError('wrong training bank')
    bank, grid = (jnp.asarray(x), jnp.asarray(g, dtype=jnp.float32))
    initial, draws = jax.random.split(jax.random.PRNGKey(seed))
    p = load_params(base / ORDER[index - 1], 'final', s) if index else s.model.init(initial, s.graph, s.initial)
    n, batch, checkpoints = (1024, 64, (256, 512, 1024)) if index else (4000, 512, (1000, 4000))
    micro = 32 if index else 64
    opt, update = optimizer_step(s, micro, batch)
    st = opt.init(p)
    out = base / name
    out.mkdir(parents=True, exist_ok=False)
    save_params(out, 'before', p)
    row = dict(stage='same_ladder_development', stream_seed=stream_seed, name=name, edges=edges, depth=depth, seed=seed, grid=g, h=h(g), batch=batch, microbatch=micro, rule='cmcd_control', sigma_nm=sigma, device=jax.devices()[0].device_kind, progress=[], status='training')
    _write_json(out / 'run.json', row)
    train_start = time.monotonic()
    metrics = []
    for step in range(1, n + 1):
        p, st, obj, norm = update(p, st, jax.random.fold_in(draws, step), bank, grid)
        metrics.append((float(obj), float(norm)))
        if not np.isfinite(metrics[-1]).all():
            row.update(status='failed', failed_step=step)
            _write_json(out / 'run.json', row)
            raise FloatingPointError('nonfinite training state')
        if step == 1:
            row['first_seconds'] = time.monotonic() - train_start
        if step % 256 == 0 or step in checkpoints:
            progress = dict(step=step, seconds=time.monotonic() - train_start, loss=np.mean(metrics[-128:], axis=0)[0])
            row['progress'].append(progress)
            print(name, edges, depth, progress, flush=True)
            _write_json(out / 'run.json', row)
        if step in checkpoints:
            loc = out / f'step-{step}'
            loc.mkdir()
            checkpoint(loc, p, st, dict(seed=seed, name=name, step=step, edges=edges, depth=depth))
            save_params(out, 'final' if step == n else str(step), p)
    row.update(training_work=training_work(depth, n * batch), train_seconds=time.monotonic() - train_start)
    np.save(out / 'loss_gradient.npy', np.array(metrics))
    if index:
        mid = time.monotonic()
        pm, sm, _ = restore(out / 'step-512', p, st, dict(seed=seed, name=name, step=512, edges=edges, depth=depth))
        replay = ReplayBuffer.from_bytes(memory.to_bytes())
        mixed, ms, loss = mix_segment(pm, sm, bank, grid, draws, loss_gradient(s), {t: loss_gradient(sampler(t)) for t in ORDER[:index]}, opt, replay)
        (out / 'mix').mkdir()
        checkpoint(out / 'mix', mixed, ms, dict(seed=seed, name=name, step=1024))
        save_params(out, 'mixed', mixed)
        np.save(out / 'mix' / 'loss_gradient.npy', np.array(loss))
        row.update(mixed_work=training_work(depth, 512 * 64), mixed_seconds=time.monotonic() - mid, mixed_slots={t: 512 // index for t in ORDER[:index]}, memory_source=ORDER[index - 1])
    row['status'] = 'admitting'
    _write_json(out / 'run.json', row)
    row['admission'] = admit(out, name, s, p, g, h, seed + 1, state, memory)
    row.update(status='completed', seconds=time.monotonic() - start)
    _write_json(out / 'run.json', row)
    print(name, depth, edges, 'admitted', row['admission']['chosen'], row['seconds'], flush=True)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for arg in ('pilot', 'root', 'data-dir'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--name', choices=ORDER, required=True)
    ap.add_argument('--depth', type=int, choices=(1, 2), required=True)
    ap.add_argument('--edges', type=int, choices=(3, 6), required=True)
    run(**vars(ap.parse_args()))

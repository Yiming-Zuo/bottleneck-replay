import argparse
import json
from pathlib import Path
import time
import jax
import numpy as np
from .anchor import compiled_sweeps, components, sample
from .molecular_run import _write_json
from .pilot_train import ORDER, load_params

def generate(pilot, data_dir, output, name):
    _, sampler = components(data_dir, 1, 'shared', name)
    scan = compiled_sweeps(sampler, False)
    for edges in (3, 6):
        record = json.loads((pilot / 'bank' / f'{name}-{edges}' / 'run.json').read_text())
        if (record['status'], record['task'], record['edges']) != ('completed', name, edges):
            raise ValueError('wrong PT grid')
        grid, h = (np.array(record['grid']), np.array(record['step_sizes']))
        loc = output / f'{name}-{edges}'
        loc.mkdir(exist_ok=False, parents=True)
        start = time.monotonic()
        work = sum((sampler.sweep_work(grid, [False] * edges, p).potential for p in (0, 1))) // 2
        for rep in range(2):
            seed = 9310000 + 1000 * ORDER.index(name) + 10 * edges + rep
            a, b = jax.random.split(jax.random.PRNGKey(seed))
            _, warm = sample(scan, None, grid, h, sampler.initial_pool(grid), a, 1024, chunk=512)
            _, (x, _, _, hmc) = sample(scan, None, grid, h, warm[0][-1], b, 8192, chunk=512)
            np.savez(loc / f'states-{rep}.npz', x=x, grid=grid, h=h, seed=seed, hmc=hmc)
            print('states', name, edges, rep, time.monotonic() - start, flush=True)
        _write_json(loc / 'bank.json', dict(name=name, edges=edges, grid=grid, h=h, warmup=1024, steps=8192, repeats=2, device=jax.devices()[0].device_kind, potential=2 * work * (1024 + 8192), seconds=time.monotonic() - start))

def contrasts(name):
    return [(before, new) for before, new in zip(ORDER, ORDER[1:]) if ORDER.index(name) <= ORDER.index(new)]

def response(ratios):
    from scipy.special import logsumexp
    from .ledger import log_ele_quantities
    values = np.asarray(ratios, dtype=float)
    if values.ndim != 2 or not values.size or (not np.isfinite(values).all()):
        raise ValueError('need finite per-frame, per-edge path ratios')
    ell = np.minimum(logsumexp(np.minimum(values, 0.0), axis=0) - np.log(len(values)), 0.0)
    r, total, _, log_b, log_f = log_ele_quantities(ell)
    return dict(acceptance=np.exp(ell), log_rate=-np.log(2) - log_b, total=total, log_one_plus_F=log_f, mean_path_loss=-0.5 * values.mean(), rejection=r)

def compare(name, logs):
    rows = []
    for before, new in contrasts(name):
        for after in (new + '-stage1', new):
            pair = np.array([logs[before], logs[after]])
            if pair.ndim != 4 or pair.shape[1] != 2 or pair.shape[2] == 0:
                raise ValueError('expected two independent matched probes')
            results = []
            for x in (pair[:, 0], pair[:, 1], pair.reshape(2, -1, pair.shape[-1])):
                a, b = map(response, x)
                results.append(dict(delta_log_p=b['log_rate'] - a['log_rate'], delta_S=b['total'] - a['total'], delta_log_one_plus_F=b['log_one_plus_F'] - a['log_one_plus_F'], delta_loss=b['mean_path_loss'] - a['mean_path_loss'], delta_rejection=b['rejection'] - a['rejection']))
            rows.append(dict(role='new' if name == new else 'old', before=before, after=after, repeats=results[:2], pooled=results[2]))
    return rows

def score(pilot, data_dir, output, name, depth):
    from .transport import swap_work
    stream = pilot / f'k{depth}'
    config = json.loads((stream / 'stream.json').read_text())
    if (config['status'], config['backward_rule'], config['depth'], tuple(config['order'])) != ('completed', 'cmcd_control', depth, ORDER):
        raise ValueError('expected the frozen CMCD development stream')
    _, s = components(data_dir, depth, 'shared', name, sigma_nm=config['sigma_nm'], backward_rule=config['backward_rule'])
    targets = sorted({x for old, new in contrasts(name) for x in (old, new + '-stage1', new)})
    weights = {tag: load_params(stream, tag, s) for tag in targets}

    def ratio(p, key, a, b, u, v):
        return s._swap(p, key, a, b, u, v, accelerated=True).log_ratio
    read = jax.jit(jax.vmap(ratio, in_axes=(None, 0, 0, 0, None, None)))
    for edges in (3, 6):
        start = time.monotonic()
        loc = output / f'{name}-{edges}'
        bank = json.loads((loc / 'bank.json').read_text())
        if (bank['name'], bank['edges'], bank['steps'], bank['repeats']) != (name, edges, 8192, 2):
            raise ValueError('incompatible probe')
        dest = loc / f'k{depth}'
        dest.mkdir(exist_ok=False)
        logs = {t: np.empty((2, 8192, edges), dtype=np.float32) for t in targets}
        for rep in range(2):
            with np.load(loc / f'states-{rep}.npz', allow_pickle=False) as pool:
                x, grid, seed = (pool['x'], pool['grid'], int(pool['seed']))
            if not np.array_equal(grid, bank['grid']) or x.shape != (8192, edges + 1, *s.initial.shape) or seed != 9310000 + 1000 * ORDER.index(name) + 10 * edges + rep:
                raise ValueError('inconsistent saved probe')
            key = jax.random.PRNGKey(seed + 10000 * depth)
            for j in range(edges):
                keys = jax.random.split(jax.random.fold_in(key, j), len(x))
                for i in range(0, len(x), 128):
                    sub = slice(i, i + 128)
                    inputs = (keys[sub], x[sub, j], x[sub, j + 1], grid[j], grid[j + 1])
                    for t, p in weights.items():
                        logs[t][rep, sub, j] = read(p, *inputs)
            print('scored', name, depth, edges, rep, time.monotonic() - start, flush=True)
        np.savez_compressed(dest / 'log_ratios.npz', **logs)
        rows = compare(name, logs)
        calls = sum((x.size for x in logs.values()))
        _write_json(dest / 'run.json', dict(stage='development_paired_response', name=name, depth=depth, edges=edges, device=jax.devices()[0].device_kind, seed=config['seed'], seconds=time.monotonic() - start, calls=calls, potential=calls * swap_work(depth).potential, comparisons=rows, status='completed'))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for option in ('pilot', 'data-dir', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--name', choices=ORDER, required=True)
    parser.add_argument('--depth', choices=(1, 2), type=int, help='omit to generate the shared probe pools')
    opts = vars(parser.parse_args())
    if opts['depth'] is None:
        opts.pop('depth')
        generate(**opts)
    else:
        score(**opts)

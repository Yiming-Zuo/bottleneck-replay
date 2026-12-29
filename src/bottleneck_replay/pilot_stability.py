import argparse
import json
import time
from pathlib import Path
import jax
import numpy as np
from scipy.special import logsumexp
from .anchor import compiled_sweeps, components, sample
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_ladder import selection
from .pilot_train import ORDER, load_params
from .transport import swap_work

def paired_prefixes(logs, gamma=0.5):
    if logs.shape not in ((2, 8192, 3, 2), (2, 8192, 6, 2)) or not np.isfinite(logs).all():
        raise ValueError('two complete probes with paired acceptance readings are required')
    results = {}
    for n in (1024, 4096, 16384):
        ell = np.minimum(logsumexp(logs[:, :n // 2], axis=1) - np.log(n // 2), 0)
        result = selection([(r[:, 0], r[:, 1]) for r in ell], gamma)
        result['improvement'] = np.exp(ell[:, :, 1]) - np.exp(ell[:, :, 0])
        results[str(n)] = result
    return results

def screen(data_dir, pilot, depth, name, edges=6):
    directory = pilot / 'ladders' / f'{name}-k{depth}-j{edges}'
    d = json.loads((directory / 'run.json').read_text())
    if d['status'] != 'completed' or d['name'] != name or d['edges'] != edges or (d['depth'] != depth) or (d['rule'] != 'cmcd_control'):
        raise ValueError('missing matched deployment')
    out = pilot / ('stability' if edges == 6 else 'stability-j3') / f'{name}-k{depth}'
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    _, s = components(data_dir, depth, 'shared', name, sigma_nm=d['sigma_nm'], backward_rule=d['rule'])
    params = load_params(pilot / f'k{depth}', name, s)
    grid, h = (np.array(d['grid']), d['step_sizes'])
    scan = compiled_sweeps(s, False)
    seed = (8930000 if edges == 6 else 8950000) + 10 * depth + tuple(TASKS).index(name)

    def pair(k, a, b, lo, hi):

        def score(active):
            return s._swap(params, k, a, b, lo, hi, accelerated=active).log_ratio
        return (score(False), score(True))
    read = jax.jit(jax.vmap(pair, in_axes=(0, 0, 0, None, None)))
    logs = np.empty((2, 8192, edges, 2), dtype=float)
    for rep, key in enumerate(jax.random.split(jax.random.PRNGKey(seed))):
        a, b, c = jax.random.split(key, 3)
        _, warm = sample(scan, None, grid, h, s.initial_pool(grid), a, 1024, chunk=512)
        _, (x, _, _, _) = sample(scan, None, grid, h, warm[0][-1], b, 16384, chunk=512)
        for j in range(edges):
            keys = jax.random.split(jax.random.fold_in(c, j), 8192)
            states = x[j % 2::2]
            for i in range(0, len(states), 128):
                sub = states[i:i + 128]
                pair_log = read(keys[i:i + 128], sub[:, j], sub[:, j + 1], grid[j], grid[j + 1])
                logs[rep, i:i + 128, j] = np.minimum(np.stack(pair_log, axis=-1), 0)
        print(name, depth, rep, time.monotonic() - start, flush=True)
    np.savez_compressed(out / 'paired.npz', log_acceptance=logs, grid=grid)
    cost = sum((s.sweep_work(grid, [False] * edges, p).potential for p in (0, 1))) / 2
    _write_json(out / 'run.json', dict(stage='development_stability', task=name, depth=depth, seed=seed, edges=edges, steps_per_repeat=16384, warmup=1024, prefixes=paired_prefixes(logs), generation_potential_per_repeat=int(cost * (16384 + 1024)), plain_read_potential_per_repeat=8192 * edges * swap_work(depth, False).potential, assisted_read_potential_per_repeat=8192 * edges * swap_work(depth, True).potential, elapsed_seconds=time.monotonic() - start))

def coverage_sensitivity(root, edges):
    cutoffs = {i / edges for i in range(edges + 1)}
    readings = {}
    folder = root / ('stability' if edges == 6 else 'stability-j3')
    for task in ORDER:
        for depth in (1, 2):
            path = folder / f'{task}-k{depth}'
            with np.load(path / 'paired.npz', allow_pickle=False) as data:
                logs = data['log_acceptance']
                if logs.shape != (2, 8192, edges, 2):
                    raise ValueError(f'incomplete paired measurements for {path}')
                ell = np.minimum(logsumexp(logs, axis=1) - np.log(8192), 0)
            reps = [(r[:, 0], r[:, 1]) for r in ell]
            readings[task, depth] = reps
            for plain, boosted in reps:
                gain = np.maximum(np.exp(boosted) - np.exp(plain), 0)
                if gain.sum():
                    cutoffs.update(np.minimum(1.0, np.cumsum(-np.sort(-gain)) / (gain.sum() * (1 - 1e-12))))
    cutoffs = sorted(cutoffs)
    candidates = sorted(set(cutoffs[1:] + [(a + b) / 2 for a, b in zip(cutoffs, cutoffs[1:])]))
    for gamma in candidates:
        if gamma <= 0:
            continue
        sets, fallbacks = ({}, [])
        for (task, depth), reps in readings.items():
            res = selection(reps, gamma)
            key = f'{task}-k{depth}'
            sets[key] = res['selected']
            if not res['resolved']:
                fallbacks.append(key)
        yield dict(coverage=float(gamma), unresolved=fallbacks, sets=sets, stored_fraction=sum(map(len, sets.values())) / (len(sets) * edges))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--task', required=True, choices=ORDER)
    parser.add_argument('--depth', required=True, type=int, choices=(1, 2))
    parser.add_argument('--edges', type=int, choices=(3, 6), default=6)
    args = parser.parse_args()
    screen(args.data_dir, args.pilot, args.depth, args.task, args.edges)

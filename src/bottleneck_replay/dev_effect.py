import argparse
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
from .ledger import rejection_ledger
from .anchor import components
from .dev_bank import curve, original_grid
from .dev_control import settings
from .dev_measure import batched_scan, draw, forecast, measure, tune
from .dev_report import load
from .dev_stream import stream_path, task_id
from .evaluation import recovery_overrides
from .molecular_run import _write_json
from .pilot_train import ORDER, load_params
from .protocol import FrozenKernel

class EdgeSampler:

    def __init__(self, sampler):
        self.sampler = sampler
        self._local = sampler._local

    def _swap(self, params, key, a, b, u, v, *, accelerated):
        updated, previous, left_endpoints, restore = params
        chosen = jnp.any((left_endpoints == u) & restore)
        weights = jax.tree_util.tree_map(lambda now, old: jnp.where(chosen, old, now), updated, previous)
        return self.sampler._swap(weights, key, a, b, u, v, accelerated=accelerated)

def edge_lanes(weights, grids, subsets):
    result = {}
    for label, (model, g) in grids.items():
        mask = np.isin(np.arange(len(g) - 1), subsets.get(label, ()))
        result[label] = ((weights[model], weights['before'], jnp.asarray(g[:-1], dtype=jnp.float32), jnp.asarray(mask)), g)
    return result

def run(pilot, root, data_dir, name, arrival, depth, edges):
    i, j = (ORDER.index(name), ORDER.index(arrival))
    if j < 1 or i > j:
        raise ValueError('invalid arrival')
    start = time.monotonic()
    base = stream_path(root, edges, depth)
    record = load(base / name)
    current = load(base / arrival)
    sigma = settings(pilot, depth)['sigma_nm']
    for task, c in ((name, record), (arrival, current)):
        if (c['name'], c['status'], c['depth'], c['edges'], c['rule'], c['stream_seed'], c['sigma_nm']) != (task, 'completed', depth, edges, 'cmcd_control', record['stream_seed'], sigma):
            raise ValueError('wrong trained checkpoint')
    h = curve(root, name)
    mol, s = components(data_dir, depth, 'shared', name, sigma_nm=sigma)
    seed = 9600000 + edges * 10000 + depth * 1000 + 100 * j + 10 * i
    out = base / 'effects' / f'{name}-at-{arrival}'
    out.mkdir(exist_ok=False, parents=True)
    w = {t: load_params(base / arrival, t, s) for t in ('before', 'final', 'mixed', '256')}
    info = dict(seed=seed, stream_seed=record['stream_seed'], name=name, arrival=arrival, edges=edges, depth=depth, device=jax.devices()[0].device_kind, status='started')
    _write_json(out / 'run.json', info)
    scan = batched_scan(s, True)
    if i == j:
        g = original_grid(pilot, name, edges)
        measure(out, mol, s, h, scan, {tag: (p, g) for tag, p in w.items()}, True, seed + 1, 'new')
    else:
        admission = record['admission']
        g = np.array(admission['grid'])
        if not np.array_equal(h(g), admission['h']):
            raise ValueError('not the frozen admission grid')

        def kernel(t):
            return FrozenKernel(w[t], task_id(name), tuple(g), tuple(h(g)), (True,) * edges)
        drops = recovery_overrides(kernel('before'), kernel('final'), admission['chosen'], rng=np.random.default_rng(seed), n_random=1)
        subsets = {label: sorted(fields) for label, fields in drops.items()}
        _, logs, _, _ = draw(scan, s, [w['final'], w['mixed']], [g, g], h, jax.random.PRNGKey(seed + 1), 8192)
        np.savez_compressed(out / 'pre.npz', grid=g, log_acceptance=logs)
        first = [forecast(log) for log in logs]
        delta = [rejection_ledger(f['rejection']).imbalance for f in first]
        info.update(grid=g, selected=subsets['bottleneck'], random=subsets['random_1'], H0=delta[0] - delta[1], pre=first, status='forecast')
        _write_json(out / 'run.json', info)
        ret, history = tune(scan, s, [w['final'], w['mixed']], g, h, jax.random.PRNGKey(seed + 2))
        info.update(retuned=ret, history=history, prior_potential=2 * (9216 + 3 * 1536) * (6 * (edges + 1) + edges * (depth + 1)), status='tuned')
        _write_json(out / 'run.json', info)
        grids = {label: (label, g) for label in ('before', 'final', 'mixed')}
        grids.update(ret_final=('final', ret[0]), ret_mixed=('mixed', ret[1]))
        if len(info['selected']) == edges:
            lanes = {t: (w[tag], grid) for t, (tag, grid) in grids.items()}
            info.update(recovery='before', random_recovery='before')
        else:
            grids['bottleneck'] = ('final', g)
            if info['random'] != info['selected']:
                grids['random_1'] = ('final', g)
            info.update(recovery='bottleneck', random_recovery='random_1' if 'random_1' in grids else 'bottleneck')
            lanes = edge_lanes(w, grids, subsets)
            scan = batched_scan(EdgeSampler(s), True)
        measure(out, mol, s, h, scan, lanes, True, seed + 3, 'old')
    info.update(status='completed', seconds=time.monotonic() - start)
    _write_json(out / 'run.json', info)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for arg in ('pilot', 'root', 'data-dir'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--name', choices=ORDER, required=True)
    ap.add_argument('--arrival', choices=ORDER[1:], required=True)
    ap.add_argument('--depth', type=int, choices=(1, 2), required=True)
    ap.add_argument('--edges', type=int, choices=(3, 6), required=True)
    run(**vars(ap.parse_args()))

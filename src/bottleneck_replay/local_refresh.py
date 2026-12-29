import argparse
import time
from pathlib import Path
import jax
import numpy as np
from .anchor import components
from .dev_bank import curve, original_grid
from .dev_measure import batched_scan, measure
from .dev_report import load
from .memory_report import trajectory
from .molecular_run import _write_json
from .order_fit import folder, seed_for
from .pilot_summary import checked_counts
from .pilot_train import load_params
from .protocol import Work

class RepeatedLocal:

    def __init__(self, sampler, moves):
        if not isinstance(moves, int) or moves < 1:
            raise ValueError('need a positive integer number of moves')
        self.moves = moves
        self.sampler = sampler
        self._swap = sampler._swap
        self.initial_pool = sampler.initial_pool

    def _local(self, keys, positions, grid, h):
        step = self.sampler._local
        x, prob = step(keys, positions, grid, h)
        if self.moves == 1:
            return (x, prob)

        def advance(idx, state):
            y, acc = state
            fresh = jax.vmap(lambda key: jax.random.fold_in(key, idx))(keys)
            y, p = step(fresh, y, grid, h)
            return (y, acc + p)
        x, total = jax.lax.fori_loop(1, self.moves, advance, (x, prob))
        return (x, total / self.moves)

    def sweep_work(self, grid, mask, parity):
        extra = (self.moves - 1) * len(grid) * (self.sampler.leapfrog_steps + 1)
        return self.sampler.sweep_work(grid, mask, parity) + Work(extra, extra)

def run(data_dir, pilot, prior, source, out, depth, base, moves):
    start = time.monotonic()
    source_dir = folder(source, 6, depth, base)
    fit = load(source_dir / 'fit')
    if (fit['seed'], fit['status'], fit['edges'], fit['depth'], fit['base']) != (seed_for(6, depth, base), 'completed', 6, depth, base):
        raise ValueError('incompatible order training')
    g = original_grid(pilot, 'AP', 6)
    h = curve(prior, 'AP')
    recorded = load(source_dir / 'AP')
    if recorded['status'] != 'completed' or not np.array_equal(recorded['grid'], g) or (not np.array_equal(recorded['h'], h(g))):
        raise ValueError('not the original fixed AP evaluation grid')
    mol, s = components(data_dir, depth, 'shared', 'AP', sigma_nm=fit['sigma_nm'], backward_rule='cmcd_control')
    wrapper = RepeatedLocal(s, moves)
    seed = 13000000 + 100 * depth + base
    lanes = {tag: (load_params(source_dir / 'fit', tag, s), g) for tag in ('root', 'P')}
    dest = out / 'refresh' / f'k{depth}-b{base}-m{moves}'
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(stage='development_AP_local_refresh', depth=depth, base=base, moves=moves, grid=g, h=h(g), seed=seed, training_seed=fit['seed'], device=jax.devices()[0].device_kind, status='measuring', potential_per_step=42 * moves + 6 * (depth + 1))
    _write_json(dest / 'run.json', meta)
    print(dest, 'start', meta['device'], flush=True)
    result = measure(dest, mol, wrapper, h, batched_scan(wrapper, True), lanes, True, seed, 'accelerator')
    arm = dest / 'accelerator'
    if result['potential'] != meta['potential_per_step'] * 2 * 2 * (8192 + 32768 + 2048):
        raise ValueError('work mismatch')
    meta['records'] = {}
    for label, record in result['records'].items():
        for i, prod in enumerate(record['production']):
            checked_counts(arm / f'{label}-production-{i}.npz', prod, g, True)
            if prod['work']['potential'] != 32768 * meta['potential_per_step'] or prod['work']['network'] != 32768 * 6 * (depth + 1):
                raise ValueError('inconsistent per-lane accounting')
        meta['records'][label] = {part: trajectory(arm, label, part) for part in ('probe', 'production')}
    meta.update(status='completed', seconds=time.monotonic() - start, potential=result['potential'])
    _write_json(dest / 'run.json', meta)
    print(dest, 'completed', meta['seconds'], flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for arg in ('data-dir', 'pilot', 'prior', 'source', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    for arg in ('depth', 'base'):
        p.add_argument('--' + arg, type=int, choices=(1, 2), required=True)
    p.add_argument('--moves', type=int, choices=(1, 4), required=True)
    run(**vars(p.parse_args()))

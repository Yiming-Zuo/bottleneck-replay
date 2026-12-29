import argparse
import json
from pathlib import Path
import time
import jax
import numpy as np
from .anchor import components, compiled_sweeps, sample, trace
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_train import ORDER, load_params

def measure(data_dir, pilot, name):
    directory = pilot / 'extended' / name
    directory.mkdir(parents=True, exist_ok=False)
    task = tuple(TASKS).index(name)
    seed = 8940000 + task
    report = dict(stage='development_exposure', task=name, seed=seed, edges=3, device=jax.devices()[0].device_kind, warmup=1024, steps=65536, records={})
    for depth in (0, 1, 2):
        path = pilot / 'ladders' / f'{name}-k{depth}-j3' if depth else pilot / 'bank' / f'{name}-3'
        settings = json.loads((path / 'run.json').read_text())
        if settings['status'] != 'completed' or settings['edges'] != 3:
            raise ValueError('missing three-edge setting')
        if depth and (settings['rule'] != 'cmcd_control' or settings['depth'] != depth or settings['name'] != name):
            raise ValueError('molecular configuration mismatch')
        start = time.monotonic()
        grid, h = (np.asarray(settings['grid']), settings['step_sizes'])
        molecule, s = components(data_dir, depth or 1, 'shared', name, sigma_nm=settings.get('sigma_nm', 0.002), backward_rule='cmcd_control')
        params = load_params(pilot / f'k{depth}', name, s) if depth else None
        scan = compiled_sweeps(s, bool(depth))
        a, b = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), depth))
        _, warm = sample(scan, params, grid, h, s.initial_pool(grid), a, report['warmup'], chunk=1024)
        t0 = time.monotonic()
        _, data = sample(scan, params, grid, h, warm[0][-1], b, report['steps'], chunk=1024)
        t1 = time.monotonic()
        result = trace(s, molecule, grid, data, bool(depth), task)
        result.save(directory / f'k{depth}.npz')
        row = result.summary()
        row.update(compile_and_warmup=t0 - start, run_seconds=t1 - t0)
        report['records'][str(depth)] = row
        if depth == 2:
            report['status'] = 'completed'
        _write_json(directory / 'run.json', report)
        print(name, depth, row['round_trips'], row['observed_rate_per_potential'], t1 - t0, flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--task', required=True, choices=ORDER)
    args = parser.parse_args()
    measure(args.data_dir, args.pilot, args.task)

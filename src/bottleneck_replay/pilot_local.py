import argparse
import json
from pathlib import Path
import time
import jax
import numpy as np
from .anchor import compiled_sweeps, components, sample, trace
from .ledger import rejection_ledger
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_ladder import mean_acceptance
from .pilot_train import ORDER, load_params

def measure(data_dir, pilot, name):
    settings = json.loads((pilot / 'ladders' / f'{name}-k1-j6' / 'run.json').read_text())
    if settings.get('status') != 'completed' or settings['name'] != name or settings['depth'] != 1 or (settings['edges'] != 6) or (settings['rule'] != 'cmcd_control'):
        raise ValueError('missing six-edge deployment')
    out = pilot / 'local' / name
    out.mkdir(parents=True, exist_ok=False)
    grid, h = (np.asarray(settings['grid']), settings['step_sizes'])
    task = tuple(TASKS).index(name)
    seed = 8970000 + task
    rows = {'5': dict(returns=settings['production']['round_trips'], eta=settings['production']['observed_rate_per_potential'], log_error=settings['log_error'], source=f'ladders/{name}-k1-j6')}
    for leapfrog in (2, 10):
        start = time.monotonic()
        molecule, sampler = components(data_dir, 1, 'shared', name, leapfrog, settings['sigma_nm'], settings['rule'])
        params = load_params(pilot / 'k1', name, sampler)
        scan = compiled_sweeps(sampler, True)

        def draw(key, burn, steps):
            k1, k2 = jax.random.split(key)
            _, warm = sample(scan, params, grid, h, sampler.initial_pool(grid), k1, burn, chunk=512)
            return sample(scan, params, grid, h, warm[0][-1], k2, steps, chunk=512)[1]
        a, b = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), leapfrog))
        probe = draw(a, 512, 2048)
        np.savez_compressed(out / f'probe-{leapfrog}.npz', log_acceptance=probe[1], grid=grid)
        predicted = rejection_ledger(-np.expm1(mean_acceptance(probe[1]))).round_trip_rate
        measured = trace(sampler, molecule, grid, draw(b, 1024, 8192), True, task)
        measured.save(out / f'count-{leapfrog}.npz')
        s = measured.summary()
        obs = s['observed_rate_per_step']
        rows[str(leapfrog)] = dict(returns=s['round_trips'], eta=s['observed_rate_per_potential'], log_error=float(np.log(predicted / obs)) if min(predicted, obs) > 0 else None, elapsed_seconds=time.monotonic() - start)
        _write_json(out / 'run.json', dict(task=name, seed=seed, local=rows, device=jax.devices()[0].device_kind))
        print(name, leapfrog, rows[str(leapfrog)], flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--task', required=True, choices=ORDER)
    args = parser.parse_args()
    measure(args.data_dir, args.pilot, args.task)

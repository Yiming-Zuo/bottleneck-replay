import argparse
from pathlib import Path
import time
import jax
import numpy as np
from .anchor import components, sample, trace, tune
from .molecular_run import _write_json
from .molecules import TASKS

def run(data_dir, output, name, edges, seed):
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    molecule, sampler = components(data_dir, 1, 'shared', name=name)
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    scan, grid, h, history = tune(sampler, keys[0], edges)
    report = dict(stage='development', task=name, edges=edges, seed=seed, grid=grid, step_sizes=h, tuning=history, device=jax.devices()[0].device_kind, tuning_seconds=time.monotonic() - start)
    _write_json(output / 'run.json', report)
    for key, phase in zip(keys[1:], ('training', 'production')):
        a, b = jax.random.split(key)
        t0 = time.monotonic()
        _, warm = sample(scan, None, grid, h, sampler.initial_pool(grid), a, 1024, chunk=512)
        t1 = time.monotonic()
        _, data = sample(scan, None, grid, h, warm[0][-1], b, 8192, chunk=512)
        t2 = time.monotonic()
        result = dict(warmup_seconds=t1 - t0, run_seconds=t2 - t1, steps=8192, mean_hmc=data[3].mean(axis=0))
        if phase == 'training':
            np.save(output / 'train.npy', data[0])
        else:
            observed = trace(sampler, molecule, grid, data, False, tuple(TASKS).index(name))
            observed.save(output / 'plain.npz')
            result.update(observed.summary())
            report['status'] = 'completed'
        report[phase] = result
        report['elapsed_seconds'] = time.monotonic() - start
        _write_json(output / 'run.json', report)
        print(name, edges, phase, result.get('round_trips'), t2 - t1, flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=('ALDP', 'AP', 'AK'), required=True)
    args = parser.parse_args()
    for j in (3, 6, 12):
        run(args.data_dir, args.output / f'{args.task}-{j}', args.task, j, 8800000 + 100 * tuple(TASKS).index(args.task) + j)

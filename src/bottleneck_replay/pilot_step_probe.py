import argparse
import json
from pathlib import Path
import time
import jax
import numpy as np
from .anchor import compiled_sweeps, components, sample, trace
from .ledger import log_ele_quantities
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_ladder import mean_acceptance

def probe(data_dir, output):
    start = time.monotonic()
    _, sampler = components(data_dir, 1, 'shared', 'AP')
    folder = output / 'AP-6'
    dest = folder / 'local-step'
    dest.mkdir(exist_ok=False)
    rows = []
    for rep in range(2):
        with np.load(folder / f'states-{rep}.npz', allow_pickle=False) as pool:
            grid, h = (pool['grid'], pool['h'])
            x = pool['x'][:, 5]
            if x.shape != (8192, 27, 3) or len(grid) != 7 or int(pool['seed']) != 9311060 + rep:
                raise ValueError('expected the AP six-edge development pool')
        key = 9341060 + rep
        keys = jax.random.split(jax.random.PRNGKey(key), len(x))
        steps = h[5] / 1.2 ** np.arange(5)
        acceptance, jump = ([], [])
        for step in steps:
            rates, sq = ([], [])
            for i in range(0, len(x), 128):
                pos = x[i:i + 128]
                new, prob = sampler._local(keys[i:i + 128], pos, np.full(128, grid[5], np.float32), np.full(128, step, np.float32))
                rates.append(np.asarray(prob))
                sq.append(np.square(np.asarray(new, dtype=float) - pos).sum(axis=(1, 2)))
            acceptance.append(np.concatenate(rates))
            jump.append(np.concatenate(sq))
        if not np.isfinite([acceptance, jump]).all():
            raise FloatingPointError('nonfinite local diagnostics')
        np.savez_compressed(dest / f'paired-{rep}.npz', steps=steps, acceptance=acceptance, jump_sq_nm2=jump)
        rows.append(dict(seed=key, grid_coordinate=grid[5], steps=steps, mean_acceptance=np.mean(acceptance, axis=1), mean_jump_sq_nm2=np.mean(jump, axis=1)))
        print(rows[-1], flush=True)
    _write_json(dest / 'run.json', dict(stage='development_local_step', name='AP', edges=6, replica=5, device=jax.devices()[0].device_kind, potential=2 * len(steps) * len(x) * (sampler.leapfrog_steps + 1), seconds=time.monotonic() - start, repeats=rows))

def plain_control(data_dir, output, rep, arm):
    start = time.monotonic()
    folder = output / 'AP-6'
    bank = json.loads((folder / 'bank.json').read_text())
    if (bank['name'], bank['edges']) != ('AP', 6):
        raise ValueError('expected AP with six edges')
    grid, h = (np.array(bank['grid']), np.array(bank['h']))
    if arm == 'reduced':
        h[5] /= 1.2 ** 2
    elif arm != 'original':
        raise ValueError('unknown control')
    dest = folder / f'pt-{rep}-{arm}'
    dest.mkdir(exist_ok=False)
    mol, sampler = components(data_dir, 1, 'shared', 'AP')
    scan = compiled_sweeps(sampler, False)
    seed = 9351060 + rep
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 4))
    for label, steps in (('probe', 8192), ('production', 32768)):
        _, warm = sample(scan, None, grid, h, sampler.initial_pool(grid), next(keys), 1024, chunk=512)
        _, data = sample(scan, None, grid, h, warm[0][-1], next(keys), steps, chunk=512)
        measured = trace(sampler, mol, grid, data, False, tuple(TASKS).index('AP'))
        measured.save(dest / f'{label}.npz')
        if label == 'probe':
            log_p = -np.log(2) - log_ele_quantities(mean_acceptance(data[1]))[3]
        print(label, rep, arm, time.monotonic() - start, flush=True)
    result = measured.summary()
    _write_json(dest / 'run.json', dict(stage='development_plain_step', name='AP', edges=6, seed=seed, device=jax.devices()[0].device_kind, grid=grid, h=h, arm=arm, warmup_each=1024, probe_steps=8192, production_steps=32768, predicted_rate=np.exp(log_p), per_replica_acceptance=data[3].mean(axis=0, dtype=float), production=result, seconds=time.monotonic() - start, status='completed'))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--rep', type=int, choices=(0, 1))
    parser.add_argument('--arm', choices=('original', 'reduced'))
    args = parser.parse_args()
    if args.rep is None and args.arm is None:
        probe(args.data_dir, args.output)
    elif args.rep is not None and args.arm is not None:
        plain_control(**vars(args))
    else:
        parser.error('supply both --rep and --arm for PT controls')

import argparse
import json
from pathlib import Path
import time
import jax
import numpy as np
from .anchor import compiled_sweeps, components, sample, trace
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_train import ORDER
from .schedule import validate_ladder

def step_update(steps, block):
    h, x = (np.asarray(steps), np.asarray(block))
    if h.ndim != 1 or x.ndim != 2 or x.shape[1] != len(h) or (not len(x)) or (not np.all(np.isfinite(h) & (h > 0))) or (not np.all((0 <= x) & (x <= 1))):
        raise ValueError('invalid HMC window')
    a = x.mean(axis=0, dtype=float)
    return h * np.where((a < 0.8) | (a > 0.9), np.clip(np.exp(2 * (a - 0.85)), 1 / 1.2, 1.2), 1.0)

def curve(root, name):
    cfg = json.loads((root / 'steps' / name / 'run.json').read_text())
    if cfg['name'] != name or cfg['status'] != 'validated':
        raise ValueError('need an independently checked, frozen step curve')
    knots = validate_ladder(cfg['knots'])
    h = np.asarray(cfg['frozen'])
    if h.shape != knots.shape or not np.all(np.isfinite(h) & (h > 0)):
        raise ValueError('invalid frozen steps')
    return lambda g: np.interp(validate_ladder(g), knots, h)

def original_grid(pilot, name, edges):
    r = json.loads((pilot / 'bank' / f'{name}-{edges}' / 'run.json').read_text())
    if (r['status'], r['task'], r['edges'], len(r['grid'])) != ('completed', name, edges, edges + 1):
        raise ValueError('mismatched plain ladder')
    return validate_ladder(r['grid'])

def build(pilot, data_dir, root, name):
    start = time.monotonic()
    dest = root / 'steps' / name
    dest.mkdir(parents=True, exist_ok=False)
    mol, s = components(data_dir, 1, 'shared', name)
    scan = compiled_sweeps(s, False)
    seed = 9410000 + 1000 * ORDER.index(name)

    def key(i):
        return jax.random.fold_in(jax.random.PRNGKey(seed), i)
    grid = original_grid(pilot, name, 6)
    report = dict(name=name, seed=seed, knots=grid, status='warming', windows=[], device=jax.devices()[0].device_kind, checks={}, pools={})
    _write_json(dest / 'run.json', report)
    h = 0.0016 / np.sqrt(1 + 3 * grid)
    _, warm = sample(scan, None, grid, h, s.initial_pool(grid), key(0), 512, chunk=256)
    report['first_512_seconds'] = time.monotonic() - start
    x = warm[0][-1]
    for i in range(12):
        _, batch = sample(scan, None, grid, h, x, key(1 + i), 256, chunk=256)
        x = batch[0][-1]
        report['windows'].append(dict(h=h, rate=batch[3].mean(axis=0, dtype=float)))
        h = step_update(h, batch[3])
    steps = np.median([r['h'] for r in report['windows'][-5:]], axis=0)
    report.update(frozen=steps, status='frozen', warmup_potential=(512 + 12 * 256) * 48)
    _write_json(dest / 'run.json', report)
    ok = True
    for j in (3, 6):
        g = original_grid(pilot, name, j)
        h = np.interp(g, grid, steps)
        for rep, phase in enumerate(('check0', 'check1', 'train', 'control')):
            if phase == 'control' and (name == 'AK' or j != 6):
                continue
            if phase in ('train', 'control') and (not ok):
                continue
            t = time.monotonic()
            a, b = jax.random.split(key(100 * j + rep))
            _, warm = sample(scan, None, g, h, s.initial_pool(g), a, 1024, chunk=256)
            _, batch = sample(scan, None, g, h, warm[0][-1], b, 8192, chunk=256)
            label = f'j{j}-{phase}'
            row = dict(grid=g, h=h, seconds=time.monotonic() - t, rate=batch[3].mean(axis=0, dtype=float), warmup=1024, steps=8192, potential=9216 * (6 * (j + 1) + j))
            if rep < 2:
                z = batch[0][::8]
                keys = jax.random.split(key(100 * j + rep + 20), len(z) * len(g))
                pos = z.reshape(-1, *z.shape[2:])
                movement = []
                for offset in range(0, len(pos), 128):
                    ids = np.arange(offset, offset + 128) % len(g)
                    sub = pos[offset:offset + 128]
                    moved, _ = s._local(keys[offset:offset + 128], sub, g[ids].astype('f'), h[ids].astype('f'))
                    movement.append(np.square(np.asarray(moved, dtype=float) - sub).sum(axis=(1, 2)))
                jump = np.concatenate(movement).reshape(len(z), len(g))
                row.update(jump_sq_nm2=jump.mean(axis=0), diagnostic_potential=6 * len(pos))
                row['usable'] = bool(min(row['rate']) >= 0.7 and np.all(row['jump_sq_nm2'] > 0))
                ok &= row['usable']
                trace(s, mol, g, batch, False, tuple(TASKS).index(name)).save(dest / f'{label}.npz')
                np.save(dest / f'{label}-jumps.npy', jump)
                report['checks'][label] = row
            else:
                np.save(dest / f'{label}.npy', batch[0])
                report['pools'][label] = row
            _write_json(dest / 'run.json', report)
            print(name, label, np.round(row['rate'], 3), round(row['seconds'], 2), flush=True)
    report.update(status='validated' if ok else 'failed_check', seconds=time.monotonic() - start)
    _write_json(dest / 'run.json', report)
    if not ok:
        raise RuntimeError('at least one frozen local kernel failed the development screen')
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for arg in ('pilot', 'data-dir', 'root'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--name', choices=ORDER, required=True)
    build(**vars(ap.parse_args()))

import argparse
import json
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
from .anchor import compiled_sweeps, components, trace
from .dev_bank import curve, original_grid
from .dev_control import settings
from .ledger import log_ele_quantities
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_ladder import mean_acceptance
from .pilot_train import ORDER, load_params
from .schedule import tune_schedule

def batched_scan(sampler, mask):
    return jax.jit(jax.vmap(compiled_sweeps(sampler, mask), in_axes=(0, 0, 0, 0, None, None)))

def draw(scan, sampler, params, grids, step_fn, key, length, warm=1024, chunk=512):
    if len(params) != len(grids) or not len(grids) or min(warm, length, chunk) < 2 or (warm | length | chunk) % 2:
        raise ValueError('nonempty lanes with matching grids and even exposure required')
    h = jnp.array([step_fn(g) for g in grids], dtype=jnp.float32)
    g = jnp.asarray(grids, dtype=jnp.float32)
    x = jnp.asarray(np.stack([sampler.initial_pool(grid) for grid in grids]))
    weights = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *params)
    parts = []
    for k, size, keep in zip(jax.random.split(key), (warm, length), (False, True), strict=True):
        for offset in range(0, size, chunk):
            m = min(size - offset, chunk)
            ids = jnp.arange(offset, offset + m, dtype=jnp.uint32)
            keys = jax.vmap(lambda i: jax.random.fold_in(k, i))(ids)
            x, _, batch = scan(weights, x, g, h, keys, jnp.zeros(m // 2, dtype=bool))
            pos, logs, events, hmc = jax.device_get(batch)
            if not np.isfinite(pos).all() or not np.isfinite(hmc).all() or any((not np.isfinite(logs[:, p::2, p::2]).all() for p in (0, 1))):
                raise FloatingPointError('nonfinite matched sweep')
            if keep:
                parts.append((pos, logs, events, hmc))
    return tuple((np.concatenate(items, axis=1) for items in zip(*parts, strict=True)))

def forecast(logs):
    ell = mean_acceptance(logs)
    r, total, _, b, f = log_ele_quantities(ell)
    if not np.isfinite([b, f]).all():
        raise FloatingPointError('unidentified path probability')
    return dict(ell=ell, rejection=r, S=total, log1B=b, log1F=f, log_rate=-np.log(2) - b, gI=b - f)

def tune(scan, sampler, params, grid, step_fn, key):
    grids = [grid.copy() for _ in params]
    tuning = []
    for i in range(3):
        _, logs, _, hmc = draw(scan, sampler, params, grids, step_fn, jax.random.fold_in(key, i), 1024, 512)
        stats = [forecast(x) for x in logs]
        tuning.append(dict(grids=grids, stats=stats, hmc=hmc.mean(axis=1)))
        grids = [tune_schedule(g, s['rejection']) for g, s in zip(grids, stats, strict=True)]
    return (grids, tuning)

def measure(out, mol, sampler, step_fn, scan, lanes, mask, seed, group, repeats=2, steps=32768):
    tags = list(lanes)
    params, grids = zip(*lanes.values(), strict=True)
    m = np.broadcast_to(np.asarray(mask, bool), (len(grids[0]) - 1,))
    report = dict(group=group, seed=seed, repeats=repeats, length=steps, mask=m, records={})
    directory = out / group
    directory.mkdir()
    for tag, g in zip(tags, grids, strict=True):
        report['records'][tag] = dict(grid=g, h=step_fn(g), probe=[], production=[])
    start = time.monotonic()
    for phase, n in (('probe', 8192), ('production', steps)):
        for rep in range(repeats):
            t = time.monotonic()
            key = jax.random.fold_in(jax.random.PRNGKey(seed), rep + (0 if phase == 'probe' else 100))
            data = draw(scan, sampler, params, grids, step_fn, key, n)
            elapsed = time.monotonic() - t
            for lane, (tag, g) in enumerate(zip(tags, grids, strict=True)):
                batch = tuple((x[lane] for x in data))
                file = directory / f'{tag}-{phase}-{rep}.npz'
                if phase == 'probe':
                    np.savez_compressed(file, grid=g, log_acceptance=batch[1], accepted=batch[2], hmc=batch[3])
                    row = forecast(batch[1])
                else:
                    measured = trace(sampler, mol, g, batch, m, tuple(TASKS).index(mol.task))
                    measured.save(file)
                    row = measured.summary()
                row.update(mean_hmc=batch[3].mean(axis=0, dtype=float), ensemble_seconds=elapsed)
                report['records'][tag][phase].append(row)
            del batch, data
            if phase == 'probe' and rep == repeats - 1:
                for tag, rec in report['records'].items():
                    with_probes = [np.asarray(row['ell']) for row in rec['probe']]
                    rec['prediction'] = forecast(np.asarray(with_probes))
            _write_json(directory / 'run.json', report)
            print(out.name, group, phase, rep, round(elapsed, 2), flush=True)
    calls = sum((sampler.sweep_work(grids[0], m, p).potential for p in (0, 1))) / 2
    report.update(status='completed', seconds=time.monotonic() - start, potential=int(calls * repeats * len(tags) * (8192 + steps + 2 * 1024)))
    _write_json(directory / 'run.json', report)
    return report

def run(pilot, root, data_dir, name, depth, edges):
    start = time.monotonic()
    cfg = settings(pilot, depth)
    h = curve(root, name)
    g = original_grid(pilot, name, edges)
    out = root / 'paired' / f'{name}-k{depth}-j{edges}'
    out.mkdir(exist_ok=False, parents=True)
    seed = 9420000 + 1000 * ORDER.index(name) + 100 * depth + 10 * edges
    mol, s = components(data_dir, depth, 'shared', name, sigma_nm=cfg['sigma_nm'])
    checkpoints = ORDER if name != 'AK' else ORDER[1:]
    w = {t: load_params(pilot / f'k{depth}', t, s) for t in checkpoints}
    old = {}
    if name != 'AK':
        src = root / 'control' / f'{name}-k{depth}'
        config = json.loads((src / 'run.json').read_text())
        if (config['status'], config['source'], config['name'], config['depth']) != ('completed', cfg['seed'], name, depth):
            raise ValueError('wrong opportunity control')
        old = {'old_' + t: load_params(src, t, s) for t in ORDER[ORDER.index(name) + 1:]}
    info = dict(stage='matched_development', seed=seed, base=cfg['seed'], name=name, depth=depth, edges=edges, device=jax.devices()[0].device_kind, status='tuning', models=checkpoints, grid=g, h=h(g), opportunities=list(old))
    _write_json(out / 'run.json', info)
    scan = batched_scan(s, True)
    tuned, history = tune(scan, s, list(w.values()), g, h, jax.random.PRNGKey(seed))
    with np.load(root / 'steps' / name / f'j{edges}-check0.npz') as checks:
        plain = mean_acceptance(checks['log_acceptance'])
    acc = history[0]['stats'][checkpoints.index(name)]['ell']
    mask = acc > plain
    info.update(status='measuring', tuning=history, plain=plain, admission=acc, mask=mask, tuning_seconds=time.monotonic() - start, grids=tuned, tuning_potential=len(w) * 3 * 1536 * (6 * (edges + 1) + edges * (1 + depth)))
    _write_json(out / 'run.json', info)
    print(out.name, 'tuned', np.round(info['tuning_seconds'], 2), mask, flush=True)
    fixed = {t: (p, g) for t, p in (w | old).items()}
    lanes = fixed | {'ret_' + t: (w[t], q) for t, q in zip(checkpoints, tuned, strict=True)}
    measure(out, mol, s, h, scan, lanes, True, seed + 1, 'accelerator')
    if not mask.all():
        measure(out, mol, s, h, batched_scan(s, mask), fixed, mask, seed + 2, 'deployment')
    info.update(status='completed', seconds=time.monotonic() - start, deployment_source='accelerator' if mask.all() else 'deployment')
    _write_json(out / 'run.json', info)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for arg in ('pilot', 'root', 'data-dir'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--name', choices=ORDER, required=True)
    ap.add_argument('--depth', choices=(1, 2), type=int, required=True)
    ap.add_argument('--edges', choices=(3, 6), type=int, required=True)
    run(**vars(ap.parse_args()))

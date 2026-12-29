import argparse
import json
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
from .anchor import components
from .anchor_fit import checkpoint, optimizer_step
from .dev_bank import curve, original_grid
from .molecular_run import _write_json
from .pilot_train import ORDER, load_params, save_params
from .transport import swap_work

def training_work(depth, pairs):
    out = {k: v * pairs for k, v in swap_work(depth)._asdict().items()}
    return dict(**out, potential_hvp=2 * depth * pairs, network_backward=2 * (depth + 1) * pairs)

def settings(pilot, depth):
    stream = pilot / f'k{depth}'
    cfg = json.loads((stream / 'stream.json').read_text())
    if (cfg['status'], cfg['depth'], cfg['backward_rule'], tuple(cfg['order']), cfg['updates'], cfg['batch'], cfg['training_edges']) != ('completed', depth, 'cmcd_control', ORDER, 256, 64, 6):
        raise ValueError('unexpected first-pilot training history')
    return cfg

def train(pilot, root, data_dir, name, depth):
    cfg = settings(pilot, depth)
    dest = root / 'control' / f'{name}-k{depth}'
    dest.mkdir(parents=True, exist_ok=False)
    _, s = components(data_dir, depth, 'shared', name, sigma_nm=cfg['sigma_nm'])
    g = original_grid(pilot, name, 6)
    h = curve(root, name)(g)
    x = np.load(root / 'steps' / name / 'j6-control.npy', allow_pickle=False)
    if x.shape != (8192, 7, *s.initial.shape) or not np.isfinite(x).all():
        raise ValueError('wrong control pool')
    bank, grid = (jnp.asarray(x), jnp.asarray(g, dtype=jnp.float32))
    opt, update = optimizer_step(s, microbatch=32, batch_size=64)
    report = dict(stage='development_old_only', name=name, depth=depth, source=cfg['seed'], device=jax.devices()[0].device_kind, grid=g, h=h, arms={}, status='started')
    _write_json(dest / 'run.json', report)
    for i in range(ORDER.index(name) + 1, 3):
        old, new = (ORDER[i - 1], ORDER[i])
        p = load_params(pilot / f'k{depth}', old, s)
        state = opt.init(p)
        key = jax.random.fold_in(jax.random.PRNGKey(cfg['seed']), i)
        t = time.monotonic()
        losses = []
        for n in range(1, 257):
            p, state, loss, norm = update(p, state, jax.random.fold_in(key, n), bank, grid)
            losses.append((float(loss), float(norm)))
            if not np.isfinite(losses[-1]).all():
                raise FloatingPointError(f'{name} control at {new}, step {n}')
            if n == 1:
                cold = time.monotonic() - t
        row = dict(before=old, arrival=new, updates=256, batch=64, loss_gradient=losses, seconds=time.monotonic() - t, first_seconds=cold, work=training_work(depth, 256 * 64))
        report['arms'][new] = row
        save_params(dest, new, p)
        (dest / new).mkdir()
        checkpoint(dest / new, p, state, row)
        _write_json(dest / 'run.json', report)
        print(name, depth, new, row['seconds'], flush=True)
    report['status'] = 'completed'
    _write_json(dest / 'run.json', report)
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for arg in ('pilot', 'root', 'data-dir'):
        ap.add_argument('--' + arg, type=Path, required=True)
    ap.add_argument('--name', choices=ORDER[:-1], required=True)
    ap.add_argument('--depth', choices=(1, 2), type=int, required=True)
    train(**vars(ap.parse_args()))

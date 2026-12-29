import json
import time
import jax
import numpy as np
from .anchor import components
from .dev_bank import curve
from .dev_measure import batched_scan, forecast, measure
from .molecular_run import _write_json
from .order_fit import common_args, experiment, folder, pool, seed_for, targets
from .pilot_train import ORDER, load_params
from .transport import swap_work

def common_path_metrics(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not values.size or (not np.isfinite(values).all()):
        raise ValueError('expected finite frame-by-edge log weights')
    skl = -0.5 * values.mean(axis=0)
    return dict(skl=skl.mean(), skl_edges=skl, **forecast(np.minimum(values, 0.0)))

def path_scores(s, weights, x, grid, key):

    def trial(p, k, a, b, u, v):
        return s._swap(p, k, a, b, u, v, accelerated=True).log_ratio
    read = jax.jit(jax.vmap(trial, in_axes=(None, 0, 0, 0, None, None)))
    if x.shape != (8192, len(grid), *s.initial.shape):
        raise ValueError('wrong held-out pool')
    logs = {t: np.empty((len(x), len(grid) - 1), dtype=np.float32) for t in weights}
    for j in range(len(grid) - 1):
        keys = jax.random.split(jax.random.fold_in(key, j), len(x))
        for index in range(0, len(x), 128):
            block = slice(index, index + 128)
            args = (keys[block], jax.device_put(x[block, j]), jax.device_put(x[block, j + 1]), grid[j], grid[j + 1])
            for tag, p in weights.items():
                logs[tag][block, j] = read(p, *args)
    return logs

def run(pilot, prior, data_dir, out, edges, depth, base, name):
    t = time.monotonic()
    root = folder(out, edges, depth, base)
    seed = seed_for(edges, depth, base)
    fit = json.loads((root / 'fit' / 'run.json').read_text())
    _, _, grids, sigma = experiment(pilot, prior, edges, depth)
    if (fit['status'], fit['seed'], fit['edges'], fit['depth'], fit['sigma_nm']) != ('completed', seed, edges, depth, sigma):
        raise ValueError('wrong trained stream')
    dest = root / name
    dest.mkdir(exist_ok=False)
    mol, s = components(data_dir, depth, 'shared', name, sigma_nm=sigma)
    g = grids[name]
    h = curve(prior, name)
    x = pool(root, name, 'metric', g, s, seed)
    w = {tag: load_params(root / 'fit', tag, s) for tag in targets(name)}
    draws = seed + 300 + 10 * ORDER.index(name)
    meta = dict(stage='order_evaluation', seed=seed, device=jax.devices()[0].device_kind, name=name, depth=depth, base=base, edges=edges, grid=g, h=h(g), path_seed=draws, measurement_seed=draws + 1, status='started')
    _write_json(dest / 'run.json', meta)
    logs = path_scores(s, w, x, g, jax.random.PRNGKey(draws))
    scores = {tag: common_path_metrics(r) for tag, r in logs.items()}
    np.savez_compressed(dest / 'ratios.npz', **logs)
    meta.update(scores=scores, path_seconds=time.monotonic() - t, status='measuring', path_potential=len(x) * len(w) * edges * swap_work(depth).potential)
    _write_json(dest / 'run.json', meta)
    print(name, 'common', len(w), round(meta['path_seconds'], 1), flush=True)
    lanes = {tag: (p, g) for tag, p in w.items()}
    r = measure(dest, mol, s, h, batched_scan(s, True), lanes, True, draws + 1, 'accelerator')
    meta.update(status='completed', measurement_potential=r['potential'], seconds=time.monotonic() - t)
    _write_json(dest / 'run.json', meta)
    print(name, 'completed', round(meta['seconds'], 1), flush=True)
if __name__ == '__main__':
    ap = common_args()
    ap.add_argument('--name', choices=ORDER, required=True)
    run(**vars(ap.parse_args()))

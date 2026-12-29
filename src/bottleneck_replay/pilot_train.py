import argparse
import json
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np
from .anchor import components
from .anchor_fit import optimizer_step, restore
from .molecular_run import _write_json
ORDER = ('ALDP', 'AP', 'AK')

def anchor_params(directory, sampler):
    config = json.loads((directory / 'run.json').read_text())
    if config['encoding'] != 'shared' or config.get('backward_rule') != 'cmcd_control' or config['completed'] != 4000 or (config['depth'] != sampler.model.steps) or (config['sigma_nm'] != sampler.model.initial_sigma_nm):
        raise ValueError('use the 4000-update shared CMCD anchor for this depth')
    template = sampler.model.init(jax.random.PRNGKey(0), sampler.graph, sampler.initial)
    opt, _ = optimizer_step(sampler, config['microbatch'])
    fields = ('seed', 'grid', 'bank_seed', 'encoding', 'depth', 'backward_rule', 'sigma_nm')
    params, _, saved = restore(directory, template, opt.init(template), {k: config[k] for k in fields})
    if saved['progress'] != config['progress']:
        raise ValueError('stale checkpoint')
    return params

def save_params(directory, name, params):
    np.savez(directory / (name + '.npz'), *jax.device_get(jax.tree_util.tree_leaves(params)))

def load_params(directory, name, sampler):
    template = sampler.model.init(jax.random.PRNGKey(0), sampler.graph, sampler.initial)
    leaves, tree = jax.tree_util.tree_flatten(template)
    with np.load(directory / (name + '.npz'), allow_pickle=False) as saved:
        arrays = [saved[f'arr_{i}'] for i in range(len(leaves))]
        if len(arrays) != len(saved.files) or any((a.shape != b.shape or a.dtype != b.dtype or (not np.isfinite(a).all()) for a, b in zip(arrays, leaves, strict=True))):
            raise ValueError('checkpoint does not match the graph network')
        return jax.tree_util.tree_unflatten(tree, list(map(jnp.asarray, arrays)))

def train(data_dir, pilot, anchor, depth, seed, updates):
    if updates < 2 or updates % 2:
        raise ValueError('need two equal segments')
    output = pilot / f'k{depth}'
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((anchor / 'run.json').read_text())
    sigma_nm = config['sigma_nm']
    _, first = components(data_dir, depth, 'shared', sigma_nm=sigma_nm, backward_rule='cmcd_control')
    params = anchor_params(anchor, first)
    report = dict(stage='development', method='fine_tune', backward_rule='cmcd_control', seed=seed, anchor_seed=config['seed'], anchor_updates=4000, depth=depth, sigma_nm=sigma_nm, batch=64, updates=updates, training_edges=6, order=ORDER, device=jax.devices()[0].device_kind, arrivals={})
    save_params(output, 'ALDP', params)
    _write_json(output / 'stream.json', report)
    for i, name in enumerate(ORDER[1:], start=1):
        directory = pilot / 'bank' / f'{name}-6'
        meta = json.loads((directory / 'run.json').read_text())
        if meta['task'] != name or meta['edges'] != 6 or meta.get('status') != 'completed':
            raise ValueError('training bank mismatch')
        start = time.monotonic()
        _, sampler = components(data_dir, depth, 'shared', name, sigma_nm=sigma_nm, backward_rule='cmcd_control')
        bank = jnp.asarray(np.load(directory / 'train.npy'))
        if bank.shape != (8192, 7, len(sampler.initial), 3):
            raise ValueError('incomplete pool')
        grid = jnp.asarray(meta['grid'], dtype=jnp.float32)
        optimizer, update = optimizer_step(sampler, microbatch=32, batch_size=64)
        state = optimizer.init(params)
        key = jax.random.fold_in(jax.random.PRNGKey(seed), i)
        rows = []
        for step in range(1, updates + 1):
            params, state, obj, norm = update(params, state, jax.random.fold_in(key, step), bank, grid)
            if not np.isfinite([float(obj), float(norm)]).all():
                raise FloatingPointError(f'nonfinite loss or gradient at {name} update {step}')
            rows.append((float(obj), float(norm)))
            if step == updates // 2:
                save_params(output, name + '-stage1', params)
        save_params(output, name, params)
        report['arrivals'][name] = dict(training_seed=meta['seed'], loss_gradient=rows, elapsed_seconds=time.monotonic() - start)
        print(name, rows[0], rows[-1], time.monotonic() - start, flush=True)
        _write_json(output / 'stream.json', report)
    report['status'] = 'completed'
    _write_json(output / 'stream.json', report)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('data-dir', 'pilot', 'anchor'):
        parser.add_argument('--' + field, type=Path, required=True)
    parser.add_argument('--depth', type=int, choices=[1, 2], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--updates', type=int, required=True)
    train(**vars(parser.parse_args()))

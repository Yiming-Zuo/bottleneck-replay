import argparse
import json
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
from .anchor import components, compiled_sweeps, sample, trace
from .molecular_run import _write_json

def objective(sampler, params, key, left, right, lo, hi, microbatch):
    n = len(left)
    if n != len(right) or microbatch < 1 or n % microbatch:
        raise ValueError('microbatch must partition the paired batch')

    def loss(p, k, a, b):
        return sampler.model.symmetric_kl(p, k, sampler.graph, sampler.energy, a, b, lo, hi)

    def part(p, keys, a, b):
        return jax.vmap(loss, in_axes=(None, 0, 0, 0))(p, keys, a, b).mean()

    def fold(total, batch):
        value = jax.value_and_grad(part)(params, *batch)
        return (jax.tree_util.tree_map(jnp.add, total, value), None)
    batches = [x.reshape((-1, microbatch, *x.shape[1:])) for x in (jax.random.split(key, n), left, right)]
    zero = (jnp.zeros((), left.dtype), jax.tree_util.tree_map(jnp.zeros_like, params))
    sums, _ = jax.lax.scan(fold, zero, batches)
    return jax.tree_util.tree_map(lambda x: x / (n // microbatch), sums)

def optimizer_step(sampler, microbatch, batch_size=512):
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.0001))

    @jax.jit
    def update(params, state, key, bank, grid):
        edge_key, idx_key, noise_key = jax.random.split(key, 3)
        edge = jax.random.randint(edge_key, (), 0, len(grid) - 1)
        rows = jax.random.randint(idx_key, (batch_size,), 0, len(bank))
        value, grad = objective(sampler, params, noise_key, bank[rows, edge], bank[rows, edge + 1], grid[edge], grid[edge + 1], microbatch)
        delta, state = optimizer.update(grad, state, params)
        return (optax.apply_updates(params, delta), state, value, optax.global_norm(grad))
    return (optimizer, update)

def checkpoint(output, params, state, result):
    leaves = jax.tree_util.tree_leaves((params, state))
    tmp = output / 'next.npz'
    np.savez(tmp, *jax.device_get(leaves), metadata=json.dumps(result, allow_nan=False))
    tmp.replace(output / 'checkpoint.npz')

def restore(output, params, state, configuration):
    with np.load(output / 'checkpoint.npz', allow_pickle=False) as saved:
        result = json.loads(str(saved['metadata']))
        for name, default in [('sigma_nm', 0.002), ('backward_rule', 'apt_print')]:
            if result.get(name, default) != configuration.get(name, default):
                raise ValueError(f'checkpoint mismatch: {name}')
        for name, value in configuration.items():
            if name not in ('device', 'progress', 'sigma_nm', 'backward_rule') and result[name] != value:
                raise ValueError(f'checkpoint mismatch: {name}')
        leaves, tree = jax.tree_util.tree_flatten((params, state))
        loaded = []
        for i, template in enumerate(leaves):
            array = saved[f'arr_{i}']
            if array.shape != template.shape or array.dtype != template.dtype or (not np.isfinite(array).all()):
                raise ValueError(f'invalid checkpoint leaf {i}')
            loaded.append(jnp.asarray(array))
        params, state = jax.tree_util.tree_unflatten(tree, loaded)
    return (params, state, result)

def fit(data_dir, plain_dir, output, depth, encoding, microbatch, seed, profile, resume, until, sigma_nm, backward_rule):
    if not 1 <= until <= 200000 or (profile and (resume or until != 200000)):
        raise ValueError('invalid training limit or profile options')
    if microbatch <= 0 or 512 % microbatch:
        raise ValueError('microbatch must divide the full batch of 512')
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    base = json.loads((plain_dir / 'run.json').read_text())
    if base['stage'] != 'ALDP/plain' or (not profile and base['status'] != 'completed'):
        raise ValueError('require the tuned ALDP grid and, for training, both complete banks')
    if base['seed'] == seed:
        raise ValueError('use a distinct seed for training')
    molecule, sampler = components(data_dir, depth, encoding, sigma_nm=sigma_nm, backward_rule=backward_rule)
    grid = jnp.asarray(base['grid'], dtype=jnp.float32)
    h = np.asarray(base['step_sizes'])
    keys = jax.random.split(jax.random.PRNGKey(seed), 6)
    params = sampler.model.init(keys[0], sampler.graph, jnp.array(sampler.initial))
    opt, update = optimizer_step(sampler, microbatch)
    state = opt.init(params)
    result = dict(stage='timing' if profile else 'ALDP/reconstruction', seed=seed, depth=depth, device=jax.devices()[0].device_kind, encoding=encoding, microbatch=microbatch, batch=512, grid=base['grid'], step_sizes=h.tolist(), bank_seed=base['seed'], progress=[])
    if backward_rule == 'cmcd_control' and (not profile):
        result['stage'] = 'ALDP/development_control'
    result['sigma_nm'] = sigma_nm
    result['backward_rule'] = backward_rule
    completed = 0
    previous_seconds = 0
    if resume:
        params, state, result = restore(output, params, state, result)
        last = result['progress'][-1]
        completed = (last['bank'] - 1) * 100000 + last['completed']
        if completed > until or (output / 'production.npz').exists():
            raise ValueError('checkpoint beyond requested limit or production already saved')
        previous_seconds = result['elapsed_seconds']
        if result['device'] != jax.devices()[0].device_kind:
            raise ValueError('resume on the original device type for comparable measurements')
    result.update(status='training', requested_steps=32 if profile else until)
    _write_json(output / 'run.json', result)
    for part in (1,) if profile else (1, 2):
        first = max(0, completed - (part - 1) * 100000)
        duration = 32 if profile else min(100000, until - (part - 1) * 100000)
        if first >= duration:
            continue
        if profile:
            scan = compiled_sweeps(sampler, False)
            _, samples = sample(scan, None, np.asarray(grid), h, sampler.initial_pool(grid), keys[3], 2000)
            bank = jnp.asarray(samples[0][1000:])
        else:
            bank = jnp.asarray(np.load(plain_dir / f'train{part}.npy'))
            if bank.shape != (200000, 4, 22, 3):
                raise ValueError('incomplete PT training bank')
        metrics = []
        before = time.monotonic()
        for i in range(first + 1, duration + 1):
            params, state, loss, norm = update(params, state, jax.random.fold_in(keys[part], i), bank, grid)
            metrics.append((loss, norm))
            if i in (1, 8, 32, 128, 512, first + 1) or i % 1000 == 0 or i == duration:
                values = np.asarray(jax.device_get(metrics), dtype=float)
                if not np.isfinite(values).all():
                    failed = i - len(values) + 1 + int(np.flatnonzero(~np.isfinite(values).all(axis=1))[0])
                    result.update(status='failed', failed_bank=part, first_nonfinite_step=failed)
                    _write_json(output / 'run.json', result)
                    raise FloatingPointError(f'nonfinite objective or gradient in training pass {part}, step {failed}')
                elapsed = time.monotonic() - before
                row = dict(bank=part, completed=i, seconds=elapsed, seconds_per_step=elapsed / len(metrics), mean_loss=float(values[:, 0].mean()), last_gradient_norm=float(values[-1, 1]))
                row['updates_in_window'] = len(metrics)
                row['includes_first_call'] = i == first + 1
                result['progress'].append(row)
                print(row, flush=True)
                result['elapsed_seconds'] = previous_seconds + time.monotonic() - start
                if not profile:
                    checkpoint(output, params, state, result)
                _write_json(output / 'run.json', result)
                metrics = []
                before = time.monotonic()
    if not profile and until < 200000:
        result.update(status='partial', completed=until)
        _write_json(output / 'run.json', result)
        return
    if not profile:
        scan = compiled_sweeps(sampler, True)
        _, warm = sample(scan, params, np.asarray(grid), h, sampler.initial_pool(grid), keys[4], 1000)
        _, batch = sample(scan, params, np.asarray(grid), h, warm[0][-1], keys[5], 100000)
        measured = trace(sampler, molecule, np.asarray(grid), batch, True)
        measured.save(output / 'production.npz')
        result['production'] = measured.summary()
        result['production']['apt_normalized'] = result['production']['round_trips'] / (depth + 1)
    result.update(status='completed', elapsed_seconds=previous_seconds + time.monotonic() - start)
    _write_json(output / 'run.json', result)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for option in ('data-dir', 'plain-dir', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--depth', type=int, choices=(1, 2), required=True)
    parser.add_argument('--encoding', choices=('single', 'shared'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--microbatch', type=int, default=64)
    parser.add_argument('--sigma-nm', type=float, default=0.002)
    parser.add_argument('--backward-rule', choices=('apt_print', 'cmcd_control'), default='cmcd_control')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--until', type=int, default=200000, help='save a partial checkpoint, without production')
    fit(**vars(parser.parse_args()))

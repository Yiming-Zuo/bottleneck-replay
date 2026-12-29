import argparse
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from .evaluation import HeldOutTrace
from .gaussian import track_replicas
from .molecular_run import _write_json
from .molecules import build_dmff_energy, load_molecule, torsion_angles
from .sampler import LadderSampler
from .schedule import tune_schedule, validate_ladder
from .transport import CMCDTransport, molecular_graph

def components(data_dir, depth, encoding, name='ALDP', leapfrog=5, sigma_nm=0.002, backward_rule='cmcd_control'):
    molecule = load_molecule(name, data_dir)
    graph = molecular_graph(molecule.atomic_numbers, molecule.bonds, masses=molecule.masses_dalton)
    if encoding == 'single':
        if name != 'ALDP':
            raise ValueError('the single-topology network is only for ALDP')
        graph = graph._replace(nodes=jnp.eye(len(molecule.atomic_numbers), dtype=jnp.float32))
    elif encoding != 'shared':
        raise ValueError('invalid molecular encoding')
    sampler = LadderSampler(molecule.positions_nm, build_dmff_energy(molecule), graph, CMCDTransport(steps=depth, initial_sigma_nm=sigma_nm, backward_rule=backward_rule), leapfrog)
    return (molecule, sampler)

def compiled_sweeps(sampler, accelerated):

    @jax.jit
    def scan(params, x, grid, h, keys, adapting):
        n = len(grid)

        def half(state, key, parity, adapt):
            pos, steps = state
            active = np.arange(parity, n - 1, 2)
            mask = np.broadcast_to(np.asarray(accelerated, dtype=bool), (n - 1,))
            local_key, exchange_key = jax.random.split(key)
            pos, hmc = sampler._local(jax.random.split(local_key, n), pos, grid, steps)
            exchange_keys = jax.random.split(exchange_key, len(active))
            logs = jnp.full(n - 1, jnp.nan)
            decisions = jnp.zeros(n - 1, dtype=bool)
            for use_transport in (False, True):
                subset = np.flatnonzero(mask[active] == use_transport)
                if not len(subset):
                    continue
                edge = active[subset]

                def exchange(k, a, b, u, v, flag=use_transport):
                    return sampler._swap(params, k, a, b, u, v, accelerated=flag)
                out = jax.vmap(exchange)(exchange_keys[subset], pos[edge], pos[edge + 1], grid[edge], grid[edge + 1])
                pos = pos.at[edge].set(out.left).at[edge + 1].set(out.right)
                logs = logs.at[edge].set(jnp.minimum(out.log_ratio, 0))
                decisions = decisions.at[edge].set(out.accepted)
            factor = jnp.where(hmc > 0.9, 1.2, jnp.where(hmc < 0.8, 1 / 1.2, 1.0))
            steps = jnp.where(adapt, steps * factor, steps)
            return ((pos, steps), (pos, logs, decisions, hmc))

        def cycle(state, inputs):
            key, adapt = inputs
            state, even = half(state, key[0], 0, adapt)
            state, odd = half(state, key[1], 1, adapt)
            return (state, jax.tree_util.tree_map(lambda x, y: jnp.stack((x, y)), even, odd))
        (x, h), data = jax.lax.scan(cycle, (x, h), (keys.reshape(-1, 2, 2), adapting))
        return (x, h, tuple((item.reshape((-1, *item.shape[2:])) for item in data)))
    return scan

def sample(scan, params, grid, h, initial, key, steps, *, adapt=0, chunk=1000):
    grid = validate_ladder(grid).astype(np.float32)
    if len(grid) < 3 or min(chunk, steps) < 2 or (not 0 <= adapt <= steps) or (chunk | steps | adapt) % 2:
        raise ValueError('need at least two edges and even sweep counts')
    x, h = (jnp.asarray(initial, dtype=jnp.float32), jnp.asarray(h, dtype=jnp.float32))
    parts = []
    for offset in range(0, steps, chunk):
        size = min(chunk, steps - offset)
        ids = jnp.arange(offset, offset + size, dtype=jnp.uint32)
        keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(ids)
        x, h, batch = scan(params, x, grid, h, keys, ids[::2] < adapt)
        pos, logs, accepted, hmc = jax.device_get(batch)
        if not np.isfinite(pos).all() or not np.isfinite(hmc).all() or (not all((np.isfinite(logs[p::2, p::2]).all() for p in (0, 1)))):
            raise FloatingPointError(f'nonfinite HMC or swap at block {offset}')
        parts.append((pos, logs, accepted, hmc))
    return (np.asarray(h), tuple((np.concatenate(values) for values in zip(*parts))))

def trace(sampler, molecule, grid, batch, accelerated, task_id=0):
    x, logs, decisions, hmc = batch
    mask = np.broadcast_to(np.asarray(accelerated, dtype=bool), (len(grid) - 1,)).copy()
    labels, events = track_replicas(decisions)
    costs = [sampler.sweep_work(grid, mask, p) for p in (0, 1)]
    work = np.tile([[w.potential, w.gradient, w.network] for w in costs], (len(x) // 2, 1))
    return HeldOutTrace(task_id, grid, mask, np.exp(logs.astype(float)), decisions, hmc, labels, events, work, torsion_angles(molecule, x[:, -1]), logs.astype(float))

def tune(sampler, key, edges=3):
    scan = compiled_sweeps(sampler, False)
    grid, h = (np.linspace(0, 1, edges + 1), np.full(edges + 1, 0.0005))
    x = sampler.initial_pool(grid)
    history = []
    for i in range(10):
        h, (pos, logs, _, hmc) = sample(scan, None, grid, h, x, jax.random.fold_in(key, i), 600, adapt=100)
        rejection = 1.0 - np.nanmean(np.exp(logs[100:].astype(float)), axis=0)
        history.append(dict(grid=grid, h=h, rejection=rejection, hmc=hmc[100:].mean(axis=0)))
        updated = tune_schedule(grid, rejection)
        h, grid, x = (np.interp(updated, grid, h), updated, pos[-1])
    return (scan, grid, h, history)

def plain(data_dir, output, seed):
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    molecule, sampler = components(data_dir, 1, 'shared')
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    scan, grid, h, history = tune(sampler, keys[0])
    result = dict(stage='ALDP/plain', status='grid_tuned', seed=seed, device=jax.devices()[0].device_kind, grid=grid, step_sizes=h, tuning=history, tune_seconds=time.monotonic() - start)
    print('tuned', grid, h, flush=True)
    _write_json(output / 'run.json', result)
    for label, length, key in zip(('production', 'train1', 'train2'), (100000, 200000, 200000), keys[1:]):
        t0 = time.monotonic()
        x = sampler.initial_pool(grid)
        _, warm = sample(scan, None, grid, h, x, jax.random.fold_in(key, 0), 1000)
        _, data = sample(scan, None, grid, h, warm[0][-1], jax.random.fold_in(key, 1), length)
        seconds = time.monotonic() - t0
        positions = data[0]
        record = dict(steps=length, warmup=1000, elapsed_seconds=seconds, sweeps_per_second=(length + 1000) / seconds, hmc=data[3].mean(axis=0))
        if label == 'production':
            measured = trace(sampler, molecule, grid, data, False)
            measured.save(output / 'production.npz')
            record.update(measured.summary())
            record['apt_normalized'] = record['round_trips'] / 2
            np.save(output / 'audit.npy', positions[::100])
        else:
            np.save(output / (label + '.npy'), positions)
        result[label] = record
        result['elapsed_seconds'] = time.monotonic() - start
        if label == 'train2':
            result['status'] = 'completed'
        _write_json(output / 'run.json', result)
        print(label, length, seconds, record.get('round_trips'), flush=True)

def exploration(data_dir, output, plain_dir, seed):
    import json
    base = json.loads((plain_dir / 'run.json').read_text())
    if seed == base['seed'] or base['status'] != 'completed':
        raise ValueError('use an independent seed and a completed plain run')
    output.mkdir(parents=True, exist_ok=False)
    grid = np.asarray(base['grid'])
    h = base['step_sizes']
    report = dict(stage='ALDP/local_exploration', seed=seed, grid=grid, step_sizes=h, by_steps={})
    for leapfrog in (2, 5, 10):
        molecule, sampler = components(data_dir, 1, 'shared', leapfrog=leapfrog)
        scan = compiled_sweeps(sampler, False)
        k = jax.random.fold_in(jax.random.PRNGKey(seed), leapfrog)
        rows = {}
        for phase, key in zip(('probe', 'count'), jax.random.split(k)):
            start = time.monotonic()
            a, b = jax.random.split(key)
            _, warm = sample(scan, None, grid, h, sampler.initial_pool(grid), a, 1024, chunk=1024)
            _, batch = sample(scan, None, grid, h, warm[0][-1], b, 32768, chunk=1024)
            measured = trace(sampler, molecule, grid, batch, False)
            measured.save(output / f'hmc{leapfrog}-{phase}.npz')
            rows[phase] = dict(**measured.summary(), elapsed_seconds=time.monotonic() - start, mean_hmc_acceptance=batch[-1].mean(axis=0))
        observed = rows['count']['observed_rate_per_step']
        error = rows['probe']['log_ele_round_trip_rate'] - np.log(observed) if observed else None
        report['by_steps'][str(leapfrog)] = dict(**rows, log_rate_error=error)
        print(leapfrog, rows['count']['round_trips'], rows['count']['observed_rate_per_potential'], error, flush=True)
        _write_json(output / 'run.json', report)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--sensitivity-of', type=Path, help='vary HMC on a previous frozen plain grid')
    args = parser.parse_args()
    if args.sensitivity_of:
        exploration(args.data_dir, args.output, args.sensitivity_of, args.seed)
    else:
        plain(args.data_dir, args.output, args.seed)

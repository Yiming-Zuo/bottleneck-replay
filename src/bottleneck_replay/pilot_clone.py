import argparse
from pathlib import Path
import json
import time
import jax
import numpy as np
import optax
from .anchor import compiled_sweeps, components, sample, trace
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_ladder import mean_acceptance
from .pilot_train import ORDER, load_params, save_params
from .protocol import Deployment, StreamState
from .replay import ReplayBuffer
from .schedule import tune_schedule

def admission(pilot, task):
    record = json.loads((pilot / 'ladders' / f'{task}-k2-j3' / 'run.json').read_text())
    if record['name'] != task or record['depth'] != 2 or record['rule'] != 'cmcd_control' or (record['edges'] != 3) or (record['sigma_nm'] != 0.000125) or (record['status'] != 'completed'):
        raise ValueError('incompatible first-learning ladder')
    return {k: record[k] for k in ('grid', 'step_sizes', 'selected', 'probe_log_acceptance')}

def sampler_for(data, task):
    return components(data, 2, 'shared', task, sigma_nm=0.000125, backward_rule='cmcd_control')

def reconstruct(data, pilot, task):
    if task not in ORDER[:-1]:
        raise ValueError('only earlier tasks have replay')
    settings = admission(pilot, task)
    out = pilot / 'clones' / task
    out.mkdir(exist_ok=False, parents=True)
    grid, h = (np.array(settings['grid']), settings['step_sizes'])
    _, sampler = sampler_for(data, task)
    seed = 8981000 + ORDER.index(task)
    a, b = jax.random.split(jax.random.PRNGKey(seed))
    scan = compiled_sweeps(sampler, False)
    _, warm = sample(scan, None, grid, h, sampler.initial_pool(grid), a, 1024, chunk=512)
    _, rows = sample(scan, None, grid, h, warm[0][-1], b, 2048, chunk=512)
    np.savez(out / 'maintenance.npz', positions=rows[0], grid=grid, seed=seed, potential=3072 * 27, warmup=1024)
    print(task, grid, rows[0].shape, flush=True)

def buffer_for(pilot, cap):
    state = StreamState(None)
    memory = ReplayBuffer(cap, seed=8981201)
    for task in ORDER[:-1]:
        record = admission(pilot, task)
        ident = tuple(TASKS).index(task)
        plain, active = np.asarray(record['probe_log_acceptance'][0])
        state.deployments[ident] = Deployment(tuple(record['grid']), tuple(record['step_sizes']), tuple(map(bool, active > plain)))
        memory.set_budget(cap - len(state.deployment_bytes()))
        chosen = memory.register(ident, TASKS[task].atoms, record['grid'], plain, active, gamma=0.5, stability_ok=record['selected']['stability']['stable'], log_inputs=True)
        if sorted(chosen.edges) != sorted(record['selected']['selected']):
            raise ValueError('stored set changed on reconstruction')
        with np.load(pilot / 'clones' / task / 'maintenance.npz') as saved:
            if not np.array_equal(saved['grid'], record['grid']) or int(saved['seed']) != 8981000 + ORDER.index(task):
                raise ValueError('wrong admission inputs')
            for x in saved['positions']:
                for j in chosen.edges:
                    memory.offer(ident, j, x[j], x[j + 1])
    memory.require_coverage()
    return (memory, memory.nbytes + len(state.deployment_bytes()))

def fit_pair(data, pilot):
    out = pilot / 'clones' / 'fit'
    out.mkdir(parents=True, exist_ok=False)
    memory, used = buffer_for(pilot, 272000)
    cfg = json.loads((pilot / 'k2' / 'stream.json').read_text())
    if cfg['depth'] != 2 or cfg['sigma_nm'] != 0.000125 or cfg['backward_rule'] != 'cmcd_control':
        raise ValueError('wrong shared transport')
    rng = np.random.default_rng(8981301)
    bank = np.load(pilot / 'bank' / 'AK-6' / 'train.npy')
    grid = np.asarray(json.loads((pilot / 'bank' / 'AK-6' / 'run.json').read_text())['grid'])
    if bank.shape != (8192, 7, 35, 3) or used > 272000:
        raise ValueError('invalid current bank or old memory')

    def gradient_function(sampler):

        def loss(params, key, a, b, lo, hi):
            return sampler.model.symmetric_kl(params, key, sampler.graph, sampler.energy, a, b, lo, hi)

        def group(params, key, a, b, lo, hi):
            return jax.vmap(loss, in_axes=(None, 0, 0, 0, 0, 0))(params, jax.random.split(key, len(a)), a, b, lo, hi).mean()
        return jax.jit(jax.value_and_grad(group))
    samplers = {n: sampler_for(data, n)[1] for n in ORDER}
    grads = {n: gradient_function(s) for n, s in samplers.items()}
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.0001))

    @jax.jit
    def update(p, state, ga, gb):
        grad = jax.tree_util.tree_map(lambda a, b: 0.5 * (a + b), ga, gb)
        delta, state = opt.update(grad, state, p)
        return (optax.apply_updates(p, delta), state, optax.global_norm(grad))
    params = load_params(pilot / 'k2', 'AK-stage1', samplers['AK'])
    arms = {name: (params, opt.init(params)) for name in ('skip', 'mix')}
    seed = 8981302
    results = dict(stage='development_joint_clone', seed=seed, sampling_seed=8981301, updates=128, batch=64, slot_steps=64, replay_in_mix=32, bytes=used, optimizer='reset_adam_both', old_pairs=len(memory), loss_and_norm=[], device=jax.devices()[0].device_kind)
    t0 = time.monotonic()
    for i in range(128):
        ka, kb = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), i))
        old = ORDER[i // 64]
        r = memory.sample_task(tuple(TASKS).index(old), 32, rng)
        replay = tuple((np.asarray([getattr(x, field) for x in r], dtype=np.float32) for field in ('left', 'right', 'lower', 'upper')))
        edge = rng.integers(6)
        new = bank[rng.integers(len(bank), size=64)]
        batches = [(new[j:j + 32, edge], new[j:j + 32, edge + 1], np.full(32, grid[edge], dtype=np.float32), np.full(32, grid[edge + 1], dtype=np.float32)) for j in (0, 32)]
        stats = {}
        for arm in arms:
            p, state = arms[arm]
            va, ga = grads['AK'](p, ka, *batches[0])
            vb, gb = grads[old](p, kb, *replay) if arm == 'mix' else grads['AK'](p, kb, *batches[1])
            p, state, norm = update(p, state, ga, gb)
            stats[arm] = [float((va + vb) / 2), float(norm)]
            if not np.isfinite(stats[arm]).all():
                raise FloatingPointError(f'nonfinite clone at step {i}, {arm}')
            arms[arm] = (p, state)
        results['loss_and_norm'].append(stats)
        if i in (0, 63, 64, 127):
            print(i + 1, stats, time.monotonic() - t0, flush=True)
            _write_json(out / 'run.json', results)
    for name, (p, state) in arms.items():
        save_params(out, name, p)
    results.update(elapsed_seconds=time.monotonic() - t0, status='completed')
    _write_json(out / 'run.json', results)

def deploy(data, pilot, task):
    directory = pilot / 'clones' / 'fit'
    if json.loads((directory / 'run.json').read_text())['status'] != 'completed':
        raise ValueError('both matched updates must complete first')
    target = pilot / 'clones' / f'deploy-{task}'
    target.mkdir(exist_ok=False)
    record = admission(pilot, task)
    molecule, sampler = sampler_for(data, task)
    grid0, h0 = (np.array(record['grid']), np.array(record['step_sizes']))
    index = tuple(TASKS).index(task)
    seed = 8981400 + index
    keys = jax.random.split(jax.random.PRNGKey(seed), 4)
    scans = {}
    for arm in ('skip', 'mix'):
        params = load_params(directory, arm, sampler)

        def simulate(mask, grid, h, key, burn, count):
            tag = tuple(map(bool, mask))
            if tag not in scans:
                scans[tag] = compiled_sweeps(sampler, tag)
            scan = scans[tag]
            a, b = jax.random.split(key)
            _, warm = sample(scan, params, grid, h, sampler.initial_pool(grid), a, burn, chunk=512)
            start = time.monotonic()
            _, batch = sample(scan, params, grid, h, warm[0][-1], b, count, chunk=512)
            return (batch, time.monotonic() - start)
        active = np.ones(3, dtype=bool)
        began = time.monotonic()
        pre, _ = simulate(active, grid0, h0, keys[0], 512, 2048)
        grid = tune_schedule(grid0, -np.expm1(mean_acceptance(pre[1])))
        h = np.interp(grid, grid0, h0)
        boosted, _ = simulate(active, grid, h, keys[1], 512, 2048)
        plain, _ = simulate(~active, grid, h, keys[2], 512, 2048)
        mask = mean_acceptance(boosted[1]) > mean_acceptance(plain[1])
        np.savez_compressed(target / f'{arm}-maintenance.npz', initial_grid=grid0, grid=grid, h=h, pre=pre[1], accelerated=boosted[1], plain=plain[1], mask=mask)
        diagnostic, seconds = simulate(mask, grid, h, keys[3], 1024, 32768)
        result = trace(sampler, molecule, grid, diagnostic, mask, index)
        result.save(target / f'{arm}.npz')
        summary = result.summary()
        _write_json(target / f'{arm}.json', dict(stage='development_joint_clone', arm=arm, seed=seed, task=task, device=jax.devices()[0].device_kind, grid=grid, mask=mask, maintenance_potential=(33 * 2 + 27) * 2560, production=summary, sampling_seconds=seconds, elapsed_seconds=time.monotonic() - began))
        print(task, arm, summary['round_trips'], summary['observed_rate_per_potential'], mask, flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('mode', choices=('reconstruct', 'fit', 'deploy'))
    parser.add_argument('--task', choices=ORDER)
    args = parser.parse_args()
    if args.mode == 'fit':
        fit_pair(args.data_dir, args.pilot)
    elif not args.task:
        parser.error('specify a task')
    elif args.mode == 'reconstruct':
        reconstruct(args.data_dir, args.pilot, args.task)
    else:
        deploy(args.data_dir, args.pilot, args.task)

import argparse
import json
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from .anchor import components, compiled_sweeps, sample, trace
from .anchor_fit import optimizer_step, restore
from .ledger import log_ele_quantities
from .molecular_run import _write_json

def validation_bank(sampler, base, seed, frames=32768):
    if seed == base['seed']:
        raise ValueError('validation and training need distinct seeds')
    grid = np.array(base['grid'])
    _, (x, _, _, _) = sample(compiled_sweeps(sampler, False), None, grid, base['step_sizes'], sampler.initial_pool(grid), jax.random.PRNGKey(seed), frames + 1024, chunk=512)
    return dict(positions=x[1024:], grid=grid, seed=seed, warmup=1024)

def probe(data_dir, plain_dir, fit_dir, output, seed=7122401, frames=8192, bank=None, count_returns=False):
    if output.exists():
        raise FileExistsError(output)
    if frames < 128 or frames % 128 or (frames >= 1024 and frames % 512):
        raise ValueError('frames must contain complete validation batches')
    base = json.loads((plain_dir / 'run.json').read_text())
    config = json.loads((fit_dir / 'run.json').read_text())
    if config['stage'] not in ('ALDP/reconstruction', 'ALDP/development_control') or config['bank_seed'] != base['seed'] or seed in (base['seed'], config['seed']) or (config['grid'] != base['grid']):
        raise ValueError('incompatible grid, training banks or validation seed')
    sigma_nm = config.get('sigma_nm', 0.002)
    rule = config.get('backward_rule', 'apt_print')
    molecule, s = components(data_dir, config['depth'], config['encoding'], sigma_nm=sigma_nm, backward_rule=rule)
    grid = np.asarray(base['grid'])
    key, draws = jax.random.split(jax.random.PRNGKey(seed))
    template = s.model.init(key, s.graph, jnp.asarray(s.initial))
    opt, _ = optimizer_step(s, config['microbatch'])
    params, _, restored = restore(fit_dir, template, opt.init(template), {k: config[k] for k in ('seed', 'grid', 'bank_seed', 'encoding', 'depth', 'backward_rule', 'sigma_nm') if k in config})
    last = restored['progress'][-1]
    completed = last['completed'] + (last['bank'] - 1) * 100000
    if count_returns:
        if bank is not None:
            raise ValueError('direct development counts use a fresh trajectory')
        result = dict(stage='development_counts', completed=completed, seed=seed, depth=config['depth'], encoding=config['encoding'], backward_rule=rule, sigma_nm=sigma_nm, steps=frames, warmup=1024, device=jax.devices()[0].device_kind)
        for name, active in (('plain', False), ('accelerated', True)):
            t0 = time.monotonic()
            scan = compiled_sweeps(s, active)
            _, warm = sample(scan, params, grid, base['step_sizes'], s.initial_pool(grid), key, 1024, chunk=512)
            t1 = time.monotonic()
            _, data = sample(scan, params, grid, base['step_sizes'], warm[0][-1], draws, frames, chunk=512)
            t2 = time.monotonic()
            measured = trace(s, molecule, grid, data, active)
            measured.save(output.with_name(f'{output.stem}-{name}.npz'))
            result[name] = dict(**measured.summary(), compile_and_warmup_seconds=t1 - t0, run_seconds=t2 - t1)
            print(name, result[name]['round_trips'], t2 - t1, flush=True)
        _write_json(output, result)
        return
    if bank is None:
        scan = compiled_sweeps(s, False)
        _, (x, _, _, _) = sample(scan, None, grid, config['step_sizes'], s.initial_pool(grid), key, frames + 1000, chunk=512)
        x = x[1000:]
    else:
        with np.load(bank, allow_pickle=False) as held:
            if int(held['seed']) != seed or not np.array_equal(held['grid'], grid):
                raise ValueError('unexpected validation seed or grid')
            x = held['positions'][:frames]
        if x.shape != (frames, 4, 22, 3) or not np.isfinite(x).all():
            raise ValueError('incomplete ALDP validation bank')
        draws = jax.random.fold_in(jax.random.PRNGKey(seed), frames + 1024)

    def trial(key, a, b, u, v):

        def log_accept(active):
            return jnp.minimum(s._swap(params, key, a, b, u, v, accelerated=active).log_ratio, 0)
        return jnp.array([log_accept(False), log_accept(True)])
    batch = jax.jit(jax.vmap(trial, in_axes=(0, 0, 0, None, None)))
    rows = []
    for edge in range(3):
        keys = jax.random.split(jax.random.fold_in(draws, edge), frames)
        rows.append(np.concatenate([np.asarray(batch(keys[i:i + 128], x[i:i + 128, edge], x[i:i + 128, edge + 1], grid[edge], grid[edge + 1])) for i in range(0, frames, 128)]))
    logs = np.stack(rows, axis=1).astype(float)
    if not np.isfinite(logs).all():
        raise FloatingPointError('nonfinite validation path')
    report = dict(stage='development_screen', seed=seed, frames=frames, completed=completed, bank=bank.name if bank else None, backward_rule=rule, encoding=config['encoding'], depth=config['depth'], sigma_nm=sigma_nm)
    for j, name in enumerate(('plain', 'accelerated')):
        ell = np.minimum(logsumexp(logs[:, :, j], axis=0) - np.log(frames), 0)
        work = sum((s.sweep_work(grid, [bool(j)] * 3, p).potential for p in range(2))) / 2
        _, _, _, log_b, _ = log_ele_quantities(ell)
        report[name] = dict(log_mean_acceptance=ell, acceptance=np.exp(ell), cost=work, log_predicted_eta=float(-np.log(2 * work) - log_b))
    report['log_predicted_ratio'] = report['accelerated']['log_predicted_eta'] - report['plain']['log_predicted_eta']
    if frames >= 1024:
        block = np.exp(logs).reshape(-1, 512, 3, 2).mean(axis=1)
        gain = block[:, :, 1] - block[:, :, 0]
        report['edge_gain_mcse'] = gain.std(axis=0, ddof=1) / np.sqrt(len(gain))
        report['edge_gain'] = gain.mean(axis=0)
    print(report, flush=True)
    _write_json(output, report)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for arg in ('data-dir', 'plain-dir', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=7122401)
    parser.add_argument('--frames', type=int, default=8192)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--fit-dir', type=Path)
    parser.add_argument('--count-returns', action='store_true')
    args = parser.parse_args()
    if args.fit_dir is not None:
        probe(**vars(args))
    else:
        if args.count_returns or args.bank is not None or args.output.exists() or (args.output.suffix != '.npz'):
            parser.error('supply a new .npz path to generate the common bank, or specify --fit-dir')
        _, sampler = components(args.data_dir, 1, 'shared')
        base = json.loads((args.plain_dir / 'run.json').read_text())
        np.savez(args.output, **validation_bank(sampler, base, args.seed, args.frames))

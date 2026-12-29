import argparse
import json
from pathlib import Path
import time
import jax
import numpy as np
from scipy.special import logsumexp
from .analysis import selection_agreement
from .anchor import components, compiled_sweeps, sample, trace
from .ledger import rejection_ledger
from .molecular_run import _write_json
from .molecules import TASKS
from .pilot_train import ORDER, load_params
from .replay import check_admission_stability, select_admission_edges
from .schedule import tune_schedule

def mean_acceptance(logs):
    n = np.isfinite(logs).sum(axis=0)
    if np.any(n == 0):
        raise ValueError('every probe must cover all edges')
    return np.minimum(logsumexp(np.where(np.isnan(logs), -np.inf, logs.astype(float)), axis=0) - np.log(n), 0.0)

def selection(readings, gamma):
    stable, stats = check_admission_stability(readings, gamma=gamma, min_jaccard=1.0, log_inputs=True)
    sets = []
    for plain, assisted in readings:
        picked = select_admission_edges(plain, assisted, gamma=gamma, log_inputs=True)
        q = len(picked.edges)
        comparator = select_admission_edges(plain, mode='unaccelerated', fixed_q=q, log_inputs=True)
        fixed = select_admission_edges(plain, assisted, fixed_q=3, log_inputs=True)
        sets.append(dict(edges=list(picked.edges), q=q, fallback=picked.fallback_reason, plain_edges=list(comparator.edges), fixed_three=list(fixed.edges), score_match=selection_agreement(picked.edges, comparator.edges, total_edges=len(plain)), count_match=selection_agreement(picked.edges, fixed.edges, total_edges=len(plain))))
    first = select_admission_edges(*readings[0], gamma=gamma, stability_ok=stable, log_inputs=True)
    return dict(repeats=sets, stability=stats, fallback=first.fallback_reason, selected=list(first.edges), resolved=bool(len(readings) > 1 and stable and (not first.fallback_reason) and (len(first.edges) < len(plain))))

def evaluate(pilot, data_dir, name, depth, edges):
    stream = pilot / f'k{depth}'
    config = json.loads((stream / 'stream.json').read_text())
    base = json.loads((pilot / 'bank' / f'{name}-{edges}' / 'run.json').read_text())
    if base.get('status') != 'completed' or base['task'] != name or base['edges'] != edges or (config['depth'] != depth) or (config['backward_rule'] != 'cmcd_control') or (tuple(config['order']) != ORDER):
        raise ValueError('incompatible deployment and training configuration')
    start = time.monotonic()
    molecule, sampler = components(data_dir, depth, 'shared', name, sigma_nm=config['sigma_nm'], backward_rule=config['backward_rule'])
    params = load_params(stream, name, sampler)
    directory = pilot / 'ladders' / f'{name}-k{depth}-j{edges}'
    directory.mkdir(exist_ok=False, parents=True)
    task = tuple(TASKS).index(name)
    seed = 8910000 + task * 1000 + depth * 100 + edges
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 12))
    grid, h = (np.array(base['grid']), np.array(base['step_sizes']))
    accelerated = compiled_sweeps(sampler, True)
    plain = compiled_sweeps(sampler, False)

    def collect(scan, length, warmup=512):
        a, b = jax.random.split(next(keys))
        _, warm = sample(scan, params, grid, h, sampler.initial_pool(grid), a, warmup, chunk=512)
        return sample(scan, params, grid, h, warm[0][-1], b, length, chunk=512)[1]
    report = dict(stage='development', name=name, depth=depth, edges=edges, seed=seed, training_seed=config['seed'], sigma_nm=config['sigma_nm'], rule=config['backward_rule'], device=jax.devices()[0].device_kind, tuning=[])
    _write_json(directory / 'run.json', report)
    for i in range(3):
        ell = mean_acceptance(collect(accelerated, 1024)[1])
        r = -np.expm1(ell)
        report['tuning'].append(dict(grid=grid, h=h, rejection=r))
        new = tune_schedule(grid, r)
        h = np.interp(new, grid, h)
        grid = new
    report.update(grid=grid, step_sizes=h, tuning_seconds=time.monotonic() - start)
    _write_json(directory / 'run.json', report)
    print(name, depth, edges, 'tuned', report['tuning_seconds'], flush=True)
    pairs = []
    for rep, n in enumerate((1024, 1024, 2048)):
        logs = []
        for label, scan in (('plain', plain), ('accelerated', accelerated)):
            data = collect(scan, n)
            np.savez_compressed(directory / f'probe-{rep}-{label}.npz', log_acceptance=data[1], accepted=data[2], hmc=data[3], grid=grid)
            logs.append(mean_acceptance(data[1]))
        pairs.append(logs)
    report.update(probe_log_acceptance=pairs, selected=selection(pairs[:2], 0.5), with_double_probe=selection(pairs, 0.5), probe_seconds=time.monotonic() - start - report['tuning_seconds'])
    _write_json(directory / 'run.json', report)
    t0 = time.monotonic()
    data = collect(accelerated, 8192, 1024)
    measured = trace(sampler, molecule, grid, data, True, task)
    measured.save(directory / 'accelerated.npz')
    observed = measured.summary()
    ref = base['production']
    tau = observed['observed_rate_per_step']
    pred = rejection_ledger(-np.expm1(pairs[-1][1])).round_trip_rate
    report.update(production=observed, production_with_warmup_seconds=time.monotonic() - t0, plain_returns=ref['round_trips'], plain_efficiency=ref['observed_rate_per_potential'], efficiency_ratio=observed['observed_rate_per_potential'] / ref['observed_rate_per_potential'] if ref['round_trips'] else None, log_error=float(np.log(pred / tau)) if min(pred, tau) > 0 else None, status='completed', elapsed_seconds=time.monotonic() - start)
    _write_json(directory / 'run.json', report)
    print(name, depth, edges, ref['round_trips'], observed['round_trips'], report['efficiency_ratio'], report['selected']['selected'], report['selected']['fallback'], flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--pilot', required=True, type=Path)
    parser.add_argument('--task', required=True, choices=ORDER)
    parser.add_argument('--depth', required=True, type=int, choices=(1, 2))
    parser.add_argument('--edges', required=True, type=int, choices=(3, 6, 12))
    options = parser.parse_args()
    evaluate(options.pilot, options.data_dir, options.task, options.depth, options.edges)

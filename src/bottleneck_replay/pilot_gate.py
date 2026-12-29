import argparse
import json
from pathlib import Path
import time
import jax
import numpy as np
from .anchor import compiled_sweeps, components, sample
from .backend import _acceptance_block_moments
from .ledger import AcceptanceBlocks, ele_log_rate_se, log_ele_quantities, stage1_scores
from .molecular_run import _write_json
from .molecules import TASKS, torsion_angles
from .pilot_ladder import mean_acceptance
from .pilot_train import ORDER, load_params
from .protocol import Deployment, StreamState
from .replay import ReplayBuffer

def effective_draws(series):
    a = np.asarray(series, dtype=float)
    if a.ndim != 2 or len(a) < 128 or len(a) % 64 or (not np.isfinite(a).all()):
        raise ValueError('finite features and complete 64-frame blocks required')
    marginal = a.var(axis=0, ddof=1)
    if np.any(marginal <= 0):
        return None
    estimates = []
    for size in (32, 64):
        means = a.reshape(-1, size, a.shape[1]).mean(axis=1)
        variance = means.var(axis=0, ddof=1) * size
        if np.any(variance <= 0):
            return None
        estimates.append(float(len(a) * np.minimum(1.0, marginal / variance).min()))
    return min(estimates)

def capacity(records, tier):
    state = StreamState(None)
    for name, record in records.items():
        plain, acc = np.array(record['probe_log_acceptance'][0])
        state.deployments[tuple(TASKS).index(name)] = Deployment(tuple(record['grid']), tuple(record['step_sizes']), tuple(map(bool, acc > plain)))
    buffer = ReplayBuffer(tier - len(state.deployment_bytes()), seed=0)
    for name, record in records.items():
        tid = tuple(TASKS).index(name)
        buffer.register(tid, TASKS[name].atoms, record['grid'], *record['probe_log_acceptance'][0], stability_ok=bool(record['selected']['stability']['stable']), log_inputs=True)
    return {name: (buffer.capacity_per_edge(tuple(TASKS).index(name)), buffer.frozen_edges(tuple(TASKS).index(name))) for name in records}

def paired_capacity(records, name, draws):
    result = {}
    for tier in (272000, 2785280):
        available, edges = capacity(records, tier)[name]
        if set(edges) != set(draws):
            raise ValueError('storage truncation changes the set of regenerated edges')
        ratio = None if None in draws.values() else min(draws.values()) / available
        result[str(tier)] = dict(pairs_per_edge=available, cache_capacity=available * len(edges), effective_fraction=ratio, trigger=None if ratio is None else ratio >= 0.5)
    return result

def stats(logs):
    means = mean_acceptance(logs)
    cov, shares = _acceptance_block_moments(logs.astype(float), 0)
    support = AcceptanceBlocks.from_shares(means, cov, shares)
    return (means, ele_log_rate_se(means, blocks=support), support)

def score_pair(reference, current, step_cost):
    ell, (ref_se, _), support0 = stats(reference)
    log_star = -np.log(2 * step_cost) - log_ele_quantities(ell)[3]
    now, se, support = stats(current)
    scores = stage1_scores(now, cost_current=step_cost, cost_tuned=step_cost, log_eta_star=log_star)
    result = {}
    for label, score, error, concentrated in zip(('current', 'retuned'), (scores.z_current, scores.z_tuned), se, (support.has_single_block_edge(), support.single_block_mean), strict=True):
        usable = support0.has_single_block_edge() is False and concentrated is False and (error is not None) and (ref_se is not None) and np.isfinite(score)
        uncertainty = float(np.hypot(error, ref_se)) if usable else None
        result[label] = dict(score=score if np.isfinite(score) else None, se=uncertainty, point_skip=bool(score >= -np.log(1.1)) if usable else None, lower_skip=bool(score - 1.645 * uncertainty >= -np.log(1.1)) if usable else None)
    return result

def evaluate(data_dir, pilot, depth, name, edges=6):
    stream = pilot / f'k{depth}'
    config = json.loads((stream / 'stream.json').read_text())
    if config['status'] != 'completed' or config['backward_rule'] != 'cmcd_control' or config['depth'] != depth:
        raise ValueError('need completed CMCD development stream')
    records = {}
    for task in ORDER[:-1]:
        path = pilot / 'ladders' / f'{task}-k{depth}-j{edges}' / 'run.json'
        row = json.loads(path.read_text())
        if row.get('status') != 'completed' or row['training_seed'] != config['seed'] or row['name'] != task or (row['rule'] != config['backward_rule']) or (row['edges'] != edges) or (row['depth'] != depth):
            raise ValueError('mismatched admission record')
        records[task] = {k: row[k] for k in ('probe_log_acceptance', 'grid', 'step_sizes', 'selected')}
    record = records[name]
    grid, h = (np.array(record['grid']), record['step_sizes'])
    mask = np.greater(*record['probe_log_acceptance'][0][::-1])
    chosen = record['selected']['selected']
    output = pilot / ('shadow' if edges == 6 else 'shadow-j3') / f'{name}-k{depth}'
    output.mkdir(parents=True, exist_ok=False)
    mol, sampler = components(data_dir, depth, 'shared', name, sigma_nm=config['sigma_nm'], backward_rule=config['backward_rule'])
    scan = compiled_sweeps(sampler, mask)
    work = sum((sampler.sweep_work(grid, mask, parity).potential for parity in (0, 1))) / 2
    seed = (8920000 if edges == 6 else 8960000) + 10 * depth + ORDER.index(name)
    keys = iter(jax.random.split(jax.random.PRNGKey(seed), 5))

    def observations(checkpoint, suffix):
        params = load_params(stream, checkpoint, sampler)
        a, b = jax.random.split(next(keys))
        _, warm = sample(scan, params, grid, h, sampler.initial_pool(grid), a, 512, chunk=512)
        _, (x, logs, _, _) = sample(scan, params, grid, h, warm[0][-1], b, 2048, chunk=512)
        np.savez_compressed(output / f'{checkpoint}-{suffix}.npz', log_acceptance=logs, grid=grid, mask=mask)
        return (x, logs)
    _, reference = observations(name, 'reference')
    report = dict(stage='development_shadow', name=name, depth=depth, seed=seed, grid=grid, mask=mask, selected=chosen, edges=edges, potential_per_operation=int(work * 2560), pairs=[])
    for index in range(ORDER.index(name) + 1, len(ORDER)):
        new = ORDER[index]
        start = time.monotonic()
        _, probe = observations(new + '-stage1', 'probe')
        scores = score_pair(reference, probe, work)
        mid = time.monotonic()
        positions, _ = observations(new + '-stage1', 'regenerate')
        angles = torsion_angles(mol, positions.reshape(-1, *positions.shape[2:]))
        raw = np.stack([v.reshape(len(positions), len(grid)) for v in angles.values()], axis=-1)
        features = np.concatenate((np.cos(raw), np.sin(raw)), axis=-1)
        np.save(output / f'{new}-angles.npy', raw)
        ess = {i: effective_draws(features[:, i:i + 2].reshape(len(raw), -1)) for i in chosen}
        caps = paired_capacity({n: records[n] for n in ORDER[:index]}, name, ess)
        report['pairs'].append(dict(arrival=new, scores=scores, action='uncalibrated', probe_seconds=mid - start, regeneration_and_readout_seconds=time.monotonic() - mid, effective_pairs=ess, tiers=caps))
        _write_json(output / 'run.json', report)
        print(name, new, scores, caps, flush=True)
    report['status'] = 'completed'
    _write_json(output / 'run.json', report)
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--depth', type=int, choices=(1, 2), required=True)
    parser.add_argument('--name', choices=ORDER[:-1], required=True)
    parser.add_argument('--edges', type=int, choices=(3, 6), default=6)
    evaluate(**vars(parser.parse_args()))

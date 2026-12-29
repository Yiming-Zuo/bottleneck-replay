import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from .evaluation import basin_estimates, evaluate_kernel, fit_basin_map, reference_readout
from .molecular_run import _backend, _warmup, _write_json
from .molecules import R_KJ_MOL_K, TASKS, torsion_angles
from .protocol import FrozenKernel
from .schedule import validate_ladder
TARGET_KBT = 300.0 * R_KJ_MOL_K

def _check_plan(plan):
    required = {'task', 'seed', 'ladder', 'step_sizes', 'warmup_steps', 'mapping_steps', 'estimate_steps', 'block_steps', 'max_population_spread', 'max_delta_f_spread_kbt'}
    if set(plan) != required or plan['task'] not in TASKS:
        raise ValueError(f'expected a known task and plan keys {sorted(required)}')
    for name, minimum in [('seed', 0), ('warmup_steps', 1), ('mapping_steps', 2), ('estimate_steps', 2), ('block_steps', 1)]:
        if type(plan[name]) is not int or plan[name] < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    for name in ('max_population_spread', 'max_delta_f_spread_kbt'):
        if not np.isfinite(plan[name]) or plan[name] <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if plan['max_population_spread'] > 1:
        raise ValueError('population spread cannot exceed 1')
    grid = validate_ladder(plan['ladder'])
    sizes = np.asarray(plan['step_sizes'])
    if sizes.shape != grid.shape or not np.all(np.isfinite(sizes) & (sizes > 0)):
        raise ValueError('supply one frozen positive step size per replica')
    return FrozenKernel(None, tuple(TASKS).index(plan['task']), tuple(grid), tuple(sizes), (False,) * (len(grid) - 1))

def _start_groups(path, molecule, replicas):
    groups, angle_rows = ({}, {})
    with np.load(path, allow_pickle=False) as archive:
        if str(archive['task'].item()) != molecule.task or str(archive['topology_sha256'].item()) != TASKS[molecule.task].digest:
            raise ValueError('start bank task or canonical PDB identity differs from the reference plan')
        for split in ('mapping', 'estimate'):
            pools = np.asarray(archive[f'{split}_nm'])
            if pools.ndim == 3:
                pools = np.repeat(pools[:, None], replicas, axis=1)
            if pools.ndim != 4 or pools.shape[1:] != (replicas, *molecule.positions_nm.shape) or len(pools) < 2 or (not np.isfinite(pools).all()):
                raise ValueError(f'{split} requires at least two finite conformers or full replica pools')
            observed = torsion_angles(molecule, pools[:, -1])
            angles = np.column_stack(list(observed.values()))
            distinct = np.max(np.abs(np.angle(np.exp(1j * (angles - angles[0]))))) > 0.0001
            if not distinct:
                raise ValueError(f'{split}: identical starting dihedrals cannot demonstrate dispersed starts')
            angle_rows[split] = {name: a.tolist() for name, a in observed.items()}
            groups[split] = pools
    return (groups, angle_rows)

def _agrees(record, endpoint, plan):
    fractions = np.asarray(record['visits_per_start']) / record['steps_per_start']
    codes = list(record['basin_codes'])
    if endpoint.startswith('population:'):
        column = codes.index(int(endpoint.split(':')[1]))
        return bool(np.ptp(fractions[:, column]) <= plan['max_population_spread'])
    visits = fractions[:, [codes.index(1), codes.index(2)]]
    if np.any(visits <= 0):
        return False
    return bool(np.ptp(np.log(visits[:, 0] / visits[:, 1])) <= plan['max_delta_f_spread_kbt'])

def _omega_counts(angle):
    cis = np.abs(np.angle(np.exp(1j * np.asarray(angle)))) < np.pi / 2
    return {'cis': int(cis.sum()), 'trans': int((~cis).sum()), 'cis_to_trans': int((cis[:-1] & ~cis[1:]).sum()), 'trans_to_cis': int((~cis[:-1] & cis[1:]).sum())}

def _basin_readout(mapping, estimates, plan):
    names = ('phi', 'psi') if plan['task'] == 'ALDP' else ('psi1', 'phi2')
    fitted = fit_basin_map(*(np.concatenate([obs[key] for obs in mapping]) for key in names))
    for trace in estimates:
        trace.observations['basin'] = fitted.assign(*(trace.observations[key] for key in names))
    common = dict(kbt=TARGET_KBT, block_steps=plan['block_steps'])
    if fitted.free_energy_available:
        output = reference_readout(estimates, coverage_ok=lambda record, key: _agrees(record, key, plan), basin_codes=(0, 1, 2), contrasts=[(1, 2)], **common)
    else:
        codes = tuple(range(len(fitted.peak_indices) + 1))
        record = basin_estimates(estimates, basin_codes=codes, contrasts=[], **common)
        endpoints = {k: dict(v, coverage_ok=False) for k, v in record['endpoints'].items()}
        if 'population:1' in endpoints:
            item = endpoints['population:1']
            column = codes.index(1)
            visits_both_ways = all((np.sum(np.asarray(record[k])[:, column]) > 0 for k in ('entries_per_start', 'exits_per_start')))
            item['coverage_ok'] = visits_both_ways and _agrees(record, 'population:1', plan) and (item['se'] is not None) and (item['se'] <= 0.02 / 4)
        endpoints['free_energy:1->2'] = {'estimate': None, 'se': None, 'coverage_ok': False}
        output = {'endpoints': endpoints, 'looks': [record], 'reason': 'mapping split contains fewer than two qualifying basins'}
    if plan['task'] == 'AP':
        output['omega_per_start'] = [_omega_counts(t.observations['omega']) for t in estimates]
    return (fitted, output)

def run_reference(config_path, kernel_config_path, data_dir, starts_path, output):
    plan = json.loads(Path(config_path).read_bytes())
    kernel = _check_plan(plan)
    stream_config = json.loads(Path(kernel_config_path).read_bytes())
    backend = _backend(stream_config, Path(data_dir))
    molecule, sampler = (backend.molecule(kernel.task_id), backend.sampler(kernel.task_id))
    groups, angle_rows = _start_groups(starts_path, molecule, len(kernel.ladder))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {'task': molecule.task, 'topology_sha256': TASKS[molecule.task].digest, 'status': 'running', 'plan': plan, 'model': stream_config['model'], 'sampling': stream_config['sampling'], 'starts_radians': angle_rows, 'mapping': [], 'estimate': []}
    mapping, estimates = ([], [])
    try:
        np.savez_compressed(output / 'start-pools.npz', task=molecule.task, topology_sha256=TASKS[molecule.task].digest, **{f'{key}_nm': value for key, value in groups.items()})
        _write_json(output / 'reference.json', report)
        for group_id, (split, starts) in enumerate(groups.items()):
            for i, start in enumerate(starts):
                streams = np.random.SeedSequence([plan['seed'], group_id, i]).spawn(2)
                warm_seed, prod_seed = (int(s.generate_state(1, dtype=np.uint64)[0]) for s in streams)
                x, warm = _warmup(sampler, kernel, plan['warmup_steps'], np.random.default_rng(warm_seed), initial_positions=start)
                trace = evaluate_kernel(sampler, kernel, x, steps=plan[f'{split}_steps'], seed=prod_seed, observe=lambda pos: torsion_angles(molecule, pos))
                name = f'{split}-{i:03d}.npz'
                trace.save(output / name)
                report[split].append({'file': name, 'start': i, 'warmup_seed': warm_seed, 'production_seed': prod_seed, 'warmup_work': asdict(warm), 'production_work': asdict(trace.work)})
                if split == 'mapping':
                    mapping.append(trace.observations)
                else:
                    estimates.append(SimpleNamespace(task_id=kernel.task_id, observations=trace.observations, trip_events=trace.trip_events, work_per_step=trace.work_per_step))
                _write_json(output / 'reference.json', report)
        fitted, readout = _basin_readout(mapping, estimates, plan)
        np.savez_compressed(output / 'basins.npz', labels=fitted.labels, peak_indices=fitted.peak_indices, population=fitted.population)
        report.update(status='completed', basin_map='basins.npz', reference=readout)
    except BaseException as exc:
        report.update(status='failed', failure={'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        _write_json(output / 'reference.json', report)
    return report

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog='Reference plan JSON fields: task, seed, ladder (0 hot, 1 cold), step_sizes (nm), warmup_steps, mapping_steps, estimate_steps, block_steps, max_population_spread and max_delta_f_spread_kbt. Fix the two spread thresholds using the pilot before running the independent reference. Each split in the NPZ is [starts, atoms, 3] or [starts, replicas, atoms, 3], in nm.')
    parser.add_argument('--config', required=True, help='reference plan with locked ladder and run lengths')
    parser.add_argument('--kernel-config', required=True, help='stream JSON with the model and sampling definitions')
    parser.add_argument('--data-dir', required=True, help='prepared canonical PDB cache')
    parser.add_argument('--starts', required=True, help='NPZ with task, topology_sha256, mapping_nm and estimate_nm in canonical atom order')
    parser.add_argument('--output', required=True, help='new reference output directory')
    args = parser.parse_args(argv)
    run_reference(args.config, args.kernel_config, args.data_dir, args.starts, args.output)
if __name__ == '__main__':
    main()

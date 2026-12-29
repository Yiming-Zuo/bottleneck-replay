import json
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
from .baselines import MemoryBudgetExceeded
from .evaluation import evaluate_kernel
from .ledger import GateCalibration
from .molecules import TASKS, torsion_angles
from .pilot import decision_opportunities, selection_opportunities
from .protocol import ArrivalConfig, EmptyCache, Method, StreamState, Work, WorkBudgetExceeded, freeze_for_evaluation, run_arrival

def _backend(config, data_dir):
    from .backend import MolecularBackend, SamplingConfig
    from .transport import CMCDTransport
    return MolecularBackend.from_directory(data_dir, CMCDTransport(**config['model']), SamplingConfig(**config['sampling']))

def _write_json(path, value):
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else vars(x))
            handle.write('\n')
            handle.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

def _rng(seed, *coordinates):
    return np.random.default_rng([seed, *coordinates])

def _json_finite(value):
    return None if value is None or not np.isfinite(value) else float(value)

def _serialize_gate_decisions(decisions):
    serialized = {}
    for task_id, entry in decisions.items():
        serialized[str(int(task_id))] = {**entry, 'z_current': _json_finite(entry.get('z_current')), 'z_tuned': _json_finite(entry.get('z_tuned')), 'current_score_se': _json_finite(entry.get('current_score_se')), 'tuned_score_se': _json_finite(entry.get('tuned_score_se')), 'current_lower_bound': _json_finite(entry.get('current_lower_bound')), 'current_upper_bound': _json_finite(entry.get('current_upper_bound')), 'tuned_lower_bound': _json_finite(entry.get('tuned_lower_bound')), 'tuned_upper_bound': _json_finite(entry.get('tuned_upper_bound')), 'lower_bound': _json_finite(entry.get('lower_bound')), 'upper_bound': _json_finite(entry.get('upper_bound'))}
    return serialized

def _resolve_task_id(key):
    names = tuple(TASKS)
    if isinstance(key, str) and key in names:
        return names.index(key)
    tid = int(key)
    if not 0 <= tid < len(names):
        raise ValueError(f'unknown task key {key!r}')
    return tid

def _stream_protocol(config):
    return {key: config[key] for key in ('seed', 'tasks', 'model', 'sampling')}

def _arrival_pairing_signature(arrival: ArrivalConfig):
    fields = ('anchor_steps', 'anchor_batch', 'total_steps', 'repair_steps', 'batch_size', 'replay_per_batch', 'memory_bytes', 'gamma', 'fixed_q', 'score_mode', 'tune_rounds', 'admission_draws', 'admission_probe_repeats', 'min_selection_jaccard', 'min_selection_tau', 'maintenance_cap')
    values = asdict(arrival)
    return {key: values[key] for key in fields}

def _validate(config, *, config_dir=None):
    keys = {'label', 'cluster_id', 'seed', 'method', 'tasks', 'model', 'sampling', 'arrival', 'evaluation'}
    if set(config) != keys:
        raise ValueError(f'expected config keys {sorted(keys)}')
    if not all((isinstance(config[k], str) and config[k].strip() for k in ('cluster_id', 'label'))):
        raise ValueError('cluster_id and label must be nonempty strings')
    seed, tasks = (config['seed'], config['tasks'])
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    if not isinstance(tasks, list) or not tasks or tasks[0] != 'ALDP' or (len(set(tasks)) != len(tasks)) or any((t not in TASKS for t in tasks)):
        raise ValueError('a stream must start with ALDP and list known distinct molecules')
    if config['model'].get('backward_rule', 'cmcd_control') not in ('cmcd_control', 'apt_print'):
        raise ValueError('unknown backward kernel')
    opts = dict(config['arrival'])
    paired_fixed_run = opts.pop('paired_fixed_run', None)
    if 'cost_by_active' in opts:
        opts['cost_by_active'] = {int(k): float(v) for k, v in opts['cost_by_active'].items()}
    if 'gates_by_task' in opts:
        opts['gates_by_task'] = {_resolve_task_id(k): {t: GateCalibration(**gate) for t, gate in pair.items()} for k, pair in opts['gates_by_task'].items()}
    if opts.get('maintenance_cap') is not None:
        opts['maintenance_cap'] = Work(**opts['maintenance_cap'])
    for gate_key in ('current_gate', 'tuned_gate'):
        if opts.get(gate_key) is not None and isinstance(opts[gate_key], dict):
            opts[gate_key] = GateCalibration(**opts[gate_key])
    if opts.get('calibrated_tuned_costs') is not None:
        opts['calibrated_tuned_costs'] = {_resolve_task_id(k): float(v) for k, v in opts['calibrated_tuned_costs'].items()}
    if opts.get('matched_q_by_task') is not None:
        if paired_fixed_run is not None:
            raise ValueError('specify only one of paired_fixed_run or matched_q_by_task')
        opts['matched_q_by_task'] = {_resolve_task_id(k): int(v) for k, v in opts['matched_q_by_task'].items()}
    if paired_fixed_run is not None:
        if config['method'] != Method.RANDOM_BOTTLENECK.value:
            raise ValueError('paired_fixed_run is only valid for random_bottleneck')
        fixed_path = Path(paired_fixed_run)
        if not fixed_path.is_absolute() and config_dir is not None:
            fixed_path = config_dir / fixed_path
        fixed_report = json.loads(fixed_path.read_text(encoding='utf-8'))
        fixed_cfg_path = fixed_path.parent / 'config.json'
        if not fixed_cfg_path.is_file():
            raise ValueError('paired_fixed_run requires sibling config.json to verify stream identity')
        fixed_config = json.loads(fixed_cfg_path.read_text(encoding='utf-8'))
        if fixed_report.get('backward_rule', 'apt_print') != config['model'].get('backward_rule', 'cmcd_control'):
            raise ValueError('paired_fixed_run uses a different backward kernel')
        if fixed_report.get('status') != 'completed' or fixed_report.get('method') != Method.FIXED_BOTTLENECK.value or fixed_report.get('cluster_id') != config['cluster_id']:
            raise ValueError('paired_fixed_run must be a completed fixed_bottleneck run from the same cluster')
        protocol = fixed_report.get('protocol')
        if fixed_report['method'] != fixed_config.get('method') or fixed_report['cluster_id'] != fixed_config.get('cluster_id') or (not isinstance(protocol, dict)) or any((protocol.get(k) != v for k, v in _stream_protocol(fixed_config).items())):
            raise ValueError('paired_fixed_run report identity and protocol must match its sibling config.json')
        arrival_tasks = [row.get('task') for row in fixed_report.get('arrivals', [])]
        if fixed_config.get('tasks') != tasks or arrival_tasks != tasks:
            raise ValueError('paired_fixed_run must have the exact same ordered task stream')
        if fixed_config.get('seed') != seed:
            raise ValueError('paired_fixed_run must have the same base seed')
        if fixed_config.get('model') != config['model']:
            raise ValueError('paired_fixed_run must have the same model configuration (including transport depth K)')
        if fixed_config.get('sampling') != config['sampling']:
            raise ValueError('paired_fixed_run must have the same sampling configuration')
        _, fixed_arrival = _validate(fixed_config, config_dir=fixed_path.parent)
        provisional = ArrivalConfig(**opts)
        fixed_signature = _arrival_pairing_signature(fixed_arrival)
        if 'arrival' in protocol and protocol['arrival'] != fixed_signature:
            raise ValueError('paired_fixed_run report arrival settings must match its sibling config.json')
        if fixed_signature != _arrival_pairing_signature(provisional):
            raise ValueError('paired_fixed_run must match memory budget, update schedule and admission parameters')
        names = tuple(TASKS)
        opts['matched_q_by_task'] = {names.index(row['task']): len(row['admission_edges']) for row in fixed_report['arrivals']}
    arrival = ArrivalConfig(**opts)
    method = Method(config['method'])
    if method is Method.RANDOM_BOTTLENECK and len(tasks) > 1 and (arrival.fixed_q is None) and (arrival.matched_q is None) and (arrival.matched_q_by_task is None):
        raise ValueError('multi-task random_bottleneck requires paired_fixed_run, matched_q_by_task, or fixed_q')
    ev = config['evaluation']
    common = {'warmup_steps', 'probe_steps', 'old_task_probability'}
    lengths = set(ev) - common
    if not common.issubset(ev) or lengths not in ({'production_steps'}, {'potential_budget'}):
        raise ValueError('specify held-out warmup, probe, old-task probability and one production exposure')
    if type(ev['warmup_steps']) is not int or ev['warmup_steps'] < 1:
        raise ValueError('positive evaluation warmup required')
    if type(ev['probe_steps']) is not int or ev['probe_steps'] < 2:
        raise ValueError('probe_steps must cover both parities')
    key = next(iter(lengths))
    if type(ev[key]) is not int or ev[key] < (2 if key == 'production_steps' else 1):
        raise ValueError('invalid production exposure')
    if not 0 < ev['old_task_probability'] <= 1:
        raise ValueError('old-task inclusion probability must be positive and at most one')
    return (method, arrival)

def _warmup(sampler, kernel, count, rng, initial_positions=None, overrides=None):
    template = sampler.initial_pool(kernel.ladder)
    positions = template if initial_positions is None else np.array(initial_positions, copy=True)
    if positions.shape != template.shape or not np.isfinite(positions).all():
        raise ValueError('invalid held-out warmup initial positions')
    work = Work()
    for i in range(count):
        row = sampler.sweep(kernel.parameters, positions, kernel.ladder, kernel.step_sizes, kernel.accelerated, (i + count) % 2, rng, **{'overrides': overrides} if overrides else {})
        positions = row.positions
        work += row.work
    return (positions, work)

def run_molecular(config_path, data_dir, output, *, on_arrival=None):
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / 'run.json'
    report = {'status': 'running', 'evidence_role': 'development', 'arrivals': [], 'started_utc': datetime.now(timezone.utc).isoformat()}
    stage = 'configuration'
    try:
        _write_json(report_path, report)
        raw = json.dumps(config_path, indent=2).encode() if isinstance(config_path, dict) else Path(config_path).read_bytes()
        (output / 'config.json').write_bytes(raw)
        config = json.loads(raw)
        method, plan = _validate(config, config_dir=None if isinstance(config_path, dict) else Path(config_path).resolve().parent)
        names, seed, ev = (config['tasks'], config['seed'], config['evaluation'])
        ids = [tuple(TASKS).index(name) for name in names]
        report.update(cluster_id=config['cluster_id'], method=method.value, label=config['label'], backward_rule=config['model'].get('backward_rule', 'cmcd_control'), protocol={**_stream_protocol(config), 'arrival': _arrival_pairing_signature(plan)})
        if plan.matched_q_by_task is not None:
            report['matched_q_by_task'] = {str(int(k)): int(v) for k, v in plan.matched_q_by_task.items()}
        stage = 'initialize'
        backend = _backend(config, Path(data_dir))
        state = StreamState(backend.initial_parameters(ids[0], _rng(seed, 0)))
        for i, (name, task) in enumerate(zip(names, ids)):
            stage = f'arrival/{name}/maintenance'
            row = {'arrival': i, 'task': name, 'status': 'training', 'evaluations': []}
            report['arrivals'].append(row)
            _write_json(report_path, report)
            train_seed = int(_rng(seed, 1, i).integers(2 ** 63))
            maintenance_start = time.monotonic()
            result = run_arrival(state, task, method=method, config=plan, backend=backend, seed=train_seed)
            state = result.state
            if on_arrival is not None:
                on_arrival(i, state)
            row.update(status='evaluating', maintenance_seed=train_seed, maintenance_elapsed_seconds=time.monotonic() - maintenance_start, update_steps=result.costs.updates, maintenance=asdict(result.costs.total), maintenance_by_phase={k: asdict(w) for k, w in result.costs.by_phase.items()}, storage=state.storage(), candidate_edges=list(result.candidate_edges), admission_edges=list(result.admission_edges), retained_edges=list(result.retained_edges), shrunk_edges_by_task={str(int(k)): list(v) for k, v in result.shrunk_edges_by_task.items()}, admission_stability=result.admission_stability, reference_counts=list(result.reference_counts) if result.reference_counts else None, realized_coverage=result.realized_coverage, fallback_reason=result.fallback_reason, gate_decisions=_serialize_gate_decisions(result.gate_decisions), doses={str(int(k)): int(v) for k, v in result.doses.items()}, slot_tasks=[None if s is None else int(s) for s in result.slot_tasks], probes=[{'stage': k, 'task_id': int(t), 'ladder': list(u), 'rejection': list(r)} for (k, t), (u, r) in result.probes.items()])
            if method in (Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY):
                row['decision_opportunities'] = decision_opportunities(result.gate_decisions, i)
            if method in (Method.FIXED_BOTTLENECK, Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY) and plan.score_mode == 'improvement' and (plan.fixed_q is None):
                row['selection_opportunities'] = selection_opportunities(result, task, plan)
            for reading in row['probes']:
                log_alpha = result.probe_log_acceptance[reading['stage'], reading['task_id']]
                reading['log_mean_acceptance'] = [_json_finite(v) for v in log_alpha]
            _write_json(report_path, report)
            for j, visited in enumerate(ids[:i + 1]):
                probability = 1.0 if j == i or i == len(ids) - 1 else ev['old_task_probability']
                selected = bool(_rng(seed, 2, i, visited).random() < probability)
                sample = {'task': names[j], 'task_id': visited, 'inclusion_probability': probability, 'selected': selected, 'surfaces': {}}
                row['evaluations'].append(sample)
                if not selected:
                    continue
                sampler = backend.sampler(visited)
                molecule = backend.molecule(visited)
                for n, surface in enumerate(('accelerator', 'production')):
                    frozen = freeze_for_evaluation(state, visited, surface)
                    readings = {'ladder': list(frozen.ladder), 'step_sizes': list(frozen.step_sizes), 'accelerated': list(frozen.accelerated)}
                    sample['surfaces'][surface] = readings
                    for p, phase in enumerate(('probe', 'production')):
                        stage = f'arrival/{name}/{names[j]}/{surface}/{phase}'
                        rng = _rng(seed, 3, i, visited, n, p)
                        warmup_start = time.monotonic()
                        positions, warmup_work = _warmup(sampler, frozen, ev['warmup_steps'], rng)
                        sampling_start = time.monotonic()
                        if phase == 'probe':
                            length = {'steps': ev['probe_steps']}
                        elif 'potential_budget' in ev:
                            length = {'potential_budget': ev['potential_budget']}
                        else:
                            length = {'steps': ev['production_steps']}
                        trace = evaluate_kernel(sampler, frozen, positions, **length, seed=int(rng.integers(2 ** 63)), observe=(lambda x: torsion_angles(molecule, x)) if phase == 'production' else None)
                        elapsed = time.monotonic() - sampling_start
                        artifact = f'a{i:02d}-{names[j]}-{surface}-{phase}.npz'
                        trace.save(output / artifact)
                        readings[phase] = {'trace': artifact, 'warmup_work': asdict(warmup_work), 'warmup_seconds': sampling_start - warmup_start, 'sampling_seconds': elapsed, 'iterations_per_second': len(trace.trip_events) / elapsed if elapsed else None, **trace.summary()}
                        _write_json(report_path, report)
            row['status'] = 'completed'
            _write_json(report_path, report)
        report['peak_retained_bytes'] = max((r['storage']['retained_bytes'] for r in report['arrivals']))
        report['status'] = 'completed'
    except BaseException as exc:
        infeasible = isinstance(exc, (WorkBudgetExceeded, MemoryBudgetExceeded, EmptyCache))
        status_label = 'budget_infeasible' if infeasible else 'failed'
        report['status'] = status_label
        report['failure'] = {'stage': stage, 'type': type(exc).__name__, 'message': str(exc)}
        if report['arrivals'] and report['arrivals'][-1]['status'] != 'completed':
            report['arrivals'][-1]['status'] = status_label
        if isinstance(exc, WorkBudgetExceeded):
            report['failure'].update(infeasible_kind='maintenance_work', completed_updates=exc.completed_updates, unfinished_phase=exc.phase, unfinished_operation=exc.operation, completed_work_by_phase={k: asdict(w) for k, w in exc.spent.items()})
        if isinstance(exc, MemoryBudgetExceeded):
            report['failure'].update(infeasible_kind='memory_bytes', required_bytes=exc.required_bytes, budget_bytes=exc.budget_bytes)
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - started
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        _write_json(report_path, report)
    return report

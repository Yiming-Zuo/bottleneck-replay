from dataclasses import asdict, replace
from collections import defaultdict
from statistics import mean
import numpy as np
from scipy import stats
from .baselines import MemoryBudgetExceeded
from .evaluation import evaluate_kernel
from .inference import holm_family, log_calibration
from .ledger import GateCalibration, rejection_ledger
from .molecular_run import _warmup
from .protocol import EmptyCache, Method, StreamState, WorkBudgetExceeded, freeze_for_evaluation, run_arrival
DELTA = float(np.log(1.1))
GATES = {'current': Method.CURRENT_GRID_GATE, 'tuned': Method.BOTTLENECK_REPLAY}

def seed_for(seed, *coords):
    return int(np.random.default_rng([seed, *coords]).integers(2 ** 63))

def measure(backend, state, task, ev, seed, *, surface='production', deployment=None, overrides=None, initial=None, observe=None, probe=False):
    kernel = freeze_for_evaluation(state, task, surface, deployment=deployment)
    sampler = backend.sampler(task)
    rng = np.random.default_rng(seed)
    x, warm = _warmup(sampler, kernel, ev['warmup_steps'], rng, initial, overrides=overrides)
    length = {'steps': ev['probe_steps']} if probe else {'steps': ev['production_steps']} if 'production_steps' in ev else {'potential_budget': ev['potential_budget']}
    trace = evaluate_kernel(sampler, kernel, x, seed=int(rng.integers(2 ** 63)), overrides=overrides, observe=observe, **length)
    return (trace, warm)

def log_efficiency(trace):
    trips = int(trace.trip_events.sum())
    return float(np.log(trips / trace.work.potential)) if trips else None

def contrast(x, y):
    return None if x is None or y is None else float(x - y)

def complete_mean(values):
    values = list(values)
    return float(mean(values)) if values and all((x is not None for x in values)) else None

def fit_gates(rows):
    out = {}
    for task in {r['task'] for r in rows}:
        valid = [r for r in rows if r['task'] == task and r['se'] is not None and (r['score'] is not None) and np.isfinite([r['score'], r['se']]).all()]
        if not valid:
            continue
        ceiling = float(np.quantile([r['se'] for r in valid], 0.95))
        errors = [r['score'] - 1.645 * r['se'] - r['final'] if r['final'] is not None else np.inf for r in valid if r['se'] <= ceiling]
        margin = sorted(errors)[int(np.ceil(0.9 * (len(errors) - 1)))]
        if np.isfinite(margin):
            out[task] = GateCalibration(margin=max(0.0, float(margin)), max_score_se=ceiling, min_mean_acceptance=0.0, se_multiplier=1.645)
    return out

def order(seed, tasks, stress=None):
    if not tasks or len(set(tasks)) != len(tasks) or tasks[0] != 0:
        raise ValueError('start with the anchor and distinct tasks')
    if stress is not None:
        if sorted(stress) != sorted(tasks) or stress[0] != 0:
            raise ValueError('invalid frozen stress order')
        return tuple(stress)
    return (0, *map(int, np.random.default_rng([seed, 73]).permutation(tasks[1:])))

def stream(backend, cfg, tasks, seed, method, *, fitted=None, permuted=False):
    params = fitted if fitted is not None else backend.initial_parameters(0, np.random.default_rng([seed, 0]))
    state = StreamState(params)
    for i, task in enumerate(tasks):
        key = seed_for(seed, 1, i)
        result = run_arrival(state, task, method=method, config=cfg, backend=backend, seed=key, fitted=i == 0 and fitted is not None, action=('permute', seed_for(seed, 2, i)) if i and permuted else None)
        yield (state, task, key, result)
        state = result.state

def calibrate(backend, cfg, tasks, ev, development, calibration):
    development, calibration = (tuple(development), tuple(calibration))
    if not development or not calibration or len(set(development + calibration)) != len(development + calibration):
        raise ValueError('use nonempty disjoint base seeds')
    raw = replace(cfg, current_gate=None, tuned_gate=None, gates_by_task={}, cost_by_active=None)
    costs = defaultdict(list)
    for seed in development:
        for _, _, _, res in stream(backend, raw, order(seed, tasks), seed, GATES['tuned']):
            for t, reading in res.gate_decisions.items():
                d = res.state.deployments[t]
                costs[reading['active_edges']].append(backend.step_potential_cost(t, d.ladder, d.accelerated))
    plan = replace(raw, cost_by_active={k: float(mean(v)) for k, v in costs.items()})
    history = []
    for iteration in range(2):
        gates = defaultdict(dict)
        for trigger, method in GATES.items():
            rows = []
            for seed in calibration:
                for before, task, key, result in stream(backend, plan, order(seed, tasks), seed, method):
                    for t, reading in result.gate_decisions.items():
                        branch = result if not reading['dose'] else run_arrival(before, task, config=plan, backend=backend.fork(), method=method, seed=key, action=('skip', t))
                        tr, warm = measure(backend, branch.state, t, ev, seed_for(key, 3, t))
                        ref = before.deployments[t].log_eta_star
                        rows.append(dict(seed=seed, arrival=task, task=t, score=reading['z_' + trigger], se=reading[trigger + '_score_se'], final=contrast(log_efficiency(tr), ref), trips=int(tr.trip_events.sum()), exposure=tr.work.potential, evaluation=asdict(warm + tr.work), maintenance=asdict(result.costs.total), clone=asdict(branch.costs.total) if branch is not result else None))
            for t, gate in fit_gates(rows).items():
                gates[t][trigger] = gate
            history.append(dict(iteration=iteration, trigger=trigger, rows=rows))
        plan = replace(plan, gates_by_task=dict(gates))
    return (plan, history)

def evaluate_strategy(backend, cfg, tasks, seed, method, ev, *, permuted=False, fitted=None, audit_actions=False):
    rows, first, work = ([], {}, [])

    def read(state, task, key, label, **options):
        trace, warm = measure(backend, state, task, ev, key, **options)
        work.append(dict(label=label, task=task, trips=int(trace.trip_events.sum()), production=asdict(trace.work), warmup=asdict(warm)))
        return log_efficiency(trace)
    result = dict(seed=seed, method=method.value, order=tasks, permuted=permuted, arrivals=rows, evaluation=work, status='completed')
    try:
        for before, task, key, res in stream(backend, cfg, tasks, seed, method, fitted=fitted, permuted=permuted):
            state = res.state
            row = dict(coverage=res.realized_coverage, fallback=res.fallback_reason, dropped=res.shrunk_edges_by_task, task=task, storage=state.storage(), maintenance=asdict(res.costs.total), updates=res.costs.updates, admission=res.admission_edges, counts=res.reference_counts, stability=res.admission_stability, gates=res.gate_decisions, doses=res.doses, evaluations={}, interventions={})
            rows.append(row)
            row['inclusion'] = {t: 1.0 if t == task or task == tasks[-1] else ev['old_task_probability'] for t in state.deployments}
            for t in state.deployments:
                if t != task and task != tasks[-1] and (np.random.default_rng([key, 8, t]).random() >= ev['old_task_probability']):
                    continue
                row['evaluations'][t] = {face: read(state, t, seed_for(key, 4, t, j), face, surface=face) for j, face in enumerate(('accelerator', 'production'))}
            first[task] = row['evaluations'][task]['production']
            if not before.deployments:
                continue
            ft = run_arrival(StreamState(before.parameters, deployments=before.deployments), task, config=cfg, backend=backend.fork(), seed=key, method=Method.FINE_TUNE)
            row['ft_cost'] = asdict(ft.costs.total)
            base = run_arrival(StreamState(before.parameters), task, method=Method.FINE_TUNE, config=cfg, backend=backend.fork(), seed=seed_for(key, 15), fitted=True)
            row['baseline_cost'] = asdict(base.costs.total)
            base = base.state
            eval_seed = seed_for(key, 4, task, 1)
            zero = read(base, task, eval_seed, 'incoming')
            row['g_ft'] = contrast(read(ft.state, task, eval_seed, 'ft'), zero)
            row['g_full'] = contrast(first[task], zero)
            row['gains'] = {'production': (row['g_full'], row['g_ft'])}
            accel_seed = seed_for(key, 4, task, 0)
            start = read(base, task, accel_seed, 'incoming_accelerator', surface='accelerator')
            row['gains']['accelerator'] = (contrast(row['evaluations'][task]['accelerator'], start), contrast(read(ft.state, task, accel_seed, 'ft_accelerator', surface='accelerator'), start))
            if audit_actions and len(res.gate_decisions) > 1:
                shuffled = run_arrival(before, task, method=method, config=cfg, backend=backend.fork(), seed=key, action=('permute', seed_for(key, 2)))
                row['permutation'] = dict(changed=shuffled.doses != res.doses, doses=shuffled.doses, cost=asdict(shuffled.costs.total), effects={t: contrast(read(state, t, seed_for(key, 6, t), 'assigned'), read(shuffled.state, t, seed_for(key, 6, t), 'permuted')) for t in state.deployments})
            if audit_actions and res.gate_decisions:
                for t, gate in res.gate_decisions.items():
                    if gate['quota'] == 0:
                        continue
                    pair = {}
                    for action in ('stage1', 'skip', 'replay'):
                        arm = run_arrival(before, task, method=method, config=cfg, backend=backend.fork(), seed=key, action=(action, t))
                        eta = read(arm.state, t, seed_for(key, 5, t), action)
                        pair[action] = dict(online=contrast(eta, before.deployments[t].log_eta_star), independent=contrast(eta, first[t]), incoming=read(arm.state, task, eval_seed, action), cost=asdict(arm.costs.total))
                    row['interventions'][t] = pair
    except (EmptyCache, WorkBudgetExceeded, MemoryBudgetExceeded) as exc:
        result.update(status='budget_infeasible', error=str(exc), spent={k: asdict(v) for k, v in getattr(exc, 'spent', {}).items()})
    return result

def endpoints(strategy, checkpoint, face='production'):
    if any((strategy[k] != checkpoint[k] for k in ('seed', 'order'))) or checkpoint['method'] != 'checkpoint':
        raise ValueError('unpaired strategy and checkpoint')
    if strategy['status'] != 'completed' or checkpoint['status'] != 'completed':
        return dict(retention=None, learning=None, preserved=None)
    rows = strategy['arrivals']
    last, ref = (rows[-1]['evaluations'], checkpoint['arrivals'][-1]['evaluations'])
    diff = complete_mean((contrast(last[t][face], ref[t][face]) for t in strategy['order'][:-1]))
    ft = complete_mean((r['gains'][face][1] for r in rows[1:]))
    full = complete_mean((r['gains'][face][0] for r in rows[1:]))
    return dict(retention=diff, learning=ft, preserved=contrast(full, None if ft is None else 0.8 * ft))

def confirmation_family(settings):
    if not settings or not next(iter(settings.values())):
        raise ValueError('empty confirmation family')
    ids = set(next(iter(settings.values())))
    tests, p = ({}, {})
    for name, clusters in settings.items():
        if set(clusters) != ids:
            raise ValueError('retain every planned cluster across settings')
        for metric, target in (('retention', -DELTA), ('learning', DELTA), ('preserved', 0.0)):
            key = f'{name}/{metric}'
            x = np.array([row[metric] for row in clusters.values()], float)
            valid = np.isfinite(x)
            tests[key] = dict(planned=len(x), unresolved=int((~valid).sum()), lower=None, mean=None)
            p[key] = None
            if valid.all() and len(x) > 1:
                se = float(stats.sem(x))
                mu = float(x.mean())
                lower = mu - stats.t.ppf(1 - 0.05 / (3 * len(settings)), len(x) - 1) * se
                tests[key].update(mean=mu, lower=float(lower))
                p[key] = float(stats.t.sf((mu - target) / se, len(x) - 1)) if se else float(mu <= target)
    for key, result in holm_family(p).items():
        tests[key].update(result)
        bound = tests[key]['lower']
        target = {'retention': -DELTA, 'learning': DELTA, 'preserved': 0.0}[key.split('/')[-1]]
        tests[key]['passed'] = bool(result['reject'] and (bound > target if target == DELTA else bound >= target))
    return tests

def panel(backend, cfg, tasks, seed, ev, *, stress=None, diagnostics=False):
    sequence = order(seed, tasks, stress)
    results = {}
    for method in (Method.FIXED_BOTTLENECK, *[m for m in Method if m != Method.FIXED_BOTTLENECK]):
        plan = cfg
        if method == Method.RANDOM_BOTTLENECK:
            fixed = results[Method.FIXED_BOTTLENECK.value]
            if fixed['status'] != 'completed':
                results[method.value] = dict(method=method.value, seed=seed, order=sequence, status='missing_matched_counts')
                continue
            plan = replace(cfg, matched_q_by_task={r['task']: len(r['admission']) for r in fixed['arrivals']})
        results[method.value] = evaluate_strategy(backend, plan, sequence, seed, method, ev, audit_actions=diagnostics and method == GATES['tuned'])
    if diagnostics:
        results['regenerated'] = evaluate_strategy(backend, replace(cfg, regeneration_draws=cfg.admission_draws), sequence, seed, GATES['tuned'], ev)
        results['permuted'] = evaluate_strategy(backend, cfg, sequence, seed, GATES['tuned'], ev, permuted=True)
        for name, changes in (('plain_score', dict(score_mode='unaccelerated')), ('fixed_three', dict(fixed_q=3))):
            if name == 'plain_score':
                donor = results[Method.FIXED_BOTTLENECK.value]
                if donor['status'] != 'completed':
                    continue
                changes['matched_q_by_task'] = {r['task']: len(r['admission']) for r in donor['arrivals']}
            results[name] = evaluate_strategy(backend, replace(cfg, **changes), sequence, seed, Method.FIXED_BOTTLENECK, ev)
    for name, result in results.items():
        if name != 'checkpoint':
            result['endpoints'] = endpoints(result, results['checkpoint'])
    return results

def physical(traces, mapping, reference, plan, looks):
    from .evaluation import fixed_precision_readout, label_basins
    from .reference import TARGET_KBT, _agrees, _omega_counts
    from .molecules import TASKS
    if len(traces) < 2 or any((t.task_id != tuple(TASKS).index(plan['task']) for t in traces)):
        raise ValueError('require independent starts for the reference molecule')
    if not mapping.free_energy_available:
        return dict(status='no_second_basin', reached=False, evaluations=None)
    angles = ('phi', 'psi') if plan['task'] == 'ALDP' else ('psi1', 'phi2')
    labeled = [label_basins(t, mapping, angles) for t in traces]
    result = fixed_precision_readout(labeled, looks=looks, kbt=TARGET_KBT, reference=reference, coverage_ok=lambda r, k: _agrees(r, k, plan), block_steps=plan['block_steps'], basin_codes=(0, 1, 2), contrasts=[(1, 2)])
    result['status'] = 'attained' if result['reached'] else 'censored'
    for reading in result['looks']:
        for key, record in reading['endpoints'].items():
            ref = reference['endpoints'].get(key, {})
            if ref.get('coverage_ok') and record['estimate'] is not None and (record['se'] is not None):
                record.update(error=record['estimate'] - ref['estimate'], error_se=float(np.hypot(record['se'], ref['se'])))
    if plan['task'] == 'AP':
        result['omega'] = [_omega_counts(t.observations['omega']) for t in traces]
    return result

def mechanism(backend, cfg, before, incoming, old, seed, ev, *, physical_inputs=None):
    from .analysis import Production, LocalCell, bottleneck_attribution, local_interaction, restoration_summary, tuning_recovery
    from .evaluation import recovery_overrides
    from .protocol import three_branches, local_factorial, Costs, _finish_deployment
    from .molecules import torsion_angles
    d = before.deployments[old]
    if d.initial_ladder and d.ladder != d.initial_ladder:
        raise ValueError('use the fixed initial grid stream')
    frozen = before.replay.frozen_edges(old)
    clean = replace(before, method=None, ewc=None, checkpoints={})
    branches = three_branches(clean, incoming, old, method=Method.FINE_TUNE, config=cfg, backend=backend, seed=seed)
    u, c, r = (branches[k].state for k in ('actual', 'unchanged', 'old_update'))
    work = {}

    def read(label, state, face, coord, grid=d, overrides=None):
        traces = []
        for j in (0, 1):
            trace, warm = measure(backend, state, old, ev, seed_for(seed, 11, coord, j), surface=face, deployment=grid, overrides=overrides, probe=j == 0)
            traces.append(trace)
            work[f'{label}/{j}'] = asdict(warm + trace.work)
        a, b = traces
        return (np.asarray(a.summary()['rejection']), Production(int(b.trip_events.sum()), len(b.trip_events), b.work.potential))
    output = dict(old=old, work=work, maintenance={k: asdict(v.costs.total) for k, v in branches.items()})
    tuned = {}
    for name, state in (('U', u), ('C', c)):
        branch = replace(state, deployments=dict(state.deployments))
        costs, rng, fork = (Costs(), np.random.default_rng(seed_for(seed, 12)), backend.fork())

        def call(phase, op, *args):
            return costs.call(phase, fork, op, *args, rng=rng, cap=cfg.maintenance_cap)
        _finish_deployment(branch, old, d, cfg, fork, call, {}, {}, retune=True)
        tuned[name] = branch
        work['tune/' + name] = asdict(costs.total)
    for face in ('production', 'accelerator'):
        data = {k: read(face + k, state, face, int(k == 'repeat')) for k, state in (('U', u), ('C', c), ('R', r), ('repeat', c))}
        ell = {k: float(np.log(b.per_potential)) if b.round_trips else None for k, (_, b) in data.items()}
        out = output[face] = dict(interference=contrast(ell['U'], ell['C']), opportunity=contrast(ell['U'], ell['R']), technical=contrast(ell['repeat'], ell['C']), acceptance_change=float(np.mean(data['C'][0] - data['U'][0])), readings={k: (a.tolist(), asdict(b)) for k, (a, b) in data.items()})
        errors = []
        for k in ('U', 'C'):
            a, b = data[k]
            errors.append(log_calibration(rejection_ledger(a).round_trip_rate, b.per_step)[0])
            post, count = read(face + k + 'post', tuned[k], face, 2, tuned[k].deployments[old])
            if max(a.max(), post.max()) < 1:
                out[k + '_recovery'] = tuning_recovery(a, post, b, count)
            else:
                out[k + '_recovery'] = None
        out['rate_error'], out['change_error'] = (errors[0], contrast(*errors))
        if physical_inputs is not None:
            starts, mapping, reference, plan, looks = physical_inputs
            if len(starts) < 2 or not any((not np.array_equal(starts[0], v) for v in starts[1:])):
                raise ValueError('dispersed physical starts required')
            molecule = backend.molecule(old)
            for label, state in (('U', u), ('C', c), ('R', r)):
                traces = []
                for j, start in enumerate(starts):
                    tr, warm = measure(backend, state, old, ev, seed_for(seed, 13, j), surface=face, deployment=d, initial=start, observe=lambda x: torsion_angles(molecule, x))
                    traces.append(tr)
                    work[f'{face}/{label}/physical/{j}'] = asdict(warm + tr.work)
                out[label + '_physical'] = physical(traces, mapping, reference, plan, looks)
    a, b = data['U']
    out['edge_fraction'] = len(frozen) / len(a)
    out['localization'] = bottleneck_attribution(data['C'][0], a, frozen)
    overrides = recovery_overrides(freeze_for_evaluation(c, old, face), freeze_for_evaluation(u, old, face, deployment=d), frozen, rng=np.random.default_rng(seed_for(seed, 14)))
    restored = [read(k, u, face, 3, overrides=v) for k, v in overrides.items()]
    out['restoration'] = restoration_summary(a, restored[0][0], [x for x, _ in restored[1:]])
    out['restoration']['efficiency_advantage'] = restored[0][1].per_potential - mean((x.per_potential for _, x in restored[1:]))
    cells = {}
    for key, arm in local_factorial(before, incoming, config=cfg, backend=backend, seed=seed).items():
        cell = read(str(key), arm.state, face, 4, arm.state.deployments[old])
        cells[key] = LocalCell(str(seed), *cell)
        work['factorial/' + str(key)] = asdict(arm.costs.total)
    out['interaction'] = local_interaction(cells, reference_rejection=data['C'][0])
    return output

def action_summary(runs):
    from collections import Counter
    counts = Counter()
    for run in runs:
        for row in run['arrivals'][1:]:
            for task, gate in row['gates'].items():
                counts['observed'] += 1
                if not gate['quota']:
                    continue
                valid = all((gate[g + '_reason'] in ('skip', 'below_threshold') for g in GATES))
                counts['joint_domain'] += int(valid)
                if (gate['current_decision'] == 'skip') != (gate['tuned_decision'] == 'skip'):
                    counts['in_domain_changes' if valid else 'fallback_changes'] += 1
                if gate['decision'] != 'skip':
                    continue
                counts['skips'] += 1
                counts['converted_steps'] += gate['quota']
                actions = row['interventions'].get(task)
                for ref in ('online', 'independent'):
                    if not actions or any((actions[k][ref] is None for k in ('skip', 'replay'))):
                        counts[ref + '_unresolved'] += 1
                    elif actions['skip'][ref] < -DELTA:
                        counts[ref + '_shortfall'] += 1
                        counts[ref + '_averted'] += int(actions['replay'][ref] >= -DELTA)
    return dict(counts)

def interval(values, tail, *, rms=False):
    x = np.asarray(values, float)
    if len(x) < 2 or not np.isfinite(x).all():
        return None
    center = float(x.mean())
    width = float(stats.t.ppf(1 - tail, len(x) - 1) * stats.sem(x))
    bounds = np.array([center - width, center, center + width])
    return (np.sqrt(np.maximum(bounds, 0)) if rms else bounds).tolist()

def summarize_mechanism(clusters, face='accelerator'):
    units = defaultdict(list)
    ratios = []
    technical = defaultdict(list)
    for arrivals in clusters:
        if not arrivals or any((len(row) != i + 1 for i, row in enumerate(arrivals))):
            raise ValueError('supply every planned earlier molecule at each arrival')
        local = defaultdict(list)
        pooled = np.zeros(4)
        for group in arrivals:
            for report in group:
                x = report[face]
                weight = 1 / (len(group) * len(arrivals))
                technical[report['old']].append(x['technical'])
                metrics = {k: x[k] for k in ('interference', 'opportunity', 'rate_error', 'change_error')}
                rec = x['U_recovery'] or {}
                metrics.update(gain=rec.get('heldout_log_gain'), forecast=rec.get('log_gain_error'), drift=rec.get('log_balanced_drift'), residual=rec.get('log_residual_imbalance'))
                if all((metrics[k] is not None for k in ('gain', 'forecast', 'drift', 'residual'))):
                    conv = metrics['forecast'] + metrics['drift'] + metrics['residual']
                    metrics['attribution'] = abs(metrics['drift']) + metrics['residual'] + abs(conv) - 0.5 * metrics['gain']
                else:
                    metrics['attribution'] = None
                if face == 'accelerator':
                    a = x['localization']
                    pooled += weight * np.array([a['net_inside'], a['net_outside'], a['deterioration_inside'], a['deterioration_outside']])
                    metrics.update(stored=x['edge_fraction'], enrichment=a['positive_enrichment'], restoration=x['restoration']['selected_recovery'], random_advantage=x['restoration']['advantage_over_random'], efficiency_advantage=x['restoration']['efficiency_advantage'], interaction=x['interaction']['scaled_heldout_error'])
                for key, value in metrics.items():
                    power = 2 if key in ('rate_error', 'change_error', 'forecast', 'drift', 'residual') else 1
                    local[key].append(np.nan if value is None else weight * value ** power)
        for key, v in local.items():
            units[key].append(sum(v))
        ratios.append(pooled)
    result = {}
    for key, x in units.items():
        rms = key in ('rate_error', 'change_error', 'forecast', 'drift', 'residual')
        family = 18 if rms else 50 if key in ('gain', 'attribution') else 26
        result[key] = interval(x, 0.05 / family, rms=rms)
    result['technical95'] = {t: float(np.quantile(np.abs(x), 0.95)) if None not in x else None for t, x in technical.items()}
    if face == 'accelerator':
        for j, k in ((0, 'net_share'), (2, 'positive_share')):
            a, b = np.array(ratios)[:, j:j + 2].T
            den = a + b
            result[k] = float(a.sum() / den.sum()) if den.sum() > 0 else None
            result[k + '_above_half'] = interval(a - 0.5 * den, 0.05 / 26)
        result['net_loss'] = interval(np.asarray(ratios)[:, :2].sum(axis=1), 0.05 / 26)
    result['technical_adjusted'] = technical_bound(clusters, face)
    result['kendall'] = rank_checks(clusters, face)
    return result

def mechanism_stream(backend, cfg, tasks, seed, ev, *, physical_inputs=None):
    history = []
    initial = {}
    plan = replace(cfg, repair_steps=0, regeneration_draws=0)
    for before, task, key, res in stream(backend, plan, tasks, seed, Method.FIXED_BOTTLENECK):
        if initial:
            fixed = replace(before, deployments=initial.copy())
            history.append([mechanism(backend, cfg, fixed, task, old, key, ev, physical_inputs=None if physical_inputs is None else physical_inputs[old]) for old in initial])
        initial[task] = res.state.deployments[task]
    return history

def physical_summary(clusters, face='production'):
    values = defaultdict(list)
    for arrivals in clusters:
        local = defaultdict(list)
        for group in arrivals:
            for record in group:
                w = 1 / (len(group) * len(arrivals))
                for branch in ('U', 'C', 'R'):
                    data = record[face][branch + '_physical']
                    local[branch + '_attainment'].append(w * data['reached'])
                    local[branch + '_restricted'].append(w * (data['evaluations'] or np.nan))
                    for stage in ('fixed', 'stop'):
                        looks = data.get('looks', [])
                        row = next((r for r in looks if stage == 'stop' and r['potential_evaluations'] == data['evaluations']), looks[-1] if looks else {})
                        for key in ('population:1', 'population:2', 'free_energy:1->2'):
                            reading = row.get('endpoints', {}).get(key, {})
                            local[f'{branch}_{stage}_{key}'].append(w * abs(reading.get('error', np.nan)))
                            if branch == 'U':
                                for ref in ('C', 'R'):
                                    comparator = record[face][ref + '_physical']
                                    lookup = comparator.get('looks', [])
                                    other = next((r for r in lookup if stage == 'stop' and r['potential_evaluations'] == comparator['evaluations']), lookup[-1] if lookup else {})
                                    delta = reading.get('error', np.nan) - other.get('endpoints', {}).get(key, {}).get('error', np.nan)
                                    local[f'U-{ref}_{stage}_{key}'].append(w * delta)
        for k, v in local.items():
            values[k].append(sum(v))
    for ref in ('C', 'R'):
        values['U-' + ref + '_cost'] = np.subtract(values['U_restricted'], values[ref + '_restricted'])
    summary = {k: interval(v, 0.05 / 38) for k, v in values.items()}
    summary['decision'] = cost_and_accuracy(summary)
    return summary

def experiment(settings, tasks, seeds, *, stress=None, diagnostics=False, physical_inputs=None):
    groups = ('development', 'calibration', 'mechanism', 'random', 'stress')
    if set(seeds) != set(groups) or not settings:
        raise ValueError('supply all five seed groups and at least one setting')
    ids = [seed for group in groups for seed in seeds[group]]
    if len(ids) != len(set(ids)) or (seeds['stress'] and stress is None):
        raise ValueError('overlapping clusters or missing stress order')
    if len({cfg.maintenance_cap for _, cfg, _ in settings.values()}) != 1:
        raise ValueError('all settings must use a common maintenance cap')
    panels = {}
    for name, (backend, cfg, ev) in settings.items():
        if cfg.maintenance_cap is None:
            raise ValueError('set the common componentwise maintenance cap')
        plan, passes = calibrate(backend, cfg, tasks, ev, seeds['development'], seeds['calibration'])
        entry = panels[name] = dict(plan=plan, passes=passes)
        for mode in ('random', 'stress'):
            entry[mode] = {seed: panel(backend, plan, tasks, seed, ev, stress=stress if mode == 'stress' else None, diagnostics=diagnostics) for seed in seeds[mode]}
        entry['mechanism'] = {seed: mechanism_stream(backend, plan, order(seed, tasks), seed, ev.get('mechanism', ev), physical_inputs=physical_inputs) for seed in seeds['mechanism']}
        if entry['mechanism']:
            clusters = list(entry['mechanism'].values())
            entry['metrics'] = {face: summarize_mechanism(clusters, face) for face in ('accelerator', 'production')}
            if physical_inputs is not None:
                entry['physical'] = {face: physical_summary(clusters, face) for face in ('accelerator', 'production')}
    tests = {}
    for mode in ('random', 'stress'):
        if not seeds[mode]:
            continue
        for method in Method:
            if method == Method.CHECKPOINT:
                continue
            tests[mode + '/' + method.value] = confirmation_family({name: {seed: r[method.value]['endpoints'] for seed, r in entry[mode].items()} for name, entry in panels.items()})
        if diagnostics:
            for entry in panels.values():
                entry.setdefault('sensitivity', {})[mode] = {method.value: sensitivity(entry[mode], method.value) for method in Method if method != Method.CHECKPOINT}
                entry.setdefault('actions', {})[mode] = action_summary([r[GATES['tuned'].value] for r in entry[mode].values()])
    return (panels, tests)

def technical_bound(clusters, face):

    def adjusted(sample):
        errors = defaultdict(list)
        for arrivals in sample:
            for group in arrivals:
                for record in group:
                    row = record[face]
                    if row['technical'] is None or row['interference'] is None:
                        return None
                    exposure = row['readings']['C'][1]['potential_evaluations']
                    errors[record['old'], exposure].append(abs(row['technical']))
        limits = {k: np.quantile(v, 0.95) for k, v in errors.items()}
        return float(mean((mean((mean((r[face]['interference'] + limits[r['old'], r[face]['readings']['C'][1]['potential_evaluations']] for r in group)) for group in arrivals)) for arrivals in sample)))
    n = len(clusters)
    point = adjusted(clusters)
    if point is None or n < 2:
        return dict(estimate=point, upper=None, resolved=None)
    loo = [adjusted(clusters[:j] + clusters[j + 1:]) for j in range(n)]
    se = float(np.std(loo) * np.sqrt(n - 1))
    upper = float(point + stats.t.ppf(1 - 0.05 / 38, n - 1) * se)
    return dict(estimate=point, upper=upper, resolved=upper < 0)

def transfer(backend, anchor, task, ev, seed):
    from .protocol import Deployment
    fork = backend.fork()
    rng = np.random.default_rng(seed)
    grid, cost = fork.tune_grid(anchor.parameters, task, rng)
    mask = (True,) * (len(grid.ladder) - 1)
    d = Deployment(grid.ladder, grid.step_sizes, mask)
    record = {'maintenance': asdict(cost)}
    initial = backend.initial_parameters(task, rng)
    for name, params in (('shared', anchor.parameters), ('plain', anchor.parameters), ('untrained', initial)):
        dep = replace(d, accelerated=(False,) * len(mask)) if name == 'plain' else d
        state = StreamState(params, deployments={task: dep})
        tr, warm = measure(backend, state, task, ev, seed_for(seed, 16))
        record[name] = dict(log_eta=log_efficiency(tr), work=asdict(warm + tr.work))
    for name, other in (('deployment_gain', 'plain'), ('forward_transfer', 'untrained')):
        record[name] = contrast(record['shared']['log_eta'], record[other]['log_eta'])
    return record

def frozen_trigger(plan):
    if plan.cost_by_active is None or plan.gates_by_task is None:
        raise ValueError('missing calibration')
    gates = {}
    for task, pair in plan.gates_by_task.items():
        gates[str(task)] = {}
        for name, gate in pair.items():
            fields = asdict(gate)
            if np.isneginf(fields['min_edge_log_acceptance']):
                del fields['min_edge_log_acceptance']
            gates[str(task)][name] = fields
    return dict(gates_by_task=gates, cost_by_active={str(k): v for k, v in plan.cost_by_active.items()})

def sensitivity(runs, method, *, draws=9999, seed=0):
    records = [r[method] for r in runs.values()]
    values = np.asarray([[r['endpoints'][k] for k in ('retention', 'learning', 'preserved')] for r in records], float)
    n = len(values)
    if n < 2 or not np.isfinite(values).all():
        return dict(planned=n, status='unresolved')
    orders = [tuple(r['order']) for r in records]
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(n, size=(draws, n))].mean(axis=1)
    loo = (values.sum(axis=0) - values) / (n - 1)
    dropped = []
    for order_key in set(orders):
        kept = values[[key != order_key for key in orders]]
        if len(kept):
            dropped.append(kept.mean(axis=0))

    def limits(x):
        return np.stack((np.min(x, axis=0), np.max(x, axis=0))).tolist()
    return dict(planned=n, status='estimated', bootstrap=np.quantile(samples, [0.025, 0.975], axis=0).tolist(), leave_base=limits(loo), leave_order=limits(dropped) if dropped else None)

def rank_checks(clusters, face):
    taus = defaultdict(list)
    for arrivals in clusters:
        pairs = defaultdict(list)
        for group in arrivals:
            for record in group:
                readings = record[face]['readings']
                logs = []
                for branch in ('U', 'C'):
                    rejection, production = readings[branch]
                    prediction = rejection_ledger(rejection).round_trip_rate
                    observed = production['round_trips'] / production['parity_steps']
                    logs.append(np.log([prediction, observed]) if min(prediction, observed) > 0 else np.full(2, np.nan))
                pairs['rate'].append(logs[0])
                pairs['change'].append(logs[0] - logs[1])
        for key, rows in pairs.items():
            x, y = np.asarray(rows).T
            taus[key].append(stats.kendalltau(x, y).statistic if len(x) > 1 else np.nan)
    return {key: interval(values, 0.025) for key, values in taus.items()}

def cost_and_accuracy(summary):
    from .reference import TARGET_KBT
    results = {}
    for ref in ('C', 'R'):
        checks = []
        for stage in ('fixed', 'stop'):
            for endpoint, tolerance in (('population:1', 0.02), ('population:2', 0.02), ('free_energy:1->2', 0.2 * TARGET_KBT)):
                for branch in ('U', ref, 'U-' + ref):
                    bounds = summary.get(f'{branch}_{stage}_{endpoint}')
                    checks.append(None if bounds is None else bounds[-1] <= tolerance and (branch in ('U', ref) or bounds[0] >= -tolerance))
        cost = summary.get('U-' + ref + '_cost')
        results[ref] = dict(accuracy=None if None in checks else all(checks), cost_increase=bool(all(checks) and cost and (cost[0] > 0)))
    return results

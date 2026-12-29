from collections.abc import Mapping
from contextlib import ExitStack
import copy
from dataclasses import dataclass, field, replace
from enum import Enum
from numbers import Integral
import pickle
import struct
import numpy as np
from .baselines import DiagonalEWC, MemoryBudgetExceeded, pack_checkpoint, unpack_checkpoint
from .ledger import AcceptanceBlocks, GateCalibration, decide_gate, ele_log_rate_se, log_ele_quantities, stage1_scores
from .replay import ReplayBuffer, check_admission_stability, select_admission_edges
from .schedule import tune_schedule

class Method(str, Enum):
    FINE_TUNE = 'fine_tune'
    SCHEDULE_ONLY = 'schedule_only'
    UNIFORM_REPLAY = 'uniform_replay'
    RANDOM_BOTTLENECK = 'random_bottleneck'
    FIXED_BOTTLENECK = 'fixed_bottleneck'
    CURRENT_GRID_GATE = 'current_grid_gate'
    BOTTLENECK_REPLAY = 'bottleneck_replay'
    EWC = 'ewc'
    CHECKPOINT = 'checkpoint'
_REPLAY = {Method.UNIFORM_REPLAY, Method.RANDOM_BOTTLENECK, Method.FIXED_BOTTLENECK, Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY}
_GATED = {Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY}
_RETUNE = {Method.SCHEDULE_ONLY, *_REPLAY, Method.EWC}

@dataclass(frozen=True)
class Work:
    potential: int = 0
    gradient: int = 0
    network: int = 0
    potential_hvp: int = 0
    network_backward: int = 0

    def __post_init__(self):
        if any((not isinstance(v, Integral) or v < 0 for v in vars(self).values())):
            raise ValueError('work counts must be nonnegative integers')

    def __add__(self, other):
        return Work(self.potential + other.potential, self.gradient + other.gradient, self.network + other.network, self.potential_hvp + other.potential_hvp, self.network_backward + other.network_backward)

    def within(self, limit):
        return all((getattr(self, name) <= getattr(limit, name) for name in ('potential', 'gradient', 'network')))

class EmptyCache(RuntimeError):
    pass

class WorkBudgetExceeded(RuntimeError):

    def __init__(self, total, cap, phase, spent, *, completed_updates=0, operation=''):
        super().__init__(f'{phase} ({operation}) would use {total}, exceeding cap {cap}')
        self.total = total
        self.cap = cap
        self.phase = phase
        self.spent = spent
        self.completed_updates = completed_updates
        self.operation = operation

@dataclass
class Costs:
    by_phase: dict = field(default_factory=dict)
    updates: int = 0

    @property
    def total(self):
        return sum(self.by_phase.values(), start=Work())

    def call(self, phase, backend, operation, *args, rng, cap):
        bound = None
        if cap is not None:
            bound = backend.work_bound(operation, *args)
            if not (self.total + bound).within(cap):
                raise WorkBudgetExceeded(self.total + bound, cap, phase, copy.copy(self.by_phase), completed_updates=self.updates, operation=operation)
        value, work = getattr(backend, operation)(*args, rng)
        if not isinstance(work, Work):
            raise TypeError(f'{operation} must return its actual Work')
        self.by_phase[phase] = self.by_phase.get(phase, Work()) + work
        if bound is not None and (not work.within(bound)):
            raise RuntimeError(f'backend underestimated {operation}: {bound} < {work}')
        if operation == 'update':
            self.updates += 1
        return value

@dataclass(frozen=True)
class ArrivalConfig:
    total_steps: int
    repair_steps: int
    batch_size: int
    replay_per_batch: int
    memory_bytes: int
    gamma: float = 0.5
    fixed_q: int | None = None
    score_mode: str = 'improvement'
    matched_q: int | None = None
    matched_q_by_task: dict | None = None
    admission_probe_repeats: int = 3
    min_selection_jaccard: float = 1.0
    min_selection_tau: float | None = None
    current_gate: GateCalibration | None = None
    tuned_gate: GateCalibration | None = None
    calibrated_tuned_costs: dict | None = None
    maintenance_cap: Work | None = None
    tune_rounds: int = 1
    ewc_strength: float = 1.0
    admission_draws: int = 1
    regeneration_draws: int = 0
    anchor_steps: int | None = None
    anchor_batch: int | None = None
    cost_by_active: dict | None = None
    gates_by_task: dict | None = None

    def __post_init__(self):
        if type(self.regeneration_draws) is not int or self.regeneration_draws < 0:
            raise ValueError('invalid regeneration budget')
        for n in (self.anchor_steps, self.anchor_batch):
            if n is not None and (type(n) is not int or n < 1):
                raise ValueError('invalid anchor budget')
        if self.tune_rounds != 1:
            raise ValueError('one post-training retuning per earlier molecule')
        counts = (self.total_steps, self.repair_steps, self.batch_size, self.replay_per_batch, self.memory_bytes, self.tune_rounds, self.admission_draws, self.admission_probe_repeats)
        if any((not isinstance(v, Integral) or isinstance(v, bool) for v in counts)):
            raise ValueError('steps, batch sizes, repeats and bytes must be integers')
        if not 0 <= self.repair_steps < self.total_steps:
            raise ValueError('repair_steps must satisfy 0 <= repair_steps < total_steps')
        if self.batch_size < 1 or not 0 <= self.replay_per_batch <= self.batch_size:
            raise ValueError('invalid batch_size or replay_per_batch')
        if self.repair_steps > 0 and self.replay_per_batch < 1:
            raise ValueError('replay_per_batch must be >= 1 when repair_steps > 0')
        if self.memory_bytes < 0 or self.tune_rounds < 1 or self.admission_draws < 1:
            raise ValueError('invalid byte, tuning or admission budget')
        if self.admission_probe_repeats < 1:
            raise ValueError('admission_probe_repeats must be >= 1')
        if not np.isfinite(self.min_selection_jaccard) or not 0.0 < self.min_selection_jaccard <= 1.0:
            raise ValueError('min_selection_jaccard must lie in (0, 1]')
        if self.min_selection_tau is not None and (not np.isfinite(self.min_selection_tau) or not -1.0 <= self.min_selection_tau <= 1.0):
            raise ValueError('min_selection_tau must lie in [-1, 1] or be None')
        if not np.isfinite(self.gamma) or not 0.0 < self.gamma <= 1.0:
            raise ValueError('gamma must lie in (0, 1]')
        if self.fixed_q is not None and (not isinstance(self.fixed_q, Integral) or isinstance(self.fixed_q, bool) or self.fixed_q < 1):
            raise ValueError('fixed_q must be a positive integer or None')
        if self.matched_q is not None and (not isinstance(self.matched_q, Integral) or isinstance(self.matched_q, bool) or self.matched_q < 1):
            raise ValueError('matched_q must be a positive integer or None')
        if self.matched_q_by_task is not None:
            if not isinstance(self.matched_q_by_task, Mapping):
                raise ValueError('matched_q_by_task must be a mapping from task_id to positive q')
            normalized = {}
            for k, v in self.matched_q_by_task.items():
                if not isinstance(k, Integral) or isinstance(k, bool) or k < 0 or (not isinstance(v, Integral)) or isinstance(v, bool) or (v < 1):
                    raise ValueError('matched_q_by_task requires nonnegative int keys and positive int values')
                normalized[int(k)] = int(v)
            object.__setattr__(self, 'matched_q_by_task', normalized)
        if self.score_mode not in ('improvement', 'unaccelerated'):
            raise ValueError("score_mode must be 'improvement' or 'unaccelerated'")
        if not np.isfinite(self.ewc_strength) or self.ewc_strength < 0:
            raise ValueError('invalid EWC strength')

@dataclass(frozen=True)
class TrainingPair:
    task_id: int
    lower: float
    upper: float
    left: object
    right: object

@dataclass(frozen=True)
class PreparedTask:
    ladder: tuple
    base_rejection: tuple | None
    n_atoms: int
    step_sizes: tuple
    base_log_acceptance: tuple | None = None
    base_rel_acceptance_cov: object = None
    base_single_block_edges: np.ndarray | None = None

@dataclass(frozen=True)
class Deployment:
    ladder: tuple
    step_sizes: tuple
    accelerated: tuple
    log_eta_star: float | None = None
    log_eta_star_se: float | None = None
    initial_ladder: tuple = ()
    reference_single_block: bool | None = None

@dataclass
class StreamState:
    parameters: object
    deployments: dict = field(default_factory=dict)
    replay: ReplayBuffer | None = None
    ewc: DiagonalEWC | None = None
    checkpoints: dict = field(default_factory=dict)
    method: Method | None = None

    def deployment_bytes(self):
        record = bytearray(struct.pack('<I', len(self.deployments)))
        for task, d in sorted(self.deployments.items()):
            init_grid = d.initial_ladder if d.initial_ladder else d.ladder
            has_eta = d.log_eta_star is not None and np.isfinite(d.log_eta_star)
            has_se = d.log_eta_star_se is not None and np.isfinite(d.log_eta_star_se)
            se_flags = int(has_se) | {None: 0, False: 2, True: 4}[d.reference_single_block]
            record.extend(struct.pack('<IIIBBdd', task, len(d.ladder), len(init_grid), int(has_eta), se_flags, float(d.log_eta_star) if has_eta else 0.0, float(d.log_eta_star_se) if has_se else 0.0))
            record.extend(np.asarray(d.ladder, dtype='<f8').tobytes())
            record.extend(np.asarray(d.step_sizes, dtype='<f8').tobytes())
            record.extend(np.asarray(init_grid, dtype='<f8').tobytes())
            record.extend(bytes(d.accelerated))
        return bytes(record)

    def storage(self):
        sizes = dict(shared_bytes=len(pickle.dumps(self.parameters, protocol=5)), deployment_bytes=len(self.deployment_bytes()), replay_bytes=self.replay.nbytes if self.replay is not None else 0, ewc_bytes=self.ewc.nbytes if self.ewc is not None else 0, checkpoint_bytes=len(pickle.dumps(self.checkpoints, protocol=5)) if self.checkpoints else 0)
        sizes['retained_bytes'] = sum((v for k, v in sizes.items() if k != 'shared_bytes'))
        sizes['total_bytes'] = sizes['retained_bytes'] + sizes['shared_bytes']
        return sizes

@dataclass(frozen=True)
class FrozenKernel:
    parameters: object
    task_id: int
    ladder: tuple
    step_sizes: tuple
    accelerated: tuple

@dataclass
class ArrivalResult:
    state: StreamState
    costs: Costs
    probes: dict
    admission_edges: tuple = ()
    retained_edges: tuple = ()
    realized_coverage: float | None = None
    fallback_reason: str | None = None
    gate_decisions: dict = field(default_factory=dict)
    doses: dict = field(default_factory=dict)
    slot_tasks: tuple = ()
    stage1_log_acceptance: dict = field(default_factory=dict)
    candidate_edges: tuple = ()
    shrunk_edges_by_task: dict = field(default_factory=dict)
    admission_stability: dict | None = None
    probe_log_acceptance: dict = field(default_factory=dict)
    reference_counts: tuple | None = None

def _rates(rejection, edges):
    r = np.asarray(rejection, dtype=float)
    if r.shape != (edges,) or not np.all((0 <= r) & (r <= 1)):
        raise ValueError('expected a rejection probability for every edge')
    return tuple(map(float, r))

def _deploy(prepared):
    u = np.asarray(prepared.ladder, dtype=float)
    hmc = np.asarray(prepared.step_sizes, dtype=float)
    if u.ndim != 1 or len(u) < 2 or u[0] != 0 or (u[-1] != 1) or (not np.all(np.diff(u) > 0)) or (hmc.shape != u.shape) or (not np.all(np.isfinite(hmc) & (hmc > 0))) or (prepared.n_atoms < 1):
        raise ValueError('invalid prepared ladder, atom count or per-replica HMC step sizes')
    if prepared.base_rejection is not None:
        _rates(prepared.base_rejection, len(u) - 1)
    grid = tuple(u)
    return Deployment(grid, tuple(hmc), (True,) * (len(u) - 1), initial_ladder=grid)

def _as_pair(sample):
    return TrainingPair(sample.task_id, sample.lower, sample.upper, sample.left, sample.right)

def _step_cost(backend, task, ladder, accelerated) -> float:
    if hasattr(backend, 'step_potential_cost'):
        return float(backend.step_potential_cost(task, ladder, accelerated))
    return 1.0

def _probe_with_logs(call, phase, backend, parameters, task, ladder, step_sizes, accelerated):
    n_edges = len(ladder) - 1
    args = (parameters, task, ladder, step_sizes, accelerated)
    blocks = AcceptanceBlocks()
    if hasattr(backend, 'probe_with_blocks'):
        raw_logs, blocks = call(phase, 'probe_with_blocks', *args)
    elif hasattr(backend, 'probe_with_stats'):
        raw_logs, cov = call(phase, 'probe_with_stats', *args)
        blocks = AcceptanceBlocks(cov)
    elif hasattr(backend, 'probe_log_acceptance'):
        raw_logs = call(phase, 'probe_log_acceptance', *args)
    else:
        rejection = _rates(call(phase, 'probe', *args), n_edges)
        with np.errstate(divide='ignore'):
            log_alpha = np.log1p(-np.asarray(rejection, dtype=float))
        return (rejection, tuple(map(float, log_alpha)), blocks)
    log_alpha = np.asarray(raw_logs, dtype=float)
    if log_alpha.shape != (n_edges,) or not np.all(log_alpha <= 0.0):
        raise ValueError('expected one nonpositive log mean acceptance per edge')
    return (_rates(-np.expm1(log_alpha), n_edges), tuple(map(float, log_alpha)), blocks)

def freeze_for_evaluation(state, task_id, surface='production', *, deployment=None):
    if surface not in ('production', 'accelerator'):
        raise ValueError(f'unknown surface {surface}')
    parameters = state.parameters
    stored = state.deployments[task_id]
    if task_id in state.checkpoints:
        parameters, stored = unpack_checkpoint(state.checkpoints[task_id])
    d = stored if deployment is None else deployment
    mask = d.accelerated if surface == 'production' else (True,) * len(d.accelerated)
    return FrozenKernel(copy.deepcopy(parameters), task_id, d.ladder, d.step_sizes, mask)

def _finish_deployment(state, task, d, cfg, backend, call, probes, probe_logs, *, retune):

    def probe(stage, accelerated):
        rates, logs, _ = _probe_with_logs(call, stage, backend, state.parameters, task, d.ladder, d.step_sizes, accelerated)
        return (rates, logs)
    after, log_after = probe('selection_accelerated', True)
    if retune:
        probes['pre_tuning', task] = (d.ladder, after)
        probe_logs['pre_tuning', task] = log_after
    for _ in range(cfg.tune_rounds if retune else 0):
        new_ladder = tuple(tune_schedule(d.ladder, after))
        step_sizes = tuple(np.interp(new_ladder, d.ladder, d.step_sizes))
        d = replace(d, ladder=new_ladder, step_sizes=step_sizes)
        after, log_after = probe('retune_confirmation', True)
    base, log_base = probe('selection_unaccelerated', False)
    state.deployments[task] = replace(d, accelerated=tuple((a > b for a, b in zip(log_after, log_base))))
    probes['selection_accelerated', task] = (d.ladder, after)
    probes['selection_unaccelerated', task] = (d.ladder, base)
    probe_logs['selection_accelerated', task] = log_after
    probe_logs['selection_unaccelerated', task] = log_base

def _fork_backend(backend):
    return backend.fork() if hasattr(backend, 'fork') else copy.deepcopy(backend)

def _end_arrival(backend):
    if hasattr(backend, 'end_arrival'):
        backend.end_arrival()

def _fresh_training_batch(call, parameters, task, deployment, count):
    ladder = deployment.ladder
    batch = []
    for _ in range(count):
        edge, left, right = call('new_samples', 'fresh', parameters, task, ladder, deployment.step_sizes)
        if not isinstance(edge, Integral) or not 0 <= edge < len(ladder) - 1:
            raise ValueError('fresh returned an invalid edge index')
        batch.append(TrainingPair(task, *ladder[edge:edge + 2], left, right))
    return batch

def _equal_quotas(eligible, repair_steps):
    if not eligible:
        return {}
    base_share, rem = divmod(repair_steps, len(eligible))
    return {task: base_share + int(idx < rem) for idx, task in enumerate(eligible)}

def _stage1_and_gate(state, task_id, *, method, cfg, backend, call, probes):
    old = tuple(state.deployments)
    training = _deploy(call('initialize', 'initialize', state.parameters, task_id))
    if method == Method.EWC and state.ewc is None:
        state.ewc = DiagonalEWC(cfg.ewc_strength)
    if not old:
        for _ in range(cfg.total_steps if cfg.anchor_steps is None else cfg.anchor_steps):
            batch = _fresh_training_batch(call, state.parameters, task_id, training, cfg.anchor_batch or cfg.batch_size)
            state.parameters = call('new_update', 'update', state.parameters, batch, state.ewc)
        return (training, {}, {}, (), {}, {})
    shared_steps = cfg.total_steps - cfg.repair_steps
    for _ in range(shared_steps):
        batch = _fresh_training_batch(call, state.parameters, task_id, training, cfg.batch_size)
        state.parameters = call('new_update', 'update', state.parameters, batch, state.ewc)
    eligible = state.replay.replayable_tasks() if method in _REPLAY and state.replay is not None else ()
    if method in _REPLAY and len(eligible) != len(old):
        raise EmptyCache('old molecule without stored pairs')
    quotas = _equal_quotas(eligible, cfg.repair_steps)
    gate_decisions = {}
    stage1_logs = {}
    doses = {}
    if method in _GATED and eligible:
        for old_t in eligible:
            d = state.deployments[old_t]
            rejection, log_alpha, blocks = _probe_with_logs(call, 'stage1_gate_probe', backend, state.parameters, old_t, d.ladder, d.step_sizes, d.accelerated)
            probes['stage1_gate', old_t] = (d.ladder, rejection)
            stage1_logs[old_t] = log_alpha
            cost_p = _step_cost(backend, old_t, d.ladder, d.accelerated)
            cost_t = float(cfg.calibrated_tuned_costs[old_t]) if cfg.calibrated_tuned_costs is not None and old_t in cfg.calibrated_tuned_costs else cost_p
            active_edges = sum(d.accelerated)
            if cfg.cost_by_active is not None:
                cost_t = cfg.cost_by_active.get(active_edges)
            gates = (cfg.gates_by_task or {}).get(old_t, {})
            cur = gates.get('current', cfg.current_gate)
            ret = gates.get('tuned', cfg.tuned_gate)
            if hasattr(backend, 'paired_probe') and cfg.cost_by_active is None and (cfg.gates_by_task is not None):
                cost_t = None
            missing_cost = cost_t is None or not np.isfinite(cost_t) or cost_t <= 0
            se_p_probe, se_t_probe = ele_log_rate_se(log_alpha, blocks=blocks)
            ref_se = d.log_eta_star_se
            score_se_p = float(np.hypot(se_p_probe, ref_se)) if se_p_probe is not None and ref_se is not None and np.isfinite(ref_se) else None
            score_se_t = float(np.hypot(se_t_probe, ref_se)) if se_t_probe is not None and ref_se is not None and np.isfinite(ref_se) else None
            if d.log_eta_star is None or not np.isfinite(d.log_eta_star):
                z_p = z_t = None
                mean_acc = float(np.mean(1.0 - np.asarray(rejection)))
                min_log = float(np.min(log_alpha))
                dec_p = decide_gate(float('nan'), calibration=cur, mean_acceptance=mean_acc, min_log_acceptance=min_log, score_se=score_se_p)
                dec_t = decide_gate(float('nan'), calibration=ret, mean_acceptance=mean_acc, min_log_acceptance=min_log, score_se=score_se_t)
            else:
                scores = stage1_scores(log_alpha, cost_current=cost_p, cost_tuned=cost_p if missing_cost else cost_t, log_eta_star=d.log_eta_star)
                z_p, z_t = (scores.z_current, np.nan if missing_cost else scores.z_tuned)
                dec_p = decide_gate(z_p, calibration=cur, mean_acceptance=scores.mean_acceptance, min_log_acceptance=scores.min_log_acceptance, score_se=score_se_p, single_block=d.reference_single_block or blocks.has_single_block_edge())
                dec_t = decide_gate(z_t, calibration=ret, mean_acceptance=scores.mean_acceptance, min_log_acceptance=scores.min_log_acceptance, score_se=score_se_t, single_block=d.reference_single_block or blocks.single_block_mean)

            def reason(dec, gate, se, cost_missing=False):
                if cost_missing or gate is None or gate.margin is None or (not np.isfinite(dec.score)):
                    return 'unresolved'
                if se is not None and gate.max_score_se is not None and (se > gate.max_score_se):
                    return 'outside_domain'
                if dec.lower_bound is None:
                    return 'unresolved'
                return 'skip' if dec.should_skip else 'below_threshold'
            active = dec_p if method is Method.CURRENT_GRID_GATE else dec_t
            dose = 0 if active.should_skip else quotas[old_t]
            doses[old_t] = dose
            gate_decisions[old_t] = {'active_edges': int(active_edges), 'cost_current': cost_p, 'cost_tuned': None if missing_cost else cost_t, 'current_reason': reason(dec_p, cur, score_se_p), 'tuned_reason': reason(dec_t, ret, score_se_t, missing_cost), 'z_current': z_p, 'z_tuned': z_t, 'reference_single_block': d.reference_single_block, 'current_probe_single_block': blocks.has_single_block_edge(), 'tuned_probe_single_block': blocks.single_block_mean, 'current_score_se': score_se_p, 'tuned_score_se': score_se_t, 'current_decision': dec_p.status, 'current_lower_bound': dec_p.lower_bound, 'current_upper_bound': dec_p.upper_bound, 'tuned_decision': dec_t.status, 'tuned_lower_bound': dec_t.lower_bound, 'tuned_upper_bound': dec_t.upper_bound, 'decision': active.status, 'lower_bound': active.lower_bound, 'upper_bound': active.upper_bound, 'quota': quotas[old_t], 'dose': dose}
    elif method in _REPLAY and eligible:
        for old_t in eligible:
            doses[old_t] = quotas[old_t]
    slots = []
    if eligible:
        for old_t in eligible:
            share = quotas[old_t]
            if doses.get(old_t, 0) > 0:
                slots.extend([old_t] * share)
            else:
                slots.extend([None] * share)
    else:
        slots.extend([None] * cfg.repair_steps)
    return (training, quotas, doses, tuple(slots), gate_decisions, stage1_logs)

def _run_stage2(state, task_id, training, slot_tasks, *, cfg, call, rng):
    regenerated = {}
    if cfg.regeneration_draws:
        for owner in dict.fromkeys(slot_tasks):
            if owner is None:
                continue
            d = state.deployments[owner]
            grid = tuple(state.replay.admission_ladder(owner))
            h = tuple(np.interp(grid, d.ladder, d.step_sizes))
            edges = state.replay.retained_edges(owner)
            bank = {e: [] for e in edges}
            for _ in range(cfg.regeneration_draws):
                pairs = call('regeneration', 'admission_pairs', state.parameters, owner, grid, h)
                for e, left, right in pairs:
                    if e in bank:
                        bank[e].append(TrainingPair(owner, *grid[e:e + 2], left, right))
            regenerated[owner] = bank
    for slot in slot_tasks:
        if slot is None:
            batch = _fresh_training_batch(call, state.parameters, task_id, training, cfg.batch_size)
            state.parameters = call('new_update', 'update', state.parameters, batch, state.ewc)
        else:
            if slot in regenerated:
                bank = regenerated[slot]
                old_pairs = [bank[e][rng.integers(len(bank[e]))] for e in rng.choice(list(bank), cfg.replay_per_batch)]
            else:
                old_pairs = [_as_pair(x) for x in state.replay.sample_task(slot, cfg.replay_per_batch, rng)]
            new_count = cfg.batch_size - len(old_pairs)
            fresh_pairs = _fresh_training_batch(call, state.parameters, task_id, training, new_count) if new_count > 0 else []
            state.parameters = call('repair_update', 'update', state.parameters, old_pairs + fresh_pairs, None)

def _finalize_arrival(state, task_id, *, method, cfg, backend, call, probes, rng, gate_decisions, doses, slot_tasks, stage1_logs):
    old_tasks = tuple(state.deployments)
    if method != Method.CHECKPOINT:
        old_logs = {}
        for task in old_tasks:
            _finish_deployment(state, task, state.deployments[task], cfg, backend, call, probes, old_logs, retune=method in _RETUNE)
    else:
        old_logs = {}
    paired = hasattr(backend, 'paired_probe')
    if cfg.score_mode == 'unaccelerated' and cfg.matched_q_by_task is not None:
        cfg = replace(cfg, fixed_q=cfg.matched_q_by_task[task_id])
    admission_stability = None
    stability_ok = True
    reference_counts = None
    if paired:
        prepared = call('admission_tuning', 'tune_grid', state.parameters, task_id)
        current = _deploy(prepared)
        probe_logs = {('stage1_gate', task): logs for task, logs in stage1_logs.items()}
        repeat = method in (Method.FIXED_BOTTLENECK, Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY)
        for multiplier in (1, 2):
            reps = []
            if repeat and cfg.admission_probe_repeats != 3:
                raise ValueError('Algorithm 1 requires three paired admission probes')
            for j in range(3 if repeat else 1):
                logs = call('admission_paired', 'paired_probe', state.parameters, task_id, current.ladder, current.step_sizes, multiplier)
                reps.append(logs)
                keys = (f'stability_unaccelerated_{j}', f'stability_accelerated_{j}') if j else ('admission_unaccelerated', 'selection_accelerated')
                for key, values in zip(keys, logs):
                    probes[key, task_id] = (current.ladder, tuple(-np.expm1(values)))
                    probe_logs[key, task_id] = tuple(values)
            log_base, log_accel = reps[0]
            base = -np.expm1(log_base)
            if not repeat:
                break
            selections = [select_admission_edges(*r, gamma=cfg.gamma, fixed_q=cfg.fixed_q, mode=cfg.score_mode, log_inputs=True) for r in reps]
            first = selections[0]
            matches = sum((x.edges == first.edges and x.fallback_reason is None for x in selections[1:]))
            stability_ok = bool(matches) or first.fallback_reason == 'zero_score'
            admission_stability = dict(replicates=3, confirmations=matches, stable=bool(matches), extended=multiplier == 2, selections=[list(x.edges) for x in selections])
            if stability_ok:
                break
    else:
        prepared = call('admission_tuning', 'prepare', state.parameters, task_id)
        current = _deploy(prepared)
        base = _rates(prepared.base_rejection, len(current.ladder) - 1)
        if prepared.base_log_acceptance is not None:
            log_base = np.asarray(prepared.base_log_acceptance, dtype=float)
            if log_base.shape != (len(base),) or not np.all(log_base <= 0.0):
                raise ValueError('expected one nonpositive log mean acceptance per edge')
        else:
            with np.errstate(divide='ignore'):
                log_base = np.log1p(-np.asarray(base, dtype=float))
        probes['admission_unaccelerated', task_id] = (current.ladder, base)
        probe_logs = {('stage1_gate', task): logs for task, logs in stage1_logs.items()}
        probe_logs['admission_unaccelerated', task_id] = tuple(log_base)
        accel, log_accel, accel_blocks = _probe_with_logs(call, 'selection_accelerated', backend, state.parameters, task_id, current.ladder, current.step_sizes, True)
        probes['selection_accelerated', task_id] = (current.ladder, accel)
        probe_logs['selection_accelerated', task_id] = log_accel
    mask_arr = np.asarray(log_accel) > log_base
    mask = tuple(mask_arr.tolist())
    if paired:
        reference_counts = call('first_deployment', 'counted_reference', state.parameters, task_id, current.ladder, current.step_sizes, mask)
        trips, exposure = reference_counts
        log_eta_star = float(np.log(trips / exposure)) if trips else None
        log_eta_star_se = float(1 / np.sqrt(trips)) if trips else None
        ref_single_block = False
    else:
        deployed_logs = np.where(mask_arr, np.asarray(log_accel), log_base)
        _, _, _, log_one_plus_b_star, _ = log_ele_quantities(deployed_logs)
        cost_star = _step_cost(backend, task_id, current.ladder, mask)
        log_eta_star = None if np.isinf(log_one_plus_b_star) else float(-(np.log(2.0) + log_one_plus_b_star + np.log(cost_star)))
        base_cov = prepared.base_rel_acceptance_cov
        accel_cov = accel_blocks.covariance
        base_blocks = AcceptanceBlocks(base_cov, prepared.base_single_block_edges)
        mode_flags = (accel_blocks.has_single_block_edge(mask_arr), base_blocks.has_single_block_edge(~mask_arr))
        ref_single_block = any(mode_flags)
        if not ref_single_block and None in mode_flags:
            ref_single_block = None
        if mask_arr.all():
            deployed_cov = accel_cov
        elif not mask_arr.any():
            deployed_cov = base_cov
        elif accel_cov is not None and base_cov is not None:
            deployed_cov = np.where(np.outer(mask_arr, mask_arr), accel_cov, np.where(np.outer(~mask_arr, ~mask_arr), base_cov, 0.0))
        else:
            deployed_cov = None
        log_eta_star_se = None
        if log_eta_star is not None and (not ref_single_block):
            log_eta_star_se, _ = ele_log_rate_se(deployed_logs, rel_cov=deployed_cov)
    state.deployments[task_id] = replace(current, accelerated=mask, log_eta_star=log_eta_star, log_eta_star_se=log_eta_star_se, initial_ladder=current.ladder, reference_single_block=ref_single_block)
    probe_logs.update(old_logs)
    deployed_bytes = len(state.deployment_bytes())
    remaining = cfg.memory_bytes - deployed_bytes
    if method != Method.CHECKPOINT and remaining < 0:
        raise MemoryBudgetExceeded(deployed_bytes, cfg.memory_bytes)
    candidate_edges = ()
    admitted = ()
    retained = ()
    shrunk_edges_by_task = {}
    realized_coverage = None
    fallback_reason = None
    if method in _REPLAY:
        if not paired and method in (Method.FIXED_BOTTLENECK, Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY):
            replicates = [(log_base, log_accel)]
            for rep in range(1, cfg.admission_probe_repeats):
                rep_base, rep_log_base, _ = _probe_with_logs(call, 'stability_unaccelerated', backend, state.parameters, task_id, current.ladder, current.step_sizes, False)
                probes[f'stability_unaccelerated_{rep}', task_id] = (current.ladder, rep_base)
                probe_logs[f'stability_unaccelerated_{rep}', task_id] = rep_log_base
                if cfg.score_mode == 'improvement':
                    rep_accel, rep_log_accel, _ = _probe_with_logs(call, 'stability_accelerated', backend, state.parameters, task_id, current.ladder, current.step_sizes, True)
                    probes[f'stability_accelerated_{rep}', task_id] = (current.ladder, rep_accel)
                    probe_logs[f'stability_accelerated_{rep}', task_id] = rep_log_accel
                else:
                    rep_log_accel = None
                replicates.append((rep_log_base, rep_log_accel))
            stability_ok, admission_stability = check_admission_stability(replicates, mode=cfg.score_mode, gamma=cfg.gamma, fixed_q=cfg.fixed_q, min_jaccard=cfg.min_selection_jaccard, min_kendall_tau=cfg.min_selection_tau, log_inputs=True)
        try:
            if state.replay is None:
                state.replay = ReplayBuffer(remaining, seed=int(rng.integers(2 ** 32)))
            else:
                state.replay.set_budget(remaining)
            if method is Method.UNIFORM_REPLAY:
                sel = state.replay.register(task_id, prepared.n_atoms, current.ladder, base, mode='uniform')
            elif method is Method.RANDOM_BOTTLENECK:
                if cfg.matched_q_by_task is not None:
                    if task_id not in cfg.matched_q_by_task:
                        raise ValueError(f'matched_q_by_task is missing task_id {task_id}')
                    q_count = cfg.matched_q_by_task[task_id]
                elif cfg.matched_q is not None:
                    q_count = cfg.matched_q
                elif cfg.fixed_q is not None:
                    q_count = cfg.fixed_q
                else:
                    ref_sel = select_admission_edges(log_base, log_accel, mode=cfg.score_mode, gamma=cfg.gamma, log_inputs=True)
                    q_count = len(ref_sel.edges)
                sel = state.replay.register(task_id, prepared.n_atoms, current.ladder, base, mode='random', fixed_q=q_count, rng=rng)
            else:
                sel = state.replay.register(task_id, prepared.n_atoms, current.ladder, log_base, log_accel, mode=cfg.score_mode, gamma=cfg.gamma, fixed_q=cfg.fixed_q, stability_ok=stability_ok, log_inputs=True)
        except MemoryBudgetExceeded as exc:
            raise MemoryBudgetExceeded(deployed_bytes + exc.required_bytes, cfg.memory_bytes) from exc
        candidate_edges = sel.candidate_edges
        admitted = sel.edges
        retained = state.replay.retained_edges(task_id)
        shrunk_edges_by_task = {t: state.replay.dropped_edges(t) for t in state.replay.registered_tasks()}
        realized_coverage = sel.realized_coverage
        fallback_reason = sel.fallback_reason
        for _ in range(cfg.admission_draws):
            pairs = call('admission_pairs', 'admission_pairs', state.parameters, task_id, current.ladder, current.step_sizes)
            if sorted((edge for edge, _, _ in pairs)) != list(range(len(mask))):
                raise ValueError('admission must offer one adjacent pair from every edge')
            for edge, left, right in pairs:
                state.replay.offer(task_id, edge, left, right)
        state.replay.require_coverage(task_id)
    if method == Method.EWC:
        scores = call('fisher', 'fisher_scores', state.parameters, task_id, current.ladder, current.step_sizes)
        try:
            state.ewc = state.ewc.consolidate(state.parameters, scores, remaining)
        except MemoryBudgetExceeded as exc:
            raise MemoryBudgetExceeded(deployed_bytes + exc.required_bytes, cfg.memory_bytes) from exc
    if method == Method.CHECKPOINT:
        state.checkpoints[task_id] = pack_checkpoint(state.parameters, state.deployments[task_id])
    return ArrivalResult(state=state, costs=None, probes=probes, admission_edges=admitted, retained_edges=retained, realized_coverage=realized_coverage, fallback_reason=fallback_reason, gate_decisions=gate_decisions, doses=doses, slot_tasks=slot_tasks, stage1_log_acceptance=stage1_logs, probe_log_acceptance=probe_logs, candidate_edges=candidate_edges, shrunk_edges_by_task=shrunk_edges_by_task, admission_stability=admission_stability, reference_counts=reference_counts)

def run_arrival(state, task_id, *, method, config, backend, seed, action=None, fitted=False):
    try:
        return _run_arrival(state, task_id, method=method, config=config, backend=backend, seed=seed, action=action, fitted=fitted)
    finally:
        _end_arrival(backend)

def extract_matched_q_by_task(source) -> dict[int, int]:
    if isinstance(source, StreamState):
        if source.replay is None:
            raise ValueError('paired StreamState has no replay buffer')
        q_map = {int(t): len(source.replay.frozen_edges(t)) for t in source.replay.registered_tasks()}
    elif isinstance(source, Mapping):
        q_map = {int(t): len(res.admission_edges) for t, res in source.items()}
    else:
        q_map = {}
        for item in source:
            if isinstance(item, ArrivalResult):
                if item.state.replay is None or not item.state.replay.registered_tasks():
                    raise ValueError('ArrivalResult has no admitted replay task')
                tid = int(item.state.replay.registered_tasks()[-1])
                q_map[tid] = len(item.admission_edges)
            else:
                tid, res = item
                q_map[int(tid)] = len(res.admission_edges)
    if not q_map or any((q < 1 for q in q_map.values())):
        raise ValueError('paired source must provide positive realized edge counts q_i')
    return q_map

def run_stream(initial_parameters, task_ids, *, method, config, backend, seed, paired_fixed=None):
    ids = tuple(task_ids)
    if not ids or any((not isinstance(t, Integral) or isinstance(t, bool) or t < 0 for t in ids)) or len(set(ids)) != len(ids):
        raise ValueError('task_ids must be a nonempty sequence of distinct nonnegative integers')
    method = Method(method)
    cfg = config
    if method is Method.RANDOM_BOTTLENECK:
        if paired_fixed is not None:
            q_map = extract_matched_q_by_task(paired_fixed)
            missing = [int(t) for t in ids if int(t) not in q_map]
            if missing:
                raise ValueError(f'paired_fixed is missing realized q_i for tasks {missing}')
            cfg = replace(cfg, matched_q_by_task={int(t): q_map[int(t)] for t in ids})
        elif len(ids) > 1 and cfg.fixed_q is None and (cfg.matched_q is None) and (cfg.matched_q_by_task is None):
            raise ValueError('multi-task random_bottleneck stream requires paired_fixed, matched_q_by_task, or fixed_q')
    state = StreamState(copy.deepcopy(initial_parameters))
    results = []
    for i, tid in enumerate(ids):
        arrival_seed = int(np.random.default_rng([seed, 1, i]).integers(2 ** 63))
        result = run_arrival(state, int(tid), method=method, config=cfg, backend=backend, seed=arrival_seed)
        state = result.state
        results.append(result)
    return results

def _run_arrival(state, task_id, *, method, config, backend, seed, action, fitted):
    method = Method(method)
    if not isinstance(task_id, Integral) or isinstance(task_id, bool) or (not 0 <= task_id <= 2 ** 32 - 1) or (task_id in state.deployments):
        raise ValueError('arrival requires a new nonnegative task id')
    if state.method not in (None, method):
        raise ValueError('cannot switch methods within one stream')
    state = copy.deepcopy(state)
    state.method = method
    rng = np.random.default_rng(seed)
    costs, probes = (Costs(), {})
    cfg = config

    def call(phase, operation, *args):
        return costs.call(phase, backend, operation, *args, rng=rng, cap=cfg.maintenance_cap)
    if fitted:
        if state.deployments or action is not None:
            raise ValueError('only the first molecule may arrive fitted')
        if method == Method.EWC:
            state.ewc = DiagonalEWC(cfg.ewc_strength)
        doses, slot_tasks, gate_decisions, stage1_logs = ({}, (), {}, {})
    else:
        training, quotas, doses, slot_tasks, gate_decisions, stage1_logs = _stage1_and_gate(state, task_id, method=method, cfg=cfg, backend=backend, call=call, probes=probes)
    if action is not None:
        kind, target = action
        if kind == 'permute':
            doses, slot_tasks, _, _ = permute_dose_slots(doses, slot_tasks, np.random.default_rng(target))
        elif kind in ('skip', 'replay') and target in quotas:
            start = sum((quotas[t] for t in tuple(quotas)[:tuple(quotas).index(target)]))
            width = quotas[target]
            doses[target] = width if kind == 'replay' else 0
            slot_tasks = slot_tasks[:start] + (target if doses[target] else None,) * width + slot_tasks[start + width:]
        elif kind == 'stage1':
            slot_tasks = ()
        else:
            raise ValueError('invalid intervention')
    if slot_tasks:
        _run_stage2(state, task_id, training, slot_tasks, cfg=cfg, call=call, rng=rng)
    result = _finalize_arrival(state, task_id, method=method, cfg=cfg, backend=backend, call=call, probes=probes, rng=rng, gate_decisions=gate_decisions, doses=doses, slot_tasks=slot_tasks, stage1_logs=stage1_logs)
    result.costs = costs
    return result

def permute_dose_slots(doses, slot_tasks, rng):
    tasks = tuple(doses)
    if len(tasks) <= 1:
        return (dict(doses), tuple(slot_tasks), {t: t for t in tasks}, False)
    new_owners = tuple((int(t) for t in rng.permutation(tasks)))
    mapping = dict(zip(tasks, new_owners))
    permuted_slots = tuple((None if s is None else mapping[s] for s in slot_tasks))
    permuted_doses = {t: 0 for t in tasks}
    for old_t, new_t in mapping.items():
        permuted_doses[new_t] = doses[old_t]
    changed = any((permuted_doses[t] != doses[t] for t in tasks))
    return (permuted_doses, permuted_slots, mapping, changed)

def dose_permutation_arrival(state, task_id, *, method, config, backend, seed, permutation_seed):
    method = Method(method)
    if method not in _GATED:
        raise ValueError('dose_permutation_arrival requires a gated method')
    if state.replay is None or not state.replay.replayable_tasks():
        raise ValueError('dose permutation needs existing replayable old tasks')
    if task_id in state.deployments:
        raise ValueError('arrival requires a new task id')
    with ExitStack() as owned:

        def fork(current):
            branch = _fork_backend(current)
            owned.callback(_end_arrival, branch)
            return branch
        seeds = np.random.SeedSequence(seed).spawn(2)
        common_state = copy.deepcopy(state)
        common_state.method = method
        common_costs, common_probes = (Costs(), {})
        common_backend = fork(backend)
        common_rng = np.random.default_rng(seeds[0])

        def common_call(phase, operation, *args):
            return common_costs.call(phase, common_backend, operation, *args, rng=common_rng, cap=config.maintenance_cap)
        training, _, doses, slot_tasks, gate_decisions, stage1_logs = _stage1_and_gate(common_state, task_id, method=method, cfg=config, backend=common_backend, call=common_call, probes=common_probes)
        perm_doses, perm_slots, mapping, changed = permute_dose_slots(doses, slot_tasks, np.random.default_rng(permutation_seed))
        outputs = {}
        for label, arm_doses, arm_slots in (('gated', doses, slot_tasks), ('permuted', perm_doses, perm_slots)):
            arm_state = copy.deepcopy(common_state)
            arm_costs = copy.deepcopy(common_costs)
            arm_probes = copy.deepcopy(common_probes)
            arm_backend = fork(common_backend)
            arm_rng = np.random.default_rng(seeds[1])

            def arm_call(phase, operation, *args, _costs=arm_costs, _b=arm_backend, _r=arm_rng):
                return _costs.call(phase, _b, operation, *args, rng=_r, cap=config.maintenance_cap)
            _run_stage2(arm_state, task_id, training, arm_slots, cfg=config, call=arm_call, rng=arm_rng)
            res = _finalize_arrival(arm_state, task_id, method=method, cfg=config, backend=arm_backend, call=arm_call, probes=arm_probes, rng=arm_rng, gate_decisions=copy.deepcopy(gate_decisions), doses=dict(arm_doses), slot_tasks=arm_slots, stage1_logs=copy.deepcopy(stage1_logs))
            res.costs = arm_costs
            outputs[label] = res
        return {**outputs, 'permutation': mapping, 'changed_assignment': changed}

def avoidable_miss_clone(state, task_id, target_old_task, *, method, config, backend, seed):
    method = Method(method)
    if method not in _GATED:
        raise ValueError('avoidable_miss_clone requires a gated method')
    if state.replay is None or target_old_task not in state.replay.replayable_tasks():
        raise ValueError('target_old_task must be a replayable old task')
    if task_id in state.deployments:
        raise ValueError('arrival requires a new task id')
    with ExitStack() as owned:

        def fork(current):
            branch = _fork_backend(current)
            owned.callback(_end_arrival, branch)
            return branch
        seeds = np.random.SeedSequence(seed).spawn(2)
        common_state = copy.deepcopy(state)
        common_state.method = method
        common_costs, common_probes = (Costs(), {})
        common_backend = fork(backend)
        common_rng = np.random.default_rng(seeds[0])

        def common_call(phase, operation, *args):
            return common_costs.call(phase, common_backend, operation, *args, rng=common_rng, cap=config.maintenance_cap)
        training, quotas, doses, slot_tasks, gate_decisions, stage1_logs = _stage1_and_gate(common_state, task_id, method=method, cfg=config, backend=common_backend, call=common_call, probes=common_probes)
        if gate_decisions[target_old_task]['decision'] != 'skip':
            raise ValueError(f"target_old_task {target_old_task} was not skipped (decision={gate_decisions[target_old_task]['decision']!r})")
        eligible = tuple(quotas)
        offset = sum((quotas[t] for t in eligible[:eligible.index(target_old_task)]))
        width = quotas[target_old_task]
        replay_slots = list(slot_tasks)
        for idx in range(offset, offset + width):
            replay_slots[idx] = target_old_task
        replay_doses = dict(doses)
        replay_doses[target_old_task] = width
        outputs = {}
        for label, arm_doses, arm_slots in (('skip', doses, slot_tasks), ('replay', replay_doses, tuple(replay_slots))):
            arm_state = copy.deepcopy(common_state)
            arm_costs = copy.deepcopy(common_costs)
            arm_probes = copy.deepcopy(common_probes)
            arm_backend = fork(common_backend)
            arm_rng = np.random.default_rng(seeds[1])

            def arm_call(phase, operation, *args, _costs=arm_costs, _b=arm_backend, _r=arm_rng):
                return _costs.call(phase, _b, operation, *args, rng=_r, cap=config.maintenance_cap)
            _run_stage2(arm_state, task_id, training, arm_slots, cfg=config, call=arm_call, rng=arm_rng)
            res = _finalize_arrival(arm_state, task_id, method=method, cfg=config, backend=arm_backend, call=arm_call, probes=arm_probes, rng=arm_rng, gate_decisions=copy.deepcopy(gate_decisions), doses=dict(arm_doses), slot_tasks=arm_slots, stage1_logs=copy.deepcopy(stage1_logs))
            res.costs = arm_costs
            outputs[label] = res
        return {**outputs, 'target_old_task': target_old_task, 'target_quota': width}

def local_factorial(state, task_id, *, config, backend, seed):
    with ExitStack() as owned:

        def fork(current):
            branch = _fork_backend(current)
            owned.callback(_end_arrival, branch)
            return branch
        return _local_factorial(state, task_id, config, seed, fork, backend)

def _local_factorial(state, task_id, config, seed, fork, backend):
    if state.replay is None or not state.replay.replayable_tasks():
        raise ValueError('a local intervention needs pre-arrival replayable memory')
    if not state.deployments or task_id in state.deployments or (not config.repair_steps):
        raise ValueError('expected a new arrival and positive repair allocation')

    def caller(costs, branch, generator):

        def call(phase, operation, *args):
            return costs.call(phase, branch, operation, *args, rng=generator, cap=config.maintenance_cap)
        return call
    common, common_costs = (copy.deepcopy(state), Costs())
    common_backend = fork(backend)
    seeds = np.random.SeedSequence(seed).spawn(4)
    common_call = caller(common_costs, common_backend, np.random.default_rng(seeds[0]))
    prepared = common_call('initialize', 'initialize', common.parameters, task_id)
    d_new = _deploy(prepared)
    for _ in range(config.total_steps - config.repair_steps):
        samples = _fresh_training_batch(common_call, common.parameters, task_id, d_new, config.batch_size)
        common.parameters = common_call('new_update', 'update', common.parameters, samples, None)
    common.deployments[task_id] = d_new
    eligible = common.replay.replayable_tasks()
    quotas = _equal_quotas(eligible, config.repair_steps)
    mixed_slots = tuple((t for t in eligible for _ in range(quotas[t])))
    new_only_slots = (None,) * config.repair_steps
    cells = {}
    for memory in (False, True):
        branch = fork(common_backend)
        trained = copy.deepcopy(common)
        train_costs = copy.deepcopy(common_costs)
        rng = np.random.default_rng(seeds[1])
        call = caller(train_costs, branch, rng)
        slots = mixed_slots if memory else new_only_slots
        _run_stage2(trained, task_id, d_new, slots, cfg=config, call=call, rng=rng)
        for retune in (False, True):
            cell = copy.deepcopy(trained)
            costs = copy.deepcopy(train_costs)
            cell_rng = np.random.default_rng(seeds[2 + int(retune)])
            cell_backend = fork(branch)
            call_cell = caller(costs, cell_backend, cell_rng)
            probes, probe_logs = ({}, {})
            for task, d in trained.deployments.items():
                _finish_deployment(cell, task, d, config, cell_backend, call_cell, probes, probe_logs, retune=retune and task != task_id)
            cells[memory, retune] = ArrivalResult(state=cell, costs=costs, probes=probes, probe_log_acceptance=probe_logs, doses=dict(quotas) if memory else {t: 0 for t in eligible}, slot_tasks=slots)
    return cells

def three_branches(state, task_id, old_task, *, method, config, backend, seed):
    if old_task not in state.deployments:
        raise ValueError('opportunity control needs a previously arrived task')
    actual = run_arrival(state, task_id, method=method, config=config, backend=_fork_backend(backend), seed=seed)
    unchanged = ArrivalResult(copy.deepcopy(state), Costs(), {})
    old = copy.deepcopy(state)
    if old_task in old.checkpoints:
        old.parameters, _ = unpack_checkpoint(old.checkpoints[old_task])
    old_backend = _fork_backend(backend)
    try:
        costs, rng = (Costs(), np.random.default_rng(seed))

        def call(phase, operation, *args):
            return costs.call(phase, old_backend, operation, *args, rng=rng, cap=config.maintenance_cap)
        deployment = old.deployments[old_task]
        for _ in range(config.total_steps):
            samples = _fresh_training_batch(call, old.parameters, old_task, deployment, config.batch_size)
            old.parameters = call('old_update', 'update', old.parameters, samples, old.ewc)
        if old_task in old.checkpoints:
            old.checkpoints[old_task] = pack_checkpoint(old.parameters, old.deployments[old_task])
        opportunity = ArrivalResult(old, costs, {})
        branches = {'actual': actual, 'unchanged': unchanged, 'old_update': opportunity}
    finally:
        _end_arrival(old_backend)
    return branches

def evaluate_three_branches(branches, task_id, *, evaluator, initial_pool, exposure, seed, surface='accelerator'):
    if exposure < 1:
        raise ValueError('production exposure must be positive')
    d = branches['unchanged'].state.deployments[task_id]
    paired, repeat = np.random.SeedSequence(seed).spawn(2)
    results = {}
    for label in ('actual', 'unchanged', 'old_update', 'unchanged_repeat'):
        branch = branches['unchanged' if label == 'unchanged_repeat' else label]
        kernel = freeze_for_evaluation(branch.state, task_id, surface, deployment=d)
        data, work = evaluator(kernel, copy.deepcopy(initial_pool), exposure, np.random.default_rng(repeat if label == 'unchanged_repeat' else paired))
        if not isinstance(work, Work):
            raise TypeError('held-out evaluator must return its actual Work')
        results[label] = (data, work)
    return results

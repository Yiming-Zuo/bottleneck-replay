from dataclasses import dataclass, field
from io import BytesIO
import math
import operator
import struct
import numpy as np
from scipy import stats
from .baselines import MemoryBudgetExceeded
_HEADER = struct.Struct('<4sQI')
_RNG = struct.Struct('<16s16sBI')
_FIXED_BYTES = _HEADER.size + 2 * _RNG.size
_TASK = struct.Struct('<IIIIIIB')
_GROUP = struct.Struct('<IffQQ')
_PAIR = struct.Struct('<ffII')
_MAGIC = b'BR04'
_FALLBACK_TO_CODE = {None: 0, 'zero_score': 1, 'unstable_ranking': 2}
_CODE_TO_FALLBACK = {v: k for k, v in _FALLBACK_TO_CODE.items()}

def _integer(value, name, maximum):
    value = operator.index(value)
    if not 0 <= value <= maximum:
        raise ValueError(f'{name} outside [0, {maximum}]')
    return value

def _nodes(ladder):
    nodes = np.asarray(ladder, dtype='<f4')
    if nodes.ndim != 1 or len(nodes) < 2 or nodes[0] != 0 or (nodes[-1] != 1) or (not np.all(np.diff(nodes) > 0)):
        raise ValueError('path must be strictly increasing from 0 (hot) to 1 (cold)')
    return nodes.astype(float)

def _rates(values, n_edges, name, *, log_inputs=False):
    arr = np.asarray(values, dtype=float)
    if log_inputs:
        if arr.shape != (n_edges,) or not np.all(arr <= 0.0):
            raise ValueError(f'expected one nonpositive log mean acceptance per edge for {name}')
        return arr
    if arr.shape != (n_edges,) or not np.all((arr >= 0.0) & (arr <= 1.0)):
        raise ValueError(f'expected one rejection probability per edge for {name}')
    return arr

def _task_metadata_bytes(n_edges: int, n_candidate: int, n_groups: int) -> int:
    return _TASK.size + 4 * (n_edges + 1) + 4 * n_edges + 4 * n_candidate + _GROUP.size * n_groups

@dataclass(frozen=True)
class AdmissionSelection:
    edges: tuple[int, ...]
    priority: tuple[int, ...]
    scores: tuple[float, ...]
    target_coverage: float | None
    realized_coverage: float | None
    fallback_reason: str | None
    candidate_edges: tuple[int, ...] | None = None
    ranking_scores: tuple[float, ...] | None = None

    def __post_init__(self):
        if self.candidate_edges is None:
            object.__setattr__(self, 'candidate_edges', self.edges)

def select_admission_edges(base_rejection, accelerated_rejection=None, *, mode: str='improvement', gamma: float=0.5, fixed_q: int | None=None, stability_ok: bool=True, log_inputs: bool=False, rng=None) -> AdmissionSelection:
    base = np.asarray(base_rejection, dtype=float)
    if base.ndim != 1 or not base.size:
        raise ValueError('base_rejection must be a nonempty 1D vector')
    edges_total = len(base)
    _rates(base, edges_total, 'base_rejection', log_inputs=log_inputs)
    if mode == 'uniform':
        all_edges = tuple(range(edges_total))
        return AdmissionSelection(all_edges, all_edges, (0.0,) * edges_total, None, None, None)
    if mode == 'random':
        if fixed_q is None:
            raise ValueError('random mode requires an explicit fixed_q cardinality')
        q_count = _integer(fixed_q, 'fixed_q', edges_total)
        if q_count < 1:
            raise ValueError('fixed_q must be at least 1')
        if rng is None:
            raise ValueError('random mode requires an explicit numpy Generator')
        chosen = tuple((int(i) for i in rng.choice(edges_total, size=q_count, replace=False)))
        return AdmissionSelection(tuple(sorted(chosen)), chosen, (0.0,) * edges_total, None, None, None)
    if mode == 'improvement':
        if accelerated_rejection is None:
            raise ValueError('improvement mode requires accelerated_rejection on the same grid')
        accel = _rates(accelerated_rejection, edges_total, 'accelerated_rejection', log_inputs=log_inputs)
        if log_inputs:
            improved = accel > base
            ranking = np.full(edges_total, -np.inf)
            scores = np.zeros(edges_total)
            if improved.any():
                ranking[improved] = accel[improved] + np.log(-np.expm1(base[improved] - accel[improved]))
                scores[improved] = np.exp(ranking[improved] - ranking.max())
        else:
            scores = ranking = np.maximum(base - accel, 0.0)
    elif mode == 'unaccelerated':
        scores = -np.expm1(base) if log_inputs else base
        ranking = -base if log_inputs else scores
    else:
        raise ValueError(f'unknown admission mode {mode!r}')
    if fixed_q is not None:
        q_count = _integer(fixed_q, 'fixed_q', edges_total)
        if q_count < 1:
            raise ValueError('fixed_q must be at least 1')
        target_coverage = None
    else:
        if not np.isfinite(gamma) or not 0.0 < gamma <= 1.0:
            raise ValueError('gamma must lie in (0, 1]')
        target_coverage = float(gamma)
    total_score = float(np.sum(scores))
    all_edges = tuple(range(edges_total))
    if not stability_ok:
        realized = 1.0 if total_score > 0.0 else None
        return AdmissionSelection(all_edges, all_edges, tuple(map(float, scores)), target_coverage, realized, 'unstable_ranking')
    if total_score <= 0.0:
        return AdmissionSelection(all_edges, all_edges, tuple(map(float, scores)), target_coverage, None, 'zero_score')
    ranked = tuple((int(i) for i in np.argsort(-ranking, kind='stable')))
    if fixed_q is not None:
        k = q_count
    elif gamma == 1.0:
        positive = np.isfinite(ranking) if log_inputs and mode == 'improvement' else scores > 0
        k = int(np.count_nonzero(positive))
    else:
        cumsum = np.cumsum(scores[list(ranked)])
        k = int(np.searchsorted(cumsum, gamma * total_score * (1.0 - 1e-12), side='left')) + 1
        k = min(k, math.ceil(gamma * edges_total))
    priority = ranked[:k]
    selected = tuple(sorted(priority))
    realized = float(np.sum(scores[list(selected)]) / total_score)
    return AdmissionSelection(selected, priority, tuple(map(float, scores)), target_coverage, realized, None, ranking_scores=tuple(map(float, ranking)) if log_inputs else None)

def check_admission_stability(replicates, *, mode: str='improvement', gamma: float=0.5, fixed_q: int | None=None, min_jaccard: float=1.0, min_kendall_tau: float | None=None, log_inputs: bool=False) -> tuple[bool, dict]:
    reps = list(replicates)
    if not reps:
        raise ValueError('replicates must contain at least one (base, accel) probe pair')
    if not np.isfinite(min_jaccard) or not 0.0 < min_jaccard <= 1.0:
        raise ValueError('min_jaccard must lie in (0, 1]')
    if min_kendall_tau is not None and (not np.isfinite(min_kendall_tau) or not -1.0 <= min_kendall_tau <= 1.0):
        raise ValueError('min_kendall_tau must lie in [-1, 1] or be None')
    if len(reps) < 2:
        return (True, {'replicates': len(reps), 'status': 'not_evaluated', 'min_jaccard': None, 'min_kendall_tau': None, 'stable': None})
    selections = [select_admission_edges(b, a, mode=mode, gamma=gamma, fixed_q=fixed_q, log_inputs=log_inputs) for b, a in reps]
    zero_flags = [sel.fallback_reason == 'zero_score' for sel in selections]
    if all(zero_flags):
        return (True, {'replicates': len(reps), 'status': 'evaluated', 'min_jaccard': 1.0, 'min_kendall_tau': None, 'stable': True})
    if any(zero_flags):
        return (False, {'replicates': len(reps), 'status': 'evaluated', 'min_jaccard': 0.0, 'min_kendall_tau': None, 'stable': False})
    jaccards = []
    taus = []
    rankings = [sel.ranking_scores or sel.scores for sel in selections]
    for i in range(len(selections)):
        set_i = set(selections[i].edges)
        for j in range(i + 1, len(selections)):
            set_j = set(selections[j].edges)
            union = len(set_i | set_j)
            jaccards.append(len(set_i & set_j) / union if union else 1.0)
            tau_val = float(stats.kendalltau(rankings[i], rankings[j]).statistic)
            taus.append(tau_val if np.isfinite(tau_val) else None)
    min_j = float(min(jaccards))
    min_t = None if any((t is None for t in taus)) else float(min(taus))
    ok = min_j >= min_jaccard and (min_kendall_tau is None or (min_t is not None and min_t >= min_kendall_tau))
    return (bool(ok), {'replicates': len(reps), 'status': 'evaluated', 'min_jaccard': min_j, 'min_kendall_tau': min_t, 'stable': bool(ok)})

@dataclass(frozen=True)
class ReplayPair:
    task_id: int
    lower: float
    upper: float
    left: np.ndarray
    right: np.ndarray
    key: int

@dataclass
class _Group:
    lower: float
    upper: float
    seen: int = 0
    records: list[bytes] = field(default_factory=list)

@dataclass
class _Task:
    n_atoms: int
    ladder: np.ndarray
    scores: np.ndarray
    candidate_priority: tuple[int, ...]
    n_frozen: int
    fallback_reason: str | None
    groups: dict[int, _Group]

    @property
    def n_edges(self):
        return len(self.ladder) - 1

    @property
    def candidate_edges(self) -> tuple[int, ...]:
        return tuple(sorted(self.candidate_priority))

    @property
    def priority(self) -> tuple[int, ...]:
        return self.candidate_priority[:self.n_frozen]

    @property
    def frozen_edges(self) -> tuple[int, ...]:
        return tuple(sorted(self.priority))

    @property
    def record_bytes(self):
        return _PAIR.size + 24 * self.n_atoms

    @property
    def metadata_bytes(self):
        return _task_metadata_bytes(self.n_edges, len(self.candidate_priority), len(self.groups))

class ReplayBuffer:

    def __init__(self, budget_bytes: int, seed: int=0):
        self._budget = _integer(budget_bytes, 'budget_bytes', 2 ** 64 - 1)
        if self._budget < _FIXED_BYTES:
            raise MemoryBudgetExceeded(_FIXED_BYTES, self._budget)
        admission, retrieval = np.random.SeedSequence(seed).spawn(2)
        self._rng = np.random.Generator(np.random.PCG64(admission))
        self._retrieval_rng = np.random.Generator(np.random.PCG64(retrieval))
        self._tasks: dict[int, _Task] = {}

    @property
    def budget_bytes(self):
        return self._budget

    @property
    def nbytes(self):
        return _FIXED_BYTES + sum((task.metadata_bytes + task.record_bytes * sum((len(g.records) for g in task.groups.values())) for task in self._tasks.values()))

    def __len__(self):
        return sum((len(g.records) for task in self._tasks.values() for g in task.groups.values()))

    def _fit_priority(self, n_atoms, n_edges, n_candidate, candidate_priority, task_count, budget, position):
        share, remainder = divmod(budget - _FIXED_BYTES, task_count)
        per_task = share + int(position < remainder)
        record_bytes = _PAIR.size + 24 * n_atoms
        for count in range(len(candidate_priority), 0, -1):
            meta = _task_metadata_bytes(n_edges, n_candidate, count)
            payload = per_task - meta
            if payload >= count * record_bytes:
                return (tuple(candidate_priority[:count]), payload // count // record_bytes)
        required = _FIXED_BYTES + task_count * (_task_metadata_bytes(n_edges, n_candidate, 1) + record_bytes)
        raise MemoryBudgetExceeded(required, budget)

    def _capacity(self, task, task_count, budget=None):
        effective_budget = self._budget if budget is None else budget
        share, remainder = divmod(effective_budget - _FIXED_BYTES, task_count)
        position = next((i for i, other in enumerate(self._tasks.values()) if other is task), len(self._tasks))
        per_task = share + int(position < remainder)
        payload = per_task - task.metadata_bytes
        if payload < 0 or not task.groups:
            required = _FIXED_BYTES + task_count * (_task_metadata_bytes(task.n_edges, len(task.candidate_priority), max(1, len(task.groups))) + task.record_bytes)
            raise MemoryBudgetExceeded(required, effective_budget)
        return payload // len(task.groups) // task.record_bytes

    def _plan_shrink(self, task_count, budget):
        plans = []
        for position, old in enumerate(self._tasks.values()):
            populated = [e for e in old.priority if e in old.groups and old.groups[e].records]
            candidates = populated if populated else [e for e in old.priority if e in old.groups]
            if not candidates:
                required = _FIXED_BYTES + task_count * (_task_metadata_bytes(old.n_edges, len(old.candidate_priority), 1) + old.record_bytes)
                raise MemoryBudgetExceeded(required, budget)
            keep_priority, capacity = self._fit_priority(old.n_atoms, old.n_edges, len(old.candidate_priority), candidates, task_count, budget, position)
            plans.append((old, set(keep_priority), capacity))
        return plans

    def _apply_shrink(self, plans):
        for old, keep_set, capacity in plans:
            for edge in tuple(old.groups):
                if edge not in keep_set:
                    del old.groups[edge]
            for group in old.groups.values():
                if len(group.records) > capacity:
                    keep = self._rng.choice(len(group.records), size=capacity, replace=False)
                    group.records = [group.records[i] for i in keep]

    def set_budget(self, new_bytes):
        budget = _integer(new_bytes, 'new_bytes', self._budget)
        if budget < _FIXED_BYTES:
            raise MemoryBudgetExceeded(_FIXED_BYTES, budget)
        plans = self._plan_shrink(len(self._tasks), budget) if self._tasks else []
        self._apply_shrink(plans)
        self._budget = budget

    def require_coverage(self, task_id=None):
        targets = self._tasks.items() if task_id is None else [(task_id, self._tasks[task_id])]
        empty_tasks = [tid for tid, t in targets if not any((g.records for g in t.groups.values()))]
        if empty_tasks:
            raise ValueError(f'no available replay pairs for tasks {empty_tasks}')

    def registered_tasks(self) -> tuple[int, ...]:
        return tuple(self._tasks)

    def capacity_per_edge(self, task_id):
        return self._capacity(self._tasks[task_id], len(self._tasks))

    def admission_ladder(self, task_id):
        return self._tasks[task_id].ladder.copy()

    def candidate_edges(self, task_id) -> tuple[int, ...]:
        return self._tasks[task_id].candidate_edges

    def frozen_edges(self, task_id) -> tuple[int, ...]:
        return self._tasks[task_id].frozen_edges

    def truncated_edges(self, task_id) -> tuple[int, ...]:
        task = self._tasks[task_id]
        return tuple((e for e in task.candidate_edges if e not in task.frozen_edges))

    def retained_edges(self, task_id) -> tuple[int, ...]:
        return tuple(sorted(self._tasks[task_id].groups))

    def dropped_edges(self, task_id) -> tuple[int, ...]:
        task = self._tasks[task_id]
        return tuple((e for e in task.frozen_edges if e not in task.groups))

    def shrunk_edges(self, task_id) -> tuple[int, ...]:
        return self.dropped_edges(task_id)

    def realized_coverage(self, task_id) -> float | None:
        task = self._tasks[task_id]
        total = float(np.sum(task.scores))
        if total <= 0.0:
            return None
        retained = [e for e in task.groups]
        return float(np.sum(task.scores[retained]) / total)

    def fallback_reason(self, task_id) -> str | None:
        return self._tasks[task_id].fallback_reason

    def replayable_tasks(self) -> tuple[int, ...]:
        return tuple((tid for tid, task in self._tasks.items() if any((g.records for g in task.groups.values()))))

    def register(self, task_id, n_atoms, ladder, base_rejection, accelerated_rejection=None, *, mode: str='improvement', gamma: float=0.5, fixed_q: int | None=None, stability_ok: bool=True, log_inputs: bool=False, rng=None) -> AdmissionSelection:
        task_id = _integer(task_id, 'task_id', 2 ** 32 - 1)
        n_atoms = _integer(n_atoms, 'n_atoms', 2 ** 32 - 1)
        if not n_atoms or task_id in self._tasks:
            raise ValueError('expected a new task with a positive atom count')
        nodes = _nodes(ladder)
        n_edges = len(nodes) - 1
        _rates(base_rejection, n_edges, 'base_rejection', log_inputs=log_inputs)
        if accelerated_rejection is not None:
            _rates(accelerated_rejection, n_edges, 'accelerated_rejection', log_inputs=log_inputs)
        selection = select_admission_edges(base_rejection, accelerated_rejection, mode=mode, gamma=gamma, fixed_q=fixed_q, stability_ok=stability_ok, log_inputs=log_inputs, rng=rng)
        new_count = len(self._tasks) + 1
        existing_plans = self._plan_shrink(new_count, self._budget)
        n_candidate = len(selection.priority)
        keep_priority, _ = self._fit_priority(n_atoms, n_edges, n_candidate, selection.priority, new_count, self._budget, new_count - 1)
        n_frozen = len(keep_priority)
        active_edges = sorted(keep_priority)
        weights = np.asarray(selection.scores)
        if weights.max() > 0:
            weights = weights / weights.max()
        scores_arr = weights.astype('<f4')
        task = _Task(n_atoms=n_atoms, ladder=nodes.astype('<f4'), scores=scores_arr, candidate_priority=selection.priority, n_frozen=n_frozen, fallback_reason=selection.fallback_reason, groups={i: _Group(float(nodes[i]), float(nodes[i + 1])) for i in active_edges})
        self._apply_shrink(existing_plans)
        self._tasks[task_id] = task
        realized = self.realized_coverage(task_id)
        return AdmissionSelection(edges=task.frozen_edges, priority=task.priority, scores=selection.scores, target_coverage=selection.target_coverage, realized_coverage=realized, fallback_reason=selection.fallback_reason, candidate_edges=task.candidate_edges, ranking_scores=selection.ranking_scores)

    def offer(self, task_id, edge, left, right):
        task = self._tasks[task_id]
        edge = _integer(edge, 'edge', task.n_edges - 1)
        group = task.groups.get(edge)
        if group is None:
            return False
        coords = np.asarray((left, right), dtype='<f4')
        if coords.shape != (2, task.n_atoms, 3) or not np.isfinite(coords).all():
            raise ValueError('expected two finite Cartesian arrays of shape (n_atoms, 3)')
        capacity = self._capacity(task, len(self._tasks))
        if capacity < 1:
            return False
        group.seen += 1
        slot = len(group.records)
        if slot >= capacity:
            slot = int(self._rng.integers(group.seen))
            if slot >= capacity:
                return False
        key = int(self._rng.integers(2 ** 32, dtype=np.uint32))
        record = _PAIR.pack(group.lower, group.upper, task_id, key) + coords.tobytes()
        if slot == len(group.records):
            group.records.append(record)
        else:
            group.records[slot] = record
        return True

    def _unpack(self, task, record) -> ReplayPair:
        lower, upper, task_id, key = _PAIR.unpack_from(record)
        coords = np.frombuffer(record, dtype='<f4', offset=_PAIR.size).reshape(2, task.n_atoms, 3)
        return ReplayPair(task_id, lower, upper, coords[0], coords[1], key)

    def sample_task(self, task_id, size, rng=None) -> list[ReplayPair]:
        size = _integer(size, 'size', np.iinfo(np.intp).max)
        if not size:
            return []
        task = self._tasks[task_id]
        non_empty = [group for group in task.groups.values() if group.records]
        if not non_empty:
            raise ValueError(f'no stored pairs for task {task_id}')
        generator = self._retrieval_rng if rng is None else rng
        chosen = generator.choice(len(non_empty), size=size)
        batch = []
        for idx in chosen:
            group = non_empty[int(idx)]
            record = group.records[int(generator.integers(len(group.records)))]
            batch.append(self._unpack(task, record))
        return batch

    def sample(self, size, rng=None, task_ids=None) -> list[ReplayPair]:
        size = _integer(size, 'size', np.iinfo(np.intp).max)
        if not size:
            return []
        candidates = self._tasks if task_ids is None else task_ids
        eligible = [tid for tid in candidates if any((g.records for g in self._tasks[tid].groups.values()))]
        if not eligible:
            raise ValueError('no stored pairs for the requested tasks')
        generator = self._retrieval_rng if rng is None else rng
        picked_tasks = generator.choice(len(eligible), size=size)
        batch = []
        for t_idx in picked_tasks:
            task = self._tasks[eligible[int(t_idx)]]
            non_empty = [group for group in task.groups.values() if group.records]
            group = non_empty[int(generator.integers(len(non_empty)))]
            record = group.records[int(generator.integers(len(group.records)))]
            batch.append(self._unpack(task, record))
        return batch

    def to_bytes(self):
        output = BytesIO()
        output.write(_HEADER.pack(_MAGIC, self._budget, len(self._tasks)))
        for generator in (self._rng, self._retrieval_rng):
            rng_state = generator.bit_generator.state
            output.write(_RNG.pack(rng_state['state']['state'].to_bytes(16, 'little'), rng_state['state']['inc'].to_bytes(16, 'little'), rng_state['has_uint32'], rng_state['uinteger']))
        for task_id, task in self._tasks.items():
            fb_code = _FALLBACK_TO_CODE[task.fallback_reason]
            output.write(_TASK.pack(task_id, task.n_atoms, task.n_edges, len(task.candidate_priority), task.n_frozen, len(task.groups), fb_code))
            output.write(task.ladder.tobytes())
            output.write(task.scores.tobytes())
            output.write(np.asarray(task.candidate_priority, dtype='<u4').tobytes())
            for edge, group in task.groups.items():
                output.write(_GROUP.pack(edge, group.lower, group.upper, group.seen, len(group.records)))
                output.writelines(group.records)
        return output.getvalue()

    @classmethod
    def from_bytes(cls, blob):
        source = BytesIO(blob)

        def read(n):
            data = source.read(n)
            if len(data) != n:
                raise ValueError('truncated replay state')
            return data
        magic, budget, n_tasks = _HEADER.unpack(read(_HEADER.size))
        if magic != _MAGIC or len(blob) > budget:
            raise ValueError('invalid replay header')
        replay = cls(budget, seed=0)
        for generator in (replay._rng, replay._retrieval_rng):
            state_b, increment, has_uint32, uinteger = _RNG.unpack(read(_RNG.size))
            if has_uint32 > 1:
                raise ValueError('invalid replay RNG state')
            generator.bit_generator.state = {'bit_generator': 'PCG64', 'has_uint32': has_uint32, 'uinteger': uinteger, 'state': {'state': int.from_bytes(state_b, 'little'), 'inc': int.from_bytes(increment, 'little')}}
        for _ in range(n_tasks):
            task_id, n_atoms, n_edges, n_candidate, n_frozen, n_groups, fb_code = _TASK.unpack(read(_TASK.size))
            if not n_atoms or not 0 < n_frozen <= n_candidate <= n_edges or (not 0 < n_groups <= n_frozen) or (fb_code not in _CODE_TO_FALLBACK) or (task_id in replay._tasks):
                raise ValueError('invalid replay task')
            ladder = np.frombuffer(read(4 * (n_edges + 1)), dtype='<f4').copy()
            if ladder[0] != 0 or ladder[-1] != 1 or (not np.all(np.diff(ladder) > 0)):
                raise ValueError('invalid replay ladder')
            scores = np.frombuffer(read(4 * n_edges), dtype='<f4').copy()
            candidate_priority = tuple((int(i) for i in np.frombuffer(read(4 * n_candidate), dtype='<u4')))
            if len(set(candidate_priority)) != n_candidate or any((not 0 <= e < n_edges for e in candidate_priority)):
                raise ValueError('invalid candidate priority edge list')
            task = _Task(n_atoms, ladder, scores, candidate_priority, n_frozen, _CODE_TO_FALLBACK[fb_code], {})
            frozen_set = set(task.frozen_edges)
            previous_edge, previous_upper = (-1, 0.0)
            for _ in range(n_groups):
                edge, lower, upper, seen, count = _GROUP.unpack(read(_GROUP.size))
                if not (previous_edge < edge < n_edges and edge in frozen_set and (previous_upper <= lower < upper <= 1) and (count <= seen)):
                    raise ValueError('invalid replay interval')
                if lower != ladder[edge] or upper != ladder[edge + 1]:
                    raise ValueError('invalid admission endpoints')
                group = _Group(lower, upper, seen)
                for _ in range(count):
                    record = read(task.record_bytes)
                    if _PAIR.unpack_from(record)[:3] != (lower, upper, task_id):
                        raise ValueError('pair does not match its admission interval')
                    group.records.append(record)
                task.groups[edge] = group
                previous_edge, previous_upper = (edge, upper)
            capacity = replay._capacity(task, n_tasks)
            if any((not 0 <= len(g.records) <= min(capacity, g.seen) for g in task.groups.values())):
                raise ValueError('invalid reservoir occupancy')
            replay._tasks[task_id] = task
        if source.read(1):
            raise ValueError('trailing replay checkpoint data')
        return replay

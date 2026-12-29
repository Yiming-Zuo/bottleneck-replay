from dataclasses import asdict, dataclass, replace
from operator import index
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp
from .gaussian import track_replicas
from .analysis import Production, precision_cost
from .ledger import rejection_ledger
from .protocol import Work
from .schedule import validate_ladder

@dataclass
class HeldOutTrace:
    task_id: int
    ladder: np.ndarray
    accelerated: np.ndarray
    acceptance: np.ndarray
    accepted: np.ndarray
    hmc_acceptance: np.ndarray
    labels: np.ndarray
    trip_events: np.ndarray
    work_per_step: np.ndarray
    observations: dict[str, np.ndarray]
    log_acceptance: np.ndarray | None = None

    @property
    def work(self):
        return Work(*map(int, self.work_per_step.sum(axis=0)))

    def summary(self):
        attempts = np.isfinite(self.acceptance).sum(axis=0)
        with np.errstate(divide='ignore'):
            logs = np.log(self.acceptance) if self.log_acceptance is None else self.log_acceptance
        log_mean = np.minimum(logsumexp(np.where(np.isnan(logs), -np.inf, logs), axis=0) - np.log(attempts), 0.0)
        rejection = -np.expm1(log_mean)
        ledger = asdict(rejection_ledger(rejection))
        with np.errstate(divide='ignore', over='ignore'):
            log_cost = float(logsumexp(np.r_[0.0, np.log(rejection) - log_mean]))
            log_mean_all = float(logsumexp(log_mean) - np.log(len(attempts)))
            if np.any(rejection == 1) and np.any(np.isfinite(log_mean)):
                ledger['barrier'] = float(np.expm1(-log_mean).sum())
                ledger['balanced_barrier'] = float(len(attempts) * np.expm1(-log_mean_all))
                if np.all(log_mean == log_mean[0]):
                    ledger['imbalance'] = 0.0
                else:
                    log_terms = 2 * np.log(np.abs(np.expm1(log_mean - log_mean_all))) - log_mean
                    ledger['imbalance'] = float(np.exp(logsumexp(log_terms)))
                ledger['round_trip_rate'] = float(0.5 * np.exp(-log_cost))
        for key, value in ledger.items():
            if value is not None and (not np.isfinite(value)):
                ledger[key] = None
        counts = Production(int(self.trip_events.sum()), len(self.trip_events), self.work.potential)
        result = {'task_id': int(self.task_id), 'steps': len(self.trip_events), 'attempts_per_edge': attempts.tolist(), 'accepts_per_edge': self.accepted.sum(axis=0).tolist(), 'rejection': rejection.tolist(), 'mean_edge_acceptance': float(np.exp(log_mean_all)), 'log_acceptance_source': 'sampler' if self.log_acceptance is not None else 'stored_probability', 'log_mean_acceptance': [float(x) if np.isfinite(x) else None for x in log_mean], 'log_mean_acceptance_status': ['finite' if np.isfinite(x) else 'zero' if self.log_acceptance is not None else 'zero_or_underflow' for x in log_mean], 'log_ele_round_trip_rate': -float(np.log(2)) - log_cost if np.isfinite(log_cost) else None, 'ledger': ledger, 'round_trips': counts.round_trips, 'round_trips_per_label': np.bincount(self.labels[1:, 0], weights=self.trip_events, minlength=len(self.ladder)).astype(int).tolist(), 'observed_rate_per_step': counts.per_step, 'observed_rate_per_potential': counts.per_potential, 'work': asdict(self.work)}
        if 'omega' in self.observations:
            cis = np.abs((self.observations['omega'] + np.pi) % (2 * np.pi) - np.pi) < np.pi / 2
            result['omega_visits'] = {'cis_frames': int(cis.sum()), 'trans_frames': int((~cis).sum()), 'cis_to_trans': int((cis[:-1] & ~cis[1:]).sum()), 'trans_to_cis': int((~cis[:-1] & cis[1:]).sum())}
        return result

    def save(self, path):
        names = list(self.observations)
        observed = np.column_stack(list(self.observations.values())) if names else np.empty((len(self.trip_events), 0))
        np.savez_compressed(path, task_id=self.task_id, ladder=self.ladder, accelerated=self.accelerated, acceptance=self.acceptance, accepted=self.accepted, hmc_acceptance=self.hmc_acceptance, labels=self.labels, trip_events=self.trip_events, work_per_step=self.work_per_step, work_columns=['potential', 'gradient', 'network'], observation_names=np.array(names, dtype=str), observations=observed, parity=np.arange(len(self.trip_events)) % 2, **{'log_acceptance': self.log_acceptance} if self.log_acceptance is not None else {})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as record:
            names = record['observation_names'].tolist()
            if record['work_columns'].tolist() != ['potential', 'gradient', 'network']:
                raise ValueError('Unrecognized work columns in held-out trace')
            observations = dict(zip(names, record['observations'].T, strict=True))
            return cls(int(record['task_id'].item()), record['ladder'], record['accelerated'], record['acceptance'], record['accepted'], record['hmc_acceptance'], record['labels'], record['trip_events'], record['work_per_step'], observations, record['log_acceptance'] if 'log_acceptance' in record else None)

def _exposure_steps(sampler, kernel, exposure):
    exposure = index(exposure)
    costs = [sampler.sweep_work(kernel.ladder, kernel.accelerated, p).potential for p in (0, 1)]
    if exposure < 1 or min(costs) < 1:
        raise ValueError('Production exposure and sweep costs must be positive')
    pairs, remainder = divmod(exposure, sum(costs))
    if remainder not in (0, costs[0]) or pairs < 1:
        raise ValueError(f'Exposure {exposure} must cover both parities and end at a whole sweep {costs}')
    return 2 * pairs + int(remainder != 0)

def evaluate_kernel(sampler, kernel, initial_positions, *, steps=None, potential_budget=None, seed, observe=None, overrides=None):
    if (steps is None) == (potential_budget is None):
        raise ValueError('Supply exactly one of steps or potential_budget')
    grid = validate_ladder(kernel.ladder).copy()
    steps = _exposure_steps(sampler, kernel, potential_budget) if steps is None else index(steps)
    positions = np.array(initial_positions, copy=True)
    accelerated = np.asarray(kernel.accelerated, dtype=bool)
    edges = len(grid) - 1
    if positions.ndim != 3 or positions.shape[0] != len(grid) or positions.shape[2] != 3 or (positions.shape[1] == 0) or (not np.all(np.isfinite(positions))) or (accelerated.shape != (edges,)) or (steps < 2):
        raise ValueError('Invalid initial replica pool, edge mask or evaluation length')
    rng = np.random.default_rng(seed)
    alpha = np.full((steps, edges), np.nan)
    log_alpha = None
    accepted = np.zeros(alpha.shape, dtype=bool)
    hmc = np.empty((steps, len(grid)))
    exposure = np.empty((steps, 3), dtype=np.int64)
    observations = {}
    for t in range(steps):
        parity = t % 2
        sweep = sampler.sweep(kernel.parameters, positions, grid, kernel.step_sizes, accelerated, parity, rng, overrides=overrides)
        positions = sweep.positions
        if np.shape(positions) != np.shape(initial_positions) or not np.all(np.isfinite(positions)):
            raise FloatingPointError(f'Invalid sampled coordinates at held-out step {t}')
        alpha[t], accepted[t], hmc[t] = (sweep.acceptance, sweep.accepted, sweep.hmc_acceptance)
        log_prob = getattr(sweep, 'log_acceptance', None)
        if t == 0 and log_prob is not None:
            log_alpha = np.empty_like(alpha)
        if (log_prob is None) != (log_alpha is None):
            raise ValueError('Log acceptance recording changed within a held-out trace')
        if log_prob is not None:
            log_prob = np.asarray(log_prob)
            if log_prob.shape != (edges,) or not np.all(log_prob[parity::2] <= 0) or (not np.isnan(log_prob[1 - parity::2]).all()):
                raise ValueError(f'Invalid log acceptance on DEO parity {parity}')
            log_alpha[t] = log_prob
        active = alpha[t, parity::2]
        if not np.all((0 <= active) & (active <= 1)) or not np.isnan(alpha[t, 1 - parity::2]).all() or np.any(accepted[t, 1 - parity::2]) or (not np.all((0 <= hmc[t]) & (hmc[t] <= 1))):
            raise ValueError(f'Invalid acceptance data for DEO parity {parity} at step {t}')
        work = sweep.work
        if not isinstance(work, Work) or work.potential < 1:
            raise ValueError('Expected actual positive potential evaluation count per sweep')
        exposure[t] = (work.potential, work.gradient, work.network)
        if potential_budget is not None and work != sampler.sweep_work(grid, accelerated, parity):
            raise RuntimeError('Sampler work disagrees with the preflight evaluation exposure')
        if observe is not None:
            values = observe(positions[-1])
            if t == 0:
                observations = {key: np.empty(steps) for key in values}
            if observations.keys() != values.keys():
                raise ValueError('Observable set changed within a held-out trace')
            for key, value in values.items():
                item = np.asarray(value)
                if item.size != 1 or not np.isfinite(item).all():
                    raise ValueError(f'Expected finite scalar observable {key}')
                observations[key][t] = item.item()
    labels, events = track_replicas(accepted)
    return HeldOutTrace(kernel.task_id, grid, accelerated.copy(), alpha, accepted, hmc, labels, events, exposure, observations, log_alpha)

def branch_evaluator(sampler, *, probe_steps, observe=None):
    if index(probe_steps) < 2:
        raise ValueError('The probe must cover both parities')

    def evaluate(kernel, initial_pool, exposure, rng):
        if set(initial_pool) != {'probe', 'production'}:
            raise ValueError('Expected separate probe and production initial-state pools')
        _exposure_steps(sampler, kernel, exposure)
        phases = {}
        work = Work()
        for phase in ('probe', 'production'):
            pool = np.asarray(initial_pool[phase])
            if pool.ndim != 4 or len(pool) == 0:
                raise ValueError(f'{phase} needs at least one pre-equilibrated ladder')
            readings = []
            for start in pool:
                options = {'steps': probe_steps} if phase == 'probe' else {'potential_budget': exposure}
                trace = evaluate_kernel(sampler, kernel, start, seed=int(rng.integers(2 ** 63)), observe=observe if phase == 'production' else None, **options)
                readings.append(trace)
                work += trace.work
            phases[phase] = readings
        return (phases, work)
    return evaluate

def _edges(indices, size):
    selected = np.array([index(i) for i in indices], dtype=np.intp)
    if not len(selected) or len(np.unique(selected)) != len(selected) or np.any((selected < 0) | (selected >= size)):
        raise ValueError('Bottleneck edges must be distinct valid edge indices')
    return selected

def recovery_overrides(before, after, bottleneck, *, rng, n_random=None):
    grid = validate_ladder(before.ladder)
    if before.task_id != after.task_id or not np.array_equal(grid, after.ladder) or (not np.all(after.accelerated)):
        raise ValueError('Use a common original ladder on the all-accelerated surface')
    edges = len(grid) - 1
    selected = _edges(bottleneck, edges)
    q = len(selected)
    if n_random is None:
        if q < edges and edges % q == 0:
            groups = rng.permutation(edges).reshape(-1, q)
        else:
            groups = [rng.choice(edges, size=q, replace=False) for _ in range(4)]
    else:
        count = index(n_random)
        if count < 1:
            raise ValueError('n_random must be a positive integer')
        groups = [rng.choice(edges, size=q, replace=False) for _ in range(count)]
    choices = {'bottleneck': selected, **{f'random_{i}': g for i, g in enumerate(groups, 1)}}
    return {name: {int(i): before.parameters for i in chosen} for name, chosen in choices.items()}

@dataclass(frozen=True)
class BasinMap:
    labels: np.ndarray
    peak_indices: tuple[int, ...]
    population: tuple[float, ...]

    @property
    def free_energy_available(self):
        return len(self.peak_indices) == 2

    def assign(self, angle_a, angle_b):
        rows, columns = _angle_bins(angle_a, angle_b)
        return self.labels[rows, columns]

def _angle_bins(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    if a.size == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('Provide finite dihedral angles in radians')
    width = np.pi / 12
    return tuple((np.floor((v + np.pi) % (2 * np.pi) / width).astype(int) % 24 for v in (a, b)))

def fit_basin_map(reference_angle_a, reference_angle_b) -> BasinMap:
    shape = (24, 24)
    i, j = _angle_bins(reference_angle_a, reference_angle_b)
    histogram = np.bincount((24 * i + j).ravel(), minlength=576).reshape(shape)
    density = gaussian_filter(histogram.astype(float), sigma=1.0, mode='wrap')
    peaks = np.empty(576, dtype=np.intp)
    for flat in range(576):
        row, col = divmod(flat, 24)
        neighbours = [(row + dr) % 24 * 24 + (col + dc) % 24 for dr in (-1, 0, 1) for dc in (-1, 0, 1)]
        peaks[flat] = max(neighbours, key=lambda n: (density.flat[n], -n))
    while not np.array_equal(peaks[peaks], peaks):
        peaks = peaks[peaks]
    mass = np.bincount(peaks, weights=histogram.ravel(), minlength=576) / histogram.sum()
    selected = sorted(np.flatnonzero(mass >= 0.05), key=lambda n: (-mass[n], n))[:2]
    labels = np.zeros(576, dtype=np.int16)
    for label, peak in enumerate(selected, 1):
        labels[peaks == peak] = label
    labels = labels.reshape(shape)
    labels.flags.writeable = False
    return BasinMap(labels, tuple(map(int, selected)), tuple((float(mass[n]) for n in selected)))

def label_basins(trace, mapping, angle_names):
    a, b = angle_names
    labels = mapping.assign(trace.observations[a], trace.observations[b])
    return replace(trace, observations={**trace.observations, 'basin': labels})

def basin_estimates(traces, *, basin_codes, contrasts, kbt, block_steps, upto=None, basin_key='basin'):
    codes = tuple(map(index, basin_codes))
    block = index(block_steps)
    if len(set(codes)) != len(codes) or not codes or block < 1 or (not np.isfinite(kbt)) or (kbt <= 0) or (not traces):
        raise ValueError('Need distinct basin codes, positive block length and finite positive kBT')
    if any((t.task_id != traces[0].task_id for t in traces)):
        raise ValueError('Pool independent starts of a single task')
    lengths = [len(t.trip_events) for t in traces]
    if upto is None and len(set(lengths)) != 1:
        raise ValueError('Specify a common look for traces with different lengths')
    stop = lengths[0] if upto is None else index(upto)
    if not 0 < stop <= min(lengths):
        raise ValueError('Look must be within every trace')
    states = np.asarray([t.observations[basin_key][:stop] for t in traces])
    if not np.isin(states, codes).all():
        raise ValueError("Observed basin codes must be declared, including any 'other' state")
    indicators = states[:, :, None] == np.asarray(codes)
    chains = len(traces)
    p = indicators.mean(axis=(0, 1))
    per_start = indicators.sum(axis=1)
    entries = (indicators[:, 1:] & ~indicators[:, :-1]).sum(axis=1)
    exits = (~indicators[:, 1:] & indicators[:, :-1]).sum(axis=1)
    blocks = stop // block
    covariances = []
    if blocks >= 2 and chains >= 2:
        batches = indicators[:, :blocks * block].reshape(chains, blocks, block, len(codes)).mean(axis=2)
        within = sum((np.atleast_2d(np.cov(x, rowvar=False)) for x in batches)) / (chains ** 2 * blocks)
        between = np.atleast_2d(np.cov(indicators.mean(axis=1), rowvar=False)) / chains
        covariances = [within, between]

    def se(gradient):
        if not covariances:
            return None
        return float(np.sqrt(max(0.0, *(gradient @ cov @ gradient for cov in covariances))))
    endpoints = {}
    eye = np.eye(len(codes))
    for i, code in enumerate(codes):
        uncertainty = se(eye[i])
        ess = float(p[i] * (1 - p[i]) / uncertainty ** 2) if uncertainty is not None and uncertainty > 0 and (0 < p[i] < 1) else None
        endpoints[f'population:{code}'] = {'estimate': float(p[i]), 'se': uncertainty, 'ess': ess}
    transitions = {}
    for a, b in contrasts:
        if a == b:
            raise ValueError('Free-energy contrasts must involve different basins')
        i, j = (codes.index(a), codes.index(b))
        counts = []
        for history in states:
            major = history[(history == a) | (history == b)]
            counts.append([int(np.sum((major[:-1] == u) & (major[1:] == v))) for u, v in ((a, b), (b, a))])
        transitions[f'free_energy:{a}->{b}'] = counts
        value = uncertainty = None
        if p[i] > 0 and p[j] > 0:
            value = float(-kbt * np.log(p[j] / p[i]))
            uncertainty = se(kbt * (eye[i] / p[i] - eye[j] / p[j]))
        endpoints[f'free_energy:{a}->{b}'] = {'estimate': value, 'se': uncertainty}
    return {'basin_codes': codes, 'visits_per_start': per_start.tolist(), 'entries_per_start': entries.tolist(), 'exits_per_start': exits.tolist(), 'potential_evaluations': sum((int(t.work_per_step[:stop, 0].sum()) for t in traces)), 'steps_per_start': stop, 'endpoints': endpoints, 'pair_transitions_per_start': transitions}

def fixed_precision_readout(traces, *, looks, coverage_ok, kbt, targets=None, reference=None, **basin_options):
    looks = tuple(map(index, looks))
    cap = min((len(t.trip_events) for t in traces)) if traces else 0
    if not looks or tuple(sorted(set(looks))) != looks or looks[0] < 1 or (looks[-1] != cap):
        raise ValueError('Supply strictly increasing analysis looks ending at the observed common cap')
    if targets is None:
        targets = {'population:1': 0.02 / 3, 'population:2': 0.02 / 3, 'free_energy:1->2': 0.2 * kbt / 3}
    if not targets or any((not np.isfinite(v) or v <= 0 for v in targets.values())):
        raise ValueError('Expected a positive finite MCSE target for every endpoint')
    readings = [basin_estimates(traces, upto=t, kbt=kbt, **basin_options) for t in looks]
    exposure = [r['potential_evaluations'] for r in readings]
    worst_errors, coverage = ([], [])
    for record in readings:
        normalized_errors = []
        for key, target in targets.items():
            se = record['endpoints'][key]['se']
            normalized_errors.append(np.nan if se is None else se / target)
        worst_errors.append(np.max(normalized_errors))
        transitions = record['pair_transitions_per_start']
        exchanged = bool(transitions) and all((np.all(np.sum(c, axis=0) > 0) for c in transitions.values()))
        coverage.append(exchanged and all((coverage_ok(record, key) for key in targets)))
    result = precision_cost(exposure, worst_errors, np.asarray(coverage), target=1.0)
    chosen = readings[exposure.index(result['evaluations'])]
    endpoints = {}
    for key, target in targets.items():
        item = chosen['endpoints'][key]
        ref = {} if reference is None else reference['endpoints'].get(key, {})
        diff = diff_se = None
        if result['reached'] and ref.get('coverage_ok') and (ref.get('estimate') is not None) and (ref.get('se') is not None) and (ref['se'] <= 0.75 * target):
            diff = item['estimate'] - ref['estimate']
            diff_se = float(np.hypot(item['se'], ref['se']))
        endpoints[key] = {**item, 'error_vs_reference': diff, 'error_se': diff_se}
    return {**result, 'endpoints': endpoints, 'looks': readings}

def reference_readout(traces, *, kbt, coverage_ok, **basin_options):
    cap = min((len(t.trip_events) for t in traces))
    limits = {'population:1': 0.02 / 4, 'population:2': 0.02 / 4, 'free_energy:1->2': 0.2 * kbt / 4}
    summary = fixed_precision_readout(traces, looks=[cap], coverage_ok=coverage_ok, kbt=kbt, targets=limits, **basin_options)
    for endpoint in summary['endpoints'].values():
        endpoint['coverage_ok'] = summary['reached']
    return summary

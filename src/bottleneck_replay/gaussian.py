from dataclasses import asdict, dataclass
from operator import index
import numpy as np
from scipy.special import erf, erfinv
from .ledger import rejection_change, rejection_ledger, rejection_vector, scheduling_gain
from .schedule import tune_schedule, validate_ladder

class GaussianPath:

    def __init__(self, knots, rejection):
        self.knots = validate_ladder(knots).copy()
        rates = rejection_vector(rejection)
        if len(rates) != len(self.knots) - 1 or np.any(rates == 1):
            raise ValueError('Each path interval needs a rejection probability below one')
        self.integral = np.r_[0.0, np.cumsum(2.0 * erfinv(rates))]

    def translations(self, ladder):
        grid = validate_ladder(ladder)
        return np.diff(np.interp(grid, self.knots, self.integral))

    def theoretical_rejection(self, ladder):
        return erf(np.abs(self.translations(ladder)) / 2.0)

def affine_transport(state, source_mean, source_cholesky, target_mean, target_cholesky, error):
    white = np.linalg.solve(source_cholesky, np.asarray(state) - source_mean)
    return target_mean + target_cholesky @ (white + error)

def track_replicas(accepted):
    decisions = np.asarray(accepted)
    if decisions.ndim != 2 or decisions.shape[1] < 1 or decisions.dtype != np.bool_:
        raise ValueError('Expected a boolean steps-by-edges matrix')
    if np.any(decisions[::2, 1::2]) or np.any(decisions[1::2, ::2]):
        raise ValueError('Accepted swaps must belong to the active parity')
    steps, edges = decisions.shape
    labels = np.empty((steps + 1, edges + 1), dtype=np.intp)
    labels[0] = np.arange(edges + 1)
    trips = np.zeros(steps, dtype=np.int8)
    phase = np.zeros(edges + 1, dtype=np.int8)
    phase[0] = 1
    for t, swaps in enumerate(decisions):
        active = np.flatnonzero(swaps)
        prev, now = (labels[t], labels[t + 1])
        now[:] = prev
        now[active], now[active + 1] = (prev[active + 1], prev[active])
        hot, cold = (now[0], now[-1])
        trips[t] = phase[hot] == 2
        phase[hot] = 1
        if phase[cold] == 1:
            phase[cold] = 2
    return (labels, trips)

@dataclass
class GaussianTrace:
    acceptance: np.ndarray
    accepted: np.ndarray
    labels: np.ndarray
    trip_events: np.ndarray

    @property
    def round_trips(self):
        return int(np.sum(self.trip_events))

    @property
    def rejection(self):
        return 1.0 - np.nanmean(self.acceptance, axis=0)

def simulate_gaussian(path, ladder, steps, rng) -> GaussianTrace:
    steps = index(steps)
    if steps < 2:
        raise ValueError('At least two parity steps are required to observe all edges')
    shifts = path.translations(ladder)
    standardized = rng.normal(size=(steps, len(shifts) + 1))
    acceptance = np.full((steps, len(shifts)), np.nan)
    accepted = np.zeros(acceptance.shape, dtype=bool)
    for parity in (0, 1):
        edges = np.arange(parity, len(shifts), 2)
        draws = standardized[parity::2]
        left, right = (draws[:, edges], draws[:, edges + 1])
        at_right, at_left = (left + shifts[edges], right - shifts[edges])
        log_ratio = 0.5 * (left ** 2 + right ** 2 - at_left ** 2 - at_right ** 2)
        log_ratio[:, shifts[edges] == 0.0] = 0.0
        alpha = np.exp(np.minimum(log_ratio, 0.0))
        acceptance[parity::2, edges] = alpha
        accepted[parity::2, edges] = rng.random(alpha.shape) < alpha
    labels, events = track_replicas(accepted)
    return GaussianTrace(acceptance, accepted, labels, events)

def _time_blocks(steps):
    size = 2 * max(1, int(np.sqrt(steps)) // 2)
    return [slice(t, t + size) for t in range(0, steps - size + 1, size)]

def _probe_error(probe, prediction):
    blocks = _time_blocks(len(probe.acceptance))
    if len(blocks) < 2 or prediction.round_trip_rate == 0:
        return None
    r_blocks = np.array([1.0 - np.nanmean(probe.acceptance[b], axis=0) for b in blocks])
    gradient = -2 * prediction.round_trip_rate ** 2 / (1 - probe.rejection) ** 2
    return float(np.std(r_blocks @ gradient, ddof=1) / np.sqrt(len(blocks)))

def _reading(path, grid, steps, probe_rng, production_rng, double_rng=None):
    probe = simulate_gaussian(path, grid, steps, probe_rng)
    production = simulate_gaussian(path, grid, steps, production_rng)
    truth = path.theoretical_rejection(grid)
    prediction = rejection_ledger(probe.rejection)
    observed = production.round_trips / steps
    blocks = _time_blocks(steps)
    observed_se = None
    if len(blocks) >= 2:
        flux = [np.mean(production.trip_events[b]) for b in blocks]
        observed_se = float(np.std(flux, ddof=1) / np.sqrt(len(blocks)))
    reading = {'ladder': grid.tolist(), 'theoretical_rejection': truth.tolist(), 'probe_rejection': probe.rejection.tolist(), 'production_rejection': production.rejection.tolist(), 'probe_attempts': np.isfinite(probe.acceptance).sum(axis=0).tolist(), 'production_accepts': production.accepted.sum(axis=0).tolist(), 'theoretical_ledger': asdict(rejection_ledger(truth)), 'probe_ledger': asdict(prediction), 'production_round_trips': production.round_trips, 'production_steps': steps, 'production_round_trip_rate': observed, 'probe_rate_batch_mcse': _probe_error(probe, prediction), 'production_rate_batch_mcse': observed_se}
    if double_rng is not None:
        long_probe = simulate_gaussian(path, grid, 2 * steps, double_rng)
        long_ledger = rejection_ledger(long_probe.rejection)
        reading.update(double_probe_steps=2 * steps, double_probe_rejection=long_probe.rejection.tolist(), double_probe_ledger=asdict(long_ledger), double_probe_rate_batch_mcse=_probe_error(long_probe, long_ledger))
    return reading

def gaussian_diagnostics(*, steps: int, seed: int, tuning_rounds: int=2, validation=False, progress=None) -> dict:
    steps, tuning_rounds = (index(steps), index(tuning_rounds))
    if steps < 2 or tuning_rounds < 0:
        raise ValueError('steps must be >= 2 and tuning_rounds >= 0')
    base_grid = np.linspace(0.0, 1.0, 11)
    cases = {'baseline': np.full(10, 0.3), 'sign_reversal': np.array([0.23] * 9 + [0.8]), 'equal_total_rejection': np.full(10, 0.287), 'all_accept': np.zeros(10)}
    delta = np.array([0.05] * 2 + [-0.01] * 8)
    if validation:
        if steps < 100 or steps % 2 or tuning_rounds < 1:
            raise ValueError('validation needs at least 100 even iterations and a tuning round')
        cases['small_concentrated'] = cases['baseline'] + delta
        cases['small_uniform'] = cases['baseline'] + delta.mean()
    outputs = {}
    for (name, rates), child in zip(cases.items(), np.random.SeedSequence(seed).spawn(len(cases))):
        tuning, initial_probe, initial_prod, tuned_probe, tuned_prod = map(np.random.default_rng, child.spawn(5))
        path = GaussianPath(base_grid, rates)
        extended = list(map(np.random.default_rng, child.spawn(2))) if validation else [None, None]
        initial = _reading(path, base_grid, steps, initial_probe, initial_prod, extended[0])
        grid = base_grid
        for _ in range(tuning_rounds):
            maintenance = simulate_gaussian(path, grid, steps, tuning)
            grid = tune_schedule(grid, maintenance.rejection)
        tuned = _reading(path, grid, steps, tuned_probe, tuned_prod, extended[1])
        if progress:
            progress(name)
        initial_rate = initial['production_round_trip_rate']
        tuned_rate = tuned['production_round_trip_rate']
        outputs[name] = {'initial': initial, 'tuned': tuned, 'theoretical_change_from_baseline': rejection_change(cases['baseline'], rates), 'finite_ladder_theory': scheduling_gain(initial['theoretical_rejection'], tuned['theoretical_rejection']), 'finite_ladder_probe': scheduling_gain(initial['probe_rejection'], tuned['probe_rejection']), 'held_out_gain_in_barrier_units': 0.5 / initial_rate - 0.5 / tuned_rate if min(initial_rate, tuned_rate) > 0 else None}
        if name == 'all_accept':
            outputs[name]['finite_window_expected_trips'] = max(0, (steps - 2 * len(rates) + 1) // 2)
    report = {'steps_per_trace': steps, 'seed': seed, 'tuning_rounds': tuning_rounds, 'cases': outputs, 'small_perturbation': {'exact': rejection_change(cases['baseline'], cases['baseline'] + delta), 'quadratic_total_change': float(delta.sum() / 0.7 ** 2 + (delta ** 2).sum() / 0.7 ** 3), 'quadratic_imbalance': float(((delta - delta.mean()) ** 2).sum() / 0.7 ** 3)}}
    if validation:
        report['validation'] = validation_checks(outputs)
    return report

def validation_checks(cases):
    checks = {}
    for name, case in cases.items():
        for grid in ('initial', 'tuned'):
            row = case[grid]
            rate = row['theoretical_ledger']['round_trip_rate']
            for source in ('probe', 'double_probe', 'production'):
                observed = row['production_round_trip_rate'] if source == 'production' else row[source + '_ledger']['round_trip_rate']
                err = row[source + '_rate_batch_mcse']
                rejection_error = np.max(np.abs(np.asarray(row[source + '_rejection']) - row['theoretical_rejection']))
                gap = abs(np.log(observed / rate)) + 4 * err / observed if observed > 0 and err is not None else None
                checks[f'{name}/{grid}/{source}'] = {'max_edge_error': float(rejection_error), 'rate_error_with_margin': gap, 'passed': bool(rejection_error <= 0.01 and gap is not None and (gap <= np.log(1.1)))}
    control = cases['all_accept']
    deterministic = all((control[g]['production_round_trips'] == control['finite_window_expected_trips'] and control[g]['theoretical_ledger']['barrier'] == 0 for g in ('initial', 'tuned')))
    base, reversal, balanced = [cases[k]['initial'] for k in ('baseline', 'sign_reversal', 'equal_total_rejection')]
    sign = np.mean(reversal['production_rejection']) < np.mean(base['production_rejection']) and reversal['production_round_trips'] < base['production_round_trips'] < balanced['production_round_trips']

    def change(name):
        row = cases[name]['initial']
        obs, ref = (row['production_round_trip_rate'], base['production_round_trip_rate'])
        ok = min(obs, ref) > 0
        return {'probe_delta_B': row['probe_ledger']['barrier'] - base['probe_ledger']['barrier'], 'production_delta_B': 0.5 / obs - 0.5 / ref if ok else None, 'production_delta_B_mcse': 0.5 * np.hypot(row['production_rate_batch_mcse'] / obs ** 2, base['production_rate_batch_mcse'] / ref ** 2) if ok else None}
    return {'checks': checks, 'all_accept_exact': deterministic, 'sign_reversal_and_control': bool(sign), 'small_perturbations': {k: change(k) for k in ('small_concentrated', 'small_uniform')}, 'passed': bool(deterministic and sign and all((c['passed'] for c in checks.values())))}

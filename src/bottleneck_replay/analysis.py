from collections import defaultdict
from dataclasses import dataclass
import operator
import numpy as np
from scipy import stats
from scipy.optimize import linprog
from .ledger import rejection_ledger, rejection_vector, scheduling_gain

@dataclass(frozen=True)
class Production:
    round_trips: int
    parity_steps: int
    potential_evaluations: int

    def __post_init__(self):
        if operator.index(self.round_trips) < 0 or operator.index(self.parity_steps) <= 0 or operator.index(self.potential_evaluations) <= 0:
            raise ValueError('production requires nonnegative counts and positive observed exposures')

    @property
    def per_step(self):
        return self.round_trips / self.parity_steps

    @property
    def per_potential(self):
        return self.round_trips / self.potential_evaluations

    @property
    def inferred_barrier(self):
        return self.parity_steps / (2 * self.round_trips) - 1 if self.round_trips else None

def calibration_residual(probe_rejection, production):
    return rejection_ledger(probe_rejection).round_trip_rate - production.per_step

def tuning_recovery(before, after, production_before, production_after, *, no_update=None):
    result = scheduling_gain(before, after)
    measures = [production_before.inferred_barrier, production_after.inferred_barrier]
    observed = None if None in measures else measures[0] - measures[1]
    first, tuned = (rejection_ledger(before), rejection_ledger(after))
    pred = np.log1p(first.barrier) - np.log1p(first.balanced_barrier)
    heldout_log = None if None in measures else np.log(production_after.per_step / production_before.per_step)
    scale_change = np.log(production_after.potential_evaluations / production_after.parity_steps / (production_before.potential_evaluations / production_before.parity_steps))
    remaining_pred = remaining_observed = None
    if no_update is not None:
        no_rejection, no_production = no_update
        no_ledger = rejection_ledger(no_rejection)
        if np.isfinite(no_ledger.barrier):
            remaining_pred = np.log1p(no_ledger.barrier) - np.log1p(first.balanced_barrier)
        if production_after.per_step > 0 and no_production.per_step > 0:
            remaining_observed = np.log(production_after.per_step / no_production.per_step)
    return {**result, 'predicted_log_gain': pred, 'heldout_log_gain': heldout_log, 'heldout_log_gain_per_potential': None if heldout_log is None else heldout_log - scale_change, 'log_gain_error': None if heldout_log is None else heldout_log - pred, 'log_balanced_drift': np.log1p(tuned.balanced_barrier) - np.log1p(first.balanced_barrier), 'log_residual_imbalance': np.log1p(tuned.barrier) - np.log1p(tuned.balanced_barrier), 'remaining_log_prediction': remaining_pred, 'remaining_log_observed': remaining_observed, 'heldout_gain': observed, 'heldout_minus_prediction': None if observed is None else observed - result['predicted_gain']}

def bottleneck_attribution(before, after, frozen_edges):
    before, after = (rejection_vector(before), rejection_vector(after))
    if before.shape != after.shape:
        raise ValueError('attribution requires matched rejection profiles on the same ladder')
    edges = tuple(map(operator.index, frozen_edges))
    if not edges or len(set(edges)) != len(edges) or min(edges) < 0 or (max(edges) >= len(before)):
        raise ValueError('expected distinct, nonempty frozen edge indices within the ladder')
    mask = np.zeros(len(before), dtype=bool)
    mask[list(edges)] = True
    delta = after - before
    denom = (1 - before).mean() * (1 - after).mean()
    signed = None if denom == 0 else delta / denom
    positive = np.maximum(delta, 0.0)
    total_positive = positive.sum()
    return {'signed_barrier_by_edge': signed, 'net_inside': delta[mask].sum(), 'net_outside': delta[~mask].sum(), 'deterioration_inside': positive[mask].sum(), 'deterioration_outside': positive[~mask].sum(), 'improvement_inside': np.maximum(-delta[mask], 0).sum(), 'improvement_outside': np.maximum(-delta[~mask], 0).sum(), 'signed_enrichment': delta[mask].sum() - mask.mean() * delta.sum(), 'positive_enrichment': positive[mask].sum() - mask.mean() * total_positive, 'positive_share': None if total_positive == 0 else positive[mask].sum() / total_positive}

def restoration_summary(updated_rejection, restored_rejection, random_rejections):
    updated = rejection_vector(updated_rejection)
    restored = rejection_vector(restored_rejection)
    if updated.shape != restored.shape:
        raise ValueError('updated and restored rejections must share the same ladder')
    random_list = [rejection_vector(r) for r in random_rejections]
    if not random_list or any((r.shape != updated.shape for r in random_list)):
        raise ValueError('provide one or more random restoration profiles matching the ladder')
    f_updated = rejection_ledger(updated).balanced_barrier
    f_restored = rejection_ledger(restored).balanced_barrier
    f_randoms = [rejection_ledger(r).balanced_barrier for r in random_list]
    selected_recovery = float(f_updated - f_restored) if np.isfinite([f_updated, f_restored]).all() else None
    random_recoveries = [float(f_updated - f_r) if np.isfinite([f_updated, f_r]).all() else None for f_r in f_randoms]
    random_mean = None if any((v is None for v in random_recoveries)) else float(np.mean(random_recoveries))
    advantage = None if selected_recovery is None or random_mean is None else float(selected_recovery - random_mean)
    return {'selected_recovery': selected_recovery, 'random_recoveries': random_recoveries, 'random_mean': random_mean, 'advantage_over_random': advantage}

def classify_avoidable_miss(skip_ci, replay_ci, *, threshold):
    if not np.isfinite(threshold):
        raise ValueError('threshold must be finite')

    def check(ci):
        if ci is None:
            return None
        low, high = ci
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError('expected finite ordered confidence interval bounds')
        if low >= threshold:
            return 'pass'
        if high < threshold:
            return 'fail'
        return 'unresolved'
    skip_state = check(skip_ci)
    replay_state = check(replay_ci)
    if skip_state == 'pass':
        return 'passed'
    if skip_state == 'fail':
        if replay_state == 'pass':
            return 'avoidable_miss'
        if replay_state == 'fail':
            return 'unavoidable_failure'
    return 'unresolved'

def avoidable_miss_summary(records):
    outcomes = ('passed', 'avoidable_miss', 'unavoidable_failure', 'unresolved')
    rows = list(records)
    if not rows:
        return {'status': 'empty', 'n_skipped': 0, 'counts': {k: 0 for k in outcomes}, 'unweighted_rates': {k: None for k in outcomes}, 'weighted_rates': {k: None for k in outcomes}}
    counts = {k: 0 for k in outcomes}
    weighted = {k: 0.0 for k in outcomes}
    total_weight = 0.0
    for row in rows:
        label = row['outcome']
        if label not in counts:
            raise ValueError(f'unknown avoidable-miss outcome {label!r}')
        inc = float(row.get('inclusion', 1.0))
        if not np.isfinite(inc) or not 0.0 < inc <= 1.0:
            raise ValueError('inclusion probability must lie in (0, 1]')
        weight = 1.0 / inc
        counts[label] += 1
        weighted[label] += weight
        total_weight += weight
    n = len(rows)
    return {'status': 'estimated', 'n_skipped': n, 'counts': counts, 'unweighted_rates': {k: counts[k] / n for k in outcomes}, 'weighted_rates': {k: weighted[k] / total_weight for k in outcomes}}

def selection_agreement(edges_a, edges_b, *, total_edges, scores_a=None, scores_b=None):
    total = operator.index(total_edges)
    if total < 1:
        raise ValueError('total_edges must be positive')
    set_a = {operator.index(e) for e in edges_a}
    set_b = {operator.index(e) for e in edges_b}
    if any((not 0 <= e < total for e in set_a | set_b)):
        raise ValueError('edge indices outside [0, total_edges)')
    overlap = len(set_a & set_b)
    union = len(set_a | set_b)
    tau = None
    if scores_a is not None and scores_b is not None:
        sa = np.asarray(scores_a, dtype=float)
        sb = np.asarray(scores_b, dtype=float)
        if sa.shape != (total,) or sb.shape != (total,) or (not (np.isfinite(sa).all() and np.isfinite(sb).all())):
            raise ValueError('score vectors must be finite and have length total_edges')
        val = float(stats.kendalltau(sa, sb).statistic)
        tau = val if np.isfinite(val) else None
    return {'size_a': len(set_a), 'size_b': len(set_b), 'overlap': overlap, 'jaccard': float(overlap / union) if union else 1.0, 'exact_match': set_a == set_b, 'identifiable': set_a != set_b, 'kendall_tau': tau}

@dataclass(frozen=True)
class LocalCell:
    snapshot_id: str
    probe_rejection: np.ndarray
    production: Production

def local_interaction(cells, *, reference_rejection=None):
    keys = ((0, 0), (0, 1), (1, 0), (1, 1))
    if set(cells) != set(keys):
        raise ValueError('local interaction requires the four memory-schedule cells')
    snapshots = {cells[key].snapshot_id for key in keys}
    if len(snapshots) != 1 or not next(iter(snapshots)):
        raise ValueError('local intervention requires the same identified pre-update snapshot')
    ledgers = [rejection_ledger(cells[k].probe_rejection) for k in keys]
    if len({ledger.edges for ledger in ledgers}) != 1:
        raise ValueError('local comparison requires the same number of edges')
    measured = [cells[k].production.inferred_barrier for k in keys]

    def difference_in_differences(x):
        return x[0] - x[1] - (x[2] - x[3])
    observed = None if None in measured else difference_in_differences(measured)
    prediction = correction = ledger_interaction = None
    if np.isfinite([ledger.barrier for ledger in (ledgers[0], ledgers[2])]).all():
        prediction = ledgers[0].imbalance - ledgers[2].imbalance
        if np.isfinite([ledger.barrier for ledger in ledgers]).all():
            eta = [post.balanced_barrier - pre.balanced_barrier + post.imbalance for pre, post in (ledgers[:2], ledgers[2:])]
            correction = eta[1] - eta[0]
            ledger_interaction = difference_in_differences([ledger.barrier for ledger in ledgers])
    scaled_error = None
    if reference_rejection is not None and observed is not None and (prediction is not None):
        reference = rejection_ledger(reference_rejection)
        if reference.edges != ledgers[0].edges:
            raise ValueError('reference must be measured on the baseline ladder')
        if np.isfinite(reference.barrier):
            scaled_error = (observed - prediction) / (1 + reference.barrier)
    return {'prediction': prediction, 'scaled_heldout_error': scaled_error, 'finite_correction': correction, 'ledger_interaction': ledger_interaction, 'heldout_interaction': observed, 'heldout_minus_prediction': None if observed is None or prediction is None else observed - prediction}

def interval_decision(interval, acceptable):
    a, b = acceptable
    if np.isnan([a, b]).any() or a > b:
        raise ValueError('invalid prespecified acceptance region')
    if interval is None:
        return 'unresolved'
    low, high = interval
    if not np.isfinite([low, high]).all() or low > high:
        raise ValueError('expected finite ordered interval bounds')
    if a <= low <= high <= b:
        return 'within'
    if low > b or high < a:
        return 'outside'
    return 'unresolved'

def discordance_events(error_delta_ci, acceptance_delta_ci, log_rate_ratio_ci, *, error_margin, log_slowdown_margin):
    if not np.isfinite([error_margin, log_slowdown_margin]).all() or min(error_margin, log_slowdown_margin) < 0:
        raise ValueError('expected nonnegative, finite prespecified margins')

    def strict_above(interval, threshold):
        if interval is None:
            return None
        low, high = interval
        if not np.isfinite([low, high]).all() or low > high:
            raise ValueError('expected finite ordered interval bounds')
        if low > threshold:
            return True
        if high <= threshold:
            return False
        return None

    def both(a, b):
        return False if a is False or b is False else None if a is None or b is None else True
    equivalent = interval_decision(error_delta_ci, (-error_margin, error_margin))
    error_ok = {'within': True, 'outside': False, 'unresolved': None}[equivalent]
    slowdown = None if log_rate_ratio_ci is None else (-log_rate_ratio_ci[1], -log_rate_ratio_ci[0])
    slow = strict_above(slowdown, log_slowdown_margin)
    return {'error_equivalent_and_slower': both(error_ok, slow), 'acceptance_up_and_slower': both(strict_above(acceptance_delta_ci, 0), slow)}

def precision_cost(cumulative_evaluations, standard_errors, coverage_ok, *, target):
    evaluations = np.asarray(cumulative_evaluations)
    errors = np.asarray(standard_errors, dtype=float)
    coverage = np.asarray(coverage_ok)
    if evaluations.ndim != 1 or not evaluations.size or errors.shape != evaluations.shape or (coverage.shape != evaluations.shape) or (coverage.dtype != bool) or (not np.issubdtype(evaluations.dtype, np.integer)) or (evaluations[0] <= 0) or np.any(evaluations[1:] <= evaluations[:-1]):
        raise ValueError('expected aligned, ordered cumulative potential counts, errors and boolean coverage')
    if not np.isfinite(target) or target <= 0 or np.any(errors < 0) or np.isinf(errors).any():
        raise ValueError('expected positive precision target and nonnegative or missing standard errors')
    crossings = np.flatnonzero(coverage & (errors <= target))
    if crossings.size:
        return {'reached': True, 'evaluations': int(evaluations[crossings[0]])}
    return {'reached': False, 'evaluations': int(evaluations[-1])}

def order_balanced_summary(cells, orders, *, draws=9999, seed=0, level=0.95):
    orders = tuple(orders)
    if len(orders) != 2 or len(set(orders)) != 2 or (not 0 < level < 1) or (operator.index(draws) < 2):
        raise ValueError('expected two distinct orders, 0 < level < 1, and at least two resamples')
    bases = {}
    for (base, order), value in cells.items():
        if order not in orders:
            raise ValueError('unexpected order')
        row = bases.setdefault(base, {})
        if value is not None and (not np.isfinite(value)):
            raise ValueError('use None for unestimable planned endpoints')
        row[order] = value
    result = {'estimate': None, 'interval': None, 'leave_one_base_out': {}, 'n_bases': len(bases)}
    if any((value is None for value in cells.values())):
        return {**result, 'status': 'unestimable_planned_cell'}
    groups = defaultdict(list)
    for row in bases.values():
        assignment = tuple((j for j, order in enumerate(orders) if order in row))
        groups[assignment].append([row[orders[j]] for j in assignment])
    counts = np.array([sum((o in row for row in bases.values())) for o in orders])
    if (counts == 0).any():
        return {**result, 'status': 'missing_order'}
    totals = np.array([sum((row.get(o, 0.0) for row in bases.values())) for o in orders])
    result['estimate'] = float(np.mean(totals / counts))
    for base, row in bases.items():
        remaining = counts - np.array([int(o in row) for o in orders])
        residual = totals - [row.get(o, 0.0) for o in orders]
        result['leave_one_base_out'][base] = float(np.mean(residual / remaining)) if remaining.min() else None
    if min(map(len, groups.values())) < 2:
        return {**result, 'status': 'insufficient_independent_bases'}
    contributions = [np.sum(np.asarray(rows) / counts[list(assignment)], axis=1) / len(orders) for assignment, rows in groups.items()]

    def statistic(*sample, axis):
        return sum((np.sum(s, axis=axis) for s in sample))
    ci = stats.bootstrap(tuple(contributions), statistic, method='percentile', paired=False, n_resamples=draws, confidence_level=level, random_state=np.random.default_rng(seed), batch=min(draws, 512)).confidence_interval
    return {**result, 'status': 'estimated', 'interval': (float(ci.low), float(ci.high))}

def fit_count_gee(round_trips, potential_evaluations, design, base_ids, *, dispersion, inclusion=None):
    import statsmodels.api as sm
    count = np.asarray(round_trips, dtype=float)
    exposure = np.asarray(potential_evaluations, dtype=float)
    x = np.asarray(design, dtype=float)
    groups = np.asarray(base_ids)
    if count.ndim != 1 or count.size == 0 or exposure.shape != count.shape or (groups.shape != count.shape) or (x.ndim != 2) or (x.shape[0] != count.size) or (x.shape[1] == 0):
        raise ValueError('count, exposure, design and base ids must have aligned rows')
    if not np.isfinite(count).all() or not np.equal(count, np.floor(count)).all() or count.min() < 0 or (not np.isfinite(exposure).all()) or (np.min(exposure) <= 0) or (not np.isfinite(x).all()):
        raise ValueError('counts must be nonnegative integers and observed exposures positive and finite')
    if not np.isfinite(dispersion) or dispersion <= 0 or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError('expected a positive NB2 dispersion and a full-rank design')
    if not np.any(count > 0) or len(set(groups)) <= x.shape[1]:
        raise ValueError('insufficient events or independent bases for clustered inference')
    event_design = x[count > 0]
    if np.linalg.matrix_rank(event_design) < x.shape[1]:
        zero_design = x[count == 0]
        if zero_design.size:
            certificate = linprog(np.zeros(x.shape[1]), A_eq=event_design, b_eq=np.zeros(len(event_design)), A_ub=np.vstack([zero_design, zero_design.sum(axis=0)]), b_ub=np.r_[np.zeros(len(zero_design)), -1.0], bounds=(None, None), method='highs')
            if certificate.success:
                raise ValueError('separated zero-count cells have no finite log-rate contrast')
            if certificate.status != 2:
                raise ValueError('could not assess finite identifiability of sparse count design')
    weights = None
    if inclusion is not None:
        probability = np.asarray(inclusion, dtype=float)
        if probability.shape != count.shape or not np.all((probability > 0) & (probability <= 1)):
            raise ValueError('invalid inclusion probabilities')
        weights = 1 / probability
    model = sm.GEE(count, x, groups=groups, family=sm.families.NegativeBinomial(alpha=dispersion), offset=np.log(exposure), weights=weights)
    result = model.fit(cov_type='robust')
    if not result.converged or not np.isfinite(result.params).all() or (not np.isfinite(result.cov_params()).all()):
        raise ValueError('NB2 clustered model did not give a finite converged fit')
    return result

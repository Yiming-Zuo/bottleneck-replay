from collections import defaultdict
from dataclasses import dataclass
import math
import operator
import numpy as np
from scipy import stats

def log_calibration(prediction, observed, reference_prediction=None, reference_observed=None):

    def error(p, measured):
        if not np.isfinite([p, measured]).all() or min(p, measured) < 0:
            raise ValueError('expected nonnegative finite rates')
        return None if min(p, measured) == 0 else float(np.log(p) - np.log(measured))
    actual = error(prediction, observed)
    if (reference_prediction is None) != (reference_observed is None):
        raise ValueError('the no-update reference requires both rates')
    reference = None if reference_prediction is None else error(reference_prediction, reference_observed)
    return (actual, None if reference is None or actual is None else actual - reference)

@dataclass(frozen=True)
class CalibrationCell:
    base: str
    arrival: int
    task: str
    inclusion: float
    sampled: bool
    error: float | None

def calibration_summary(cells, *, draws=9999, level=0.95, seed=0):
    cells = list(cells)
    if not cells or draws < 2 or (not 0 < level < 1):
        raise ValueError('expected a nonempty design, at least two draws and a valid confidence level')
    design = defaultdict(lambda: defaultdict(dict))
    unresolved = 0
    for cell in cells:
        slot = design[cell.base][cell.arrival]
        if cell.task in slot or not 0 < cell.inclusion <= 1:
            raise ValueError('duplicate planned unit or invalid inclusion probability')
        if not cell.sampled and cell.error is not None:
            raise ValueError('an unsampled task cannot have an observed calibration error')
        if cell.error is not None and (not np.isfinite(cell.error)):
            raise ValueError('undefined log-errors must use None')
        unresolved += int(cell.sampled and cell.error is None)
        slot[cell.task] = cell
    result = {'planned': len(cells), 'sampled': sum((c.sampled for c in cells)), 'unresolved': unresolved, 'rms': None, 'bias': None, 'abs_p90': None, 'abs_max': None, 'upper': None}
    if unresolved:
        return {**result, 'status': 'unidentified_log_error'}
    moments, values, weights = ([], [], [])
    for arrivals in design.values():
        moment = 0.0
        for old in arrivals.values():
            if not any((c.sampled for c in old.values())):
                return {**result, 'status': 'unobserved_arrival'}
            for c in old.values():
                if c.sampled:
                    w = 1 / (len(arrivals) * len(old) * c.inclusion)
                    moment += w * c.error ** 2
                    values.append(c.error)
                    weights.append(w / len(design))
        moments.append(moment)
    v, w = (np.array(values), np.array(weights))
    idx = np.argsort(abs(v))
    percentile_index = np.searchsorted(np.cumsum(w[idx]), 0.9 * w.sum())
    result.update(rms=float(np.sqrt(np.mean(moments))), bias=float(w @ v), abs_p90=float(abs(v[idx[percentile_index]])), abs_max=float(np.max(abs(v))))
    if len(design) < 2:
        return {**result, 'status': 'insufficient_independent_bases'}

    def rms(sample, axis):
        return np.sqrt(np.mean(sample, axis=axis))
    upper = stats.bootstrap((np.array(moments),), rms, method='percentile', alternative='less', confidence_level=level, n_resamples=draws, batch=min(draws, 512), random_state=np.random.default_rng(seed)).confidence_interval.high
    return {**result, 'status': 'estimated', 'upper': float(upper)}

def deming_by_base(samples, *, error_variance_ratio, draws=1999, level=0.95, seed=0):
    if not np.isfinite(error_variance_ratio) or error_variance_ratio <= 0 or (not 0 < level < 1) or (draws < 2):
        raise ValueError('expected a positive variance ratio, valid confidence level and at least two draws')
    result = {'slope': None, 'intercept': None, 'slope_interval': None, 'intercept_interval': None, 'undefined_draws': 0, 'bases': len(samples)}
    blocks = []
    for pair in samples.values():
        if pair is None:
            return {**result, 'status': 'missing_base'}
        x, y = map(lambda v: np.asarray(v, dtype=float), pair)
        if x.ndim != 1 or x.shape != y.shape or (not np.isfinite([x, y]).all()) or (x < 0).any() or (y < 0).any():
            raise ValueError('expected aligned, finite nonnegative paired rate vectors')
        if not x.size:
            return {**result, 'status': 'missing_base'}
        blocks.append(np.column_stack((x, y)))
    if not blocks:
        return {**result, 'status': 'missing_base'}
    scale = np.sqrt(error_variance_ratio)

    def fit(data):
        means = data.mean(axis=0)
        centered = data - means
        centered[:, 1] /= scale
        spectrum, axes = np.linalg.eigh(centered.T @ centered)
        eps = 16 * np.finfo(float).eps
        axis = axes[:, -1]
        if spectrum[1] <= 0 or spectrum[1] - spectrum[0] <= eps * spectrum[1] or abs(axis[0]) < eps:
            return None
        slope = float(scale * axis[1] / axis[0])
        return (slope, float(means[1] - slope * means[0]))
    fitted = fit(np.concatenate(blocks))
    if fitted is None:
        return {**result, 'status': 'unidentified_line'}
    result.update(slope=fitted[0], intercept=fitted[1])
    if len(blocks) < 2:
        return {**result, 'status': 'insufficient_independent_bases'}
    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(draws):
        sample = rng.integers(len(blocks), size=len(blocks))
        estimate = fit(np.concatenate([blocks[i] for i in sample]))
        if estimate is None:
            result['undefined_draws'] += 1
        else:
            bootstrap.append(estimate)
    if result['undefined_draws']:
        return {**result, 'status': 'unidentified_resamples'}
    q = np.quantile(bootstrap, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return {**result, 'status': 'estimated', 'slope_interval': tuple(q[:, 0]), 'intercept_interval': tuple(q[:, 1])}

def leave_one_molecule_errors(pairs, target, predictors):
    edges = [tuple(pair) for pair in pairs]
    y = np.asarray(target, dtype=float)
    if not edges or any((len(pair) != 2 or pair[0] == pair[1] for pair in edges)) or y.shape != (len(edges),) or (not np.isfinite(y).all()) or (not predictors):
        raise ValueError('expected distinct molecule endpoints, finite outcomes and named predictors')
    matrices = {}
    for name, feature in predictors.items():
        x = np.asarray(feature, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[0] != len(y) or (not x.shape[1]) or (not np.isfinite(x).all()):
            raise ValueError('expected one finite feature row per pair')
        matrices[name] = np.column_stack([np.ones(len(y)), x])
    result = {}
    for held_out in dict.fromkeys((molecule for pair in edges for molecule in pair)):
        held = np.array([held_out in pair for pair in edges])
        fold = {'train_indices': np.flatnonzero(~held).tolist(), 'test_indices': np.flatnonzero(held).tolist(), 'models': {}}
        for name, x in matrices.items():
            train = x[~held]
            unresolved = {'status': 'unidentified_fit', 'errors': None, 'rmse': None}
            if len(train) < train.shape[1]:
                fold['models'][name] = unresolved
                continue
            coefficient, _, rank, _ = np.linalg.lstsq(train, y[~held], rcond=None)
            if rank < train.shape[1]:
                fold['models'][name] = unresolved
                continue
            error = x[held] @ coefficient - y[held]
            fold['models'][name] = {'status': 'estimated', 'errors': error, 'rmse': np.sqrt(np.mean(error ** 2))}
        result[held_out] = fold
    return result

def holm_family(pvalues, *, alpha=0.05):
    from statsmodels.stats.multitest import multipletests
    if not pvalues or not 0 < alpha < 1 or any((p is not None and (not 0 <= p <= 1) for p in pvalues.values())):
        raise ValueError('expected named p-values in [0, 1] or None and a valid FWER')
    reject, adjusted, _, _ = multipletests([1.0 if p is None else p for p in pvalues.values()], alpha=alpha, method='holm')
    return {name: {'reject': None if p is None else bool(flag), 'adjusted_p': None if p is None else float(value)} for (name, p), flag, value in zip(pvalues.items(), reject, adjusted)}

def noninferior(adjusted_lower_bound, *, margin):
    if not np.isfinite(margin) or (adjusted_lower_bound is not None and np.isnan(adjusted_lower_bound)):
        raise ValueError('expected a finite margin and an adjusted lower bound or None')
    if adjusted_lower_bound is None:
        return 'unresolved'
    return 'established' if adjusted_lower_bound >= margin else 'not_established'

def conformal_risk_margin(calib_loss_table, margins, *, alpha=0.05, bound=1.0, monotone_tol=1e-12):
    losses = np.asarray(calib_loss_table, dtype=float)
    grid = np.asarray(margins, dtype=float)
    if losses.ndim != 2 or losses.shape[0] < 1 or losses.shape[1] < 1 or (grid.ndim != 1) or (grid.shape[0] != losses.shape[1]) or (not np.isfinite(losses).all()) or (not np.isfinite(grid).all()):
        raise ValueError('expected finite 2D cluster loss table and matching 1D margin grid')
    if np.any(np.diff(grid) < 0.0):
        raise ValueError('margins must be ordered non-decreasing')
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0 or (not np.isfinite(bound)) or (bound <= 0.0):
        raise ValueError('expected 0 < alpha < 1 and positive finite loss bound')
    if not np.isfinite(monotone_tol) or monotone_tol < 0.0:
        raise ValueError('monotone_tol must be finite and nonnegative')
    if np.any(losses < 0.0) or np.any(losses > bound):
        raise ValueError('cluster losses must lie in [0, bound]')
    n = losses.shape[0]
    if losses.shape[1] > 1 and np.any(np.diff(losses, axis=1) > monotone_tol):
        return {'status': 'non_monotone', 'margin': None, 'empirical_risk': None, 'risk_bound': None, 'n_clusters': n}
    rhat = losses.mean(axis=0)
    risk_bounds = n / (n + 1.0) * rhat + bound / (n + 1.0)
    passing = np.flatnonzero(risk_bounds <= alpha)
    if not passing.size:
        return {'status': 'unresolved', 'margin': None, 'empirical_risk': None, 'risk_bound': float(np.min(risk_bounds)), 'n_clusters': n}
    idx = int(passing[0])
    return {'status': 'calibrated', 'margin': float(grid[idx]), 'empirical_risk': float(rhat[idx]), 'risk_bound': float(risk_bounds[idx]), 'n_clusters': n}

def learn_then_test_margin(calib_loss_table, margins, *, alpha=0.05, delta=None, bound=1.0):
    losses = np.asarray(calib_loss_table, dtype=float)
    grid = np.asarray(margins, dtype=float)
    if losses.ndim != 2 or losses.shape[0] < 1 or losses.shape[1] < 1 or (grid.ndim != 1) or (grid.shape[0] != losses.shape[1]) or (not np.isfinite(losses).all()) or (not np.isfinite(grid).all()):
        raise ValueError('expected finite 2D cluster loss table and matching 1D margin grid')
    if np.any(np.diff(grid) < 0.0):
        raise ValueError('margins must be ordered non-decreasing')
    eff_delta = alpha if delta is None else delta
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0 or (not np.isfinite(eff_delta)) or (not 0.0 < eff_delta < 1.0) or (not np.isfinite(bound)) or (bound <= 0.0):
        raise ValueError('expected 0 < alpha, delta < 1 and positive finite loss bound')
    if np.any(losses < 0.0) or np.any(losses > bound):
        raise ValueError('cluster losses must lie in [0, bound]')
    n = losses.shape[0]
    rhat = losses.mean(axis=0)
    is_binary = bool(np.all(np.isclose(losses, 0.0, atol=1e-12) | np.isclose(losses, bound, atol=1e-12)))
    if is_binary:
        bound_method = 'clopper_pearson'
        risk_bounds = np.array([bound * clopper_pearson_upper(int(np.sum(losses[:, j] > 0.5 * bound)), n, alpha=eff_delta) for j in range(len(grid))], dtype=float)
    else:
        bound_method = 'hoeffding'
        radius = bound * math.sqrt(math.log(1.0 / eff_delta) / (2.0 * n))
        risk_bounds = np.minimum(bound, rhat + radius)
    chosen = None
    for j in range(len(grid) - 1, -1, -1):
        if risk_bounds[j] <= alpha:
            chosen = j
        else:
            break
    if chosen is None:
        return {'status': 'unresolved', 'margin': None, 'empirical_risk': None, 'risk_bound': float(risk_bounds[-1]), 'bound_method': bound_method, 'alpha': float(alpha), 'delta': float(eff_delta), 'n_clusters': n}
    return {'status': 'calibrated', 'margin': float(grid[chosen]), 'empirical_risk': float(rhat[chosen]), 'risk_bound': float(risk_bounds[chosen]), 'bound_method': bound_method, 'alpha': float(alpha), 'delta': float(eff_delta), 'n_clusters': n}

def optimism_margin_quantile(cluster_max_errors, *, alpha=0.05):
    errors = np.asarray(cluster_max_errors, dtype=float)
    if errors.ndim != 1 or not errors.size or (not np.isfinite(errors).all()):
        raise ValueError('expected a nonempty 1D vector of finite cluster errors')
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError('expected 0 < alpha < 1')
    n = len(errors)
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return {'status': 'unresolved', 'margin': None, 'rank': rank, 'n_clusters': n}
    ordered = np.sort(errors)
    return {'status': 'calibrated', 'margin': float(ordered[rank - 1]), 'rank': rank, 'n_clusters': n}

def clopper_pearson_upper(events, trials, *, alpha=0.05) -> float:
    k = operator.index(events)
    n = operator.index(trials)
    if n < 1 or not 0 <= k <= n:
        raise ValueError('expected integer 0 <= events <= trials with trials >= 1')
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError('expected 0 < alpha < 1')
    if k == n:
        return 1.0
    return float(stats.beta.ppf(1.0 - alpha, k + 1, n - k))

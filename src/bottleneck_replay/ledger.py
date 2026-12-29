from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp

def rejection_vector(values):
    rates = np.asarray(values, dtype=np.float64)
    if rates.ndim != 1 or not rates.size or (not np.all((rates >= 0) & (rates <= 1))):
        raise ValueError('Expected a nonempty vector of finite rejection probabilities in [0, 1]')
    return rates

@dataclass(frozen=True)
class RejectionLedger:
    edges: int
    total_rejection: float
    barrier: float
    balanced_barrier: float
    imbalance: float | None
    round_trip_rate: float

def rejection_ledger(rejection) -> RejectionLedger:
    rates = rejection_vector(rejection)
    acceptance = 1.0 - rates
    total = float(np.sum(rates))
    mean_acceptance = float(np.mean(acceptance))
    if mean_acceptance == 0.0:
        return RejectionLedger(len(rates), total, np.inf, np.inf, None, 0.0)
    balanced = total / mean_acceptance
    if np.any(acceptance == 0.0):
        return RejectionLedger(len(rates), total, np.inf, balanced, np.inf, 0.0)
    barrier = float(np.sum(rates / acceptance))
    imbalance = float(np.sum((acceptance - mean_acceptance) ** 2 / acceptance) / mean_acceptance ** 2)
    return RejectionLedger(len(rates), total, barrier, balanced, imbalance, 0.5 / (1.0 + barrier))

def rejection_change(before, after) -> dict[str, float]:
    first, last = (rejection_ledger(before), rejection_ledger(after))
    if first.edges != last.edges or not np.isfinite([first.barrier, last.barrier]).all():
        raise ValueError('A finite barrier decomposition requires comparable communicating ladders')
    return {'total_change': last.barrier - first.barrier, 'barrier_term': last.balanced_barrier - first.balanced_barrier, 'imbalance_term': last.imbalance - first.imbalance}

def scheduling_gain(original, tuned) -> dict[str, float]:
    change = rejection_change(original, tuned)
    first, last = (rejection_ledger(original), rejection_ledger(tuned))
    return {'predicted_gain': first.imbalance, 'realized_ledger_gain': -change['total_change'], 'residual_imbalance': last.imbalance, 'balanced_barrier_drift': change['barrier_term'], 'total_rejection_drift': last.total_rejection - first.total_rejection}

def log_ele_quantities(log_mean_acceptance):
    ell = np.asarray(log_mean_acceptance, dtype=np.float64)
    if ell.ndim != 1 or not ell.size or np.isnan(ell).any() or np.any(ell > 0.0):
        raise ValueError('Expected a nonempty 1D vector of nonpositive log mean acceptances')
    rejection = -np.expm1(ell)
    total_rejection = float(np.sum(rejection))
    edges = len(ell)
    if np.all(np.isneginf(ell)):
        log_mean_all = -np.inf
    else:
        log_mean_all = float(min(logsumexp(ell) - np.log(edges), 0.0))
    if np.any(np.isneginf(ell)):
        log_one_plus_b = np.inf
    else:
        positive = rejection > 0.0
        if np.any(positive):
            log_one_plus_b = float(logsumexp(np.r_[0.0, np.log(rejection[positive]) - ell[positive]]))
        else:
            log_one_plus_b = 0.0
    if np.isneginf(log_mean_all):
        log_one_plus_f = np.inf
    elif total_rejection == 0.0:
        log_one_plus_f = 0.0
    else:
        log_one_plus_f = float(np.logaddexp(log_mean_all, np.log(total_rejection)) - log_mean_all)
    return (rejection, total_rejection, log_mean_all, log_one_plus_b, log_one_plus_f)

@dataclass(frozen=True)
class Stage1Scores:
    z_current: float
    z_tuned: float
    mean_acceptance: float
    min_log_acceptance: float
    total_rejection: float

def stage1_scores(log_mean_acceptance, *, cost_current: float, cost_tuned: float, log_eta_star: float) -> Stage1Scores:
    if not np.isfinite(cost_current) or cost_current <= 0.0:
        raise ValueError('cost_current must be finite and positive')
    if not np.isfinite(cost_tuned) or cost_tuned <= 0.0:
        raise ValueError('cost_tuned must be finite and positive')
    if not np.isfinite(log_eta_star):
        raise ValueError('log_eta_star must be finite')
    ell = np.asarray(log_mean_acceptance, dtype=np.float64)
    _, total_rejection, log_mean_all, log_one_plus_b, log_one_plus_f = log_ele_quantities(ell)
    z_current = -np.inf if np.isinf(log_one_plus_b) else float(-(np.log(2.0) + log_one_plus_b + np.log(cost_current) + log_eta_star))
    z_tuned = -np.inf if np.isinf(log_one_plus_f) else float(-(np.log(2.0) + log_one_plus_f + np.log(cost_tuned) + log_eta_star))
    mean_acceptance = 0.0 if np.isneginf(log_mean_all) else float(np.exp(log_mean_all))
    return Stage1Scores(z_current=z_current, z_tuned=z_tuned, mean_acceptance=mean_acceptance, min_log_acceptance=float(np.min(ell)), total_rejection=total_rejection)
_UNIT_TOL = 1e-12

@dataclass(frozen=True)
class AcceptanceBlocks:
    covariance: np.ndarray | None = None
    single_block_edges: np.ndarray | None = None
    single_block_mean: bool | None = None

    @classmethod
    def from_shares(cls, log_means, covariance, shares):
        if shares is None:
            return cls(covariance)
        single_edges = shares.max(axis=0) >= 1.0 - _UNIT_TOL
        log_means = np.asarray(log_means, dtype=np.float64)
        peak = np.max(log_means)
        single_mean = None
        if np.isfinite(peak):
            weights = np.exp(log_means - peak)
            weights /= weights.sum()
            single_mean = bool(np.max(shares @ weights) >= 1.0 - _UNIT_TOL)
        return cls(covariance, single_edges, single_mean)

    def has_single_block_edge(self, selected=None) -> bool | None:
        if selected is not None and (not np.any(selected)):
            return False
        if self.single_block_edges is None:
            return None
        edges = self.single_block_edges if selected is None else self.single_block_edges[selected]
        return bool(np.any(edges))

def ele_log_rate_se(log_mean_acceptance, *, blocks=None, rel_cov=None, r_cov=None) -> tuple[float | None, float | None]:
    if sum((arg is not None for arg in (blocks, rel_cov, r_cov))) > 1:
        raise ValueError('specify at most one of blocks, rel_cov or r_cov')
    if blocks is not None:
        rel_cov = blocks.covariance
    if rel_cov is None and r_cov is None:
        return (None, None)
    ell = np.asarray(log_mean_acceptance, dtype=np.float64)
    _, _, log_mean_all, log_one_plus_b, log_one_plus_f = log_ele_quantities(ell)
    edges = len(ell)
    cov = np.asarray(rel_cov if rel_cov is not None else r_cov, dtype=np.float64)
    if cov.ndim != 2 or cov.shape != (edges, edges) or (not np.isfinite(cov).all()):
        raise ValueError(f'expected finite ({edges}, {edges}) joint covariance matrix')
    if not np.allclose(cov, cov.T, atol=1e-10) or np.any(np.diag(cov) < -1e-15):
        raise ValueError('covariance matrix must be symmetric with nonnegative diagonal')
    se_b: float | None
    se_f: float | None
    if rel_cov is not None:
        if np.isinf(log_one_plus_b) or np.any(np.isneginf(ell)) or np.any(np.diag(cov) >= 1.0 - _UNIT_TOL) or (blocks is not None and blocks.has_single_block_edge()):
            se_b = None
        else:
            w_b = np.exp(-log_one_plus_b - ell)
            var_b = float(w_b @ cov @ w_b)
            se_b = float(np.sqrt(max(0.0, var_b))) if np.isfinite(var_b) else None
        if np.isinf(log_one_plus_f) or np.isneginf(log_mean_all) or (blocks is not None and blocks.single_block_mean):
            se_f = None
        else:
            finite = np.isfinite(ell)
            v = np.zeros(edges, dtype=np.float64)
            v[finite] = np.exp(ell[finite] - log_mean_all) / edges
            rel_var_mean = float(v @ cov @ v)
            if rel_var_mean >= 1.0 - _UNIT_TOL:
                se_f = None
            else:
                w_f = np.zeros(edges, dtype=np.float64)
                w_f[finite] = np.exp(-log_one_plus_f + ell[finite] - 2.0 * log_mean_all)
                var_f = float(w_f @ cov @ w_f)
                se_f = float(np.sqrt(max(0.0, var_f))) if np.isfinite(var_f) else None
        return (se_b, se_f)
    if np.isinf(log_one_plus_b) or np.any(np.isneginf(ell)):
        se_b = None
    else:
        log_g_b = -log_one_plus_b - 2.0 * ell
        if np.any(log_g_b > 350.0):
            se_b = None
        else:
            g_b = np.exp(log_g_b)
            var_b = float(g_b @ cov @ g_b)
            se_b = float(np.sqrt(max(0.0, var_b))) if np.isfinite(var_b) else None
    if np.isinf(log_one_plus_f) or np.isneginf(log_mean_all):
        se_f = None
    else:
        log_g_f = -log_one_plus_f - 2.0 * log_mean_all
        if log_g_f > 350.0:
            se_f = None
        else:
            scale_f = float(np.exp(log_g_f))
            var_f = scale_f ** 2 * max(0.0, float(np.sum(cov)))
            se_f = float(np.sqrt(var_f)) if np.isfinite(var_f) else None
    return (se_b, se_f)

@dataclass(frozen=True)
class GateCalibration:
    margin: float | None = None
    upper_margin: float | None = None
    log_kappa_gate: float = float(-np.log(1.1))
    min_mean_acceptance: float = 1e-06
    min_edge_log_acceptance: float = -np.inf
    max_score_se: float | None = None
    se_multiplier: float = 0.0
    allow_missing_se: bool = False

    def __post_init__(self):
        if self.margin is not None and (not np.isfinite(self.margin)):
            raise ValueError('margin must be finite or None')
        if self.upper_margin is not None and (np.isnan(self.upper_margin) or np.isneginf(self.upper_margin)):
            raise ValueError('upper_margin must be finite, +inf, or None')
        if self.margin is not None and self.upper_margin is not None and np.isfinite(self.upper_margin):
            if self.margin + self.upper_margin < 0.0:
                raise ValueError('margin + upper_margin must be nonnegative')
        if not np.isfinite(self.log_kappa_gate):
            raise ValueError('log_kappa_gate must be finite')
        if not np.isfinite(self.min_mean_acceptance) or not 0.0 <= self.min_mean_acceptance < 1.0:
            raise ValueError('min_mean_acceptance must lie in [0, 1)')
        if np.isnan(self.min_edge_log_acceptance) or self.min_edge_log_acceptance > 0.0:
            raise ValueError('min_edge_log_acceptance must be <= 0 (or -inf)')
        if self.max_score_se is not None and (not np.isfinite(self.max_score_se) or self.max_score_se < 0.0):
            raise ValueError('max_score_se must be finite and nonnegative or None')
        if not np.isfinite(self.se_multiplier) or self.se_multiplier < 0.0:
            raise ValueError('se_multiplier must be finite and nonnegative')
        if type(self.allow_missing_se) is not bool:
            raise ValueError('allow_missing_se must be a boolean')

@dataclass(frozen=True)
class GateDecision:
    status: str
    score: float
    lower_bound: float | None
    upper_bound: float | None = None

    def __post_init__(self):
        if self.status not in ('skip', 'replay_below_threshold', 'replay_unresolved'):
            raise ValueError(f'unknown gate decision status {self.status!r}')

    @property
    def should_skip(self) -> bool:
        return self.status == 'skip'

def decide_gate(score: float, *, calibration: GateCalibration | None, mean_acceptance: float, min_log_acceptance: float, score_se: float | None=None, single_block: bool | None=False) -> GateDecision:
    if single_block or np.isnan(score):
        return GateDecision('replay_unresolved', float(score), None, None)
    if calibration is None or calibration.margin is None:
        return GateDecision('replay_unresolved', float(score), None, None)
    if not np.isfinite(mean_acceptance) or mean_acceptance <= calibration.min_mean_acceptance:
        return GateDecision('replay_unresolved', float(score), None, None)
    if np.isnan(min_log_acceptance) or min_log_acceptance < calibration.min_edge_log_acceptance:
        return GateDecision('replay_unresolved', float(score), None, None)
    if score_se is None:
        if not calibration.allow_missing_se or calibration.max_score_se is not None or calibration.se_multiplier > 0.0:
            return GateDecision('replay_unresolved', float(score), None, None)
    elif not np.isfinite(score_se) or score_se < 0.0 or (calibration.max_score_se is not None and score_se > calibration.max_score_se):
        return GateDecision('replay_unresolved', float(score), None, None)
    has_finite_upper = calibration.upper_margin is not None and np.isfinite(calibration.upper_margin)
    if np.isneginf(score):
        if has_finite_upper:
            return GateDecision('replay_below_threshold', -np.inf, -np.inf, -np.inf)
        return GateDecision('replay_unresolved', -np.inf, -np.inf, None)
    if not np.isfinite(score):
        return GateDecision('replay_unresolved', float(score), None, None)
    penalty = calibration.se_multiplier * (0.0 if score_se is None else float(score_se))
    lower_bound = float(score - calibration.margin - penalty)
    upper_bound = float(score + calibration.upper_margin + penalty) if has_finite_upper else None
    if lower_bound >= calibration.log_kappa_gate:
        return GateDecision('skip', float(score), lower_bound, upper_bound)
    if upper_bound is not None and upper_bound < calibration.log_kappa_gate:
        return GateDecision('replay_below_threshold', float(score), lower_bound, upper_bound)
    return GateDecision('replay_unresolved', float(score), lower_bound, upper_bound)

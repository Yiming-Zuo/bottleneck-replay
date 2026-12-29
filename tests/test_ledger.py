import numpy as np
import pytest
from bottleneck_replay.ledger import GateCalibration, decide_gate, ele_log_rate_se, log_ele_quantities, rejection_change, rejection_ledger, scheduling_gain, stage1_scores

def test_paper_example_masks_positive_transfer():
    baseline = [0.3] * 10
    concentrated = [0.23] * 9 + [0.8]
    first, last = (rejection_ledger(baseline), rejection_ledger(concentrated))
    delta = rejection_change(baseline, concentrated)
    assert first.round_trip_rate == pytest.approx(0.09459, abs=5e-06)
    assert last.round_trip_rate / first.round_trip_rate == pytest.approx(0.688, abs=0.001)
    assert delta['barrier_term'] == pytest.approx(-0.26, abs=0.001)
    assert delta['imbalance_term'] == pytest.approx(2.663, abs=0.001)
    assert delta['total_change'] == pytest.approx(delta['barrier_term'] + delta['imbalance_term'])

def test_finite_ladder_decomposition_keeps_drift_and_residual_separate():
    result = scheduling_gain([0.7, 0.1, 0.1], [0.29, 0.3, 0.35])
    assert result['balanced_barrier_drift'] > 0
    assert result['residual_imbalance'] > 0
    assert result['realized_ledger_gain'] == pytest.approx(result['predicted_gain'] - result['residual_imbalance'] - result['balanced_barrier_drift'])

def test_closed_edges_are_not_regularized_into_finite_communication():
    assert rejection_ledger([0.0, 0.0]).round_trip_rate == 0.5
    blocked = rejection_ledger([0.2, 1.0])
    assert blocked.round_trip_rate == 0 and np.isinf(blocked.barrier)
    assert np.isinf(blocked.imbalance)
    assert rejection_ledger([1.0, 1.0]).imbalance is None
    with pytest.raises(ValueError):
        rejection_change([1.0, 1.0], [1.0, 1.0])
    for bad in [[], [0.2, np.nan], [-0.01], [1.01], [[0.5]]]:
        with pytest.raises(ValueError):
            rejection_ledger(bad)

def test_stage1_scores_distinguish_single_blocked_edge_from_all_blocked():
    base_logs = np.log(np.full(10, 0.7))
    _, _, _, log_1_plus_b0, _ = log_ele_quantities(base_logs)
    log_eta_star = -(np.log(2.0) + log_1_plus_b0)
    unchanged = stage1_scores(base_logs, cost_current=1.0, cost_tuned=1.0, log_eta_star=log_eta_star)
    assert unchanged.z_current == pytest.approx(0.0)
    assert unchanged.z_tuned == pytest.approx(0.0)
    mixed_logs = np.r_[np.log(np.full(9, 0.8)), -np.inf]
    scores = stage1_scores(mixed_logs, cost_current=1.0, cost_tuned=1.0, log_eta_star=log_eta_star)
    assert np.isneginf(scores.z_current)
    assert np.isfinite(scores.z_tuned) and scores.z_tuned > 0.0
    cal_one = GateCalibration(margin=0.02, allow_missing_se=True)
    cal_two = GateCalibration(margin=0.02, upper_margin=0.02, allow_missing_se=True)
    dec_p_one = decide_gate(scores.z_current, calibration=cal_one, mean_acceptance=scores.mean_acceptance, min_log_acceptance=scores.min_log_acceptance)
    dec_p_two = decide_gate(scores.z_current, calibration=cal_two, mean_acceptance=scores.mean_acceptance, min_log_acceptance=scores.min_log_acceptance)
    dec_t = decide_gate(scores.z_tuned, calibration=cal_one, mean_acceptance=scores.mean_acceptance, min_log_acceptance=scores.min_log_acceptance)
    assert dec_p_one.status == 'replay_unresolved' and (not dec_p_one.should_skip)
    assert dec_p_two.status == 'replay_below_threshold' and (not dec_p_two.should_skip)
    assert dec_t.status == 'skip' and dec_t.should_skip
    tiny_logs = np.array([-1000.0, np.log(0.7)])
    tiny = stage1_scores(tiny_logs, cost_current=1.0, cost_tuned=1.0, log_eta_star=-2.0)
    assert np.isfinite(tiny.z_current) and np.isfinite(tiny.z_tuned)
    all_blocked = stage1_scores([-np.inf, -np.inf], cost_current=1.0, cost_tuned=1.0, log_eta_star=-2.0)
    assert np.isneginf(all_blocked.z_current) and np.isneginf(all_blocked.z_tuned)
    assert decide_gate(all_blocked.z_tuned, calibration=cal_two, mean_acceptance=all_blocked.mean_acceptance, min_log_acceptance=all_blocked.min_log_acceptance).status == 'replay_unresolved'
    assert decide_gate(0.0, calibration=None, mean_acceptance=0.7, min_log_acceptance=-0.3).status == 'replay_unresolved'
    assert decide_gate(0.0, calibration=GateCalibration(margin=0.05, max_score_se=0.1), mean_acceptance=0.7, min_log_acceptance=-0.3, score_se=0.2).status == 'replay_unresolved'

def test_decide_gate_three_states_separates_unresolved_from_below_threshold():
    thr = float(-np.log(1.1))
    cal_two = GateCalibration(margin=0.15, upper_margin=0.15, log_kappa_gate=thr, allow_missing_se=True)
    straddle = decide_gate(0.0, calibration=cal_two, mean_acceptance=0.7, min_log_acceptance=-0.3)
    assert straddle.status == 'replay_unresolved' and (not straddle.should_skip)
    assert straddle.lower_bound == pytest.approx(-0.15)
    assert straddle.upper_bound == pytest.approx(0.15)
    below = decide_gate(-0.3, calibration=cal_two, mean_acceptance=0.7, min_log_acceptance=-0.3)
    assert below.status == 'replay_below_threshold' and (not below.should_skip)
    assert below.lower_bound == pytest.approx(-0.45)
    assert below.upper_bound == pytest.approx(-0.15)
    safe = decide_gate(0.2, calibration=cal_two, mean_acceptance=0.7, min_log_acceptance=-0.3)
    assert safe.status == 'skip' and safe.should_skip
    for cal_one in (GateCalibration(margin=0.15, log_kappa_gate=thr, allow_missing_se=True), GateCalibration(margin=0.15, upper_margin=np.inf, log_kappa_gate=thr, allow_missing_se=True)):
        assert decide_gate(0.2, calibration=cal_one, mean_acceptance=0.7, min_log_acceptance=-0.3).status == 'skip'
        dec_fin = decide_gate(-0.3, calibration=cal_one, mean_acceptance=0.7, min_log_acceptance=-0.3)
        assert dec_fin.status == 'replay_unresolved' and dec_fin.upper_bound is None
        dec_inf = decide_gate(-np.inf, calibration=cal_one, mean_acceptance=0.7, min_log_acceptance=-0.3)
        assert dec_inf.status == 'replay_unresolved' and dec_inf.upper_bound is None

def test_unidentifiable_uncertainty_keeps_a_positive_gate_score_unresolved():
    ell = np.full(2, -np.log(8.0))
    score = stage1_scores(ell, cost_current=1, cost_tuned=1, log_eta_star=-np.log(60.0))
    errors = ele_log_rate_se(ell, rel_cov=np.ones((2, 2)))
    assert errors == (None, None)
    domain = dict(mean_acceptance=score.mean_acceptance, min_log_acceptance=score.min_log_acceptance)
    for z, se in zip((score.z_current, score.z_tuned), errors):
        assert z == pytest.approx(np.log(2.0))
        decision = decide_gate(z, score_se=se, calibration=GateCalibration(margin=0.15), **domain)
        assert decision.status == 'replay_unresolved' and decision.lower_bound is None
        for settings in ({'max_score_se': 0.2}, {'se_multiplier': 1.0}):
            cal = GateCalibration(margin=0.15, allow_missing_se=True, **settings)
            assert decide_gate(z, score_se=se, calibration=cal, **domain).status == 'replay_unresolved'
    cal = GateCalibration(margin=0.15, allow_missing_se=True)
    assert decide_gate(score.z_tuned, score_se=None, calibration=cal, **domain).should_skip
    for invalid in (-0.1, np.nan, np.inf):
        assert decide_gate(score.z_tuned, score_se=invalid, calibration=cal, **domain).status == 'replay_unresolved'

def test_ele_log_rate_se_matches_finite_difference_and_survives_extreme_rejection():
    r = np.array([0.2, 0.45, 0.3, 0.65])
    alpha = 1.0 - r
    ell = np.log1p(-r)
    a = np.array([[0.04, 0.01, -0.01, 0.0], [0.01, 0.05, 0.02, -0.01], [-0.01, 0.02, 0.03, 0.01], [0.0, -0.01, 0.01, 0.06]])
    cov = a @ a.T * 0.01
    rel_cov = cov / np.outer(alpha, alpha)
    se_b, se_f = ele_log_rate_se(ell, r_cov=cov)
    rel_b, rel_f = ele_log_rate_se(ell, rel_cov=rel_cov)
    eps = 1e-07
    gb_num = np.zeros(len(r))
    gf_num = np.zeros(len(r))
    for i in range(len(r)):
        rp, rm = (r.copy(), r.copy())
        rp[i] += eps
        rm[i] -= eps
        _, _, _, bp, fp = log_ele_quantities(np.log1p(-rp))
        _, _, _, bm, fm = log_ele_quantities(np.log1p(-rm))
        gb_num[i] = (bp - bm) / (2 * eps)
        gf_num[i] = (fp - fm) / (2 * eps)
    expected_b = float(np.sqrt(gb_num @ cov @ gb_num))
    expected_f = float(np.sqrt(gf_num @ cov @ gf_num))
    assert se_b == pytest.approx(expected_b, rel=1e-06)
    assert se_f == pytest.approx(expected_f, rel=1e-06)
    assert rel_b == pytest.approx(expected_b, rel=1e-06)
    assert rel_f == pytest.approx(expected_f, rel=1e-06)
    expected_extreme = float(np.tanh(1.0) / np.sqrt(7.0))
    extreme_rel_cov = np.diag([np.tanh(1.0) ** 2 / 7.0, 0.0])
    for base_log in (-40.0, -400.0):
        ell_ext = np.array([base_log + np.log((1.0 + np.exp(-2.0)) / 2.0), np.log(0.7)])
        se_ext_b, se_ext_f = ele_log_rate_se(ell_ext, rel_cov=extreme_rel_cov)
        assert se_ext_b == pytest.approx(expected_extreme, rel=1e-06)
        assert se_ext_f == pytest.approx(0.0, abs=1e-12)
    spike_cov = np.diag([1.0, 0.01])
    spike_b, spike_f = ele_log_rate_se(np.array([-40.0, np.log(0.7)]), rel_cov=spike_cov)
    assert spike_b is None and spike_f is not None and np.isfinite(spike_f)
    blocked_b, blocked_f = ele_log_rate_se(np.array([np.log(0.8), np.log(0.7), -np.inf, np.log(0.9)]), r_cov=cov)
    assert blocked_b is None and blocked_f is not None and np.isfinite(blocked_f)

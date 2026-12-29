from itertools import combinations
import numpy as np
import pytest
from bottleneck_replay.analysis import LocalCell, Production, local_interaction, tuning_recovery
from bottleneck_replay.inference import CalibrationCell, calibration_summary, clopper_pearson_upper, conformal_risk_margin, deming_by_base, holm_family, learn_then_test_margin, leave_one_molecule_errors, log_calibration, noninferior, optimism_margin_quantile

def test_calibration_log_errors_and_population_weighted_rms():
    actual, change = log_calibration(0.3, 0.15, 0.1, 0.05)
    assert actual == pytest.approx(np.log(2))
    assert change == pytest.approx(0)
    assert log_calibration(0.3, 0, 0.1, 0) == (None, None)
    rows = [CalibrationCell(base, arrival, task, prob, sampled, error) for base in ('a', 'b') for arrival, task, prob, sampled, error in [(1, 'X', 1, True, 2), (2, 'X', 0.25, True, 1), (2, 'Y', 0.75, False, None)]]
    result = calibration_summary(rows, draws=50)
    assert result['rms'] == result['upper'] == pytest.approx(np.sqrt(3))
    assert result['sampled'] == 4 and result['planned'] == 6
    rows[0] = CalibrationCell('a', 1, 'X', 1, True, None)
    assert calibration_summary(rows)['status'] == 'unidentified_log_error'

def test_deming_line_ratio_orientation_and_whole_base_resampling():
    blocks = {base: ([0.1, 0.2, 0.3], np.array([0.1, 0.2, 0.3]) * 0.7 + 0.02 + offset) for base, offset in [('a', -0.01), ('b', 0), ('c', 0.01)]}
    fit = deming_by_base(blocks, error_variance_ratio=3, seed=5, draws=200)
    xy = np.concatenate([np.column_stack(pair) for pair in blocks.values()])
    sx, sy = xy.var(axis=0)
    sxy = np.cov(xy.T, bias=True)[0, 1]
    expected = (sy - 3 * sx + np.sqrt((sy - 3 * sx) ** 2 + 12 * sxy ** 2)) / (2 * sxy)
    assert fit['slope'] == pytest.approx(expected)
    assert fit['slope_interval'][0] == pytest.approx(0.7)
    assert fit['intercept_interval'][0] <= 0.02 <= fit['intercept_interval'][1]
    assert deming_by_base({'one': blocks['a']}, error_variance_ratio=3)['slope_interval'] is None
    assert deming_by_base({'one': ([], [])}, error_variance_ratio=3)['status'] == 'missing_base'
    vertical = deming_by_base({'a': ([0.2, 0.2], [0.1, 0.3])}, error_variance_ratio=1)
    assert vertical['slope'] is None
    result = deming_by_base({'a': ([0], [0.1]), 'b': ([0.2], [0.3])}, error_variance_ratio=1, draws=30)
    assert result['slope_interval'] is None and result['undefined_draws'] > 0

def test_molecule_fold_excludes_all_incident_pairs_in_both_orientations():
    pairs = list(combinations(['A', 'B', 'C', 'D', 'E'], 2)) + [('C', 'A')]
    x = np.arange(len(pairs), dtype=float)
    signal = x * 0.3 + 1
    folds = leave_one_molecule_errors(pairs, signal, {'local': x, 'global': np.ones_like(x)})
    for molecule, fold in folds.items():
        assert all((molecule not in pairs[i] for i in fold['train_indices']))
        assert all((molecule in pairs[i] for i in fold['test_indices']))
        assert fold['models']['local']['rmse'] < 1e-10
        assert fold['models']['global']['rmse'] is None
    a_test = folds['A']['test_indices']
    shifted = signal.copy()
    shifted[a_test] += 500
    new = leave_one_molecule_errors(pairs, shifted, {'local': x})['A']
    np.testing.assert_allclose(new['models']['local']['errors'], -500.0)

def test_holm_preserves_missing_slots_and_adjusted_noninferiority():
    pytest.importorskip('statsmodels.api', minversion='0.14.6')
    result = holm_family({'old1': 0.02, 'old2': 0.03, 'old3': None})
    assert result['old1'] == {'reject': False, 'adjusted_p': 0.06}
    assert result['old3'] == {'reject': None, 'adjusted_p': None}
    assert noninferior(1 / 1.1, margin=1 / 1.1) == 'established'
    assert noninferior(0.85, margin=1 / 1.1) == 'not_established'
    assert noninferior(None, margin=1 / 1.1) == 'unresolved'

def test_finite_ladder_log_gain_and_scaled_interaction():
    before, after = ([0.1, 0.8], [0.5, 0.5])
    p0, p1 = (Production(3, 120, 300), Production(8, 120, 450))
    r = tuning_recovery(before, after, p0, p1, no_update=([0.2, 0.2], p1))
    assert r['heldout_log_gain_per_potential'] == pytest.approx(np.log(p1.per_potential / p0.per_potential))
    assert r['remaining_log_observed'] == 0
    inp = {(m, s): LocalCell('snap', before if m == 0 else after, Production(2 + m * s, 80, 300)) for m in (0, 1) for s in (0, 1)}
    result = local_interaction(inp, reference_rejection=[0.5, 0.5])
    assert result['scaled_heldout_error'] == pytest.approx(result['heldout_minus_prediction'] / 3)

def test_conformal_risk_margin_quantile_and_clopper_pearson_bounds():
    assert clopper_pearson_upper(0, 6, alpha=0.05) == pytest.approx(1 - 0.05 ** (1 / 6))
    assert clopper_pearson_upper(0, 12, alpha=0.05) == pytest.approx(1 - 0.05 ** (1 / 12))
    assert clopper_pearson_upper(6, 6, alpha=0.05) == 1.0
    assert optimism_margin_quantile(np.linspace(0.0, 0.1, 10), alpha=0.05)['status'] == 'unresolved'
    q_ok = optimism_margin_quantile(np.arange(19, dtype=float) / 100.0, alpha=0.05)
    assert q_ok['status'] == 'calibrated' and q_ok['margin'] == pytest.approx(0.18)
    margins = [0.05, 0.1, 0.2]
    losses = np.zeros((25, 3))
    losses[:5, 0] = 1.0
    losses[:1, 1] = 1.0
    cal = conformal_risk_margin(losses, margins, alpha=0.1, bound=1.0)
    assert cal['status'] == 'calibrated' and cal['margin'] == pytest.approx(0.1)
    assert conformal_risk_margin(losses, margins, alpha=0.02, bound=1.0)['status'] == 'unresolved'
    non_monotone = np.zeros((35, 3))
    non_monotone[:15, 1] = 1.0
    crc_nm = conformal_risk_margin(non_monotone, margins, alpha=0.1, bound=1.0)
    assert crc_nm['status'] == 'non_monotone' and crc_nm['margin'] is None
    ltt_nm = learn_then_test_margin(non_monotone, margins, alpha=0.1, bound=1.0)
    assert ltt_nm['status'] == 'calibrated'
    assert ltt_nm['bound_method'] == 'clopper_pearson'
    assert ltt_nm['margin'] == pytest.approx(0.2)
    assert ltt_nm['risk_bound'] == pytest.approx(clopper_pearson_upper(0, 35, alpha=0.1))
    cont = np.zeros((80, 3))
    cont[:, 0] = 0.01
    cont[:, 1] = 0.25
    cont[:, 2] = 0.02
    ltt_cont = learn_then_test_margin(cont, margins, alpha=0.2, bound=1.0)
    assert ltt_cont['status'] == 'calibrated'
    assert ltt_cont['bound_method'] == 'hoeffding'
    assert ltt_cont['margin'] == pytest.approx(0.2)
    assert learn_then_test_margin(np.ones((20, 3)) * 0.5, margins, alpha=0.1, bound=1.0)['status'] == 'unresolved'
    zeros_29 = np.zeros((29, 3))
    ltt_sep = learn_then_test_margin(zeros_29, margins, alpha=0.1, delta=0.05, bound=1.0)
    assert ltt_sep['status'] == 'calibrated' and ltt_sep['alpha'] == 0.1 and (ltt_sep['delta'] == 0.05)
    assert ltt_sep['margin'] == pytest.approx(0.05) and ltt_sep['risk_bound'] < 0.1
    assert learn_then_test_margin(zeros_29, margins, alpha=0.05, delta=0.05, bound=1.0)['status'] == 'unresolved'

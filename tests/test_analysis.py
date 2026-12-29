import numpy as np
import pytest
from bottleneck_replay.analysis import LocalCell, Production, avoidable_miss_summary, bottleneck_attribution, calibration_residual, classify_avoidable_miss, discordance_events, fit_count_gee, interval_decision, local_interaction, order_balanced_summary, precision_cost, restoration_summary, selection_agreement, tuning_recovery
from bottleneck_replay.ledger import rejection_ledger

def test_zero_trips_count_and_exposure_survive():
    zero = Production(0, 60, 840)
    assert zero.per_step == zero.per_potential == 0
    assert zero.inferred_barrier is None
    assert calibration_residual([0.5], zero) == 0.25
    positive = Production(15, 60, 840)
    assert positive.per_step == 0.25
    assert positive.per_potential == 15 / 840
    assert positive.inferred_barrier == 1
    assert tuning_recovery([0.5], [0.2], zero, positive)['heldout_gain'] is None
    with pytest.raises(ValueError):
        Production(0, 100, 0)

def test_signed_enrichment_does_not_imply_positive_enrichment():
    before = [0.5] * 4
    after = [0.52, 0.6, 0.2, 0.5]
    result = bottleneck_attribution(before, after, [0])
    assert result['signed_enrichment'] > 0 > result['positive_enrichment']
    expected = rejection_ledger(after).balanced_barrier - rejection_ledger(before).balanced_barrier
    assert result['signed_barrier_by_edge'].sum() == pytest.approx(expected)
    assert result['improvement_outside'] == pytest.approx(0.3)
    assert bottleneck_attribution(before, before, [1])['positive_share'] is None
    with pytest.raises(ValueError):
        bottleneck_attribution(before, after, [0, 0])

def test_independent_measurement_of_local_interaction_and_four_cell_identity():
    rates = [[0.1, 0.8], [0.5, 0.5], [0.2, 0.5], [0.37, 0.37]]
    counts = [9, 16, 12, 20]
    keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
    cells = {key: LocalCell('base-17/arrival-3', r, Production(c, 100, 1300)) for key, r, c in zip(keys, rates, counts)}
    result = local_interaction(cells)
    assert result['ledger_interaction'] == pytest.approx(result['prediction'] + result['finite_correction'])
    assert result['heldout_interaction'] == pytest.approx(50 / 9 - 50 / 16 - 50 / 12 + 50 / 20)
    cells[0, 0] = LocalCell('diverged', rates[0], Production(0, 100, 1300))
    with pytest.raises(ValueError, match='snapshot'):
        local_interaction(cells)
    cells[0, 0] = LocalCell('base-17/arrival-3', rates[0], Production(0, 100, 1300))
    assert local_interaction(cells)['heldout_interaction'] is None

def test_predeclared_tolerance_precision_and_same_unit_discordance():
    assert interval_decision((-0.1, 0.2), (-0.3, 0.3)) == 'within'
    assert interval_decision((-0.6, 0.5), (-0.3, 0.3)) == 'unresolved'
    assert interval_decision((0.4, 0.5), (-0.3, 0.3)) == 'outside'
    events = discordance_events((-0.2, 0.2), (0.02, 0.1), (-1, -0.4), error_margin=0.2, log_slowdown_margin=0.1)
    assert events == {'error_equivalent_and_slower': True, 'acceptance_up_and_slower': True}
    assert discordance_events(None, (-0.02, 0.1), (-1, -0.4), error_margin=0.2, log_slowdown_margin=0.1) == dict.fromkeys(events, None)
    samples = [10, 20, 30]
    assert precision_cost(samples, [0.01, 0.02, 0.01], [False, True, True], target=0.02) == {'reached': True, 'evaluations': 20}
    assert precision_cost(samples, [np.nan, 0.09, 0.01], [True, True, False], target=0.02) == {'reached': False, 'evaluations': 30}

def test_order_balance_and_whole_base_resampling():
    cells = {(1, 'random'): 0, (2, 'random'): 0, (3, 'random'): 0, (4, 'fixed'): 1, (5, 'fixed'): 1}
    result = order_balanced_summary(cells, ('random', 'fixed'), draws=60)
    assert result['estimate'] == 0.5
    assert result['interval'] == (0.5, 0.5)
    shared = {(base, order): value for base in (1, 2, 3) for order, value in [('random', base), ('fixed', 4 - base)]}
    result = order_balanced_summary(shared, ('random', 'fixed'), draws=60)
    np.testing.assert_allclose(result['interval'], [2, 2], atol=1e-12)
    assert all((v == 2 for v in result['leave_one_base_out'].values()))
    cells[1, 'random'] = None
    assert order_balanced_summary(cells, ('random', 'fixed'))['interval'] is None

def test_count_model_uses_observed_exposure_and_keeps_zeros():
    pytest.importorskip('statsmodels.api', minversion='0.14.6')
    rng = np.random.default_rng(37)
    group = np.repeat(np.arange(40), 2)
    arm = np.tile([0.0, 1.0], 40)
    exposure = rng.integers(10, 91, group.size)
    counts = rng.poisson(exposure * np.exp(-3 + arm * 0.5))
    assert np.any(counts == 0)
    design = np.column_stack((np.ones_like(arm), arm))
    fitted = fit_count_gee(counts, exposure, design, group, dispersion=0.6)
    assert fitted.converged and fitted.nobs == len(counts)
    np.testing.assert_allclose(fitted.model.offset, np.log(exposure))
    with pytest.raises(ValueError, match='no finite'):
        fit_count_gee(counts * (1 - arm), exposure, design, group, dispersion=0.6)
    with pytest.raises(ValueError, match='events'):
        fit_count_gee(counts * 0, exposure, design, group, dispersion=0.6)

def test_restoration_avoidable_miss_and_selection_agreement_readouts():
    rest = restoration_summary([0.5, 0.5, 0.8, 0.5], [0.5, 0.5, 0.2, 0.5], [[0.4, 0.5, 0.8, 0.5], [0.5, 0.4, 0.8, 0.5]])
    assert rest['selected_recovery'] > 0 and rest['advantage_over_random'] > 0
    thr = -np.log(1.1)
    assert classify_avoidable_miss((-0.05, 0.02), (-0.02, 0.03), threshold=thr) == 'passed'
    assert classify_avoidable_miss((-0.4, -0.2), (-0.05, 0.05), threshold=thr) == 'avoidable_miss'
    assert classify_avoidable_miss((-0.4, -0.2), (-0.3, -0.15), threshold=thr) == 'unavoidable_failure'
    assert classify_avoidable_miss((-0.2, 0.05), (-0.05, 0.05), threshold=thr) == 'unresolved'
    summary = avoidable_miss_summary([{'outcome': 'passed', 'inclusion': 1.0}, {'outcome': 'avoidable_miss', 'inclusion': 0.5}, {'outcome': 'unavoidable_failure', 'inclusion': 1.0}])
    assert summary['status'] == 'estimated' and summary['counts']['avoidable_miss'] == 1
    assert summary['unweighted_rates']['avoidable_miss'] == pytest.approx(1 / 3)
    assert summary['weighted_rates']['avoidable_miss'] == pytest.approx(2 / 4)
    agree = selection_agreement([0, 2, 4], [2, 4, 6], total_edges=12, scores_a=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], scores_b=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
    assert agree['overlap'] == 2 and agree['jaccard'] == pytest.approx(0.5)
    assert not agree['exact_match'] and agree['identifiable'] and (agree['kendall_tau'] == pytest.approx(1.0))

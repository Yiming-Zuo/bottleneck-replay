import numpy as np
import pytest
from bottleneck_replay.gaussian import GaussianPath, affine_transport, gaussian_diagnostics, simulate_gaussian, track_replicas
from bottleneck_replay.ledger import rejection_ledger
from bottleneck_replay.schedule import tune_schedule

def test_affine_exchange_inverse_on_nonidentical_covariances():
    mean_a = np.array([-2.0, 3.1])
    mean_b = np.array([4.5, 0.0])
    chol_a = np.array([[1.2, 0], [0.9, 2.1]])
    chol_b = np.array([[2.0, 0], [-0.4, 0.7]])
    x, error = (np.array([3.0, 1.0]), np.array([0.1, 0.6]))
    y = affine_transport(x, mean_a, chol_a, mean_b, chol_b, error)
    np.testing.assert_allclose(affine_transport(y, mean_b, chol_b, mean_a, chol_a, -error), x)

def test_schedule_quantiles_and_plateaux():
    grid = np.linspace(0.0, 1.0, 11)
    for rates in [np.zeros(10), np.full(10, 0.25)]:
        np.testing.assert_array_equal(tune_schedule(grid, rates), grid)
    concentrated = np.array([0.0] * 9 + [1.0])
    updated = tune_schedule(grid, concentrated)
    assert np.all(np.diff(updated) > 0)
    assert updated[0] == 0.0 and updated[-1] == 1.0
    assert updated[1] > grid[-2]
    with pytest.raises(ValueError):
        tune_schedule([0, 1, 1], [0.1, 0.2])

def test_rescheduling_uses_same_endpoint_family_and_changes_total_rejection():
    grid = np.linspace(0, 1, 11)
    rates = np.array([0.23] * 9 + [0.8])
    path = GaussianPath(grid, rates)
    np.testing.assert_allclose(path.theoretical_rejection(grid), rates)
    updated = grid.copy()
    for _ in range(8):
        updated = tune_schedule(updated, path.theoretical_rejection(updated))
    tuned = path.theoretical_rejection(updated)
    assert rejection_ledger(tuned).imbalance < 1e-05
    assert abs(tuned.sum() - rates.sum()) > 0.01
    np.testing.assert_allclose(path.translations(updated).sum(), path.translations(grid).sum())

def test_actual_attempts_and_permutation_count():
    decisions = np.array([[True, False], [False, True]] * 5)
    labels, events = track_replicas(decisions)
    np.testing.assert_array_equal(labels[:4], [[0, 1, 2], [1, 0, 2], [1, 2, 0], [2, 1, 0]])
    np.testing.assert_array_equal(np.flatnonzero(events), [4, 6, 8])
    labels, events = track_replicas(np.zeros((6, 3), dtype=bool))
    np.testing.assert_array_equal(labels, np.tile(np.arange(4), (7, 1)))
    assert not events.any()
    with pytest.raises(ValueError, match='parity'):
        track_replicas(np.ones((2, 2), dtype=bool))

def test_gaussian_probability_and_independent_production_rate():
    ladder, rates = (np.linspace(0, 1, 4), [0.03, 0.45, 0.15])
    path = GaussianPath(ladder, rates)
    rng_probe, rng_prod = map(np.random.default_rng, np.random.SeedSequence(87).spawn(2))
    probe = simulate_gaussian(path, ladder, 4096, rng_probe)
    production = simulate_gaussian(path, ladder, 4096, rng_prod)
    assert np.isnan(probe.acceptance[::2, 1::2]).all()
    assert np.isnan(probe.acceptance[1::2, ::2]).all()
    assert not np.array_equal(probe.accepted, production.accepted)
    np.testing.assert_allclose(probe.rejection, rates, atol=0.025)
    np.testing.assert_allclose(production.round_trips / 4096, rejection_ledger(rates).round_trip_rate, atol=0.025)
    np.testing.assert_array_equal(np.sort(production.labels, axis=1), np.tile(np.arange(4), (4097, 1)))

def test_diagnostics_are_reproducible_and_keep_holds_independent():
    kwargs = dict(steps=64, seed=42, tuning_rounds=1)
    result = gaussian_diagnostics(**kwargs)
    assert result == gaussian_diagnostics(**kwargs)
    assert len(result['cases']) == 4
    certainty = result['cases']['all_accept']['initial']
    assert certainty['probe_ledger']['round_trip_rate'] == 0.5
    assert certainty['probe_rejection'] == [0.0] * 10
    assert certainty['production_round_trips'] == result['cases']['all_accept']['finite_window_expected_trips']
    example = result['cases']['sign_reversal']
    assert example['initial']['probe_rejection'] != example['initial']['production_rejection']
    assert example['finite_ladder_theory']['total_rejection_drift'] != 0
    assert result['small_perturbation']['exact']['imbalance_term'] == pytest.approx(0.0179, abs=5e-05)

def test_validation_checks_both_probe_lengths_and_counts_failed_units():
    from bottleneck_replay.gaussian import validation_checks
    result = gaussian_diagnostics(steps=256, seed=114, validation=True)
    checks = result['validation']
    assert checks['all_accept_exact'] and len(checks['checks']) == 36
    assert not checks['passed']
    cases = result['cases']
    small = cases['small_concentrated']['initial']
    assert small['double_probe_steps'] == 512
    assert small['double_probe_rejection'] != small['probe_rejection']
    assert sum(small['theoretical_rejection']) == pytest.approx(sum(cases['small_uniform']['initial']['theoretical_rejection']))
    cases['all_accept']['tuned']['production_round_trips'] -= 1
    cases['small_concentrated']['initial']['production_round_trip_rate'] = 0
    failed = validation_checks(cases)
    assert not failed['all_accept_exact']
    assert failed['small_perturbations']['small_concentrated']['production_delta_B'] is None

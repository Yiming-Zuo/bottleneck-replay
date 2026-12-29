from types import SimpleNamespace
import jax.numpy as jnp
import numpy as np
import pytest
from bottleneck_replay.backend import MolecularBackend, SamplingConfig, _acceptance_block_moments, _joint_block_relative_acceptance_cov
from bottleneck_replay.ledger import AcceptanceBlocks, ele_log_rate_se
from bottleneck_replay.protocol import TrainingPair
from bottleneck_replay.transport import CMCDTransport

def test_unequal_mass_frozen_sweeps_and_maintenance_accounting():
    masses = np.array([1.0, 12.0, 16.0])
    xyz = np.array([[0.16, 0.2, 0], [0.0, 0.01, 0.0], [0.01, -0.1, 0.03]])
    system = SimpleNamespace(positions_nm=xyz, atomic_numbers=np.array([1, 6, 8]), bonds=np.array([[0, 1], [1, 2]]), masses_dalton=masses)

    def energy(x):
        return 150 * jnp.sum(jnp.diff(x, axis=0) ** 2)
    backend = MolecularBackend(CMCDTransport(2, 4, 1), SamplingConfig(3, 2, 1, 3, 1, 1, 1, 0.001, 0.0001), lambda _: (system, energy))
    rng = np.random.default_rng(34)
    parameters = backend.initial_parameters(0, rng)

    def check(operation, *args):
        bound = backend.work_bound(operation, parameters, *args)
        value, actual = getattr(backend, operation)(parameters, *args, rng)
        assert actual == bound
        return value
    sampler = backend.sampler(0)
    ladder = (0.0, 0.3, 0.7, 1.0)
    pool = sampler.initial_pool(ladder)

    def one_sweep(start):
        return sampler.sweep(parameters, start, ladder, [0.001] * 4, [False] * 3, 0, np.random.default_rng(19)).positions
    np.testing.assert_allclose(one_sweep(pool), one_sweep(pool + [0.1, -0.3, 0.25]), atol=1e-07)
    check('initialize', 0)
    grid = check('tune_grid', 0)
    for multiplier in (1, 2):
        plain, assisted = check('paired_probe', 0, grid.ladder, grid.step_sizes, multiplier)
        assert plain.shape == assisted.shape == (3,)
        assert np.all(plain <= 0) and np.all(assisted <= 0)
    trips, cost = check('counted_reference', 0, grid.ladder, grid.step_sizes, (True, False, True))
    assert trips == 0 and cost > 0
    task = check('prepare', 0)
    args = (0, task.ladder, task.step_sizes)
    check('probe', *args, False)
    check('probe', *args, (True, False, True))
    check('probe_log_acceptance', *args, (True, False, True))
    log_stats, cov_short = check('probe_with_stats', *args, (True, False, True))
    assert len(log_stats) == 3 and cov_short is None
    assert backend.step_potential_cost(0, task.ladder, (True, False, True)) > backend.step_potential_cost(0, task.ladder, False)
    pairs = check('admission_pairs', *args)
    training = []
    for edge, left, right in pairs:
        for x in (left, right):
            np.testing.assert_allclose(np.average(x, axis=0, weights=masses), 0, atol=2e-07)
        training.append(TrainingPair(0, task.ladder[edge], task.ladder[edge + 1], left, right))
    check('fresh', *args)
    updated = check('update', training, None)
    assert any((np.any(updated[path][w] != parameters[path][w]) for path in updated for w in updated[path]))
    scores = check('fisher_scores', *args)
    assert scores.shape[0] == 2 and np.isfinite(scores).all() and (np.linalg.norm(scores) > 0)
    backend.end_arrival()
    assert backend._chain is None
    backend_blocks = MolecularBackend(CMCDTransport(2, 4, 1), SamplingConfig(3, 2, 1, 4, 1, 1, 1, 0.001, 0.0001), lambda _: (system, energy))
    prep_bound = backend_blocks.work_bound('prepare', parameters, 0)
    prep, prep_work = backend_blocks.prepare(parameters, 0, rng)
    assert prep_work == prep_bound
    assert prep.base_log_acceptance is not None and len(prep.base_log_acceptance) == 3
    assert prep.base_rel_acceptance_cov is not None and prep.base_rel_acceptance_cov.shape == (3, 3)
    assert prep.base_single_block_edges.shape == (3,)
    np.testing.assert_allclose(prep.base_rel_acceptance_cov, prep.base_rel_acceptance_cov.T, atol=1e-12)
    assert np.all(np.diag(prep.base_rel_acceptance_cov) >= 0.0)
    stat_bound = backend_blocks.work_bound('probe_with_stats', parameters, 0, prep.ladder, prep.step_sizes, True)
    (stat_logs, stat_cov), stat_work = backend_blocks.probe_with_stats(parameters, 0, prep.ladder, prep.step_sizes, True, np.random.default_rng(72))
    assert stat_work == stat_bound and stat_logs.shape == (3,)
    assert stat_cov is not None and stat_cov.shape == (3, 3)
    probe_args = (parameters, 0, prep.ladder, prep.step_sizes, True)
    (logs, blocks), work = backend_blocks.probe_with_blocks(*probe_args, np.random.default_rng(72))
    assert work == stat_work == backend_blocks.work_bound('probe_with_blocks', *probe_args)
    np.testing.assert_array_equal(logs, stat_logs)
    np.testing.assert_array_equal(blocks.covariance, stat_cov)
    assert blocks.single_block_edges.shape == (3,) and blocks.single_block_mean is not None

def test_joint_block_relative_acceptance_cov_avoids_near_total_rejection_cancellation():
    for base_log in (-40.0, -400.0):
        steps = np.full((16, 2), np.nan, dtype=np.float64)
        for k in range(8):
            steps[2 * k, 0] = base_log if k % 2 == 0 else base_log - 2.0
            steps[2 * k + 1, 1] = np.log(0.7)
        rel_cov = _joint_block_relative_acceptance_cov(steps, start_parity=0)
        assert rel_cov.shape == (2, 2)
        assert rel_cov[0, 0] == pytest.approx(np.tanh(1.0) ** 2 / 7.0, rel=1e-12)
        assert rel_cov[1, 1] == pytest.approx(0.0, abs=1e-15)
        ell = np.array([base_log + np.log((1.0 + np.exp(-2.0)) / 2.0), np.log(0.7)])
        se_b, _ = ele_log_rate_se(ell, rel_cov=rel_cov)
        assert se_b == pytest.approx(np.tanh(1.0) / np.sqrt(7.0), rel=1e-06)
    sparse = np.full((16, 2), np.nan, dtype=np.float64)
    for k in range(8):
        sparse[2 * k, 0] = -40.0 if k == 0 else -np.inf
        sparse[2 * k + 1, 1] = np.log(0.7)
    sparse_cov = _joint_block_relative_acceptance_cov(sparse, start_parity=0)
    assert sparse_cov[0, 0] == pytest.approx(1.0, rel=1e-12)
    se_sparse_b, se_sparse_f = ele_log_rate_se(np.array([-40.0 - np.log(8.0), np.log(0.7)]), rel_cov=sparse_cov)
    assert se_sparse_b is None and se_sparse_f == pytest.approx(0.0, abs=1e-12)

@pytest.mark.parametrize('count', [30, 31])
@pytest.mark.parametrize('start_parity', [0, 1])
def test_joint_blocks_cover_the_same_attempts_as_the_point_mean(count, start_parity):
    readings = np.full((count, 2), np.nan)
    for sweep in range(count):
        edge = (sweep + start_parity) % 2
        readings[sweep, edge] = 0.5 if sweep < 16 else (0.05, 0.8)[edge]
    if count % 2:
        readings[-1, start_parity] = 1.0
    cuts = [0, 2, 6, 10, 14, 18, 22, 26, count]
    mean = np.nanmean(readings, axis=0)
    attempts = np.sum(~np.isnan(readings), axis=0)
    expected = np.zeros((2, 2))
    for first, last in zip(cuts, cuts[1:]):
        batch = readings[first:last]
        weight = np.sum(~np.isnan(batch), axis=0) / attempts
        delta = np.sqrt(weight) * (np.nanmean(batch, axis=0) / mean - 1)
        expected += np.outer(delta, delta) / 7
    observed = _joint_block_relative_acceptance_cov(np.log(readings), start_parity)
    np.testing.assert_allclose(observed, expected, rtol=1e-12)
    assert observed[0, 0] > 0 and observed[0, 1] < 0

@pytest.mark.parametrize('relative_mass,dominated', [(9.5e-13, False), (8.5e-13, True)])
@pytest.mark.parametrize('start_parity', [0, 1])
def test_tuned_support_weights_edge_means_on_an_odd_probe(relative_mass, dominated, start_parity):
    rows = np.full((19, 2), np.nan)
    for offset in (0, 1):
        rows[offset::2, (start_parity + offset) % 2] = -np.inf
    rows[-1, start_parity] = -1000.0
    rows[1, 1 - start_parity] = -1000.0 + np.log(relative_mass)
    means = np.empty(2)
    means[start_parity] = -1000.0 - np.log(10)
    means[1 - start_parity] = -1000.0 + np.log(relative_mass / 9)
    cov, shares = _acceptance_block_moments(rows, start_parity)
    blocks = AcceptanceBlocks.from_shares(means, cov, shares)
    np.testing.assert_array_equal(blocks.single_block_edges, [True, True])
    assert blocks.single_block_mean is dominated

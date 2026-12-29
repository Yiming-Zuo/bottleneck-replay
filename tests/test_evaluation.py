from dataclasses import replace
import json
from types import SimpleNamespace
import numpy as np
import pytest
from bottleneck_replay.evaluation import HeldOutTrace, basin_estimates, branch_evaluator, evaluate_kernel, fixed_precision_readout, fit_basin_map, recovery_overrides, reference_readout
from bottleneck_replay.protocol import FrozenKernel, Work

class FixtureSampler:

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def sweep_work(self, ladder, accelerated, parity):
        return Work(4 + parity, 1, int(sum(accelerated[parity::2])))

    def sweep(self, params, positions, ladder, step_sizes, accelerated, parity, rng, *, overrides):
        alpha = np.full(len(ladder) - 1, np.nan)
        alpha[parity::2] = self.alpha
        accepted = rng.random(len(alpha)) < alpha
        return SimpleNamespace(positions=positions + 1, work=self.sweep_work(ladder, accelerated, parity), acceptance=alpha, accepted=accepted, hmc_acceptance=np.ones(len(ladder)))
KERNEL = FrozenKernel(None, 2, (0.0, 0.5, 1.0), (0.1,) * 3, (True, True))
START = np.zeros((3, 1, 3))

@pytest.mark.parametrize('active_logs', [(-1000.0, -np.inf), (-50.0, -52.0), (-1000.0, -1000.0)])
def test_native_log_acceptance_survives_cancellation_and_round_trip(tmp_path, active_logs):

    class LogSampler(FixtureSampler):

        def sweep(self, *args, **kwargs):
            out = super().sweep(*args, **kwargs)
            parity = args[5]
            out.log_acceptance = np.full(2, np.nan)
            out.log_acceptance[parity] = active_logs[parity]
            out.acceptance[parity] = np.exp(active_logs[parity])
            return out
    trace = evaluate_kernel(LogSampler(0), KERNEL, START, steps=6, seed=3)
    path = tmp_path / 'logs.npz'
    trace.save(path)
    native = HeldOutTrace.load(path)
    np.testing.assert_equal(native.log_acceptance, trace.log_acceptance)
    summary = native.summary()
    assert summary['log_acceptance_source'] == 'sampler'
    assert summary['log_mean_acceptance'][0] == pytest.approx(active_logs[0])
    if np.isneginf(active_logs[1]):
        assert summary['log_mean_acceptance'] == [active_logs[0], None]
        assert summary['log_mean_acceptance_status'] == ['finite', 'zero']
        assert summary['log_ele_round_trip_rate'] is None
    else:
        assert summary['log_mean_acceptance_status'] == ['finite', 'finite']
        expected = -np.log(2) - np.logaddexp.reduce([-active_logs[0], -active_logs[1]])
        assert summary['log_ele_round_trip_rate'] == pytest.approx(expected)
        if active_logs[0] == -50:
            assert summary['ledger']['round_trip_rate'] > 0
            assert summary['ledger']['barrier'] == pytest.approx(1 / summary['ledger']['round_trip_rate'] / 2 - 1)
    json.dumps(summary, allow_nan=False)
    legacy_path = tmp_path / 'probability-only.npz'
    replace(trace, log_acceptance=None).save(legacy_path)
    old = HeldOutTrace.load(legacy_path)
    assert old.log_acceptance is None
    assert old.summary()['log_acceptance_source'] == 'stored_probability'
    if active_logs[0] == -1000.0:
        assert old.summary()['log_mean_acceptance_status'][0] == 'zero_or_underflow'

def test_budget_raw_traces_and_all_label_round_trips(tmp_path):
    trace = evaluate_kernel(FixtureSampler(), KERNEL, START, potential_budget=45, seed=8, observe=lambda x: {'test': x[0, 0], 'omega': np.pi * (int(x[0, 0]) % 2)})
    summary = trace.summary()
    assert summary['attempts_per_edge'] == [5, 5]
    assert summary['round_trips'] == 3
    assert summary['observed_rate_per_potential'] == 3 / 45
    assert summary['omega_visits'] == {'cis_frames': 5, 'trans_frames': 5, 'cis_to_trans': 4, 'trans_to_cis': 5}
    assert np.all(START == 0)
    path = tmp_path / 'trace.npz'
    trace.save(path)
    with np.load(path, allow_pickle=False) as file:
        assert np.isnan(file['acceptance'][::2, 1]).all()
        assert file['labels'].shape == (11, 3)
        np.testing.assert_array_equal(file['observations'][:, 0], np.arange(1, 11))
        np.testing.assert_array_equal(file['work_per_step'].sum(axis=0), [45, 10, 10])
    assert HeldOutTrace.load(path).summary() == summary
    with pytest.raises(ValueError, match='whole sweep'):
        evaluate_kernel(FixtureSampler(), KERNEL, START, potential_budget=44, seed=8)

def test_zero_trips_and_independent_probe_and_production():
    production = np.stack([START, START + 9])
    pools = {'probe': START[None] + 100, 'production': production}

    def observe(x):
        return {'x': x[0, 0]}
    phases, work = branch_evaluator(FixtureSampler(0), probe_steps=8, observe=observe)(KERNEL, pools, 36, np.random.default_rng(35))
    assert work == Work(36 * 3, 8 * 3, 8 * 3)
    assert not phases['probe'][0].observations
    by_start = phases['production']
    assert len(by_start) == 2
    assert by_start[1].observations['x'][0] - by_start[0].observations['x'][0] == 9
    assert by_start[0].summary()['observed_rate_per_potential'] == 0
    assert by_start[0].summary()['ledger']['barrier'] is None
    phases, _ = branch_evaluator(FixtureSampler(0.55), probe_steps=64)(KERNEL, pools, 288, np.random.default_rng(35))
    assert not np.array_equal(phases['probe'][0].accepted, phases['production'][0].accepted)

def test_fixed_precision_absent_basin_censor_and_reference_uncertainty():

    def observations(x):
        return {'basin': int(x[0, 0]) % 2}
    traces = [evaluate_kernel(FixtureSampler(), KERNEL, START + v, steps=16, seed=v, observe=observations) for v in (10, 21)]
    options = dict(basin_codes=[0, 1, 2], contrasts=[(0, 1), (0, 2)], block_steps=4, kbt=2.5)
    snap = basin_estimates(traces, **options)
    assert snap['endpoints']['population:1']['estimate'] == 0.5
    assert snap['endpoints']['free_energy:0->1']['estimate'] == pytest.approx(0)
    assert snap['endpoints']['free_energy:0->2']['estimate'] is None
    for item in snap['endpoints'].values():
        item['coverage_ok'] = True
    targets = {'population:1': 0.01, 'population:2': 0.02, 'free_energy:0->2': 0.1}
    output = fixed_precision_readout(traces, looks=[4, 8, 16], targets=targets, coverage_ok=lambda r, k: True, reference=snap, **options)
    assert not output['reached'] and output['evaluations'] == 2 * 72
    assert output['endpoints']['population:1']['error_vs_reference'] is None
    measurable = {**options, 'contrasts': [(0, 1)]}
    evaluated = fixed_precision_readout(traces, looks=[4, 8, 16], targets={'population:1': 0.01}, coverage_ok=lambda r, k: True, reference=snap, **measurable)
    assert evaluated['reached'] and evaluated['evaluations'] == 2 * 36
    assert evaluated['endpoints']['population:1']['error_vs_reference'] == 0
    assert not fixed_precision_readout(traces, looks=[16], targets={'population:1': 0.01}, coverage_ok=lambda r, k: False, **measurable)['reached']
    assert not fixed_precision_readout(traces[:1], looks=[16], targets={'population:1': 0.01}, coverage_ok=lambda r, k: True, **measurable)['reached']
    for t in traces:
        t.observations['basin'] += 1
    science = dict(basin_codes=[0, 1, 2], contrasts=[(1, 2)], block_steps=4, kbt=2.5)
    independent = reference_readout(traces, coverage_ok=lambda r, k: True, **science)
    assert independent['reached'] and independent['endpoints']['population:1']['coverage_ok']
    independent['endpoints']['population:1']['se'] = 0.004
    method = fixed_precision_readout(traces, looks=[8, 16], coverage_ok=lambda r, k: True, reference=independent, **science)
    assert method['endpoints']['population:1']['error_se'] == pytest.approx(0.004)

def test_basin_map_wraps_and_requires_two_populated_basins():
    narrow = np.r_[np.full(30, -3.12), np.full(30, 3.12), np.full(40, 0.0)]
    fitted = fit_basin_map(narrow, narrow)
    assert fitted.free_energy_available
    np.testing.assert_allclose(fitted.population, [0.6, 0.4])
    np.testing.assert_array_equal(fitted.assign([-3.12, 3.12, 0], [-3.12, 3.12, 0]), [1, 1, 2])
    assert fitted.assign(2 * np.pi, 2 * np.pi) == 2
    single = fit_basin_map(np.r_[np.zeros(100), 2.8], np.r_[np.zeros(100), 2.8])
    assert not single.free_energy_available

def test_recovery_samples_all_edges_with_natural_overlap():
    before = replace(KERNEL, parameters=object())
    after = replace(KERNEL, parameters=object())
    control_sets = set()
    for seed in range(10):
        overrides = recovery_overrides(before, after, [1], rng=np.random.default_rng(seed))
        assert overrides['bottleneck'] == {1: before.parameters}
        assert set(overrides['random_1']) | set(overrides['random_2']) == {0, 1}
        assert all((p is before.parameters for p in overrides['random_1'].values()))
        control_sets.add(tuple(overrides['random_1']))
    assert control_sets == {(0,), (1,)}
    with pytest.raises(ValueError):
        recovery_overrides(before, replace(after, accelerated=(False, True)), [1], rng=np.random.default_rng(0))

def test_recovery_overrides_supports_non_divisible_variable_q_and_full_fallback():
    ladder = tuple(np.linspace(0.0, 1.0, 13))
    k_before = FrozenKernel(object(), 0, ladder, (0.1,) * 13, (True,) * 12)
    k_after = FrozenKernel(object(), 0, ladder, (0.1,) * 13, (True,) * 12)
    non_div = recovery_overrides(k_before, k_after, [0, 2, 5, 7, 11], rng=np.random.default_rng(9))
    assert set(non_div) == {'bottleneck', 'random_1', 'random_2', 'random_3', 'random_4'}
    assert all((len(v) == 5 for v in non_div.values()))
    full = recovery_overrides(k_before, k_after, list(range(12)), rng=np.random.default_rng(1), n_random=2)
    assert set(full) == {'bottleneck', 'random_1', 'random_2'}
    assert all((len(v) == 12 for v in full.values()))

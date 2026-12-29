import copy
from dataclasses import replace
import numpy as np
import pytest
from bottleneck_replay.baselines import DiagonalEWC, MemoryBudgetExceeded
from bottleneck_replay.ledger import GateCalibration
from bottleneck_replay.protocol import ArrivalConfig, Method, PreparedTask, StreamState, Work, WorkBudgetExceeded, avoidable_miss_clone, dose_permutation_arrival, evaluate_three_branches, extract_matched_q_by_task, freeze_for_evaluation, local_factorial, permute_dose_slots, run_arrival, run_stream, three_branches

class Fixture:

    def __init__(self, *, stage1_rates=None):
        self.edge = 0
        self.actions = []
        self.stage1_rates = stage1_rates or {}

    def initialize(self, theta, task, rng):
        return (PreparedTask((0.0, 0.25, 0.5, 0.75, 1.0), None, 1, (0.1, 0.2, 0.25, 0.3, 0.35)), Work(1))

    def admission_pairs(self, theta, task, ladder, hmc, rng):
        self.actions.append(('admission_pairs', task))
        x = np.full((1, 3), task, dtype=np.float32)
        return ([(i, x, x + 1.0) for i in range(len(ladder) - 1)], Work(len(ladder)))

    def prepare(self, theta, task, rng):
        self.actions.append(('admission_tuning', task, float(theta[0])))
        return (PreparedTask((0.0, 0.25, 0.5, 0.75, 1.0), (0.3, 0.3, 0.8, 0.3), 1, (0.1, 0.2, 0.25, 0.3, 0.35)), Work(2))

    def fresh(self, theta, task, ladder, step_sizes, rng):
        edge = self.edge % (len(ladder) - 1)
        self.edge += 1
        x = np.full((1, 3), task, dtype=np.float32)
        return ((edge, x, x + 1.0), Work(1))

    def update(self, theta, samples, ewc, rng):
        self.actions.append(('update', tuple((s.task_id for s in samples))))
        grad = np.mean([s.task_id + 1.0 for s in samples])
        return (theta + grad, Work(gradient=len(samples), network=len(samples)))

    def probe(self, theta, task, ladder, step_sizes, accelerated, rng):
        self.actions.append(('probe', task, accelerated, ladder, float(theta[0])))
        if isinstance(accelerated, tuple) and task in self.stage1_rates:
            return (self.stage1_rates[task], Work(2, 2))
        n = len(ladder) - 1
        accel_r = (0.2, 0.25, 0.2, 0.25)[:n]
        base_r = (0.3, 0.3, 0.8, 0.3)[:n]
        if isinstance(accelerated, tuple):
            return (tuple((a if m else b for a, b, m in zip(accel_r, base_r, accelerated))), Work(2, 2))
        return (accel_r if accelerated else base_r, Work(2, 2))

    def fisher_scores(self, theta, task, ladder, step_sizes, rng):
        return (np.stack([theta + 1, -theta - 1]), Work(2, 2))

    def work_bound(self, operation, *args):
        return Work(10, 10, 10)

@pytest.fixture
def config():
    calibration = GateCalibration(margin=0.05, upper_margin=0.05, allow_missing_se=True)
    return ArrivalConfig(total_steps=4, repair_steps=2, batch_size=4, replay_per_batch=2, memory_bytes=8192, admission_probe_repeats=1, gamma=0.5, current_gate=calibration, tuned_gate=calibration)

def arrival(state=None, *, method=Method.BOTTLENECK_REPLAY, cfg, backend=None, task=0):
    return run_arrival(StreamState(np.zeros(1)) if state is None else state, task, method=method, config=cfg, backend=backend or Fixture(), seed=18)

@pytest.mark.parametrize('method', list(Method))
def test_nine_canonical_strategies_share_update_budget_and_probe_rules(method, config):
    first = arrival(method=method, cfg=config)
    b = Fixture(stage1_rates={0: (0.75, 0.75, 0.75, 0.75)})
    second = arrival(first.state, method=method, cfg=config, task=1, backend=b)
    assert first.costs.updates == second.costs.updates == config.total_steps
    assert set(first.state.deployments) == {0} and set(second.state.deployments) == {0, 1}
    assert second.costs.total == sum(second.costs.by_phase.values(), Work())
    if method in (Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY):
        assert 'stage1_gate_probe' in second.costs.by_phase
        assert 0 in second.gate_decisions
    else:
        assert 'stage1_gate_probe' not in second.costs.by_phase
        assert not second.gate_decisions
    if method in (Method.UNIFORM_REPLAY, Method.RANDOM_BOTTLENECK, Method.FIXED_BOTTLENECK, Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY):
        updates = [a for a in b.actions if a[0] == 'update']
        assert len(updates) == 4
        assert updates[0][1] == (1, 1, 1, 1) and updates[1][1] == (1, 1, 1, 1)
        assert updates[2][1] == (0, 0, 1, 1) and updates[3][1] == (0, 0, 1, 1)
        assert second.state.storage()['retained_bytes'] <= config.memory_bytes
        if method is Method.UNIFORM_REPLAY:
            assert second.admission_edges == (0, 1, 2, 3)
        elif method is Method.RANDOM_BOTTLENECK:
            assert len(second.admission_edges) == 1
        else:
            assert second.admission_edges == (2,)
        assert second.state.deployments[1].log_eta_star is not None
        assert second.state.deployments[0].initial_ladder == first.state.deployments[0].ladder
    if method in (Method.SCHEDULE_ONLY, Method.UNIFORM_REPLAY, Method.RANDOM_BOTTLENECK, Method.FIXED_BOTTLENECK, Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY, Method.EWC):
        retune_probes = [a for a in b.actions if a[0] == 'probe' and a[1] == 0 and (a[2] is True)]
        assert len(retune_probes) == 1 + config.tune_rounds
        assert second.state.deployments[0].ladder != first.state.deployments[0].ladder
    elif method is Method.FINE_TUNE:
        assert second.state.deployments[0].ladder == first.state.deployments[0].ladder
    if method is Method.CHECKPOINT:
        assert np.array_equal(freeze_for_evaluation(second.state, 0).parameters, first.state.parameters)
        assert second.state.storage()['checkpoint_bytes'] > first.state.storage()['checkpoint_bytes']
    if method is Method.EWC:
        assert len(second.state.ewc.terms) == 2 and second.costs.by_phase['fisher'] == Work(2, 2)

def test_imbalance_only_divides_current_grid_gate_from_tuned_gate(config):
    imbalanced = {0: (0.05, 0.05, 0.05, 0.7)}
    first_p = arrival(method=Method.CURRENT_GRID_GATE, cfg=config)
    bp = Fixture(stage1_rates=imbalanced)
    res_p = arrival(first_p.state, method=Method.CURRENT_GRID_GATE, cfg=config, task=1, backend=bp)
    first_t = arrival(method=Method.BOTTLENECK_REPLAY, cfg=config)
    bt = Fixture(stage1_rates=imbalanced)
    res_t = arrival(first_t.state, method=Method.BOTTLENECK_REPLAY, cfg=config, task=1, backend=bt)
    assert res_p.gate_decisions[0]['decision'] == 'replay_below_threshold'
    assert res_p.doses[0] == 2
    assert res_t.gate_decisions[0]['decision'] == 'skip'
    assert res_t.doses[0] == 0
    one_sided_cfg = replace(config, current_gate=replace(config.current_gate, upper_margin=None))
    res_p_one = arrival(first_p.state, method=Method.CURRENT_GRID_GATE, cfg=one_sided_cfg, task=1, backend=Fixture(stage1_rates=imbalanced))
    assert res_p_one.gate_decisions[0]['decision'] == 'replay_unresolved' and res_p_one.doses[0] == 2
    updates_t = [a[1] for a in bt.actions if a[0] == 'update']
    assert updates_t == [(1, 1, 1, 1)] * 4

def test_dose_permutation_preserves_slots_totals_and_shape_while_avoidable_miss_clones(config):
    s0 = arrival(method=Method.BOTTLENECK_REPLAY, cfg=config, task=0).state
    s1 = arrival(s0, method=Method.BOTTLENECK_REPLAY, cfg=config, task=1).state
    cfg_even = replace(config, total_steps=6, repair_steps=4)
    heterogeneous = {0: (0.05, 0.05, 0.05, 0.7), 1: (0.75, 0.75, 0.75, 0.75)}
    doses = {0: 4, 1: 0, 2: 2, 3: 0}
    slots = (0, 0, 0, 0, None, None, 2, 2, None, None)
    p_doses, p_slots, mapping, changed = permute_dose_slots(doses, slots, np.random.default_rng(3))
    assert sorted(p_doses.values()) == sorted(doses.values())
    assert [s is None for s in p_slots] == [s is None for s in slots]
    assert changed
    for perm_seed in range(20):
        pair = dose_permutation_arrival(s1, 2, method=Method.BOTTLENECK_REPLAY, config=cfg_even, backend=Fixture(stage1_rates=heterogeneous), seed=42, permutation_seed=perm_seed)
        if pair['changed_assignment']:
            break
    assert pair['changed_assignment']
    assert pair['gated'].doses == {0: 0, 1: 2}
    assert pair['permuted'].doses == {0: 2, 1: 0}
    assert pair['gated'].slot_tasks == (None, None, 1, 1)
    assert pair['permuted'].slot_tasks == (None, None, 0, 0)
    assert pair['gated'].costs.updates == pair['permuted'].costs.updates == cfg_even.total_steps
    cloned = avoidable_miss_clone(s1, 2, target_old_task=0, method=Method.BOTTLENECK_REPLAY, config=cfg_even, backend=Fixture(stage1_rates=heterogeneous), seed=42)
    assert cloned['target_quota'] == 2
    assert cloned['skip'].slot_tasks == (None, None, 1, 1)
    assert cloned['replay'].slot_tasks == (0, 0, 1, 1)
    assert cloned['skip'].doses == {0: 0, 1: 2}
    assert cloned['replay'].doses == {0: 2, 1: 2}
    assert set(s1.deployments) == {0, 1}

def test_fisher_is_mean_of_individual_squared_scores_and_cap_is_real():
    ew = DiagonalEWC(2).consolidate(np.zeros(2), [[2.0, -1.0], [-2.0, 1.0]], 4096)
    assert ew.penalty(np.array([1.0, 2.0])) == 8.0
    assert ew.nbytes == len(ew.to_bytes())
    with pytest.raises(MemoryBudgetExceeded) as err:
        ew.consolidate(np.zeros(2), [[1.0, 1.0]], ew.nbytes)
    assert err.value.required_bytes > err.value.budget_bytes and len(ew.terms) == 1

def test_budget_prevents_backend_work_records_completed_updates_and_preserves_state(config):
    source = StreamState(np.ones(1))
    b = Fixture()
    with pytest.raises(WorkBudgetExceeded) as err:
        arrival(source, cfg=replace(config, maintenance_cap=Work(0, 0, 0)), backend=b)
    assert err.value.phase == 'initialize' and err.value.operation == 'initialize'
    assert err.value.completed_updates == 0 and b.edge == 0 and (not source.deployments)

def test_local_factorial_pairs_each_frozen_model_without_modifying_stream(config):
    stream = arrival(cfg=config).state
    before = stream.replay.to_bytes()
    cells = local_factorial(stream, 1, config=config, backend=Fixture(), seed=28)
    for m in (0, 1):
        a, b = (cells[m, False], cells[m, True])
        assert a.costs.updates == b.costs.updates == config.total_steps
        assert np.array_equal(a.state.parameters, b.state.parameters)
        assert a.state.deployments[0].ladder != b.state.deployments[0].ladder
    assert not np.array_equal(cells[0, 0].state.parameters, cells[1, 0].state.parameters)
    assert stream.replay.to_bytes() == before and set(stream.deployments) == {0}

def test_three_way_control_paired_evaluation_and_repeat(config):
    src = arrival(cfg=config).state
    original = copy.deepcopy(src)
    controls = three_branches(src, 1, 0, method=Method.BOTTLENECK_REPLAY, config=config, backend=Fixture(), seed=11)
    assert {k: c.costs.updates for k, c in controls.items()} == {'unchanged': 0, 'old_update': config.total_steps, 'actual': config.total_steps}

    def evaluator(kernel, pool, exposure, rng):
        assert kernel.ladder == original.deployments[0].ladder and kernel.accelerated == (True, True, True, True)
        assert pool == ['heldout starts']
        pool.clear()
        return (rng.random(), Work(exposure))
    results = evaluate_three_branches(controls, 0, evaluator=evaluator, initial_pool=['heldout starts'], exposure=5, seed=4)
    assert results['actual'] == results['old_update'] == results['unchanged']
    assert results['unchanged_repeat'] != results['unchanged']
    assert set(src.deployments) == {0} and np.array_equal(src.parameters, original.parameters)

def test_ewc_budget_charges_the_deployment_and_reports_required_total(config):
    first = arrival(method=Method.EWC, cfg=config)
    used = first.state.storage()['retained_bytes']
    with pytest.raises(MemoryBudgetExceeded) as err:
        arrival(method=Method.EWC, cfg=replace(config, memory_bytes=used - 1))
    assert (err.value.required_bytes, err.value.budget_bytes) == (used, used - 1)

def test_stage1_log_probe_drives_extreme_rejection_gating(config):

    class LogFixture(Fixture):

        def prepare(self, theta, task, rng):
            return (PreparedTask((0.0, 0.25, 0.5, 0.75, 1.0), (0.6, 0.6, 0.9, 0.6), 1, (0.1, 0.2, 0.25, 0.3, 0.35)), Work(2))

        def probe_log_acceptance(self, params, task, grid, hmc, accelerated, rng):
            self.actions.append(('log_probe', task, accelerated))
            if isinstance(accelerated, tuple):
                return (np.array([np.log(0.95), np.log(0.95), np.log(0.95), -np.inf]), Work(2, 2))
            return (np.log(1.0 - np.array([0.45, 0.45, 0.45, 0.45])), Work(2, 2))
    first = arrival(cfg=config, backend=LogFixture()).state
    b = LogFixture()
    second = arrival(first, method=Method.BOTTLENECK_REPLAY, cfg=config, task=1, backend=b)
    assert np.isneginf(second.gate_decisions[0]['z_current'])
    assert np.isfinite(second.gate_decisions[0]['z_tuned']) and second.gate_decisions[0]['z_tuned'] > 0.0
    assert second.gate_decisions[0]['current_decision'] == 'replay_below_threshold'
    assert second.gate_decisions[0]['tuned_decision'] == 'skip'
    assert second.doses[0] == 0

@pytest.mark.parametrize('uncertain', ['reference', 'both_scores', 'current_only'])
def test_gate_uses_its_own_probe_and_reference_uncertainty(config, uncertain):

    class StatsFixture(Fixture):

        def prepare(self, theta, task, rng):
            prepared, work = super().prepare(theta, task, rng)
            return (replace(prepared, base_rejection=(0.99,) * 4), work)

        def probe_with_stats(self, theta, task, grid, steps, accelerated, rng):
            if isinstance(accelerated, tuple):
                cov = np.ones((4, 4)) if uncertain == 'both_scores' else np.diag([1.0, 0.0, 0.0, 0.0])
                return ((np.full(4, -np.log(8.0)), cov), Work(2, 2))
            ref_cov = np.ones((4, 4)) if uncertain == 'reference' else np.zeros((4, 4))
            return ((np.full(4, np.log(0.03 if accelerated else 0.01)), ref_cov), Work(2, 2))
    default_gate = GateCalibration(margin=0.15)
    cfg = replace(config, current_gate=default_gate, tuned_gate=default_gate)
    first = arrival(cfg=cfg, backend=StatsFixture())
    second = arrival(first.state, task=1, cfg=cfg, backend=StatsFixture())
    decision = second.gate_decisions[0]
    assert decision['z_current'] > 0 and decision['z_tuned'] > 0
    assert decision['current_probe_single_block'] is decision['tuned_probe_single_block'] is None
    assert decision['reference_single_block'] is None
    assert decision['current_decision'] == 'replay_unresolved'
    assert decision['tuned_decision'] == ('skip' if uncertain == 'current_only' else 'replay_unresolved')
    assert second.doses[0] == (0 if uncertain == 'current_only' else config.repair_steps)

@pytest.mark.parametrize('sweeps,peak,floor,pattern', [(18, 0, -np.inf, 'joint'), (18, -1, -np.inf, 'joint'), (30, -1, -np.inf, 'joint'), (32, -1, -np.inf, 'joint'), (18, -1, -80.0, 'joint'), (19, -1, -80.0, 'one_edge'), (19, -1, -80.0, 'split')])
def test_single_block_support_drives_each_gate_and_its_replay_dose(config, sweeps, peak, floor, pattern):
    from bottleneck_replay.backend import _acceptance_block_moments
    from bottleneck_replay.ledger import AcceptanceBlocks
    rows = np.full((sweeps, 4), np.nan)
    logs = []
    for edge in range(4):
        readings = rows[edge % 2::2, edge]
        if pattern == 'one_edge' and edge != 0:
            readings[:] = np.log(0.7)
        else:
            readings[:] = floor
            readings[0 if pattern == 'split' and edge % 2 else peak] = 0.0
        logs.append(np.logaddexp.reduce(readings) - np.log(len(readings)))
    cov, shares = _acceptance_block_moments(rows, 0)
    probe_blocks = AcceptanceBlocks.from_shares(logs, cov, shares)

    class BlockFixture(Fixture):

        def prepare(self, theta, task, rng):
            prepared, work = super().prepare(theta, task, rng)
            return (replace(prepared, base_rejection=(0.99,) * 4), work)

        def probe_with_blocks(self, theta, task, grid, steps, accelerated, rng):
            if isinstance(accelerated, tuple):
                return ((logs, probe_blocks), Work(2, 2))
            return ((np.full(4, np.log(0.03)), AcceptanceBlocks(np.zeros((4, 4)))), Work(2, 2))
    assert config.tuned_gate.allow_missing_se
    for method in (Method.CURRENT_GRID_GATE, Method.BOTTLENECK_REPLAY):
        first = arrival(method=method, cfg=config, backend=BlockFixture())
        result = arrival(first.state, task=1, method=method, cfg=config, backend=BlockFixture())
        gate = result.gate_decisions[0]
        assert gate['z_current'] > 0 and gate['z_tuned'] > 0
        assert gate['current_probe_single_block'] and gate['current_score_se'] is None
        assert gate['current_decision'] == 'replay_unresolved'
        assert gate['tuned_probe_single_block'] == (pattern == 'joint')
        assert (gate['tuned_score_se'] is None) == (pattern == 'joint')
        assert gate['tuned_decision'] == ('replay_unresolved' if pattern == 'joint' else 'skip')
        expected_dose = config.repair_steps if method == Method.CURRENT_GRID_GATE or pattern == 'joint' else 0
        assert result.doses[0] == expected_dose

@pytest.mark.parametrize('source,edge,selected', [('base', 0, False), ('base', 1, True), ('accelerated', 0, True), ('accelerated', 1, False)])
def test_mixed_reference_inherits_single_block_status_only_from_deployed_edges(config, source, edge, selected):
    from bottleneck_replay.ledger import AcceptanceBlocks
    flags = np.arange(4) == edge
    zeros = np.zeros((4, 4))
    dispersed = np.zeros(4, dtype=bool)

    class MixedFixture(Fixture):

        def prepare(self, theta, task, rng):
            prepared, work = super().prepare(theta, task, rng)
            return (replace(prepared, base_rejection=(0.98,) * 4, base_rel_acceptance_cov=zeros, base_single_block_edges=flags if source == 'base' else dispersed), work)

        def probe_with_blocks(self, theta, task, grid, steps, accelerated, rng):
            if isinstance(accelerated, tuple):
                return ((np.full(4, np.log(0.5)), AcceptanceBlocks(zeros)), Work(2, 2))
            return ((np.log([0.04, 0.01, 0.04, 0.01]), AcceptanceBlocks(zeros, flags if source == 'accelerated' else dispersed)), Work(2, 2))
    first = arrival(cfg=config, backend=MixedFixture())
    d = first.state.deployments[0]
    assert d.accelerated == (True, False, True, False)
    assert d.reference_single_block == selected and (d.log_eta_star_se is None) == selected
    second = arrival(first.state, task=1, cfg=config, backend=MixedFixture())
    gate = second.gate_decisions[0]
    assert gate['reference_single_block'] == selected
    assert gate['current_decision'] == gate['tuned_decision'] == ('replay_unresolved' if selected else 'skip')

@pytest.mark.parametrize('log_acc', [-40.0, -400.0, -1000.0])
def test_extreme_finite_improvement_survives_admission_retuning_and_storage(config, log_acc):
    base = np.array([log_acc - 2, *np.log([0.5, 0.6, 0.7])])
    accel = base.copy()
    accel[0] = log_acc

    class ExtremeFixture(Fixture):

        def prepare(self, theta, task, rng):
            prepared, work = super().prepare(theta, task, rng)
            return (replace(prepared, base_rejection=tuple(-np.expm1(base)), base_log_acceptance=tuple(base)), work)

        def probe_log_acceptance(self, params, task, ladder, steps, accelerated, rng):
            return (np.where(accelerated, accel, base), Work(2, 2))
    cfg = replace(config, admission_probe_repeats=2, min_selection_tau=1.0)
    first = arrival(method=Method.FIXED_BOTTLENECK, cfg=cfg, backend=ExtremeFixture())
    assert first.probes['admission_unaccelerated', 0][1][0] == first.probes['selection_accelerated', 0][1][0] == 1.0
    assert first.probe_log_acceptance['selection_accelerated', 0][0] == log_acc
    assert first.admission_edges == (0,) and first.fallback_reason is None
    assert first.admission_stability['stable'] and first.realized_coverage == 1.0
    memory = first.state.replay
    assert type(memory).from_bytes(memory.to_bytes()).realized_coverage(0) == 1.0
    second = arrival(first.state, task=1, method=Method.FIXED_BOTTLENECK, cfg=cfg, backend=ExtremeFixture())
    for deployment in (first.state.deployments[0], second.state.deployments[0]):
        assert deployment.accelerated == (True, False, False, False)

def test_repeated_admission_probes_trigger_unstable_ranking_fallback_and_bill_work(config):
    stable_cfg = replace(config, admission_probe_repeats=2, min_selection_jaccard=1.0)
    stable = arrival(method=Method.BOTTLENECK_REPLAY, cfg=stable_cfg, backend=Fixture())
    assert stable.admission_edges == (2,)
    assert stable.fallback_reason is None
    assert stable.admission_stability['stable'] is True
    assert 'stability_unaccelerated' in stable.costs.by_phase
    assert 'stability_accelerated' in stable.costs.by_phase

    class UnstableFixture(Fixture):

        def probe(self, theta, task, ladder, step_sizes, accelerated, rng):
            if accelerated is False:
                return ((0.85, 0.3, 0.3, 0.3), Work(2, 2))
            return super().probe(theta, task, ladder, step_sizes, accelerated, rng)
    unstable = arrival(method=Method.BOTTLENECK_REPLAY, cfg=stable_cfg, backend=UnstableFixture())
    assert unstable.fallback_reason == 'unstable_ranking'
    assert unstable.admission_edges == (0, 1, 2, 3)
    assert unstable.admission_stability['stable'] is False
    assert unstable.admission_stability['min_jaccard'] == 0.0

def test_paired_random_stream_tracks_fixed_q_across_diverging_histories(config):

    class DivergingQFixture(Fixture):

        def update(self, theta, samples, ewc, rng):
            grad = np.mean([s.task_id + 1.0 + 3.0 * s.lower for s in samples])
            return (theta + grad, Work(gradient=len(samples), network=len(samples)))

        def prepare(self, theta, task, rng):
            if task == 0:
                return (PreparedTask((0.0, 0.25, 0.5, 0.75, 1.0), (0.3, 0.3, 0.8, 0.3), 1, (0.1,) * 5), Work(2))
            if float(theta[0]) > 7.2:
                base = (0.6, 0.6, 0.6, 0.6)
            else:
                base = (0.3, 0.3, 0.85, 0.3)
            return (PreparedTask((0.0, 0.25, 0.5, 0.75, 1.0), base, 1, (0.1,) * 5), Work(2))
    fixed = run_stream(np.zeros(1), (0, 1), method=Method.FIXED_BOTTLENECK, config=config, backend=DivergingQFixture(), seed=5)
    q_map = extract_matched_q_by_task(fixed)
    assert q_map == {0: len(fixed[0].admission_edges), 1: len(fixed[1].admission_edges)}
    assert q_map[1] == 2
    paired_random = run_stream(np.zeros(1), (0, 1), method=Method.RANDOM_BOTTLENECK, config=config, backend=DivergingQFixture(), seed=5, paired_fixed=fixed)
    assert [len(r.admission_edges) for r in paired_random] == [len(r.admission_edges) for r in fixed]
    with pytest.raises(ValueError, match='paired_fixed'):
        run_stream(np.zeros(1), (0, 1), method=Method.RANDOM_BOTTLENECK, config=config, backend=DivergingQFixture(), seed=5)

def test_normal_admission_populates_log_eta_star_se_and_enables_se_aware_gate():
    from types import SimpleNamespace
    import jax.numpy as jnp
    from bottleneck_replay.backend import MolecularBackend, SamplingConfig
    from bottleneck_replay.transport import CMCDTransport
    masses = np.array([1.0, 12.0, 16.0])
    xyz = np.array([[0.16, 0.2, 0.0], [0.0, 0.01, 0.0], [0.01, -0.1, 0.03]])
    system = SimpleNamespace(positions_nm=xyz, atomic_numbers=np.array([1, 6, 8]), bonds=np.array([[0, 1], [1, 2]]), masses_dalton=masses)

    def energy(x):
        return 150.0 * jnp.sum(jnp.diff(x, axis=0) ** 2)
    backend = MolecularBackend(CMCDTransport(2, 4, 1), SamplingConfig(3, 1, 1, 64, 1, 1, 1, 0.001, 0.0001, moves=8), lambda _: (system, energy))
    params = backend.initial_parameters(0, np.random.default_rng(7))
    se_gate = GateCalibration(margin=0.05, log_kappa_gate=-5.0, max_score_se=10.0, se_multiplier=0.5)
    cfg = ArrivalConfig(total_steps=2, repair_steps=1, batch_size=2, replay_per_batch=1, memory_bytes=65536, gamma=0.5, current_gate=se_gate, tuned_gate=se_gate)
    first = run_arrival(StreamState(params), 0, method=Method.BOTTLENECK_REPLAY, config=cfg, backend=backend, seed=11)
    dep0 = first.state.deployments[0]
    trips, exposure = first.reference_counts
    assert trips > 0 and dep0.log_eta_star == pytest.approx(np.log(trips / exposure))
    assert dep0.log_eta_star_se == pytest.approx(1 / np.sqrt(trips))
    assert dep0.log_eta_star is not None and np.isfinite(dep0.log_eta_star)
    assert dep0.log_eta_star_se is not None and np.isfinite(dep0.log_eta_star_se) and (dep0.log_eta_star_se >= 0.0)
    second = run_arrival(first.state, 1, method=Method.BOTTLENECK_REPLAY, config=cfg, backend=backend, seed=12)
    gd = second.gate_decisions[0]
    assert gd['tuned_score_se'] is not None and np.isfinite(gd['tuned_score_se'])
    assert gd['tuned_decision'] == 'skip' and gd['decision'] == 'skip'

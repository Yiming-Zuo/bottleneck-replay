import math
import numpy as np
import pytest
from bottleneck_replay.baselines import MemoryBudgetExceeded
from bottleneck_replay.replay import ReplayBuffer, check_admission_stability, select_admission_edges

def coords(n_atoms, value):
    return np.full((n_atoms, 3), value, dtype=np.float32)

def test_improvement_prefix_respects_cardinality_bound_ties_and_fallbacks():
    r0 = np.array([0.2, 0.8, 0.3, 0.7, 0.25, 0.25] + [0.2] * 6)
    ra = np.full(12, 0.2)
    sel = select_admission_edges(r0, ra, mode='improvement', gamma=0.5)
    assert sel.edges == (1, 3) and sel.priority == (1, 3)
    assert sel.realized_coverage >= 0.5 and sel.fallback_reason is None
    assert len(sel.edges) <= math.ceil(0.5 * 12)
    flat = select_admission_edges(np.full(12, 0.5), np.full(12, 0.2), mode='improvement', gamma=0.5)
    assert flat.edges == (0, 1, 2, 3, 4, 5)
    assert len(flat.edges) == 6
    zero = select_admission_edges([0.2, 0.3, 0.4], [0.3, 0.3, 0.5], mode='improvement', gamma=0.5)
    assert zero.edges == (0, 1, 2) and zero.fallback_reason == 'zero_score'
    unstable = select_admission_edges([0.8, 0.2, 0.2], [0.1, 0.1, 0.1], stability_ok=False)
    assert unstable.edges == (0, 1, 2) and unstable.fallback_reason == 'unstable_ranking'
    r0_cmp = [0.6, 0.55, 0.2]
    ra_cmp = [0.55, 0.1, 0.19]
    by_u = select_admission_edges(r0_cmp, ra_cmp, mode='improvement', fixed_q=1)
    by_r0 = select_admission_edges(r0_cmp, mode='unaccelerated', fixed_q=1)
    assert by_u.edges == (1,) and by_r0.edges == (0,)
    rand_sel = select_admission_edges(r0, mode='random', fixed_q=4, rng=np.random.default_rng(7))
    assert len(rand_sel.edges) == 4 and len(set(rand_sel.edges)) == 4

def test_log_inputs_preserve_fixed_q_and_kendall_ranks_after_coverage_weights_underflow():
    base = [-np.inf] * 3
    first, second = ([-1000.0, -5.0, -900.0], [-900.0, -5.0, -1000.0])
    selection = select_admission_edges(base, first, fixed_q=2, log_inputs=True)
    assert selection.priority == (1, 2)
    assert select_admission_edges(base, first, gamma=1.0, log_inputs=True).priority == (1, 2, 0)
    stable, evidence = check_admission_stability([(base, first), (base, second)], fixed_q=1, min_kendall_tau=0.5, log_inputs=True)
    assert evidence['min_jaccard'] == 1 and evidence['min_kendall_tau'] == pytest.approx(1 / 3)
    assert not stable
    assert select_admission_edges([-40.0, -42.0], mode='unaccelerated', fixed_q=1, log_inputs=True).edges == (1,)
    assert select_admission_edges(base, base, log_inputs=True).fallback_reason == 'zero_score'

def test_real_byte_caps_and_equal_task_interval_quotas():
    for budget in (272000, 2785280):
        replay = ReplayBuffer(budget, seed=18)
        empty_size = replay.nbytes
        sel = replay.register(10, 22, [0, 0.5, 1], [0.8, 0.2], [0.2, 0.2], fixed_q=1)
        assert sel.edges == (0,) and replay.frozen_edges(10) == (0,)
        initial = replay.nbytes
        assert initial > empty_size
        left = coords(22, 1)
        assert replay.offer(10, 0, left, -left)
        assert replay.nbytes == initial + 544
        cap = (budget - initial) // 544
        for _ in range(cap + 7):
            replay.offer(10, 0, left, -left)
        assert len(replay) == cap
        assert len(replay.to_bytes()) == replay.nbytes <= budget
        replay.register(12, 35, [0, 0.5, 1], [0.5, 0.8], mode='uniform')
        assert len(replay) < cap
        right = coords(35, 2)
        for _ in range(cap + 2):
            for edge in [0, 1]:
                replay.offer(12, edge, right, right)
        assert budget - replay.nbytes < 544 + 2 * 856 + 3
        assert len(replay.to_bytes()) == replay.nbytes <= budget
        pairs = replay.sample(100, np.random.default_rng(2))
        assert {p.left.shape for p in pairs} == {(22, 3), (35, 3)}

def test_byte_truncation_separates_candidate_frozen_retained_and_shrunk_edges():
    ladder = np.linspace(0, 1, 5)
    replay = ReplayBuffer(320, seed=3)
    sel = replay.register(0, 1, ladder, [0.5, 0.9, 0.7, 0.1], [0.1, 0.1, 0.1, 0.1], gamma=0.9)
    assert sel.candidate_edges == (0, 1, 2)
    assert sel.edges == (1, 2)
    assert replay.candidate_edges(0) == (0, 1, 2)
    assert replay.frozen_edges(0) == (1, 2)
    assert replay.truncated_edges(0) == (0,)
    assert replay.retained_edges(0) == (1, 2)
    assert replay.dropped_edges(0) == ()
    assert replay.shrunk_edges(0) == ()
    assert replay.realized_coverage(0) == pytest.approx((0.8 + 0.6) / (0.4 + 0.8 + 0.6), rel=1e-05)
    assert replay.offer(0, 1, coords(1, 1), coords(1, 1))
    assert replay.offer(0, 2, coords(1, 2), coords(1, 2))
    assert not replay.offer(0, 0, coords(1, 0), coords(1, 0))
    replay.set_budget(250)
    assert replay.candidate_edges(0) == (0, 1, 2)
    assert replay.frozen_edges(0) == (1, 2)
    assert replay.truncated_edges(0) == (0,)
    assert replay.retained_edges(0) == (1,)
    assert replay.dropped_edges(0) == (2,)
    assert replay.shrunk_edges(0) == (2,)
    restored = ReplayBuffer.from_bytes(replay.to_bytes())
    assert restored.candidate_edges(0) == (0, 1, 2)
    assert restored.frozen_edges(0) == (1, 2)
    assert restored.truncated_edges(0) == (0,)
    assert restored.retained_edges(0) == (1,)
    assert restored.dropped_edges(0) == (2,)

def test_check_admission_stability_flags_disagreeing_replicates():
    rep_a = ([0.3, 0.8, 0.3, 0.2], [0.2, 0.2, 0.2, 0.2])
    rep_b = ([0.31, 0.79, 0.29, 0.21], [0.2, 0.2, 0.2, 0.2])
    rep_flip = ([0.3, 0.25, 0.85, 0.2], [0.2, 0.2, 0.2, 0.2])
    rep_zero = ([0.2, 0.2, 0.2, 0.2], [0.3, 0.3, 0.3, 0.3])
    ok_single, info_single = check_admission_stability([rep_a], gamma=0.5)
    assert ok_single and info_single == {'replicates': 1, 'status': 'not_evaluated', 'min_jaccard': None, 'min_kendall_tau': None, 'stable': None}
    ok_stable, info_stable = check_admission_stability([rep_a, rep_b], gamma=0.5, min_jaccard=1.0, min_kendall_tau=0.5)
    assert ok_stable and info_stable['status'] == 'evaluated'
    assert info_stable['min_jaccard'] == 1.0 and info_stable['min_kendall_tau'] >= 0.5
    ok_flip, info_flip = check_admission_stability([rep_a, rep_flip], gamma=0.5, min_jaccard=1.0)
    assert not ok_flip and info_flip['status'] == 'evaluated' and (info_flip['min_jaccard'] == 0.0)
    ok_mixed, info_mixed = check_admission_stability([rep_a, rep_zero], gamma=0.5)
    assert not ok_mixed and info_mixed['status'] == 'evaluated'

def test_uniform_task_and_edge_retrieval_avoids_atom_count_and_occupancy_bias():
    replay = ReplayBuffer(100000, seed=11)
    replay.register(0, 1, [0, 0.5, 1], [0.5, 0.6], [0.1, 0.1], mode='uniform')
    replay.offer(0, 0, coords(1, 0), coords(1, 0))
    for i in range(10):
        replay.offer(0, 1, coords(1, i + 1), coords(1, i + 1))
    replay.register(1, 35, [0, 1], [0.8], [0.1], mode='uniform')
    replay.offer(1, 0, coords(35, 9), coords(35, 9))
    rng = np.random.default_rng(123)
    t0_draws = replay.sample_task(0, 2000, rng=rng)
    edge0_frac = sum((p.lower == 0.0 for p in t0_draws)) / len(t0_draws)
    assert 0.44 < edge0_frac < 0.56
    all_draws = replay.sample(2000, rng=rng)
    task0_frac = sum((p.task_id == 0 for p in all_draws)) / len(all_draws)
    assert 0.44 < task0_frac < 0.56

def test_recovery_continues_same_reservoir_after_arrival():
    replay = ReplayBuffer(2400, seed=87)
    replay.register(0, 2, [0, 0.25, 0.75, 1], [0.2, 0.4, 0.6], [0.1, 0.1, 0.1], gamma=1.0)
    for step in range(101):
        x = coords(2, step)
        replay.offer(0, step % 3, x, -x)
    restored = ReplayBuffer.from_bytes(replay.to_bytes())
    for buf in (replay, restored):
        buf.register(1, 3, [0, 1], [0.5], [0.1], mode='uniform')
        for step in range(79):
            x = coords(3, step)
            buf.offer(1, 0, x, -x)
        records = buf.sample_task(1, 8, np.random.default_rng(2))
        assert all((p.task_id == 1 for p in records))
    assert restored.to_bytes() == replay.to_bytes()
    assert [p.key for p in restored.sample(32)] == [p.key for p in replay.sample(32)]
    assert len(replay.to_bytes()) == replay.nbytes
    with pytest.raises(ValueError, match='truncated'):
        ReplayBuffer.from_bytes(replay.to_bytes()[:-1])

def test_registration_and_budget_shrink_are_atomic():
    replay = ReplayBuffer(300, seed=5)
    replay.register(7, 1, [0, 1], [0.5], [0.1], mode='uniform')
    replay.offer(7, 0, coords(1, 1), coords(1, 2))
    frozen = replay.to_bytes()
    with pytest.raises(MemoryBudgetExceeded):
        replay.register(1, 10, np.linspace(0, 1, 13), np.ones(12), mode='uniform')
    with pytest.raises(ValueError):
        replay.offer(7, 0, coords(2, 2), coords(2, 3))
    with pytest.raises(ValueError):
        replay.register(7, 1, [0, 1], [0.5], mode='uniform')
    with pytest.raises(MemoryBudgetExceeded):
        replay.set_budget(100)
    assert replay.to_bytes() == frozen

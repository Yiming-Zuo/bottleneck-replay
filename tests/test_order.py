import jax
import jax.numpy as jnp
import numpy as np
import pytest
from bottleneck_replay.order_fit import ORDER, cosine, gradient, seed_for, targets, transitions
from bottleneck_replay.order_evaluate import common_path_metrics
from bottleneck_replay.sampler import LadderSampler
from bottleneck_replay.transport import CMCDTransport, molecular_graph

def test_order_includes_each_arrival_reference_without_future_tasks():
    assert list(transitions('ALDP')) == [('P', 'root'), ('K', 'root'), ('PK', 'P'), ('KP', 'K')]
    assert [len(targets(n)) for n in ORDER] == [13, 11, 11]
    assert 'K-512' not in targets('AP') and 'K' in targets('AP')
    assert 'P-256' not in targets('AK') and 'P' in targets('AK')
    seeds = [seed_for(j, k, b) + i for j in (3, 6) for k in (1, 2) for b in range(1, 10) for i in range(400)]
    assert len(set(seeds)) == len(seeds)
    with pytest.raises(ValueError):
        seed_for(3, 1, 10)

def test_forecast_alignment_and_balanced_full_gradient():
    assert cosine(np.zeros(3), np.ones(3)) is None
    assert cosine(np.array([2.0, -1.0]), np.array([-4.0, 2.0])) == pytest.approx(-1.0)

    def part(p, keys, a, b, u, v):
        return (0.0, {'g': jnp.stack([a.mean(), b.mean(), u.mean(), v.mean()])})
    x = np.tile(np.array([0.0, 2.0, 7.0]), (64, 1))
    observed = gradient(None, part, x, [0.0, 0.3, 1.0], jax.random.PRNGKey(3))
    np.testing.assert_allclose(observed, [1.0, 4.5, 0.15, 0.65], atol=1e-06)

def test_skl_sign_and_acceptance_clipping_match_molecular_kernel():
    graph = molecular_graph([1, 6, 8], [[0, 1], [1, 2]], masses=[1, 12, 16])
    s = LadderSampler(np.diag([0.04, 0.1, 0.1]), lambda x: 40 * jnp.sum(x * x), graph, CMCDTransport(2, 4, 1), 2)
    p = s.model.init(jax.random.PRNGKey(1), graph, s.initial)
    x = jnp.asarray(s.initial)
    y = x * 1.2
    key = jax.random.PRNGKey(94)
    ratio = s._swap(p, key, x, y, 0.0, 1.0, accelerated=True).log_ratio
    loss = s.model.symmetric_kl(p, jax.random.split(key)[0], s.graph, s.energy, x, y, 0.0, 1.0)
    assert float(-ratio / 2) == pytest.approx(float(loss), abs=0.0001)
    row = common_path_metrics(np.array([[1.0, -1.0], [-3.0, -1.0]]))
    np.testing.assert_allclose(row['skl_edges'], [0.5, 0.5])
    np.testing.assert_allclose(row['rejection'], [0.5 * (1 - np.exp(-3)), 1 - np.exp(-1)])
    with pytest.raises(ValueError):
        common_path_metrics(np.array([[np.nan]]))

def test_direction_uses_pooled_production_and_keeps_unresolved_cases():
    from bottleneck_replay.order_summary import comparison
    opposite = comparison([180, 107], [61, 305])
    assert opposite['direction'] == 1 and (not opposite['consistent'])
    assert not opposite['large_consistent']
    assert comparison([0, 0], [2, 4])['log_change'] is None
    assert comparison([4, 6], [8, 7])['large_consistent']
    assert not comparison([4, 6], [4, 7])['consistent']
    assert comparison([2, 3], [1, 4])['direction'] == 0

def test_third_order_base_resumes_mid_branch_without_restarting_anchor(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from bottleneck_replay import order_fit as src
    name_grid = {name: np.linspace(0, 1, 4) for name in ORDER}
    monkeypatch.setattr(src, 'experiment', lambda *args: (None, name_grid, name_grid, 0.0005))
    sampler = SimpleNamespace(model=SimpleNamespace(init=lambda *args: np.array([0], np.float32)), graph=None, initial=None)
    monkeypatch.setattr(src, 'components', lambda *args, **kw: (None, sampler))
    monkeypatch.setattr(src, 'loss_gradient', lambda *args: None)
    monkeypatch.setattr(src, 'pool', lambda *args: np.zeros(1, np.float32))
    monkeypatch.setattr(src, 'gradient', lambda *args: np.ones(2))
    count = 0

    def step(p, st, key, x, g):
        nonlocal count
        count += 1
        if count == 4000 + 513:
            raise RuntimeError('interrupted')
        return (np.asarray(p) + 1, np.asarray(st) + 1, 1.0, float(st[0]))
    optimizer = SimpleNamespace(init=lambda p: np.zeros_like(p))
    monkeypatch.setattr(src, 'optimizer_step', lambda *args: (optimizer, step))
    folder = src.folder(tmp_path, 3, 1, 3)
    folder.mkdir()
    args = (None, None, None, tmp_path, 3, 1, 3)
    with pytest.raises(RuntimeError, match='interrupted'):
        src.fit(*args, resume=True)
    src.fit(*args, resume=True)
    assert count == 4000 + 4 * 1024 + 1
    np.testing.assert_array_equal(np.load(folder / 'fit/P-loss.npy')[:, 1], np.arange(1024))
    for seq in ('PK', 'KP'):
        assert int(src.load_params(folder / 'fit', seq, sampler)[0]) == 4000 + 2 * 1024

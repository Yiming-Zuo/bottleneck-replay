import jax
import jax.numpy as jnp
import numpy as np
import pytest
from bottleneck_replay.anchor import compiled_sweeps, sample
from bottleneck_replay.gaussian import track_replicas
from bottleneck_replay.sampler import LadderSampler
from bottleneck_replay.transport import CMCDTransport, molecular_graph

@pytest.mark.parametrize('accelerated', [False, True, (True, False, False)])
def test_scan_uses_both_parities_and_frozen_steps(accelerated):
    graph = molecular_graph([1, 6, 8], [[0, 1], [1, 2]], masses=[1, 12, 16])
    sampler = LadderSampler(np.array([[0.04, 0, 0], [0, 0.1, 0], [0, 0, 0.1]]), lambda x: 40 * jnp.sum(x ** 2), graph, CMCDTransport(1, 4, 1), 2)
    grid = np.linspace(0, 1, 4)
    h = np.full(4, 0.0005, dtype=np.float32)
    x = sampler.initial_pool(grid)
    key = jax.random.PRNGKey(7)
    params = sampler.model.init(key, graph, x[0]) if accelerated else None
    scan = compiled_sweeps(sampler, accelerated)
    steps, (pos, logs, acc, hmc) = sample(scan, params, grid, h, x, key, 8, chunk=4)
    np.testing.assert_array_equal(h, steps)
    assert np.isnan(logs[::2, 1::2]).all() and np.isnan(logs[1::2, ::2]).all()
    assert np.max(abs(np.average(pos, axis=2, weights=[1, 12, 16]))) < 2e-07
    track_replicas(acc)
    for t in range(8):
        a, b = jax.random.split(jax.random.fold_in(key, t))
        x, hmc_ref = sampler._local(jax.random.split(a, len(x)), x, grid, h)
        np.testing.assert_allclose(hmc[t], hmc_ref, atol=2e-05)
        edges = range(t % 2, len(grid) - 1, 2)
        for i, k in zip(edges, jax.random.split(b, len(edges))):
            out = sampler._swap(params, k, x[i], x[i + 1], grid[i], grid[i + 1], accelerated=bool(np.broadcast_to(accelerated, (3,))[i]))
            assert acc[t, i] == bool(out.accepted)
            assert logs[t, i] == pytest.approx(min(0, float(out.log_ratio)), abs=0.0001)
            x = x.at[i].set(out.left).at[i + 1].set(out.right)
        np.testing.assert_allclose(pos[t], x, atol=1e-06)

def test_microbatch_differentiation_matches_full_pair_loss():
    from bottleneck_replay.anchor_fit import objective
    graph = molecular_graph([1, 6, 8], [[0, 1], [1, 2]], masses=[1, 12, 16])
    sampler = LadderSampler(np.array([[0.04, 0, 0], [0, 0.1, 0], [0, 0, 0.1]]), lambda x: 100 * jnp.sum(x ** 2), graph, CMCDTransport(2, 4, 1), 2)
    key = jax.random.PRNGKey(578)
    left = jax.random.normal(key, (4, 3, 3)) * 0.1
    right = left * 0.86
    params = sampler.model.init(key, graph, left[0])

    def mean(p):
        return jax.vmap(lambda k, x, y: sampler.model.symmetric_kl(p, k, graph, sampler.energy, x, y, 0.0, 0.4))(jax.random.split(key, 4), left, right).mean()
    expected = jax.jit(jax.value_and_grad(mean))(params)
    actual = jax.jit(lambda p: objective(sampler, p, key, left, right, 0.0, 0.4, 2))(params)
    for a, b in zip(jax.tree_util.tree_leaves(actual), jax.tree_util.tree_leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=3e-05, rtol=0.0002)

def test_anchor_resume_preserves_optimizer_and_rejects_wrong_bank(tmp_path):
    import optax
    from bottleneck_replay.anchor_fit import checkpoint, restore
    params = {'scale': jnp.array([0.1, 0.3])}
    opt = optax.adam(0.0001)
    state = opt.init(params)
    _, updated = opt.update(params, state)
    config = {'depth': 1, 'bank_seed': 23, 'encoding': 'shared'}
    checkpoint(tmp_path, params, updated, config)
    actual, restored, meta = restore(tmp_path, params, state, config)
    assert meta == config
    for a, b in zip(jax.tree_util.tree_leaves((actual, restored)), jax.tree_util.tree_leaves((params, updated)), strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match='backward_rule'):
        restore(tmp_path, params, state, dict(config, backward_rule='cmcd_control'))
    with pytest.raises(ValueError, match='sigma_nm'):
        restore(tmp_path, params, state, dict(config, sigma_nm=0.001))
    with pytest.raises(ValueError, match='bank_seed'):
        restore(tmp_path, params, state, dict(config, bank_seed=5))

def test_independent_endpoint_count_includes_only_completed_returns():
    from bottleneck_replay.anchor_audit import count_returns
    swaps = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1], [0, 1, 0]] * 10, dtype=bool)
    labels, events = track_replicas(swaps)
    assert count_returns(labels) == np.bincount(labels[1:, 0], weights=events, minlength=4).tolist()
    labels[0, 1] = labels[0, 0]
    with pytest.raises(ValueError, match='replica identity'):
        count_returns(labels)

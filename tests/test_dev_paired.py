import jax
import jax.numpy as jnp
import numpy as np
import pytest
from bottleneck_replay.anchor import compiled_sweeps, sample
from bottleneck_replay.dev_bank import step_update
from bottleneck_replay.dev_measure import batched_scan, draw, forecast
from bottleneck_replay.sampler import LadderSampler
from bottleneck_replay.transport import CMCDTransport, molecular_graph

def test_window_ignores_last_spike_and_respects_adjustment_bounds():
    block = np.ones((20, 4))
    block[:3, 0] = 0
    block[:, 1] = 0
    block[:3, 3] = 0
    block[[0, -1], 3] = block[[-1, 0], 3]
    np.testing.assert_allclose(step_update(np.ones(4), block), [1, 1 / 1.2, 1.2, 1])
    with pytest.raises(ValueError):
        step_update(np.ones(2), np.array([[0.8, np.nan]]))

def test_pooled_prediction_uses_mean_acceptance_not_mean_log_or_mean_rate():
    a = np.array([[0.1, 0.7, 0.4], [0.8, 0.2, 0.3]])
    expected = 0.5 / (1 + np.sum(1 / a.mean(axis=0) - 1))
    assert np.exp(forecast(np.log(a))['log_rate']) == pytest.approx(expected)

@pytest.mark.parametrize('mask', [True, (False, True, False)])
def test_paired_lanes_match_individual_sweeps(mask):
    graph = molecular_graph([1, 6, 8], [[0, 1], [1, 2]], masses=[1, 12, 16])
    sampler = LadderSampler(np.diag([0.04, 0.1, 0.1]), lambda x: 40 * jnp.sum(x * x), graph, CMCDTransport(1, 4, 1), 2)
    grids = [np.linspace(0, 1, 4), np.array([0.0, 0.15, 0.5, 1.0])]

    def h(g):
        return 0.001 / np.sqrt(1 + 3 * g)
    params = [sampler.model.init(jax.random.PRNGKey(i), graph, sampler.initial) for i in range(2)]
    key = jax.random.PRNGKey(90)
    out = draw(batched_scan(sampler, mask), sampler, params, grids, h, key, 8, warm=4, chunk=4)
    single = compiled_sweeps(sampler, mask)
    a, b = jax.random.split(key)
    for i, g in enumerate(grids):
        _, w = sample(single, params[i], g, h(g), sampler.initial_pool(g), a, 4, chunk=4)
        _, ref = sample(single, params[i], g, h(g), w[0][-1], b, 8, chunk=4)
        for values, expected in zip(out, ref, strict=True):
            np.testing.assert_allclose(values[i], expected, rtol=0.0003, atol=0.0001, equal_nan=True)

def test_noisy_repeat_and_no_rms_drop():
    from bottleneck_replay.dev_report import fixed, rms

    def rec(nums):
        return dict(grid=[0, 1], h=[0.1, 0.1], prediction=dict(log_rate=-3), production=[dict(steps=100, round_trips=n, work=dict(potential=500)) for n in nums])
    row = fixed({'ALDP': rec([2, 5]), 'AP': rec([0, 0]), 'old_AP': rec([3, 2])}, 'ALDP', 'AP', True)
    assert row['observed'] is None and row['e_delta'] is None and (row['old_only'] == 5)
    assert rms([None, 0.1, 0.2], [0.5, 0.25, 0.25]) is None
    assert rms([1, 0, 0], [0.5, 0.25, 0.25]) == pytest.approx(np.sqrt(0.5))

def test_restoration_uses_only_requested_edges():
    from bottleneck_replay.dev_effect import EdgeSampler, edge_lanes

    class Tiny:
        _local = None

        def _swap(self, p, key, a, b, u, v, *, accelerated):
            return p['p']
    g = np.array([0.0, 0.2, 0.4, 1.0])
    w = {'final': {'p': jnp.array([4.0, 6.0])}, 'before': {'p': jnp.array([2.0, 3.0])}}
    lanes = edge_lanes(w, {'target': ('final', g)}, {'target': [1]})
    params, _ = lanes['target']
    adapter = EdgeSampler(Tiny())
    results = jax.vmap(lambda u: adapter._swap(params, None, None, None, u, None, accelerated=True))(jnp.array(g[:-1]))
    np.testing.assert_array_equal(results, [[4, 6], [2, 3], [4, 6]])

def test_mixed_gradient_is_averaged_before_clipping_and_preserves_adam():
    import optax
    from bottleneck_replay.dev_stream import mix_update
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.0001))
    p = jnp.array([0.1, -0.4])
    _, state = opt.update(jnp.array([1.0, 1.0]), opt.init(p), p)
    a, b = (jnp.array([10.0, -3.0]), jnp.array([-3.0, 1.0]))
    dp, next_state = opt.update(0.5 * (a + b), state, p)
    q, st, n = mix_update(opt)(p, state, a, b)
    np.testing.assert_allclose(q, p + dp, rtol=1e-06)
    assert n == pytest.approx(np.linalg.norm(0.5 * (a + b)))
    for x, y in zip(jax.tree_util.tree_leaves(next_state), jax.tree_util.tree_leaves(st), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-06)

@pytest.mark.parametrize('cap', [272000, 2785280])
def test_common_admission_roundtrip_keeps_original_grid_and_budget(tmp_path, cap):
    from bottleneck_replay.dev_stream import read_history, task_id
    from bottleneck_replay.protocol import Deployment
    from bottleneck_replay.molecular_run import _write_json
    name = 'ALDP'
    state, buffer = read_history(tmp_path, 0, 11, cap=cap)
    g = [0.0, 0.23, 0.71, 1.0]
    a = dict(mask=[True, False, True], grid=g, h=[0.001] * 4, log_eta_star=-7.0)
    state.deployments[task_id(name)] = Deployment(tuple(g), tuple(a['h']), tuple(a['mask']), -7.0)
    blob = state.deployment_bytes()
    buffer.set_budget(cap - len(blob))
    tid = task_id(name)
    picked = buffer.register(tid, 22, g, [0.6, 0.5, 0.7], [0.4, 0.5, 0.5], gamma=0.5)
    for edge in picked.edges:
        buffer.offer(tid, edge, np.zeros((22, 3)), np.ones((22, 3)))
    folder = tmp_path / name
    folder.mkdir()
    (folder / 'deployment.bin').write_bytes(blob)
    (folder / 'memory.bin').write_bytes(buffer.to_bytes())
    _write_json(folder / 'run.json', dict(stream_seed=11, name=name, admission=a, status='completed'))
    clone, restored = read_history(tmp_path, 1, 11, cap=cap)
    assert restored.to_bytes() == buffer.to_bytes()
    assert clone.deployment_bytes() == blob
    assert len(blob) + restored.nbytes <= cap
    with pytest.raises(ValueError, match='storage cap'):
        read_history(tmp_path, 1, 11, cap=cap + 1)
    assert restored.sample_task(tid, 1)[0].key == buffer.sample_task(tid, 1)[0].key

def test_four_cells_include_complete_overlap():
    from bottleneck_replay.dev_effect_report import mechanism
    g = [0.0, 0.25, 0.5, 1.0]

    def fake(n):
        return dict(grid=g, prediction=dict(rejection=[0.7, 0.6, 0.7]), production=[dict(steps=1024, round_trips=n, work=dict(potential=30720))])
    cells = {tag: fake(n) for tag, n in zip(('before', 'final', 'ret_final', 'mixed', 'ret_mixed'), (10, 6, 8, 9, 11))}
    info = dict(selected=[0, 1, 2], random=[0, 1, 2], grid=g, recovery='before', random_recovery='before', pre=[cells['final']['prediction'], cells['mixed']['prediction']], H0=0.0, seed=9)
    r = mechanism(cells, info)
    assert r['distinct'] is False and r['over_random'] == 0 and (r['real_over_random'] == 0)
    assert r['H_obs'] == pytest.approx(512 * (1 / 6 - 1 / 8 - 1 / 9 + 1 / 11))

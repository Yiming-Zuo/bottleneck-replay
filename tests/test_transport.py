import numpy as np
import pytest
jax = pytest.importorskip('jax')
pytest.importorskip('haiku')
pytest.importorskip('jraph')
jnp = pytest.importorskip('jax.numpy')
from bottleneck_replay.transport import CMCDTransport, center_coordinates, molecular_graph, project_vectors, score_work, swap_work

def harmonic(x):
    return 400.0 * jnp.sum(x ** 2)

def system(steps=2):
    graph = molecular_graph([6, 1, 8], [[0, 1], [0, 2]], masses=[12.011, 1.008, 15.999])
    x = center_coordinates(jnp.array([[0.0, 0.1, 0.0], [-0.1, 0.02, 0.03], [0.15, 0.0, 0.04]]), graph.globals[0])
    model = CMCDTransport(steps=steps, num_layers=1, hidden_size=4, initial_sigma_nm=0.012)
    params = model.init(jax.random.PRNGKey(0), graph, x)
    return (model, graph, params, x)

def inv_temperature(u):
    return (0.25 + 0.75 * u) / (300.0 * 0.00831446261815324)

@pytest.mark.parametrize('steps', [1, 2])
def test_extended_target_mh_and_skl(steps):
    model, graph, params, left = system(steps)
    u, v = (0.1, 0.8)
    right = 0.4 * left
    key = jax.random.PRNGKey(123)
    pair_key, _ = jax.random.split(key)
    a_key, b_key = jax.random.split(pair_key)
    a = model.sample_path(params, a_key, graph, harmonic, left, u, v)
    b = model.sample_path(params, b_key, graph, harmonic, right, u, v, forward=False)
    for path in (a, b):
        np.testing.assert_allclose(np.average(path.positions, axis=1, weights=graph.globals[0]), 0.0, atol=1e-07)
    np.testing.assert_allclose(a.positions[0], left, atol=1e-07)
    np.testing.assert_allclose(b.positions[-1], right, atol=1e-07)

    def log_joint(first, second):
        p = model.conditional_log_density(params, graph, harmonic, first, u, v)
        q = model.conditional_log_density(params, graph, harmonic, second, u, v, forward=False)
        return -inv_temperature(u) * harmonic(first[0]) - inv_temperature(v) * harmonic(second[-1]) + p + q
    expected = log_joint(b.positions, a.positions) - log_joint(a.positions, b.positions)
    result = model.swap(params, key, graph, harmonic, left, right, u, v)
    np.testing.assert_allclose(result.log_ratio, expected, atol=2e-05)
    np.testing.assert_allclose(result.probability, np.exp(np.minimum(0.0, expected)), atol=2e-05)
    np.testing.assert_allclose(result.left, b.positions[0] if result.accepted else left, atol=1e-07)
    np.testing.assert_allclose(result.right, a.positions[-1] if result.accepted else right, atol=1e-07)
    skl = model.symmetric_kl(params, pair_key, graph, harmonic, left, right, u, v)
    np.testing.assert_allclose(skl, -0.5 * expected, atol=1e-05)

def test_density_on_projected_cartesian_subspace():
    model, graph, params, x = system(1)
    params = jax.tree_util.tree_map(jnp.zeros_like, params)
    u, v = (0.1, 1.0)
    x_next = 0.8 * x
    path = jnp.stack([x, x_next])
    sigma = model.initial_sigma_nm
    dimension = 3 * (len(x) - 1)
    for forward in (True, False):
        origin, target = (x, x_next) if forward else (x_next, x)
        beta = inv_temperature(u if forward else v)
        sign = -1
        mean = origin + sign * sigma ** 2 * beta * 800 * origin
        variance = 2 * sigma ** 2
        expected = -float(jnp.sum((target - mean) ** 2)) / (2 * variance)
        expected -= 0.5 * dimension * np.log(2 * np.pi * variance)
        actual = model.conditional_log_density(params, graph, harmonic, path, u, v, forward=forward)
        np.testing.assert_allclose(actual, expected, atol=5e-06)

def test_parameter_score_and_learning_gradient():
    model, graph, params, x = system(2)
    u, v = (0.1, 0.8)
    key = jax.random.PRNGKey(8)
    path = model.sample_path(params, key, graph, harmonic, x, u, v).positions
    score = model.path_score(params, graph, harmonic, path, u, v)

    def shifted(offset):
        return {**params, '~': {**params['~'], 'log_diffusion': params['~']['log_diffusion'].at[0].add(offset)}}

    def finite_difference(func, h=0.002):
        return (func(shifted(h)) - func(shifted(-h))) / (2 * h)

    def density(p):
        return model.conditional_log_density(p, graph, harmonic, path, u, v)

    def skl(p):
        return model.symmetric_kl(p, key, graph, harmonic, x, x * 0.2, u, v)
    for objective, grad in ((density, score), (skl, jax.grad(skl)(params))):
        actual = grad['~']['log_diffusion'][0]
        np.testing.assert_allclose(actual, finite_difference(objective), rtol=0.04, atol=0.003)
        assert all((np.isfinite(arr).all() for arr in jax.tree_util.tree_leaves(grad)))

def test_cached_work_and_plain_exchange():
    calls = []
    model, graph, params, x = system(2)

    def counted(x):
        calls.append(x.shape)
        return harmonic(x)
    for accelerated in (True, False):
        calls.clear()
        result = model.swap(params, jax.random.PRNGKey(4), graph, counted, x, x * 0.2, 0.0, 1.0, accelerated=accelerated)
        assert len(calls) == swap_work(2, accelerated).potential
        if not accelerated:
            expected = (inv_temperature(1.0) - inv_temperature(0.0)) * (harmonic(x * 0.2) - harmonic(x))
            np.testing.assert_allclose(result.log_ratio, expected)
            assert swap_work(2, False) == (2, 0, 0)
    assert swap_work(2) == (6, 6, 6)
    path = model.sample_path(params, jax.random.PRNGKey(4), graph, harmonic, x, 0.0, 1.0).positions
    calls.clear()
    model.path_score(params, graph, counted, path, 0.0, 1.0, forward=False)
    assert len(calls) == score_work(2).potential == 2

def test_shared_graph_model_endpoints_and_rigid_transforms():
    model, graph, params, x = system()

    def field(graph, x, u, v):
        return model._network.apply(params, graph, x, u, v, 0.5)[0]
    before = field(graph, x, 0.1, 0.75)
    rotation = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    after = field(graph, x @ rotation + 0.3, 0.1, 0.75)
    np.testing.assert_allclose(before @ rotation, after, atol=4e-08)
    assert np.max(np.abs(before - field(graph, x, 0.3, 0.9))) > 0
    g2 = molecular_graph([6, 8], [[0, 1]], masses=[12.011, 15.999])
    assert field(g2, x[:2], 0.2, 0.7).shape == (2, 3)

def test_physical_com_gauge_and_tangent_projection():
    from scipy.linalg import null_space
    _, graph, _, x = system()
    masses = np.asarray(graph.globals[0])
    basis = null_space(masses[None, :].astype(float))
    raw = np.asarray(x) + np.array([1.3, 0.1, -0.7], dtype=np.float32)
    np.testing.assert_allclose(center_coordinates(raw, masses), x, atol=2e-07)
    projected = project_vectors(raw, masses)
    np.testing.assert_allclose(projected, basis @ (basis.T @ raw), atol=2e-07)
    assert np.linalg.norm(projected - x) > 0.1
    assert np.linalg.norm(x.mean(axis=0)) > 0.001
    np.testing.assert_allclose(np.average(x, axis=0, weights=masses), 0, atol=1e-07)

@pytest.mark.parametrize('depth', [1, 2])
def test_printed_comparator_uses_its_own_reverse_density(depth):
    from dataclasses import replace
    model, graph, params, x = system(depth)
    assert model.backward_rule == 'cmcd_control'
    alt = replace(model, backward_rule='apt_print')
    for k in range(depth + 1):
        p = model._local(params, graph, harmonic, x, 0.2, 0.6, k)
        q = alt._local(params, graph, harmonic, x, 0.2, 0.6, k)
        np.testing.assert_allclose(q.forward_mean, p.forward_mean)
        np.testing.assert_allclose(p.backward_mean + q.backward_mean, 2 * x, atol=2e-07)
        np.testing.assert_allclose(q.scale, p.scale)
    for forward in (True, False):
        path = alt.sample_path(params, jax.random.PRNGKey(23), graph, harmonic, x, 0.2, 0.6, forward=forward)

        def log_q(direction):
            return alt.conditional_log_density(params, graph, harmonic, path.positions, 0.2, 0.6, forward=direction)
        expected = inv_temperature(0.2) * harmonic(path.positions[0]) - inv_temperature(0.6) * harmonic(path.positions[-1]) + log_q(False) - log_q(True)
        np.testing.assert_allclose(path.log_weight, expected, atol=2e-05)

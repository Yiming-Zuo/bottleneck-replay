import jax
import jax.numpy as jnp
import numpy as np
from bottleneck_replay.local_refresh import RepeatedLocal
from bottleneck_replay.sampler import LadderSampler
from bottleneck_replay.transport import molecular_graph, CMCDTransport

def test_four_moves_refresh_momenta_and_only_charge_one_exchange():
    graph = molecular_graph([1, 6, 8], [[0, 1], [1, 2]], masses=[1, 12, 16])
    s = LadderSampler(np.diag([0.04, 0.1, 0.1]), lambda x: 40 * jnp.sum(x * x), graph, CMCDTransport(2, 4, 1), 5)
    keys = jax.random.split(jax.random.PRNGKey(1717), 7)
    grid = jnp.linspace(0, 1, 7)
    h = jnp.full(7, 0.001)
    x = s.initial_pool(grid)
    single, ref = s._local(keys, x, grid, h)
    np.testing.assert_array_equal(RepeatedLocal(s, 1)._local(keys, x, grid, h)[0], single)
    four = RepeatedLocal(s, 4)
    actual, mean_prob = jax.jit(four._local)(keys, x, grid, h)
    y = single
    for i in range(1, 4):
        y, prob = s._local(jax.vmap(lambda key: jax.random.fold_in(key, i))(keys), y, grid, h)
        ref += prob
    np.testing.assert_allclose(actual, y, atol=1e-06)
    np.testing.assert_allclose(mean_prob, ref / 4, atol=1e-05)
    mask = np.ones(6, dtype=bool)
    for parity in (0, 1):
        before = s.sweep_work(grid, mask, parity)
        after = four.sweep_work(grid, mask, parity)
        assert before.potential == 60 and after.potential == 186
        assert before.network == after.network == 18

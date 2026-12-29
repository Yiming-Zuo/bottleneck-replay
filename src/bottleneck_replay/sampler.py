from dataclasses import dataclass
import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import null_space
from .protocol import Work
from .schedule import validate_ladder
from .transport import center_coordinates, swap_work

def random_key(rng):
    return jax.random.PRNGKey(rng.integers(0, 2 ** 32, dtype=np.uint32))

@dataclass(frozen=True)
class Sweep:
    positions: np.ndarray
    acceptance: np.ndarray
    accepted: np.ndarray
    hmc_acceptance: np.ndarray
    work: Work
    log_acceptance: np.ndarray

class LadderSampler:

    def __init__(self, positions_nm, energy, graph, model, leapfrog_steps, moves=1):
        from .molecules import reduced_energy
        if leapfrog_steps < 1:
            raise ValueError('at least one leapfrog step is required')
        self.initial = np.array(positions_nm, dtype=np.float32, copy=True)
        masses = np.asarray(graph.globals[0], dtype=np.float64)
        self.initial -= np.average(self.initial, axis=0, weights=masses)
        self.model, self.graph, self.energy = (model, graph, energy)
        self.leapfrog_steps = leapfrog_steps
        self.moves = moves
        self._basis = jnp.asarray(null_space(masses[None, :]).T, dtype=jnp.float32)
        inverse_mass = jnp.ones(self._basis.shape[0] * 3, dtype=jnp.float32)
        hmc = blackjax.hmc.build_kernel()

        def local_move(key, x, u, step_size):

            def cartesian(z):
                return jnp.matmul(self._basis.T, z, precision=jax.lax.Precision.HIGHEST)

            def density(z):
                return -reduced_energy(energy, cartesian(z), u)
            centered = center_coordinates(x, graph.globals[0])
            initial = jnp.matmul(self._basis, centered, precision=jax.lax.Precision.HIGHEST)
            state = blackjax.hmc.init(initial, density)
            state, info = hmc(key, state, density, step_size, inverse_mass, leapfrog_steps)
            return (cartesian(state.position), info.acceptance_rate)
        self._local = jax.jit(jax.vmap(local_move))

        def swap(params, key, a, b, u, v, accelerated):
            return model.swap(params, key, graph, energy, a, b, u, v, accelerated=accelerated)
        self._swap = jax.jit(swap, static_argnames=('accelerated',))

    def initial_pool(self, ladder):
        return np.repeat(self.initial[None, :, :], len(ladder), axis=0)

    def sweep_work(self, ladder, accelerated, parity):
        calls = self.moves * len(ladder) * (self.leapfrog_steps + 1)
        work = Work(calls, calls)
        for edge in range(parity, len(ladder) - 1, 2):
            count = swap_work(self.model.steps, accelerated=bool(accelerated[edge]))
            work += Work(count.potential, count.gradient, count.network)
        return work

    def sweep(self, parameters, positions, ladder, step_sizes, accelerated, parity, rng, *, overrides=None):
        grid = validate_ladder(ladder)
        points = np.asarray(positions)
        step_sizes = np.asarray(step_sizes)
        mask = np.asarray(accelerated)
        if parity not in (0, 1) or points.shape != (len(grid), *self.initial.shape) or step_sizes.shape != grid.shape or (not np.all(np.isfinite(step_sizes) & (step_sizes > 0))) or (mask.shape != (len(grid) - 1,)) or (mask.dtype != np.bool_):
            raise ValueError('incompatible ladder, positions, steps, edge mask or parity')
        local, hmc_alpha = (points, 0.0)
        for _ in range(self.moves):
            local, acceptance = self._local(jax.random.split(random_key(rng), len(grid)), local, grid, step_sizes)
            hmc_alpha = hmc_alpha + acceptance / self.moves
        coords = np.array(local, copy=True)
        alpha = np.full(len(grid) - 1, np.nan)
        log_alpha = np.full_like(alpha, np.nan)
        accepted = np.zeros(len(alpha), dtype=bool)
        for edge in range(parity, len(alpha), 2):
            active = bool(mask[edge])
            params = (overrides or {}).get(edge, parameters)
            out = self._swap(params, random_key(rng), coords[edge], coords[edge + 1], grid[edge], grid[edge + 1], accelerated=active)
            coords[edge], coords[edge + 1] = (out.left, out.right)
            alpha[edge], accepted[edge] = (float(out.probability), bool(out.accepted))
            log_alpha[edge] = np.minimum(float(out.log_ratio), 0.0)
        if not np.isfinite(coords).all() or not np.isfinite(hmc_alpha).all() or (not np.isfinite(alpha[parity::2]).all()):
            raise FloatingPointError('nonfinite HMC or swap result')
        return Sweep(coords, alpha, accepted, np.asarray(hmc_alpha), self.sweep_work(grid, mask, parity), log_alpha)

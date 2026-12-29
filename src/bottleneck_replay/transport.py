from dataclasses import dataclass, field
from typing import NamedTuple
import haiku as hk
import jax
import jax.numpy as jnp
import jraph
import numpy as np
from ._vendor.egnn_jax.egnn import EGNN
from .molecules import inverse_thermal_energy

def center_coordinates(x, masses):
    masses = jnp.asarray(masses, dtype=x.dtype)
    return x - jnp.sum(x * masses[:, None], axis=-2, keepdims=True) / jnp.sum(masses)

def project_vectors(vectors, masses):
    masses = jnp.asarray(masses, dtype=vectors.dtype)
    normal = masses / jnp.linalg.norm(masses)
    component = jnp.sum(vectors * normal[:, None], axis=-2, keepdims=True)
    return vectors - normal[:, None] * component

def molecular_graph(atomic_numbers, bonds, *, masses=None):
    atoms = np.asarray(atomic_numbers)
    if atoms.ndim != 1 or len(atoms) < 2 or atoms.dtype.kind not in 'iu':
        raise ValueError('atomic_numbers must be an integer vector with at least two atoms')
    if np.any((atoms < 1) | (atoms > 118)):
        raise ValueError('invalid atomic number')
    if masses is None:
        raise ValueError('supply the atomic masses in daltons for the constrained target')
    masses = np.asarray(masses, dtype=np.float32)
    if masses.shape != atoms.shape or not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError('each atom requires a finite positive mass')
    bonds = np.asarray(bonds)
    if bonds.size == 0:
        bonds = np.empty((0, 2), dtype=np.int32)
    if bonds.ndim != 2 or bonds.shape[1] != 2 or bonds.dtype.kind not in 'iu' or np.any((bonds < 0) | (bonds >= len(atoms))) or np.any(bonds[:, 0] == bonds[:, 1]):
        raise ValueError('invalid bond indices')
    bonded = np.zeros((len(atoms), len(atoms)), dtype=np.float32)
    bonded[bonds[:, 0], bonds[:, 1]] = 1
    bonded[bonds[:, 1], bonds[:, 0]] = 1
    send, receive = np.where(~np.eye(len(atoms), dtype=bool))
    return jraph.GraphsTuple(nodes=jax.nn.one_hot(jnp.asarray(atoms), 119), edges=jnp.asarray(bonded[send, receive, None]), receivers=jnp.asarray(receive), senders=jnp.asarray(send), globals=jnp.asarray(masses[None, :]), n_node=jnp.array([len(atoms)]), n_edge=jnp.array([len(send)]))

class KernelWork(NamedTuple):
    potential: int
    gradient: int
    network: int

def swap_work(steps, accelerated=True):
    if not accelerated:
        return KernelWork(2, 0, 0)
    count = 2 * (steps + 1)
    return KernelWork(count, count, count)

def score_work(steps):
    return KernelWork(steps, steps, steps)

class Path(NamedTuple):
    positions: jax.Array
    log_weight: jax.Array

class Swap(NamedTuple):
    left: jax.Array
    right: jax.Array
    probability: jax.Array
    accepted: jax.Array
    log_ratio: jax.Array

class _Local(NamedTuple):
    log_target: jax.Array
    forward_mean: jax.Array
    backward_mean: jax.Array
    scale: jax.Array

def _log_normal(x, mean, scale):
    dimension = (x.shape[0] - 1) * x.shape[1]
    z = (x - mean) / scale
    return -0.5 * jnp.sum(z * z) - dimension * (jnp.log(scale) + 0.5 * np.log(2 * np.pi))

@dataclass(frozen=True)
class CMCDTransport:
    steps: int = 1
    hidden_size: int = 64
    num_layers: int = 4
    initial_sigma_nm: float = 0.002
    backward_rule: str = 'cmcd_control'
    _network: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if self.backward_rule not in ('apt_print', 'cmcd_control'):
            raise ValueError('unknown backward kernel')
        if self.steps not in (1, 2) or self.hidden_size < 1 or self.num_layers < 1:
            raise ValueError('use K=1 or K=2 and positive network dimensions')
        if not np.isfinite(self.initial_sigma_nm) or self.initial_sigma_nm <= 0:
            raise ValueError('initial_sigma_nm must be finite and positive')

        def control(graph, x, u, v, s):
            context = jnp.asarray([u, v, s], dtype=x.dtype)
            nodes = jnp.concatenate((graph.nodes, jnp.broadcast_to(context, (len(x), 3))), axis=-1)
            features, out = EGNN(self.hidden_size, 1, num_layers=self.num_layers)(graph._replace(nodes=nodes), x, edge_attribute=graph.edges)
            diffusion = hk.get_parameter('log_diffusion', (4,), x.dtype, init=jnp.zeros)
            warp = hk.get_parameter('path_warp', (3,), x.dtype, init=jnp.zeros)
            sigma = self.initial_sigma_nm * jnp.exp(jnp.tanh(diffusion @ jnp.stack((1.0, u, v, s))))
            stretch = jnp.exp(jnp.tanh(warp @ jnp.stack((1.0, u, v))))
            phi = s / (s + (1.0 - s) * stretch)
            drift = (out - x) * (1.0 + jnp.tanh(features))
            return (project_vectors(drift, graph.globals[0]), sigma, phi)
        object.__setattr__(self, '_network', hk.without_apply_rng(hk.transform(control)))

    def init(self, key, graph, x):
        return self._network.init(key, graph, center_coordinates(jnp.asarray(x), graph.globals[0]), 0.0, 1.0, 0.0)

    def _local(self, params, graph, energy, x, u, v, index):
        drift, sigma, phi = self._network.apply(params, graph, x, u, v, index / self.steps)
        value, gradient = jax.value_and_grad(energy)(x)
        beta = inverse_thermal_energy(u + phi * (v - u))
        score = -beta * project_vectors(gradient, graph.globals[0])
        step = 1.0 / self.steps
        offset = step * sigma ** 2 * score
        middle = x + step * drift
        backward = middle - offset if self.backward_rule == 'apt_print' else x - step * drift + offset
        return _Local(-beta * value, middle + offset, backward, jnp.sqrt(2 * step) * sigma)

    def sample_path(self, params, key, graph, energy, x, u, v, *, forward=True):
        state = center_coordinates(jnp.asarray(x), graph.globals[0])
        times = list(range(self.steps + 1))
        if not forward:
            times.reverse()
        local = self._local(params, graph, energy, state, u, v, times[0])
        start_target = local.log_target
        conditional_ratio = jnp.asarray(0.0, state.dtype)
        states = [state]
        for time, noise_key in zip(times[1:], jax.random.split(key, self.steps)):
            mean = local.forward_mean if forward else local.backward_mean
            noise = project_vectors(jax.random.normal(noise_key, state.shape, dtype=state.dtype), graph.globals[0])
            proposal = project_vectors(mean + local.scale * noise, graph.globals[0])
            other = self._local(params, graph, energy, proposal, u, v, time)
            if forward:
                log_q = _log_normal(state, other.backward_mean, other.scale)
                log_p = _log_normal(proposal, local.forward_mean, local.scale)
            else:
                log_q = _log_normal(proposal, local.backward_mean, local.scale)
                log_p = _log_normal(state, other.forward_mean, other.scale)
            conditional_ratio = conditional_ratio + (log_q - log_p)
            states.append(proposal)
            state, local = (proposal, other)
        endpoint_ratio = local.log_target - start_target
        if not forward:
            states.reverse()
            endpoint_ratio = -endpoint_ratio
        return Path(jnp.stack(states), endpoint_ratio + conditional_ratio)

    def conditional_log_density(self, params, graph, energy, path, u, v, *, forward=True):
        if path.shape != (self.steps + 1, graph.nodes.shape[0], 3):
            raise ValueError('path must contain K+1 Cartesian states on this graph')
        terms = []
        for k in range(self.steps):
            index, target = (k, k + 1) if forward else (k + 1, k)
            local = self._local(params, graph, energy, path[index], u, v, index)
            mean = local.forward_mean if forward else local.backward_mean
            terms.append(_log_normal(path[target], mean, local.scale))
        return jnp.sum(jnp.stack(terms))

    def path_score(self, params, graph, energy, path, u, v, *, forward=True):
        return jax.grad(self.conditional_log_density)(params, graph, energy, jax.lax.stop_gradient(path), u, v, forward=forward)

    def _pair(self, params, key, graph, energy, x_left, x_right, u, v):
        a, b = jax.random.split(key)
        return (self.sample_path(params, a, graph, energy, x_left, u, v), self.sample_path(params, b, graph, energy, x_right, u, v, forward=False))

    def symmetric_kl(self, params, key, graph, energy, x_left, x_right, u, v):
        a, b = self._pair(params, key, graph, energy, x_left, x_right, u, v)
        return 0.5 * (b.log_weight - a.log_weight)

    def swap(self, params, key, graph, energy, x_left, x_right, u, v, *, accelerated=True):
        pair_key, accept_key = jax.random.split(key)
        x_left = center_coordinates(x_left, graph.globals[0])
        x_right = center_coordinates(x_right, graph.globals[0])
        if accelerated:
            a, b = self._pair(params, pair_key, graph, energy, x_left, x_right, u, v)
            log_ratio = a.log_weight - b.log_weight
            left, right = (b.positions[0], a.positions[-1])
        else:
            log_ratio = (inverse_thermal_energy(v) - inverse_thermal_energy(u)) * (energy(x_right) - energy(x_left))
            left, right = (x_right, x_left)
        probability = jnp.exp(jnp.minimum(0.0, log_ratio))
        accepted = jax.random.uniform(accept_key) < probability
        return Swap(jnp.where(accepted, left, x_left), jnp.where(accepted, right, x_right), probability, accepted, log_ratio)

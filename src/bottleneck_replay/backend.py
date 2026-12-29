import copy
from dataclasses import dataclass
import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree
from .ledger import AcceptanceBlocks
from .molecules import TASKS, build_dmff_energy, load_molecule
from .protocol import PreparedTask, Work
from .sampler import LadderSampler, random_key
from .schedule import tune_schedule
from .transport import molecular_graph, score_work, swap_work

def _times(work, count):
    return Work(count * work.potential, count * work.gradient, count * work.network, count * getattr(work, 'potential_hvp', 0), count * getattr(work, 'network_backward', 0))

def _edge_mask(accelerated, n_edges):
    if isinstance(accelerated, (bool, np.bool_)):
        return np.full(n_edges, bool(accelerated), dtype=bool)
    mask = np.asarray(accelerated)
    if mask.ndim != 1 or len(mask) != n_edges or mask.dtype != np.bool_:
        raise ValueError(f'expected a bool or length-{n_edges} boolean edge mask')
    return mask

def _acceptance_block_moments(step_log_acceptance, start_parity):
    count, n_edges = step_log_acceptance.shape
    n_pairs = count // 2
    if n_pairs < 2:
        return (None, None)
    n_blocks = 16 if n_pairs >= 16 else min(n_pairs, 8)
    starts = np.arange(n_blocks) * n_pairs // n_blocks
    residuals = np.empty((n_blocks, n_edges), dtype=np.float64)
    block_shares = np.empty_like(residuals)
    for offset in (0, 1):
        edges = slice((start_parity + offset) % 2, None, 2)
        logs = step_log_acceptance[offset::2, edges]
        peak = np.max(logs, axis=0)
        scaled = np.exp(logs - np.where(np.isneginf(peak), 0.0, peak))
        sums = np.add.reduceat(scaled, starts, axis=0)
        total = sums.sum(axis=0)
        weights = (np.diff(np.append(starts, len(logs))) / len(logs))[:, None]
        shares = np.divide(sums, total, out=np.broadcast_to(weights, sums.shape).copy(), where=total != 0)
        residuals[:, edges] = (shares - weights) / np.sqrt(weights)
        block_shares[:, edges] = np.where(total > 0, shares, 0.0)
    return (residuals.T @ residuals / (n_blocks - 1), block_shares)

def _joint_block_relative_acceptance_cov(step_log_acceptance: np.ndarray, start_parity: int) -> np.ndarray | None:
    return _acceptance_block_moments(step_log_acceptance, start_parity)[0]

@dataclass(frozen=True)
class SamplingConfig:
    edges: int
    leapfrog_steps: int
    warmup_steps: int
    probe_steps: int
    fresh_steps: int
    fisher_pairs: int
    tuning_rounds: int
    initial_step_nm: float
    learning_rate: float
    moves: int = 1

    def __post_init__(self):
        for name in ('moves', 'edges', 'leapfrog_steps', 'warmup_steps', 'probe_steps', 'fresh_steps', 'fisher_pairs', 'tuning_rounds'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.probe_steps < 2:
            raise ValueError('probes must attempt both parities')
        for name in ('initial_step_nm', 'learning_rate'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')

class MolecularBackend:

    def __init__(self, model, config, load):
        self.model, self.config, self._load = (model, config, load)
        self._molecules, self._samplers, self._grads = ({}, {}, {})
        self._paths, self._scores = ({}, {})
        self._chain = None
        self._optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(config.learning_rate))
        self._opt_state = None

    @classmethod
    def from_directory(cls, data_dir, model, sampler_config):
        names = tuple(TASKS)

        def load(task):
            if task < 0 or task >= len(names):
                raise ValueError(f'unknown molecular task id {task}')
            molecule = load_molecule(names[task], data_dir)
            return (molecule, build_dmff_energy(molecule, precision='single'))
        return cls(model, sampler_config, load)

    def sampler(self, task):
        if task not in self._samplers:
            molecule, energy = self._load(task)
            graph = molecular_graph(molecule.atomic_numbers, molecule.bonds, masses=molecule.masses_dalton)
            sampler = LadderSampler(molecule.positions_nm, energy, graph, self.model, self.config.leapfrog_steps, self.config.moves)
            self._molecules[task] = molecule
            self._samplers[task] = sampler

            def loss(params, key, left, right, lo, hi):
                return self.model.symmetric_kl(params, key, graph, energy, left, right, lo, hi)

            def draw_path(params, key, x, lo, hi, forward):
                return self.model.sample_path(params, key, graph, energy, x, lo, hi, forward=forward)

            def fisher(params, positions, lo, hi, forward):
                score = self.model.path_score(params, graph, energy, positions, lo, hi, forward=forward)
                return ravel_pytree(score)[0]
            self._grads[task] = jax.jit(jax.value_and_grad(loss))
            self._paths[task] = jax.jit(draw_path, static_argnames=('forward',))
            self._scores[task] = jax.jit(fisher, static_argnames=('forward',))
        return self._samplers[task]

    def molecule(self, task):
        self.sampler(task)
        return self._molecules[task]

    def initial_parameters(self, task, rng):
        sampler = self.sampler(task)
        return self.model.init(random_key(rng), sampler.graph, jnp.asarray(sampler.initial))

    def fork(self):
        fork = copy.copy(self)
        fork._chain = copy.deepcopy(self._chain)
        return fork

    def end_arrival(self):
        self._chain = None
        self._opt_state = None

    def _trajectory(self, params, task, ladder, stepsizes, active, count, rng, *, adapt=False, initial=None, parity=0, measure=False, record_steps=False):
        sampler = self.sampler(task)
        x = sampler.initial_pool(ladder) if initial is None else initial
        h = np.array(stepsizes, dtype=np.float32)
        mask = _edge_mask(active, len(ladder) - 1)
        log_totals = np.full(len(mask), -np.inf)
        attempts = np.zeros(len(mask), dtype=int)
        step_logs = np.full((count, len(mask)), np.nan, dtype=np.float64) if measure and record_steps else None
        work = Work()
        for i in range(count):
            p = (i + parity) % 2
            row = sampler.sweep(params, x, ladder, h, mask, p, rng)
            x = row.positions
            work += row.work
            if adapt:
                h *= np.where(row.hmc_acceptance > 0.9, 1.2, np.where(row.hmc_acceptance < 0.8, 1 / 1.2, 1.0))
            if measure:
                log_totals[p::2] = np.logaddexp(log_totals[p::2], row.log_acceptance[p::2])
                attempts[p::2] += 1
                if step_logs is not None:
                    step_logs[i, p::2] = row.log_acceptance[p::2]
        if not measure:
            return (x, h, None, work)
        log_means = np.minimum(log_totals - np.log(attempts), 0.0)
        if record_steps:
            cov, shares = _acceptance_block_moments(step_logs, parity)
            return (x, h, (log_means, AcceptanceBlocks.from_shares(log_means, cov, shares)), work)
        return (x, h, log_means, work)

    def probe(self, params, task, ladder, stepsizes, accelerated, rng):
        log_means, work = self.probe_log_acceptance(params, task, ladder, stepsizes, accelerated, rng)
        return (-np.expm1(log_means), work)

    def probe_with_blocks(self, params, task, ladder, stepsizes, accelerated, rng):
        cfg = self.config
        x, _, _, warm = self._trajectory(params, task, ladder, stepsizes, accelerated, cfg.warmup_steps, rng)
        _, _, stats_pair, work = self._trajectory(params, task, ladder, stepsizes, accelerated, cfg.probe_steps, rng, initial=x, parity=cfg.warmup_steps % 2, measure=True, record_steps=True)
        return (stats_pair, warm + work)

    def probe_with_stats(self, params, task, ladder, stepsizes, accelerated, rng):
        (log_means, blocks), work = self.probe_with_blocks(params, task, ladder, stepsizes, accelerated, rng)
        return ((log_means, blocks.covariance), work)

    def probe_log_acceptance(self, params, task, ladder, stepsizes, accelerated, rng):
        (log_means, _), work = self.probe_with_stats(params, task, ladder, stepsizes, accelerated, rng)
        return (log_means, work)

    def step_potential_cost(self, task, ladder, accelerated) -> float:
        sampler = self.sampler(task)
        mask = _edge_mask(accelerated, len(ladder) - 1)
        even = sampler.sweep_work(ladder, mask, 0).potential
        odd = sampler.sweep_work(ladder, mask, 1).potential
        return 0.5 * (even + odd)

    def initialize(self, params, task, rng):
        cfg = self.config
        self.end_arrival()
        grid = np.linspace(0.0, 1.0, cfg.edges + 1)
        h = np.full(len(grid), cfg.initial_step_nm)
        _, h, _, total = self._trajectory(params, task, grid, h, True, cfg.warmup_steps, rng, adapt=True)
        return (PreparedTask(tuple(grid), None, len(self.sampler(task).initial), tuple(h)), total)

    def tune_grid(self, params, task, rng):
        cfg = self.config
        prepared, total = self.initialize(params, task, rng)
        grid, h = (np.asarray(prepared.ladder), np.asarray(prepared.step_sizes))
        for _ in range(cfg.tuning_rounds):
            r, work = self.probe(params, task, grid, h, True, rng)
            total += work
            tuned = tune_schedule(grid, r)
            h = np.interp(tuned, grid, h)
            grid = tuned
        return (PreparedTask(tuple(grid), None, prepared.n_atoms, tuple(h)), total)

    def prepare(self, params, task, rng):
        prepared, total = self.tune_grid(params, task, rng)
        grid, h = (prepared.ladder, prepared.step_sizes)
        (base_logs, base_blocks), work = self.probe_with_blocks(params, task, grid, h, False, rng)
        base = -np.expm1(base_logs)
        return (PreparedTask(tuple(grid), tuple(base), len(self.sampler(task).initial), tuple(h), base_log_acceptance=tuple(map(float, base_logs)), base_rel_acceptance_cov=base_blocks.covariance, base_single_block_edges=base_blocks.single_block_edges), total + work)

    def counted_reference(self, params, task, grid, h, mask, rng):
        from .evaluation import evaluate_kernel
        from .protocol import FrozenKernel
        n = self.config.warmup_steps
        x, _, _, warm = self._trajectory(params, task, grid, h, mask, n, rng, parity=n % 2)
        kernel = FrozenKernel(params, task, grid, h, mask)
        trace = evaluate_kernel(self.sampler(task), kernel, x, steps=self.config.probe_steps, seed=int(rng.integers(2 ** 63)))
        return ((int(trace.trip_events.sum()), trace.work.potential), warm + trace.work)

    def paired_probe(self, params, task, grid, h, multiplier, rng):
        sampler = self.sampler(task)
        n = self.config.probe_steps * multiplier
        x, _, _, work = self._trajectory(params, task, grid, h, False, self.config.warmup_steps, rng, parity=self.config.warmup_steps % 2)
        plain = (False,) * (len(grid) - 1)
        totals = np.full((2, len(plain)), -np.inf)
        for t in range(n):
            parity = t % 2
            row = sampler.sweep(params, x, grid, h, plain, parity, rng)
            x = row.positions
            work += row.work
            for j in range(parity, len(plain), 2):
                left, right = x[j:j + 2]
                if row.accepted[j]:
                    left, right = (right, left)
                out = sampler._swap(params, random_key(rng), left, right, grid[j], grid[j + 1], accelerated=True)
                work += Work(*swap_work(self.model.steps))
                totals[:, j] = np.logaddexp(totals[:, j], (row.log_acceptance[j], np.minimum(0.0, float(out.log_ratio))))
        attempts = (n + 1 - np.arange(len(plain)) % 2) // 2
        logs = np.minimum(0.0, totals - np.log(attempts))
        if np.isnan(logs).any():
            raise FloatingPointError('invalid paired acceptance')
        return (tuple(logs), work)

    def fresh(self, params, task, ladder, stepsizes, rng):
        pairs, work = self.admission_pairs(params, task, ladder, stepsizes, rng)
        return (pairs[int(rng.integers(len(pairs)))], work)

    def admission_pairs(self, params, task, ladder, stepsizes, rng):
        key = (task, tuple(ladder), tuple(stepsizes))
        cost = Work()
        if self._chain is None or self._chain[0] != key:
            x, _, _, cost = self._trajectory(params, task, ladder, stepsizes, True, self.config.warmup_steps, rng)
            parity = self.config.warmup_steps % 2
        else:
            _, x, parity = self._chain
        n = self.config.fresh_steps
        x, _, _, work = self._trajectory(params, task, ladder, stepsizes, True, n, rng, initial=x, parity=parity)
        self._chain = (key, x, (parity + n) % 2)
        return ([(i, x[i].copy(), x[i + 1].copy()) for i in range(len(ladder) - 1)], cost + work)

    def update(self, params, samples, ewc, rng):
        if not samples:
            raise ValueError('update requires a nonempty adjacent-pair batch')
        add = jax.tree_util.tree_map
        gradient = None
        for pair in samples:
            self.sampler(pair.task_id)
            value, g = self._grads[pair.task_id](params, random_key(rng), pair.left, pair.right, pair.lower, pair.upper)
            if not np.isfinite(float(value)):
                raise FloatingPointError('nonfinite symmetric KL')
            gradient = g if gradient is None else add(jnp.add, gradient, g)
        gradient = add(lambda x: x / len(samples), gradient)
        if ewc is not None and ewc.terms:
            gradient = add(jnp.add, gradient, jax.grad(ewc.penalty)(params))
        if self._opt_state is None:
            self._opt_state = self._optimizer.init(params)
        updates, self._opt_state = self._optimizer.update(gradient, self._opt_state, params)
        result = optax.apply_updates(params, updates)
        if not all((np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(result))):
            raise FloatingPointError('nonfinite CMCD parameter update')
        return (result, self._update_work(len(samples)))

    def fisher_scores(self, params, task, ladder, stepsizes, rng):
        scores, work = ([], Work())
        for _ in range(self.config.fisher_pairs):
            (edge, left, right), draw = self.fresh(params, task, ladder, stepsizes, rng)
            work += draw
            lo, hi = ladder[edge:edge + 2]
            for x, forward in ((left, True), (right, False)):
                path = self._paths[task](params, random_key(rng), x, lo, hi, forward=forward)
                if not np.isfinite(float(path.log_weight)):
                    raise FloatingPointError('nonfinite Fisher path weight')
                scores.append(self._scores[task](params, path.positions, lo, hi, forward=forward))
            work += self._fisher_work()
        return (np.stack(scores), work)

    def _update_work(self, n_pairs):
        k = self.model.steps
        return _times(Work(*swap_work(k), potential_hvp=2 * k, network_backward=2 * (k + 1)), n_pairs)

    def _fisher_work(self):
        k = self.model.steps
        return Work(*swap_work(k), network_backward=2 * k) + _times(score_work(k), 2)

    def work_bound(self, operation, *args):
        cfg = self.config
        if operation == 'update':
            return self._update_work(len(args[1]))
        task = args[1]
        sampler = self.sampler(task)
        grid = np.linspace(0, 1, cfg.edges + 1) if operation in ('initialize', 'prepare', 'tune_grid') else args[2]

        def sweeps(n, active, start=0):
            mask = _edge_mask(active, len(grid) - 1)
            costs = [sampler.sweep_work(grid, mask, i) for i in (0, 1)]
            return _times(costs[start], (n + 1) // 2) + _times(costs[1 - start], n // 2)

        def probe_cost(active):
            return sweeps(cfg.warmup_steps, active) + sweeps(cfg.probe_steps, active, cfg.warmup_steps % 2)
        if operation == 'initialize':
            return sweeps(cfg.warmup_steps, True)
        if operation == 'counted_reference':
            return sweeps(cfg.warmup_steps, args[4], cfg.warmup_steps % 2) + sweeps(cfg.probe_steps, args[4])
        if operation == 'paired_probe':
            n = cfg.probe_steps * args[4]
            attempts = n // 2 * cfg.edges + n % 2 * ((cfg.edges + 1) // 2)
            return sweeps(cfg.warmup_steps, False, cfg.warmup_steps % 2) + sweeps(n, False) + _times(swap_work(self.model.steps), attempts)
        if operation == 'tune_grid':
            return sweeps(cfg.warmup_steps, True) + _times(probe_cost(True), cfg.tuning_rounds)
        if operation == 'prepare':
            return sweeps(cfg.warmup_steps, True) + _times(probe_cost(True), cfg.tuning_rounds) + probe_cost(False)
        if operation in ('probe', 'probe_log_acceptance', 'probe_with_stats', 'probe_with_blocks'):
            return probe_cost(args[4])
        if operation not in ('fresh', 'admission_pairs', 'fisher_scores'):
            raise ValueError(f'unknown maintenance operation {operation}')
        key = (task, tuple(grid), tuple(args[3]))
        if self._chain is None or self._chain[0] != key:
            warm = sweeps(cfg.warmup_steps, True)
            parity = cfg.warmup_steps % 2
        else:
            warm, parity = (Work(), self._chain[2])
        draws = cfg.fisher_pairs if operation == 'fisher_scores' else 1
        work = warm + sweeps(cfg.fresh_steps * draws, True, parity)
        return work + _times(self._fisher_work(), draws) if operation == 'fisher_scores' else work

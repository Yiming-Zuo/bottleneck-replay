import argparse
import json
from pathlib import Path
import jax
import numpy as np
import openmm
from openmm import unit
from .evaluation import HeldOutTrace
from .molecular_run import _write_json
from .molecules import inverse_thermal_energy, load_molecule

def count_returns(labels):
    labels = np.asarray(labels)
    if not np.array_equal(np.sort(labels, axis=1), np.broadcast_to(np.arange(labels.shape[1]), labels.shape)):
        raise ValueError('duplicate or missing replica identity')
    counts = []
    for label in range(labels.shape[1]):
        hot, cold = (labels[:, 0] == label, labels[:, -1] == label)
        visits = hot[hot | cold]
        if visits.any():
            visits = visits[np.argmax(visits):]
        counts.append(int(np.sum(~visits[:-1] & visits[1:])))
    return counts

def audit(plain, data_dir):
    run = json.loads((plain / 'run.json').read_text())
    obs = HeldOutTrace.load(plain / 'production.npz')
    counts = count_returns(obs.labels)
    if counts != run['production']['round_trips_per_label']:
        raise ValueError('independent count disagrees')
    if obs.accelerated.any() or obs.task_id or len(obs.ladder) != 4:
        raise ValueError('expected the plain ALDP anchor')
    selected = np.arange(0, len(obs.accepted), 100)
    positions = np.load(plain / 'audit.npy')
    if len(positions) != len(selected):
        raise ValueError('unexpected number of selected frames')
    molecule = load_molecule('ALDP', data_dir)
    context = openmm.Context(molecule.ff14sb_system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName('Reference'))
    energies = np.empty(positions.shape[:2])
    for idx in np.ndindex(positions.shape[:2]):
        context.setPositions(positions[idx].astype(float) * unit.nanometer)
        value = context.getState(getEnergy=True).getPotentialEnergy()
        energies[idx] = value.value_in_unit(unit.kilojoule_per_mole)
    accepted = obs.accepted[selected, ::2]
    delta = (energies[:, 1::2] - energies[:, ::2]) * np.where(accepted, -1, 1)
    log_ratio = delta * np.diff(inverse_thermal_energy(obs.ladder))[::2]
    log_alpha = np.minimum(log_ratio, 0.0)
    error = abs(log_alpha - obs.log_acceptance[selected, ::2])
    key = jax.random.fold_in(jax.random.split(jax.random.PRNGKey(run['seed']), 4)[1], 1)

    def uniforms(t):
        exchange = jax.random.split(jax.random.fold_in(key, t))[1]
        return jax.vmap(lambda k: jax.random.uniform(jax.random.split(k)[1]))(jax.random.split(exchange, 2))
    u = np.asarray(jax.vmap(uniforms)(selected.astype(np.uint32)))
    changed = (u < np.exp(log_alpha)) != accepted
    high = np.maximum(energies[:, ::2], energies[:, 1::2])
    tail = high >= np.quantile(high, 0.9)
    if not np.isfinite(error).all():
        raise FloatingPointError('nonfinite energy re-evaluation')
    return dict(label_counts=counts, frame_stride=100, checked_edges=[0, 2], pairs=error.size, max_abs_log_acceptance_error=float(error.max()), changed=int(changed.sum()), high_energy_pairs=int(tail.sum()), high_energy_changed=int(changed[tail].sum()), high_energy_max_error=float(error[tail].max()), accepted=int(accepted.sum()), preserved_com=int(len(positions)), max_com_nm=float(np.max(abs(np.average(positions, axis=2, weights=molecule.masses_dalton)))))

def path_audit(fit, data_dir, bank, seed):
    import jax.numpy as jnp
    from .anchor import components
    from .anchor_fit import optimizer_step, restore
    from .molecules import build_dmff_energy, reduced_energy
    config = json.loads((fit / 'run.json').read_text())
    rule = config.get('backward_rule', 'apt_print')
    sigma = config.get('sigma_nm', 0.002)
    molecule, sampler = components(data_dir, config['depth'], config['encoding'], sigma_nm=sigma, backward_rule=rule)
    model, graph = (sampler.model, sampler.graph)
    key = jax.random.PRNGKey(seed)
    params = model.init(key, graph, jnp.asarray(sampler.initial))
    opt, _ = optimizer_step(sampler, config['microbatch'])
    params, _, saved = restore(fit, params, opt.init(params), {'seed': config['seed'], 'bank_seed': config['bank_seed'], 'grid': config['grid'], 'depth': config['depth'], 'encoding': config['encoding'], 'backward_rule': rule, 'sigma_nm': sigma})
    with np.load(bank, allow_pickle=False) as source:
        x = source['positions']
        grid = source['grid']
        if not np.array_equal(config['grid'], grid) or seed in (int(source['seed']), config['seed']):
            raise ValueError('path audit needs the same grid and a separate random stream')
    pos = x[::max(1, len(x) // 128)]
    left, right = (pos[:, :-1].reshape(-1, 22, 3), pos[:, 1:].reshape(-1, 22, 3))
    lo, hi = (np.tile(grid[:-1], len(pos)), np.tile(grid[1:], len(pos)))

    def propose(k, a, b, u, v):
        pair, coin = jax.random.split(k)
        f, r = model._pair(params, pair, graph, sampler.energy, a, b, u, v)
        ratio = f.log_weight - r.log_weight
        uniform = jax.random.uniform(coin)
        return (f.positions, r.positions, ratio, uniform, uniform < jnp.exp(jnp.minimum(ratio, 0.0)))
    f, r, single, uniform, decision = jax.device_get(jax.jit(jax.vmap(propose))(jax.random.split(key, len(left)), left, right, lo, hi))
    cpu = jax.devices('cpu')[0]
    with jax.experimental.enable_x64(True), jax.default_device(cpu):
        energy = build_dmff_energy(molecule, precision='double')
        p64 = jax.tree_util.tree_map(lambda v: jnp.asarray(np.asarray(v), dtype=jnp.float64), params)

        def promote(v):
            arr = np.asarray(v)
            return jnp.asarray(arr, dtype=jnp.float64 if arr.dtype.kind == 'f' else arr.dtype)
        g64 = jax.tree_util.tree_map(promote, graph)

        def score(a, b, u, v):

            def work(path):
                initial = reduced_energy(energy, path[0], u)
                final = reduced_energy(energy, path[-1], v)
                return initial - final + model.conditional_log_density(p64, g64, energy, path, u, v, forward=False) - model.conditional_log_density(p64, g64, energy, path, u, v, forward=True)
            return (work(a) - work(b), jnp.maximum(energy(a[0]), energy(b[-1])))
        double, energies = jax.device_get(jax.jit(jax.vmap(score))(*map(promote, (f, r, lo, hi))))
    error = np.abs(double - single)
    if not np.isfinite(error).all():
        raise FloatingPointError('nonfinite re-scored work')
    changed = (uniform < np.exp(np.minimum(double, 0))) != decision
    high = energies >= np.quantile(energies, 0.9)
    return dict(stage='development_path_audit', backward_rule=rule, seed=seed, bank=bank.name, completed=saved['progress'][-1]['completed'] + (saved['progress'][-1]['bank'] - 1) * 100000, pairs=len(error), high_energy_pairs=int(high.sum()), max_log_ratio_error=float(error.max()), high_energy_max_error=float(error[high].max()), accepted=int(decision.sum()), changed=int(changed.sum()), high_energy_changed=int(changed[high].sum()))
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plain', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--fit-dir', type=Path)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--seed', type=int, default=7122801)
    args = parser.parse_args()
    if args.fit_dir is None:
        report = audit(args.plain, args.data_dir)
        destination = args.plain / 'cpu-audit.json'
    else:
        if not args.bank:
            parser.error('pass --bank with --fit-dir')
        report = path_audit(args.fit_dir, args.data_dir, args.bank, args.seed)
        destination = args.fit_dir / f"path-audit-{report['completed']}.json"
    if destination.exists():
        raise FileExistsError(destination)
    print(report)
    _write_json(destination, report)

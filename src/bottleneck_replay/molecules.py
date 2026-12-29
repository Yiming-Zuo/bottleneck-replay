import argparse
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from importlib.resources import files
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import numpy as np
R_KJ_MOL_K = 0.00831446261815324
TIMEWARP_ROOT = 'https://huggingface.co/datasets/microsoft/timewarp/resolve/1ba1e6533bd9e7a0153b3ca28230f63ad49f9a5c/2AA-complete'

@dataclass(frozen=True)
class TopologySource:
    atoms: int
    residues: tuple[str, ...]
    url: str
    digest: str
TASKS = {'ALDP': TopologySource(22, ('ACE', 'ALA', 'NME'), 'https://raw.githubusercontent.com/noegroup/bgflow/fbba56fac3eb88f6825d2bd4f745ee75ae9715e1/tests/data/alanine-dipeptide-nowater.pdb', '20d4ff8f96df706d42f2efa334ab7facf256d16d5f8ba80175b407c3885bf9f5')}
for key, residue, atoms, split, digest in (('AG', 'GLY', 20, 'train', 'bd8063ad00c50afca59c5e6d578ce48ec0aeaddd07e7250cb143b7c0a63123ac'), ('AP', 'PRO', 27, 'test', 'eff4a6f9e539c6241b5b89f3c2f6ed3c27f4bc3c50400fff795402720e5cd6f1'), ('AF', 'PHE', 33, 'train', 'ed2e76ca05e116a19572efefac10cd9e52366f2e3c58c549112443b7e06a52ce'), ('AK', 'LYS', 35, 'train', 'c025fb406a4b00c4701f2824571b97cd4b5789f7e06dbdaa725d8aac0f6196b7')):
    TASKS[key] = TopologySource(atoms, ('ALA', residue), f'{TIMEWARP_ROOT}/{split}/{key}-traj-state0.pdb', digest)

def _verify_content(task, data):
    if sha256(data).hexdigest() != TASKS[task].digest:
        raise ValueError(f'{task}: PDB content differs from the pinned source')

def fetch_topology(task, data_dir):
    source = TASKS[task]
    path = Path(data_dir) / f'{task}.pdb'
    if path.exists():
        _verify_content(task, path.read_bytes())
        return path
    with urlopen(source.url, timeout=30) as response:
        data = response.read()
    _verify_content(task, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path

@dataclass(frozen=True)
class Molecule:
    task: str
    topology: object
    positions_nm: np.ndarray
    masses_dalton: np.ndarray
    atomic_numbers: np.ndarray
    bonds: np.ndarray
    torsions: dict[str, tuple[int, int, int, int]]
    ff14sb_system: object
    partial_charges_e: np.ndarray

    @property
    def total_charge_e(self):
        return float(self.partial_charges_e.sum())

    @cached_property
    def mdtraj_topology(self):
        import mdtraj as md
        return md.Topology.from_openmm(self.topology)

def _check_chemistry(task, topology, ids):
    from openmm import app, NonbondedForce, unit
    neighbours = {a.index: set() for a in topology.atoms()}
    for a, b in topology.bonds():
        neighbours[a.index].add(b.index)
        neighbours[b.index].add(a.index)
    atoms = list(topology.atoms())

    def bonded_hydrogens(residue, name):
        return sum((atoms[b].element.atomic_number == 1 for b in neighbours[ids[residue, name]]))
    if task == 'ALDP':
        if ids[1, 'N'] not in neighbours[ids[0, 'C']] or ids[2, 'N'] not in neighbours[ids[1, 'C']] or bonded_hydrogens(2, 'N') != 1:
            raise ValueError('ALDP must have covalently connected ACE and NME caps')
    elif bonded_hydrogens(0, 'N') != 3 or ids[1, 'N'] not in neighbours[ids[0, 'C']] or any((neighbours[ids[1, oxygen]] != {ids[1, 'C']} for oxygen in ('O', 'OXT'))):
        raise ValueError(f'{task}: expected ammonium and carboxylate free termini')
    if task == 'AK' and bonded_hydrogens(1, 'NZ') != 3:
        raise ValueError('AK must retain protonated lysine')
    system = app.ForceField(_ff14sb_path()).createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False)
    nonbonded, = (f for f in system.getForces() if isinstance(f, NonbondedForce))
    charges = np.array([nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nonbonded.getNumParticles())])
    expected = float(task == 'AK')
    if len(charges) != len(atoms) or not np.isclose(charges.sum(), expected, atol=1e-06, rtol=0):
        raise ValueError(f'{task}: ff14SB total charge {charges.sum():g} differs from {expected:g} e')
    return (system, charges)

def load_molecule(task, data_dir):
    from openmm import app, unit
    source = TASKS[task]
    data = (Path(data_dir) / f'{task}.pdb').read_bytes()
    _verify_content(task, data)
    pdb = app.PDBFile(StringIO(data.decode('ascii')))
    topology = pdb.topology
    topology.setPeriodicBoxVectors(None)
    residues = list(topology.residues())
    if tuple((r.name for r in residues)) != source.residues or topology.getNumAtoms() != source.atoms:
        raise ValueError(f'{task}: unexpected residue sequence or atom count')
    atoms = list(topology.atoms())
    atom_ids = {(a.residue.index, a.name): a.index for a in atoms}

    def quartet(*names):
        return tuple((atom_ids[key] for key in names))
    if task == 'ALDP':
        torsions = {'phi': quartet((0, 'C'), (1, 'N'), (1, 'CA'), (1, 'C')), 'psi': quartet((1, 'N'), (1, 'CA'), (1, 'C'), (2, 'N'))}
    else:
        torsions = {'psi1': quartet((0, 'N'), (0, 'CA'), (0, 'C'), (1, 'N')), 'phi2': quartet((0, 'C'), (1, 'N'), (1, 'CA'), (1, 'C'))}
        if task == 'AP':
            torsions['omega'] = quartet((0, 'CA'), (0, 'C'), (1, 'N'), (1, 'CA'))
    positions = pdb.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    bonds = sorted((tuple(sorted((a.index, b.index))) for a, b in topology.bonds()))
    system, charges = _check_chemistry(task, topology, atom_ids)
    return Molecule(task, topology, np.asarray(positions), np.array([system.getParticleMass(a.index).value_in_unit(unit.dalton) for a in atoms]), np.array([a.element.atomic_number for a in atoms], dtype=np.int32), np.asarray(bonds, dtype=np.int32), torsions, system, charges)

def torsion_angles(molecule, positions_nm):
    import mdtraj as md
    xyz = np.asarray(positions_nm)
    if xyz.ndim == 2:
        xyz = xyz[None, ...]
    if xyz.ndim != 3 or xyz.shape[1:] != molecule.positions_nm.shape:
        raise ValueError('expected frames of molecular Cartesian coordinates')
    trajectory = md.Trajectory(xyz, molecule.mdtraj_topology)
    angles = md.compute_dihedrals(trajectory, list(molecule.torsions.values()), periodic=False)
    return dict(zip(molecule.torsions, angles.T))

def inverse_thermal_energy(u):
    return ((1.0 - u) / 1200.0 + u / 300.0) / R_KJ_MOL_K

def reduced_energy(energy, x_nm, beta):
    return energy(x_nm) * inverse_thermal_energy(beta)

def _ff14sb_path():
    return str(files('openmm.app') / 'data' / 'amber14' / 'protein.ff14SB.xml')

def _ff14sb_torsion_energy(system, dtype):
    import jax.numpy as jnp
    from dmff.classical.intra import PeriodicTorsionJaxForce
    from openmm import PeriodicTorsionForce, unit
    force, = (f for f in system.getForces() if isinstance(f, PeriodicTorsionForce))
    rows = [force.getTorsionParameters(i) for i in range(force.getNumTorsions())]
    atoms = jnp.asarray([row[:4] for row in rows], dtype=jnp.int32).T
    orders = jnp.asarray([row[4] for row in rows], dtype=jnp.int32)
    phases = jnp.asarray([row[5].value_in_unit(unit.radian) for row in rows], dtype=dtype)
    strengths = jnp.asarray([row[6].value_in_unit(unit.kilojoule_per_mole) for row in rows], dtype=dtype)
    kernel = PeriodicTorsionJaxForce(*atoms, jnp.arange(len(rows)), orders).get_energy
    return lambda x, box, pairs: kernel(x, box, pairs, strengths, phases)

def build_dmff_energy(molecule, *, precision='single'):
    import jax
    import jax.numpy as jnp
    from openmm import app
    if precision not in ('single', 'double'):
        raise ValueError("precision must be 'single' or 'double'")
    initial_global_mode = jax.config.values['jax_enable_x64']
    try:
        from dmff import Hamiltonian
    finally:
        if jax.config.values['jax_enable_x64'] != initial_global_mode:
            jax.config.update('jax_enable_x64', initial_global_mode)
    double = precision == 'double'

    def require_precision():
        if jax.config.x64_enabled != double:
            mode = int(double)
            raise ValueError(f'DMFF {precision} precision requires JAX_ENABLE_X64={mode}')
    require_precision()
    dtype = jnp.float64 if double else jnp.float32
    hamiltonian = Hamiltonian(_ff14sb_path())
    potential = hamiltonian.createPotential(molecule.topology, nonbondedMethod=app.NoCutoff)
    dmff_charges = np.array([float(a.meta['charge']) for a in potential.topology.atoms()])
    if not np.allclose(dmff_charges, molecule.partial_charges_e, atol=1e-06, rtol=0):
        raise RuntimeError('DMFF charges differ from ff14SB at corresponding atom indices')
    required_terms = {'HarmonicBondForce', 'HarmonicAngleForce', 'PeriodicTorsionForce', 'NonbondedForce'}
    if potential.dmff_potentials.keys() != required_terms:
        raise RuntimeError('DMFF did not construct all four ff14SB terms')
    first, second = np.triu_indices(len(molecule.atomic_numbers), k=1)
    cov_map = np.asarray(potential.meta['cov_map'])
    pairs = jnp.asarray(np.column_stack((first, second, cov_map[first, second])), dtype=jnp.int32)
    box = jnp.eye(3, dtype=dtype)
    parameters = hamiltonian.getParameters()
    evaluate = potential.getPotentialFunc(names=['HarmonicBondForce', 'HarmonicAngleForce', 'NonbondedForce'])
    torsions = _ff14sb_torsion_energy(molecule.ff14sb_system, dtype)

    def energy(x_nm):
        require_precision()
        x = jnp.asarray(x_nm, dtype=dtype)
        return evaluate(x, box, pairs, parameters) + torsions(x, box, pairs)
    return energy

def main(argv=None):
    parser = argparse.ArgumentParser(description='Cache and validate pinned bottleneck-replay state-zero PDBs')
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--task', action='append', choices=tuple(TASKS))
    args = parser.parse_args(argv)
    for task in args.task or TASKS:
        path = fetch_topology(task, args.data_dir)
        molecule = load_molecule(task, args.data_dir)
        print(f'{task} {len(molecule.atomic_numbers)} atoms {round(molecule.total_charge_e)} e {path}')
if __name__ == '__main__':
    main()

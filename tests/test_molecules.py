import os
from pathlib import Path
import numpy as np
import pytest
from bottleneck_replay.molecules import TASKS, R_KJ_MOL_K, build_dmff_energy, fetch_topology
from bottleneck_replay.molecules import load_molecule, reduced_energy, torsion_angles

def test_pinned_systems_and_geometric_temperature_path():
    assert [x.atoms for x in TASKS.values()] == [22, 20, 27, 33, 35]
    assert all((len(x.digest) == 64 for x in TASKS.values()))

    def fn(x):
        return 1.5 * x
    for beta, temperature in [(0, 1200), (0.5, 480), (1, 300)]:
        assert reduced_energy(fn, 2.0, beta) == pytest.approx(3.0 / (R_KJ_MOL_K * temperature))

def test_rejects_damaged_local_cache(tmp_path):
    (tmp_path / 'ALDP.pdb').write_bytes(b'invalid')
    with pytest.raises(ValueError, match='pinned source'):
        fetch_topology('ALDP', tmp_path)

@pytest.fixture
def data_dir():
    directory = Path(os.environ.get('BOTTLENECK_REPLAY_DATA', 'data/topologies'))
    if not directory.is_dir():
        pytest.skip('Prepare topologies using python -m bottleneck_replay.molecules --data-dir data/topologies')
    return directory

@pytest.mark.parametrize('task', TASKS)
def test_openmm_topologies_and_observables(task, data_dir):
    pytest.importorskip('openmm')
    pytest.importorskip('mdtraj')
    molecule = load_molecule(task, data_dir)
    assert not molecule.topology.getPeriodicBoxVectors()
    assert molecule.bonds.shape[0] >= TASKS[task].atoms - 1
    assert np.all(molecule.bonds[:, 0] < molecule.bonds[:, 1])
    assert np.all(molecule.masses_dalton > 0)
    assert molecule.partial_charges_e.shape == molecule.atomic_numbers.shape
    assert molecule.total_charge_e == pytest.approx(float(task == 'AK'), abs=1e-06)
    frames = np.stack((molecule.positions_nm, molecule.positions_nm + 1.0))
    values = torsion_angles(molecule, frames)
    expected = {'phi', 'psi'} if task == 'ALDP' else {'psi1', 'phi2'}
    if task == 'AP':
        expected.add('omega')
    assert set(values) == expected
    for angle in values.values():
        assert np.isfinite(angle).all()
        assert np.cos(angle[0] - angle[1]) > 0.99999

@pytest.mark.parametrize('task', TASKS)
def test_dmff_energy_and_gradient_match_openmm_reference(task, data_dir):
    jax = pytest.importorskip('jax')
    openmm = pytest.importorskip('openmm')
    from importlib.util import find_spec
    if find_spec('dmff') is None:
        pytest.skip('DMFF optional molecular environment is missing')
    from openmm import app, unit
    molecule = load_molecule(task, data_dir)
    system = app.ForceField('amber14/protein.ff14SB.xml').createSystem(molecule.topology, nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False)
    context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName('Reference'))
    positions = molecule.positions_nm + np.random.default_rng(897).normal(0, 0.001, molecule.positions_nm.shape)
    context.setPositions(positions * unit.nanometer)
    reference = context.getState(getEnergy=True, getForces=True)
    expected_energy = reference.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    expected_grad = -reference.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    for precision, eta, grad_tol in [('double', 2e-05, 0.0001), ('single', 0.03, 0.5)]:
        with jax.experimental.enable_x64(precision == 'double'):
            potential = build_dmff_energy(molecule, precision=precision)
            x = positions.astype(np.float64 if precision == 'double' else np.float32)
            energy, grad = jax.jit(jax.value_and_grad(potential))(x)
            assert energy.dtype == x.dtype
            np.testing.assert_allclose(energy, expected_energy, rtol=1e-06, atol=eta)
            np.testing.assert_allclose(grad, expected_grad, rtol=5e-05, atol=grad_tol)

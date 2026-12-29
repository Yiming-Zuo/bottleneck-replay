import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from bottleneck_replay.molecules import TASKS, load_molecule
from bottleneck_replay.reference import _basin_readout, _check_plan, run_reference

def plan(task):
    return {'task': task, 'seed': 53, 'ladder': [0.0, 0.5, 1.0], 'step_sizes': [0.0001] * 3, 'warmup_steps': 1, 'mapping_steps': 2, 'estimate_steps': 4, 'block_steps': 2, 'max_population_spread': 0.2, 'max_delta_f_spread_kbt': 0.5}

def trace(phi, psi, omega=None):
    observations = {'psi1': phi, 'phi2': psi}
    if omega is not None:
        observations['omega'] = omega
    return SimpleNamespace(task_id=2, observations=observations, trip_events=np.zeros(len(phi)), work_per_step=np.ones((len(phi), 3), dtype=int))

def test_map_split_controls_basin_identity_and_missing_free_energy():
    config = plan('AP')
    other = np.tile([-2.0, 2.0], 32)
    sample = [trace(other, other, other + 1.0) for _ in range(2)]
    one = np.zeros(24)
    fitted, output = _basin_readout([{'psi1': one, 'phi2': one}], sample, config)
    assert len(fitted.peak_indices) == 1
    assert output['endpoints']['free_energy:1->2']['estimate'] is None
    assert output['omega_per_start'][0] == {'cis': 32, 'trans': 32, 'cis_to_trans': 32, 'trans_to_cis': 31}
    fitted, output = _basin_readout([{'psi1': other, 'phi2': other}], sample, config)
    assert fitted.free_energy_available
    assert output['endpoints']['free_energy:1->2']['estimate'] == pytest.approx(0.0)
    assert output['endpoints']['population:1']['coverage_ok']
    trapped = [trace(np.repeat(i, 64), np.repeat(i, 64), other) for i in (-2.0, 2.0)]
    _, report = _basin_readout([{'psi1': other, 'phi2': other}], trapped, config)
    assert not report['endpoints']['population:1']['coverage_ok']

def test_requires_a_complete_reference_plan():
    config = plan('AG')
    config['step_sizes'] = [0.0001]
    with pytest.raises(ValueError, match='step size'):
        _check_plan(config)

def test_independent_reference_entrypoint_short_engineering_run(tmp_path):
    for dep in ('dmff', 'blackjax', 'mdtraj'):
        from importlib.util import find_spec
        if find_spec(dep) is None:
            pytest.skip('reference integration needs the molecular environment')
    cache = Path(os.environ.get('BOTTLENECK_REPLAY_DATA', 'data/topologies'))
    if not (cache / 'AG.pdb').is_file():
        pytest.skip('reference integration needs the prepared topology cache')
    config = plan('AG')
    mol = load_molecule('AG', cache)
    rng = np.random.default_rng(987)
    starts = mol.positions_nm + rng.normal(0.0, 0.003, (4, *mol.positions_nm.shape))
    bank = dict(task='AG', topology_sha256=TASKS['AG'].digest, mapping_nm=starts[:2], estimate_nm=starts[2:])
    config_path = tmp_path / 'plan.json'
    config_path.write_text(json.dumps(config))
    kernel_config = Path(__file__).resolve().parents[1] / 'configs/molecular-smoke.json'
    np.savez(tmp_path / 'starts.npz', **bank)
    out = run_reference(config_path, kernel_config, cache, tmp_path / 'starts.npz', tmp_path / 'ref')
    assert out['status'] == 'completed'
    assert (tmp_path / 'ref/basins.npz').is_file()
    assert len({r['production_seed'] for phase in ('estimate', 'mapping') for r in out[phase]}) == 4
    for phase in ('mapping', 'estimate'):
        for row in out[phase]:
            assert row['production_work']['network'] == 0
            with np.load(tmp_path / 'ref' / row['file']) as archive:
                assert not archive['accelerated'].any()
                assert list(archive['observation_names']) == ['psi1', 'phi2']
    assert not out['reference']['endpoints']['free_energy:1->2']['coverage_ok']
    bank['topology_sha256'] = 'wrong'
    np.savez(tmp_path / 'wrong.npz', **bank)
    with pytest.raises(ValueError, match='identity'):
        run_reference(config_path, kernel_config, cache, tmp_path / 'wrong.npz', tmp_path / 'wrong')

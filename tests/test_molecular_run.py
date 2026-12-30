import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from bottleneck_replay import molecular_run
from bottleneck_replay.protocol import PreparedTask, Work

class Backend:

    def __init__(self):
        self.started = []
        self.closed = 0
        self.seeds = []
        self.fail = False

    def initial_parameters(self, task, rng):
        return np.array([0.0])

    def initialize(self, params, task, rng):
        self.started.append(task)
        if task and self.fail:
            raise FloatingPointError('fixture nonfinite molecular energy')
        return (PreparedTask((0.0, 0.2, 0.5, 1.0), None, 1, (0.12,) * 4), Work(4))

    def prepare(self, params, task, rng):
        return (PreparedTask((0.0, 0.2, 0.5, 1.0), (0.1, 0.3, 0.4), 1, (0.12,) * 4), Work(10))

    def admission_pairs(self, params, task, ladder, hmc, rng):
        return ([(i, np.zeros((1, 3)), np.ones((1, 3))) for i in range(3)], Work(4))

    def fresh(self, params, task, ladder, hmc, rng):
        return ((0, np.zeros((1, 3)), np.ones((1, 3))), Work(1))

    def update(self, params, batch, ewc, rng):
        return (params + 1.0, Work(gradient=len(batch)))

    def probe(self, params, task, ladder, hmc, accelerated, rng):
        accel = (0.1, 0.2, 0.4)
        base = (0.3, 0.1, 0.5)
        if isinstance(accelerated, tuple):
            return (tuple((a if m else b for a, b, m in zip(accel, base, accelerated))), Work(4))
        return (accel if accelerated else base, Work(4))

    def work_bound(self, operation, *args):
        return Work(10, 10, 10)

    def end_arrival(self):
        self.closed += 1

    def sampler(self, task):
        return self

    def molecule(self, task):
        return task

    def initial_pool(self, grid):
        return np.zeros((len(grid), 1, 3))

    def sweep(self, params, coordinates, grid, hmc, mask, parity, rng, *, overrides=None):
        u = rng.random()
        self.seeds.append(u)
        a = np.full(len(mask), np.nan)
        a[parity::2] = 0.68
        return SimpleNamespace(positions=coordinates + u, acceptance=a, accepted=a > u, hmc_acceptance=np.ones(len(grid)), work=Work(3, 4, 1))

@pytest.fixture
def setup(tmp_path, monkeypatch):
    b = Backend()
    monkeypatch.setattr(molecular_run, '_backend', lambda config, data_dir: b)
    monkeypatch.setattr(molecular_run, 'torsion_angles', lambda mol, x: {'phi': np.asarray([x.mean()])})
    config = Path(__file__).resolve().parents[1] / 'configs/molecular-smoke.json'
    return (b, config, tmp_path)

def test_two_task_development_run_writes_inspectable_raw_traces_and_accounts_work(setup):
    b, config, root = setup
    output = root / 'result'
    report = molecular_run.run_molecular(config, root / 'data', output)
    assert report == json.loads((output / 'run.json').read_text())
    assert report['status'] == 'completed' and report['evidence_role'] == 'development'
    assert b.started == [0, 2] and b.closed == 2
    assert len(list(output.glob('*.npz'))) == 12
    rows = report['arrivals']
    assert [r['update_steps'] for r in rows] == [2, 2]
    assert report['elapsed_seconds'] >= sum((row['maintenance_elapsed_seconds'] for row in rows)) > 0
    assert rows[1]['decision_opportunities']['prior_tasks'] == 1
    assert rows[1]['decision_opportunities']['probability_doses_change'] == 0
    for row in rows:
        assert row['status'] == 'completed'
        assert 'admission_edges' in row and 'retained_edges' in row and ('gate_decisions' in row)
        assert 'doses' in row and 'slot_tasks' in row
        for reading in row['probes']:
            np.testing.assert_allclose(-np.expm1(reading['log_mean_acceptance']), reading['rejection'])
        for sample in row['evaluations']:
            assert sample['selected'] and sample['inclusion_probability'] == 1.0
            for readings in sample['surfaces'].values():
                for phase in ('probe', 'production'):
                    item = readings[phase]
                    assert item['warmup_seconds'] >= 0 and item['sampling_seconds'] > 0
                    assert item['iterations_per_second'] == pytest.approx(item['steps'] / item['sampling_seconds'])
                assert readings['production']['warmup_work']['potential'] == 6
                with np.load(output / readings['production']['trace']) as data:
                    assert data['observation_names'].tolist() == ['phi']
                    assert data['work_per_step'].shape == (2, 3) and data['labels'].shape[-1] == 4
    with pytest.raises(FileExistsError):
        molecular_run.run_molecular(config, root / 'data', output)
    assert (output / 'config.json').read_bytes() == config.read_bytes()

def test_failed_arrival_keeps_preceding_traces_and_failing_stage(setup):
    b, config, root = setup
    b.fail = True
    with pytest.raises(FloatingPointError, match='nonfinite'):
        molecular_run.run_molecular(config, root, root / 'failed')
    report = json.loads((root / 'failed/run.json').read_text())
    assert report['status'] == 'failed' and report['failure']['stage'] == 'arrival/AP/maintenance'
    assert report['elapsed_seconds'] > 0
    assert [r['status'] for r in report['arrivals']] == ['completed', 'failed']
    assert len(list((root / 'failed').glob('*.npz'))) == 4 and b.closed == 2

def test_budget_cap_marks_run_budget_infeasible_and_records_completed_updates(setup):
    from bottleneck_replay.protocol import WorkBudgetExceeded
    b, config, root = setup
    cfg = json.loads(config.read_text())
    cfg['arrival']['maintenance_cap'] = {'potential': 0, 'gradient': 0, 'network': 0}
    tight = root / 'tight.json'
    tight.write_text(json.dumps(cfg))
    with pytest.raises(WorkBudgetExceeded):
        molecular_run.run_molecular(tight, root / 'data', root / 'infeasible')
    report = json.loads((root / 'infeasible/run.json').read_text())
    assert report['status'] == 'budget_infeasible'
    assert report['arrivals'][0]['status'] == 'budget_infeasible'
    assert report['failure']['infeasible_kind'] == 'maintenance_work'
    assert report['failure']['completed_updates'] == 0
    assert report['failure']['unfinished_phase'] == 'initialize'
    assert report['failure']['unfinished_operation'] == 'initialize'

def test_paired_fixed_run_supplies_q_by_task_and_rejects_unpaired_random_stream(setup):
    b, config, root = setup
    base_cfg = json.loads(config.read_text())
    fixed_cfg = json.loads(json.dumps(base_cfg))
    fixed_cfg['method'] = 'fixed_bottleneck'
    fixed_cfg_path = root / 'fixed.json'
    fixed_cfg_path.write_text(json.dumps(fixed_cfg))
    fixed_out = root / 'fixed_run'
    fixed_report = molecular_run.run_molecular(fixed_cfg_path, root / 'data', fixed_out)
    assert fixed_report['status'] == 'completed'
    expected_q = [len(a['admission_edges']) for a in fixed_report['arrivals']]
    rand_cfg = json.loads(json.dumps(base_cfg))
    rand_cfg['method'] = 'random_bottleneck'
    rand_cfg['arrival']['paired_fixed_run'] = str(fixed_out / 'run.json')
    rand_cfg_path = root / 'random_paired.json'
    rand_cfg_path.write_text(json.dumps(rand_cfg))
    rand_report = molecular_run.run_molecular(rand_cfg_path, root / 'data', root / 'random_run')
    assert rand_report['status'] == 'completed'
    assert [len(a['admission_edges']) for a in rand_report['arrivals']] == expected_q
    assert rand_report['matched_q_by_task'] == {'0': expected_q[0], '2': expected_q[1]}
    for row in rand_report['arrivals']:
        assert 'candidate_edges' in row and 'shrunk_edges_by_task' in row
    report_path = fixed_out / 'run.json'
    for key, bad_value in (('seed', fixed_cfg['seed'] + 1), ('tasks', []), ('model', {}), ('sampling', {})):
        altered = copy.deepcopy(fixed_report)
        altered['protocol'][key] = bad_value
        report_path.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match='sibling config'):
            molecular_run._validate(rand_cfg)
    altered = copy.deepcopy(fixed_report)
    altered['protocol']['arrival']['memory_bytes'] += 1
    report_path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match='arrival settings'):
        molecular_run._validate(rand_cfg)
    del altered['protocol']['arrival']
    report_path.write_text(json.dumps(altered))
    assert molecular_run._validate(rand_cfg)[1].matched_q_by_task == {0: expected_q[0], 2: expected_q[1]}
    del altered['protocol']
    report_path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match='sibling config'):
        molecular_run._validate(rand_cfg)
    report_path.write_text(json.dumps(fixed_report))
    for key, bad_value in (('cluster_id', 'unrelated'), ('method', 'schedule_only')):
        (fixed_out / 'config.json').write_text(json.dumps({**fixed_cfg, key: bad_value}))
        with pytest.raises(ValueError, match='sibling config'):
            molecular_run._validate(rand_cfg)
    (fixed_out / 'config.json').write_text(json.dumps(fixed_cfg))
    unpaired_cfg = json.loads(json.dumps(base_cfg))
    unpaired_cfg['method'] = 'random_bottleneck'
    unpaired_path = root / 'random_unpaired.json'
    unpaired_path.write_text(json.dumps(unpaired_cfg))
    with pytest.raises(ValueError, match='paired_fixed_run'):
        molecular_run.run_molecular(unpaired_path, root / 'data', root / 'random_unpaired_out')
    fixed3_cfg = json.loads(json.dumps(base_cfg))
    fixed3_cfg['method'] = 'fixed_bottleneck'
    fixed3_cfg['tasks'] = ['ALDP', 'AP', 'AG']
    fixed3_path = root / 'fixed3.json'
    fixed3_path.write_text(json.dumps(fixed3_cfg))
    fixed3_out = root / 'fixed3_run'
    assert molecular_run.run_molecular(fixed3_path, root / 'data', fixed3_out)['status'] == 'completed'
    for tag, mutator, pattern in (('order', lambda c: c.__setitem__('tasks', ['ALDP', 'AG', 'AP']), 'ordered task stream'), ('seed', lambda c: c.__setitem__('seed', c['seed'] + 1), 'base seed'), ('memory', lambda c: c['arrival'].__setitem__('memory_bytes', 2785280), 'memory budget'), ('depth_k', lambda c: c['model'].__setitem__('steps', 2), 'model configuration')):
        bad = json.loads(json.dumps(fixed3_cfg))
        bad['method'] = 'random_bottleneck'
        bad['arrival']['paired_fixed_run'] = str(fixed3_out / 'run.json')
        mutator(bad)
        bad_path = root / f'bad_{tag}.json'
        bad_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=pattern):
            molecular_run.run_molecular(bad_path, root / 'data', root / f'bad_{tag}_out')

def test_reverse_kernel_configuration(setup):
    _, config, _ = setup
    data = json.loads(config.read_text())
    for rule in ('cmcd_control', 'apt_print'):
        data['model']['backward_rule'] = rule
        molecular_run._validate(data)
    data['model']['backward_rule'] = 'invalid'
    with pytest.raises(ValueError, match='unknown backward kernel'):
        molecular_run._validate(data)

@pytest.mark.parametrize('count', [1.9, True, '2', 0, -1])
def test_matched_edge_counts_require_positive_integers(setup, count):
    _, config, _ = setup
    data = json.loads(config.read_text())
    data['method'] = 'random_bottleneck'
    data['arrival']['matched_q_by_task'] = {'ALDP': count, '2': 1}
    with pytest.raises(ValueError, match='matched_q_by_task'):
        molecular_run._validate(data)

def test_matched_edge_counts_preserve_integers(setup):
    _, config, _ = setup
    data = json.loads(config.read_text())
    data['method'] = 'random_bottleneck'
    data['arrival']['matched_q_by_task'] = {'ALDP': 2, '2': 1}
    _, plan = molecular_run._validate(data)
    assert plan.matched_q_by_task == {0: 2, 2: 1}

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
from bottleneck_replay import study
from bottleneck_replay.ledger import AcceptanceBlocks, GateCalibration
from bottleneck_replay.protocol import ArrivalConfig, Method, Work, StreamState, run_arrival
from bottleneck_replay.pilot import decision_opportunities
from test_protocol import Fixture

class Backend(Fixture):

    def __init__(self, peaks=(), trips=24):
        super().__init__()
        self.peaks = list(peaks)
        self.trips = trips
        self.calls = []

    def work_bound(self, operation, *args):
        return Work(128) if operation == 'counted_reference' else super().work_bound(operation, *args)

    def initial_parameters(self, task, rng):
        return np.zeros(1)

    def fork(self):
        import copy
        return copy.deepcopy(self)

    def tune_grid(self, *args):
        return self.initialize(*args)

    def paired_probe(self, params, task, grid, h, multiplier, rng):
        self.calls.append(multiplier)
        base = np.full(4, 0.7)
        base[self.peaks.pop(0) if self.peaks else 0] = 0.2
        return ((np.log(base), np.log([0.75] * 4)), Work(2))

    def counted_reference(self, *args):
        return ((self.trips, 128), Work(128))

    def probe_with_blocks(self, *args):
        return ((np.log([0.75] * 4), AcceptanceBlocks(np.zeros((4, 4)), np.zeros(4, bool), False)), Work(2))

    def step_potential_cost(self, *args):
        return 1.0

    def sampler(self, task):
        return self

    def initial_pool(self, ladder):
        return np.zeros((len(ladder), 1, 3))

    def sweep(self, params, x, grid, h, mask, parity, rng, **kw):
        a = np.full(4, np.nan)
        a[parity::2] = 0.75
        return SimpleNamespace(positions=x, acceptance=a, accepted=a > 0, hmc_acceptance=np.ones(5), work=Work(1))
CFG = ArrivalConfig(4, 2, 4, 2, 65536, gamma=0.2, anchor_steps=5, anchor_batch=6, admission_probe_repeats=3)
EV = dict(probe_steps=32, warmup_steps=2, production_steps=64, old_task_probability=1.0)

@pytest.mark.parametrize('peaks,edges,steps', [([0, 0, 1], (0,), [1] * 3), ([0, 1, 1, 2, 2, 1], (2,), [1] * 3 + [2] * 3), ([0, 1, 2, 0, 1, 2], (0, 1, 2, 3), [1] * 3 + [2] * 3)])
def test_paired_admission_and_zero_count(peaks, edges, steps):
    b = Backend(peaks, 0)
    s = run_arrival(StreamState(np.zeros(1)), 0, method=Method.BOTTLENECK_REPLAY, config=CFG, backend=b, seed=33, fitted=True)
    assert b.calls == steps and s.admission_edges == edges and (s.costs.updates == 0)
    assert s.costs.by_phase['admission_paired'].potential == 2 * len(steps)
    assert s.reference_counts == (0, 128) and s.state.deployments[0].log_eta_star is None
    plan = replace(CFG, tuned_gate=GateCalibration(margin=0))
    t = run_arrival(s.state, 1, method=Method.BOTTLENECK_REPLAY, config=plan, backend=b, seed=45)
    assert t.gate_decisions[0]['tuned_reason'] == 'unresolved' and t.doses[0] == 2

def test_cost_gate_and_reasons():
    gate = GateCalibration(margin=0, max_score_se=0.3, se_multiplier=1.645)
    cfg = replace(CFG, cost_by_active={4: 0.5}, gates_by_task={0: dict(current=gate, tuned=gate)})
    a, t = list(study.stream(Backend(), cfg, [0, 1], 11, Method.BOTTLENECK_REPLAY))
    assert a[-1].costs.updates == 5 and t[-1].costs.updates == 4
    row = t[-1].gate_decisions[0]
    assert row['current_reason'] == 'below_threshold' and row['tuned_reason'] == 'skip'
    assert row['tuned_score_se'] == pytest.approx(1 / np.sqrt(24))
    assert decision_opportunities({0: row}, 1)['resolved_changes'] == 1
    miss = replace(cfg, cost_by_active={})
    assert list(study.stream(Backend(), miss, [0, 1], 11, Method.BOTTLENECK_REPLAY))[-1][-1].doses[0] == 2

def test_calibration_panel_and_mechanism():
    b = Backend()
    with pytest.raises(ValueError):
        study.calibrate(b, CFG, [0, 1], EV, [1], [1])
    cfg, h = study.calibrate(b, CFG, [0, 1, 2], EV, [1], [2, 3])
    assert len(h) == 4 and all((len(x['rows']) == 6 for x in h))
    assert cfg.gates_by_task[0]['current'].se_multiplier == 1.645
    results = study.panel(b, cfg, [0, 1, 2], 9, EV, diagnostics=True)
    assert len(results) == 13
    for arm in results.values():
        assert arm['status'] == 'completed'
        if arm['method'] != 'checkpoint':
            assert arm['endpoints'] == dict(retention=0, learning=0, preserved=0)
    x = results['bottleneck_replay']['arrivals'][1]['interventions'][0]
    assert set(x) == {'stage1', 'skip', 'replay'}
    a = next(study.stream(b, cfg, [0], 2, Method.FIXED_BOTTLENECK))[-1]
    report = study.mechanism(b, cfg, a.state, 1, 0, 22, EV)
    assert report['production']['technical'] == 0
    assert report['accelerator']['interaction']['scaled_heldout_error'] == pytest.approx(0)

def test_bounds_and_undecided():
    row = dict(retention=0.01, learning=0.2, preserved=0.01)
    settings = {str(i): {k: row for k in range(4)} for i in range(4)}
    settings['1'][2] = dict(row, learning=None)
    result = study.confirmation_family(settings)
    assert len(result) == 12 and result['0/learning']['passed']
    assert not result['1/learning']['passed'] and result['1/learning']['unresolved'] == 1

def test_end_to_end_phase_separation():
    seeds = dict(development=[11], calibration=[12, 13], mechanism=[14, 15], random=[16, 17], stress=[18, 19])
    cfg = replace(CFG, maintenance_cap=Work(10000, 10000, 10000))
    settings = {'tiny': (Backend(), cfg, EV)}
    with pytest.raises(ValueError):
        study.experiment(settings, [0, 1], dict(seeds, stress=[11]), stress=[0, 1])
    panels, tests = study.experiment(settings, [0, 1, 2], seeds, stress=[0, 2, 1], diagnostics=True)
    assert len(tests) == 16
    assert panels['tiny']['stress'][18]['checkpoint']['order'] == (0, 2, 1)
    m = study.summarize_mechanism(list(panels['tiny']['mechanism'].values()))
    assert m['net_share'] is None and m['interaction'] == [0.0, 0.0, 0.0]
    assert study.action_summary([panels['tiny']['random'][16]['bottleneck_replay']])['observed'] == 3

def test_physical_aggregation_and_censor():
    from bottleneck_replay.evaluation import fit_basin_map
    from bottleneck_replay.reference import TARGET_KBT
    t = np.tile([0.0, 2.0], 64)
    mapping = fit_basin_map(t, t)
    b = Backend()
    traces = []
    for j in (2, 3):
        arm = next(study.stream(b, CFG, [0], j, Method.FIXED_BOTTLENECK))[-1]
        tr, _ = study.measure(b, arm.state, 0, dict(EV, production_steps=len(t)), j)
        tr.observations = dict(phi=t, psi=t)
        traces.append(tr)
    ref = dict(endpoints={k: dict(estimate=v, se=0.001, coverage_ok=True) for k, v in (('population:1', 0.5), ('population:2', 0.5), ('free_energy:1->2', 0.0))})
    plan = dict(task='ALDP', block_steps=8, max_population_spread=0.1, max_delta_f_spread_kbt=0.1)
    r = study.physical(traces, mapping, ref, plan, [32, 128])
    assert r['reached'] and r['evaluations'] == 64
    assert r['endpoints']['free_energy:1->2']['error_se'] < TARGET_KBT / 100
    for tr in traces:
        tr.observations = {'phi': t * 0, 'psi': t * 0}
    censored = study.physical(traces, mapping, ref, plan, [32, 128])
    assert not censored['reached'] and censored['evaluations'] == 256
    record = dict(production=dict(U_physical=censored, C_physical=r, R_physical=r))
    summary = study.physical_summary([[[record]], [[record]]])
    assert summary['U-C_cost'] == [192.0] * 3
    assert summary['U_stop_free_energy:1->2'] is None

def test_frozen_trigger_json_round_trip():
    import json
    from pathlib import Path
    from bottleneck_replay.molecular_run import _validate
    gate = GateCalibration(margin=0.01, max_score_se=0.05, se_multiplier=1.645)
    cfg = replace(CFG, gates_by_task={0: dict(current=gate, tuned=gate)}, cost_by_active={2: 11.0})
    payload = study.frozen_trigger(cfg)
    config = json.loads((Path(__file__).parents[1] / 'configs/molecular-smoke.json').read_text())
    config['arrival'].update(json.loads(json.dumps(payload, allow_nan=False)))
    _, restored = _validate(config)
    assert restored.gates_by_task == cfg.gates_by_task and restored.cost_by_active == cfg.cost_by_active

def test_missing_data_and_transfer():
    assert study.cost_and_accuracy({'U-C_cost': [1.0, 2.0, 3.0]})['C']['cost_increase'] is False
    assert study.sensitivity({1: {'ft': {'endpoints': dict(retention=None, learning=0.2, preserved=0.2)}}}, 'ft')['status'] == 'unresolved'
    b = Backend()
    init = StreamState(np.zeros(1))
    assert study.transfer(b, init, 1, EV, 113)['forward_transfer'] == 0
    rows = [dict(task=1, score=0.1, se=0.01, final=None)]
    assert study.fit_gates(rows) == {}

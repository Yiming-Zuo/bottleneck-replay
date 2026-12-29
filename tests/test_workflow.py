import json
from pathlib import Path
import numpy as np
import pytest
from src.utils import compose_config, stream_config
from src.metrics import evaluate_traces
from bottleneck_replay.molecular_run import _validate
from bottleneck_replay.protocol import FrozenKernel

def test_compose_training_and_test():
    run = stream_config(compose_config('experiment=tempering/bottleneck_replay', 'datamodule=peptides'))
    original = json.loads((Path(__file__).parents[1] / 'configs/molecular-smoke.json').read_text())
    original['model']['backward_rule'] = 'cmcd_control'
    assert original == run
    baseline = stream_config(compose_config('experiment=tempering/fine_tune', 'trainer.sampling.moves=8'))
    assert baseline['model'] == run['model'] and baseline['sampling']['moves'] == 8
    assert _validate(baseline)[0].value == 'fine_tune'
    test = compose_config('name=local', 'mode=predict', config_name='test')
    assert test.experiment_path == 'logs/local' and test.mode == 'predict'

def test_checkpoint_round_trip_and_task_mismatch(tmp_path):
    pytest.importorskip('jax')
    from src.models import save_kernel, restore_kernel

    class Model:

        def initial_parameters(self, task, rng):
            return {'w': np.zeros((2, 3), np.float32)}
    p = {'w': np.ones((2, 3), np.float32)}
    kernel = FrozenKernel(p, 0, (0.0, 1.0), (0.1, 0.2), (True,))
    path = tmp_path / 'model.npz'
    save_kernel(path, kernel)
    restored = restore_kernel(path, Model(), 0)
    assert restored.accelerated == kernel.accelerated and restored.ladder == kernel.ladder
    np.testing.assert_array_equal(restored.parameters['w'], p['w'])
    with pytest.raises(ValueError):
        restore_kernel(path, Model(), 1)

def test_stats_validate_all_traces(tmp_path, monkeypatch):
    from test_molecular_run import Backend
    from bottleneck_replay import molecular_run
    monkeypatch.setattr(molecular_run, '_backend', lambda *args: Backend())
    monkeypatch.setattr(molecular_run, 'torsion_angles', lambda *args: {})
    run = stream_config(compose_config())
    record = molecular_run.run_molecular(run, tmp_path, tmp_path / 'run')
    assert len(list(evaluate_traces(tmp_path / 'run'))) == 12
    record['arrivals'][0]['evaluations'][0]['surfaces']['production']['probe']['round_trips'] += 1
    (tmp_path / 'run' / 'run.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='summary mismatch'):
        list(evaluate_traces(tmp_path / 'run'))

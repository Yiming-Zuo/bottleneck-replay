import json
from pathlib import Path
import numpy as np
from bottleneck_replay.evaluation import evaluate_kernel
from bottleneck_replay.molecular_run import _backend, _warmup, run_molecular
from bottleneck_replay.molecules import TASKS, torsion_angles
from bottleneck_replay.protocol import freeze_for_evaluation
from src.models import restore_kernel, save_kernel
from src.utils import stream_config

def train(cfg):
    root = Path(cfg.paths.experiment_dir)
    run = stream_config(cfg)

    def checkpoint(index, state):
        name = 'last' if index == len(run['tasks']) - 1 else f'arrival-{index}'
        for task in state.deployments:
            directory = root / 'checkpoints' / tuple(TASKS)[task]
            directory.mkdir(exist_ok=True, parents=True)
            save_kernel(directory / f'{name}.npz', freeze_for_evaluation(state, task))
    return run_molecular(run, Path(cfg.datamodule.data_dir), root, on_arrival=checkpoint if cfg.callbacks.save_checkpoints else None)

class Tempering:

    def __init__(self, experiment_path, data_dir='data/topologies', ckpt_path='last.npz'):
        self.root = Path(experiment_path)
        self.config = json.loads((self.root / 'config.json').read_text())
        self.backend = _backend(self.config, Path(data_dir))
        self.ckpt_path = ckpt_path
        if Path(ckpt_path).name != ckpt_path:
            raise ValueError('supply a checkpoint filename')

    def evaluate(self, molecule, *, seed, mode='test', surface='production'):
        from dataclasses import replace
        if molecule not in self.config['tasks'] or mode not in ('test', 'predict') or surface not in ('production', 'accelerator'):
            raise ValueError('unknown task, evaluation mode or surface')
        task = tuple(TASKS).index(molecule)
        kernel = restore_kernel(self.root / 'checkpoints' / molecule / self.ckpt_path, self.backend, task)
        if surface == 'accelerator':
            kernel = replace(kernel, accelerated=(True,) * len(kernel.accelerated))
        sampler = self.backend.sampler(task)
        ev = self.config['evaluation']
        rng = np.random.default_rng([seed, task, int(mode == 'predict'), int(surface == 'accelerator')])
        x, _ = _warmup(sampler, kernel, ev['warmup_steps'], rng)
        exposure = {'steps': ev['probe_steps']} if mode == 'predict' else {'steps': ev['production_steps']} if 'production_steps' in ev else {'potential_budget': ev['potential_budget']}
        molecule_data = self.backend.molecule(task)
        return evaluate_kernel(sampler, kernel, x, seed=int(rng.integers(2 ** 63)), **exposure, observe=(lambda x: torsion_angles(molecule_data, x)) if mode == 'test' else None)

import json
from pathlib import Path
import hydra
from src.modules import score
from src.tasks import Tempering

@hydra.main(version_base='1.3', config_path='configs', config_name='test')
def main(cfg):
    if cfg.data_split != 'test':
        raise ValueError('expected the held-out test split')
    model = Tempering(cfg.experiment_path, cfg.datamodule.data_dir, cfg.ckpt_path)
    output = Path(cfg.experiment_path) / 'evaluation' / Path(cfg.ckpt_path).stem / cfg.surface / cfg.mode / str(cfg.evaluation_seed)
    output.mkdir(parents=True, exist_ok=False)
    metrics = {}
    for task in model.config['tasks']:
        if not (model.root / 'checkpoints' / task / cfg.ckpt_path).is_file():
            if cfg.ckpt_path == 'last.npz':
                raise FileNotFoundError(task)
            continue
        trace = model.evaluate(task, seed=cfg.evaluation_seed, mode=cfg.mode, surface=cfg.surface)
        trace.save(output / f'{task}.npz')
        metrics[task] = score(trace)
    if not metrics:
        raise FileNotFoundError(cfg.ckpt_path)
    report = json.dumps(metrics, indent=2, allow_nan=False)
    (output / 'metrics.json').write_text(report + '\n')
    print(report)
if __name__ == '__main__':
    main()

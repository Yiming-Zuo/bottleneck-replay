from pathlib import Path
import json
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
ROOT = Path(__file__).resolve().parents[2]

def compose_config(*overrides, config_name='config'):
    if not (ROOT / '.project-root').is_file():
        raise FileNotFoundError('Missing .project-root')
    with initialize_config_dir(version_base='1.3', config_dir=str(ROOT / 'configs')):
        return compose(config_name=config_name, overrides=list(overrides))

def stream_config(cfg):
    if cfg.logger.print_config:
        print(OmegaConf.to_yaml(cfg, resolve=True))
    raw = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    run = {**raw['experiment'], **raw['trainer'], 'tasks': raw['datamodule']['tasks'], 'seed': raw['seed'], 'cluster_id': raw['cluster_id']}
    if raw['calibration_path']:
        profile = json.loads(Path(raw['calibration_path']).read_text())
        if set(profile) != {'cost_by_active', 'gates_by_task'}:
            raise ValueError('expected a frozen_trigger export')
        run['arrival'].update(profile)
    return run

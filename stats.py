import json
import hydra
from src.metrics import evaluate_traces

@hydra.main(version_base='1.3', config_path='configs', config_name='test')
def main(cfg):
    print(json.dumps(list(evaluate_traces(cfg.experiment_path)), indent=2, allow_nan=False))
if __name__ == '__main__':
    main()

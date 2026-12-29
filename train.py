import hydra
from src.tasks import train

@hydra.main(version_base='1.3', config_path='configs', config_name='config')
def main(cfg):
    report = train(cfg)
    print(report['status'], cfg.paths.experiment_dir)
if __name__ == '__main__':
    main()

import hydra
from src.datamodules import prepare_data

@hydra.main(version_base='1.3', config_path='configs', config_name='config')
def main(cfg):
    prepare_data(cfg.datamodule)
if __name__ == '__main__':
    main()

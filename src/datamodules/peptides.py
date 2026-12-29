from pathlib import Path
from bottleneck_replay.molecules import TASKS, fetch_topology, load_molecule

def prepare_data(cfg):
    directory = Path(cfg.data_dir)
    for task in cfg.tasks:
        path = fetch_topology(task, directory)
        molecule = load_molecule(task, directory)
        print(f'{task} {TASKS[task].atoms} atoms {round(molecule.total_charge_e)} e {path}')

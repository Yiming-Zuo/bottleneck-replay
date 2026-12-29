# Bottleneck Replay

Code for **Incremental Learning in Neural Parallel Tempering via Bottleneck Replay**.

Exact Metropolis correction keeps earlier target distributions unchanged, shifting forgetting from accuracy to sampling cost (*efficiency forgetting*). Swap rejection rates price this loss without reference solutions, separating ladder imbalance that schedule retuning recovers from higher total rejection that requires repairing the transport.

Bottleneck replay stores configuration pairs from the intervals where initial training lowered rejection most, and skips replay only when a calibrated probe confirms retuning suffices.

![Bottleneck Replay](model.png)

## Setup

Python 3.11:

```bash
pip install -r requirements.txt
```

Or `conda env create -f environment.yml`.

## Inputs

Peptide topologies are configured in `configs/datamodule/peptides.yaml`:

- `ALDP`: [bgflow](https://github.com/noegroup/bgflow/tree/fbba56fac3eb88f6825d2bd4f745ee75ae9715e1/tests/data)
- `AG`, `AP`, `AF`, `AK`: [Timewarp 2AA-complete](https://huggingface.co/datasets/microsoft/timewarp/tree/1ba1e6533bd9e7a0153b3ca28230f63ad49f9a5c/2AA-complete)

## Usage

```bash
python preprocess.py
python train.py experiment=tempering/bottleneck_replay
python test.py experiment_path=logs/tempering/peptides/bottleneck_replay
python stats.py experiment_path=logs/tempering/peptides/bottleneck_replay
```

Gaussian check and tests:

```bash
bottleneck-replay gaussian --steps 4096 --seed 137
python -m pytest -q
```

## Structure

```text
configs/                Hydra and JSON configurations
src/bottleneck_replay/  package implementation and CLI
src/                    Hydra workflow wrappers
scripts/                shell wrappers for data and training
tests/                  mathematical and workflow tests
preprocess.py           peptide topology preparation
train.py                continual tempering runs
test.py                 held-out evaluation and probes
stats.py                swap-trace verification
```

## Acknowledgements

Built on [JAX](https://github.com/jax-ml/jax), [BlackJAX](https://github.com/blackjax-devs/blackjax), [DMFF](https://github.com/deepmodeling/DMFF), [OpenMM](https://github.com/openmm/openmm), and [Optax](https://github.com/google-deepmind/optax), with equivariant layers adapted from [egnn-jax](https://github.com/gerkone/egnn-jax), backward control following [CMCD](https://github.com/shreyaspadhy/CMCD), and replica scheduling following [Pigeons](https://github.com/Julia-Tempering/Pigeons.jl). Original licenses for vendored files are kept alongside their sources.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

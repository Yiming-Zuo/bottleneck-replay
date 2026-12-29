#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python train.py experiment=tempering/bottleneck_replay datamodule=peptides "$@"

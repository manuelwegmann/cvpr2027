#!/usr/bin/env bash
# Energy of N Merlin forward passes on one H100:  bash addons/energy_smoke/submit.sh [N]
R=$(cd "$(dirname "$0")/../.." && pwd)
B=$R/addons/backbone_compare
L=$R/logs/energy_smoke
mkdir -p "$L"
sbatch --job-name=merlin_energy --partition=defq --account=iu_0122 \
  --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=00:15:00 \
  --output="$L/merlin_energy-%j.out" \
  --wrap=". $R/.venv/bin/activate && cd $R && export PYTHONPATH=$B:$B/.pylib && \
carbontracker check && \
carbontracker --country DK --log-dir $L python -u $R/addons/energy_smoke/merlin_energy.py ${1:-100}"

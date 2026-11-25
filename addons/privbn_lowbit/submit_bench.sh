#!/usr/bin/env bash
# One H100 job: per-step cost of the MSE weight clip in training (bench_wclip.py).
# Prints the sbatch command; --submit queues it.
#
#   bash addons/privbn_lowbit/submit_bench.sh [--submit]
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit
LOGS=$R/logs/privbn_lowbit
mkdir -p "$OUT" "$LOGS"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
RES=$(env PYTHONPATH=$R "$R/.venv/bin/python" -m rsqr_eval._slurm flags train \
      time=00:45:00 gres=gpu:1 cpus-per-task=8 mem=64G)

# shellcheck disable=SC2206
args=(sbatch --parsable --job-name=pbl_bench "--output=$LOGS/bench-%j.out"
      "--error=$LOGS/bench-%j.out" $RES
      "--wrap=$ACT python -u -m bench_wclip --out $OUT/bench_wclip.json")
if [ "$DRY" = 1 ]; then
  printf '%q ' "${args[@]}"; printf '\n# dry run: nothing submitted (pass --submit)\n'
else
  "${args[@]}"
fi

#!/usr/bin/env bash
# Sanity check of Merlin's quantized evaluation (check_baked.py): quantized_forward against a
# copy with baked (overwritten) quantized weights and pre-hook activation quantization, on
# the first 4 val scans, for the four evaluations the reported numbers come from. One GPU job.
#
#   bash addons/privbn_lowbit/submit_check_baked.sh [--submit]
#
# Writes runs/privbn_lowbit/check_baked/ (one JSON per condition, summary.md).
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit/check_baked
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
[ -f "$OUT/summary.md" ] && { echo "$OUT/summary.md exists; move it first"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"

args=(sbatch --parsable "--job-name=pbl_check_baked"
      "--output=$LOGS/pbl_check_baked-%j.out" "--error=$LOGS/pbl_check_baked-%j.out")
# shellcheck disable=SC2206
args+=($($FLAGS extract time=01:00:00 gres=gpu:1 cpus-per-task=6 mem=96G)
       "--wrap=$ACT python -u check_baked.py --workers 4 --out-dir $OUT")
if [ "$DRY" = 1 ]; then
  printf '%q ' "${args[@]}"; printf '\n# dry run: nothing submitted (pass --submit)\n'
else
  j=$("${args[@]}"); echo "check_baked -> $j"
fi

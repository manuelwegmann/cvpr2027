#!/usr/bin/env bash
# Integer deployment of the low_1pass student (run.py, METHOD §8): correctness against the
# stored W4A4 / W2A2 features, then memory and latency against the bf16 baseline at batch
# 1, 2, 4, 8. One H100 job.
#
#   bash addons/int_deploy/submit_run.sh [--smoke] [--submit]
#
# --smoke: 8 check scans, batches 1 and 2, 5 timed passes (first run of the kernels on a
# GPU), to runs/int_deploy/low_1pass_smoke. Otherwise runs/int_deploy/low_1pass.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
DRY=1; SMOKE=0
for a in "$@"; do
  case "$a" in
    --submit) DRY=0 ;;
    --smoke) SMOKE=1 ;;
    *) echo "unknown argument $a"; exit 1 ;;
  esac
done
if [ "$SMOKE" = 1 ]; then
  OUT=$R/runs/int_deploy/low_1pass_smoke; NAME=intdep_smoke; TIME=00:45:00
  EXTRA="--n-check 8 --batches 1 2 --warmup 3 --iters 5 --breakdown 2"
else
  OUT=$R/runs/int_deploy/low_1pass; NAME=intdep_run; TIME=02:00:00; EXTRA=""
fi
[ -f "$OUT/summary.md" ] && { echo "$OUT/summary.md exists; move it first"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
PP=$A:$R/addons/privbn_lowbit:$B:$B/.pylib:$R
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$PP $THREADS &&"
LOGS=$R/logs/int_deploy
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"

args=(sbatch --parsable "--job-name=$NAME"
      "--output=$LOGS/$NAME-%j.out" "--error=$LOGS/$NAME-%j.out")
# shellcheck disable=SC2206
args+=($($FLAGS extract time=$TIME gres=gpu:1 cpus-per-task=6 mem=96G)
       "--wrap=$ACT python -u run.py --workers 4 --out-dir $OUT $EXTRA")
if [ "$DRY" = 1 ]; then
  printf '%q ' "${args[@]}"; printf '\n# dry run: nothing submitted (pass --submit)\n'
else
  j=$("${args[@]}"); echo "int_deploy -> $j"
fi

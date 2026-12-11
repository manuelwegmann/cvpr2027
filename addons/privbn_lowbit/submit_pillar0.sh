#!/usr/bin/env bash
# Pillar-0 with private BN on 8 GPUs (METHOD §3 "Several GPUs", §4 "Pillar-0"). Prints the
# sbatch commands; --submit queues them.
#
# Stage 2 of the staged path (after submit_pillar0_check.sh passed), SMOKE=1:
#   train_smoke    8 GPUs, one node (gres gpu:8, 208 CPUs, all memory): the real training
#                  step, 40 steps in one round on the smoke's 320 scans, the full 280 es scans,
#                  observers seeded on the full 256 scans, teacher cache on 600 scans; limit 1 h
#   extract_smoke  1 GPU, afterok: the smoke student on val[:60] + test[:60], --ranges
#                  observers, into <out>/smoke/eval_obs; limit 1 h
# Then: estimate_pillar0.py reads both and prints the full run's GPU-hours.
#
#   SMOKE=1 bash addons/privbn_lowbit/submit_pillar0.sh [--submit]
#
# The full run (student, no-update mirror, extraction, probes) is not built yet: it follows
# the estimate and the decisions on the published teacher's PTQ and the extraction layout.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=${OUT:-$R/runs/privbn_pillar0}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
if [ "${SMOKE:-0}" != 1 ]; then
  echo "only the smoke (SMOKE=1) is built; the full run follows the cost estimate"; exit 1
fi
WORKERS=${WORKERS:-16}            # loader workers per GPU (8 x 16 = 128 of 208 CPUs)
EVAL_WORKERS=8; EVAL_CPUS=10; EVAL_MEM=96G
[ -f "$OUT/scans.json" ] || { echo "no $OUT/scans.json: run the scans step first"; exit 1; }
[ -f "$OUT/dist_check/report.json" ] || { echo "no $OUT/dist_check/report.json: run submit_pillar0_check.sh first"; exit 1; }
[ -e "$OUT/smoke" ] && { echo "$OUT/smoke exists; move it first"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_pillar0
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
BB="--backbone pillar0 --out $OUT --smoke"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pp0_$name"
              "--output=$LOGS/pp0_$name-%j.out" "--error=$LOGS/pp0_$name-%j.out")
  [ -n "$dep" ] && args+=("--dependency=afterok:$dep")
  # shellcheck disable=SC2206
  args+=($res "--wrap=$ACT $body")
  if [ "$DRY" = 1 ]; then
    printf '\n# %s%s\n' "$name" "${dep:+   [afterok:$dep]}" >&2
    printf '%q ' "${args[@]}" >&2; printf '\n' >&2
    echo "PENDING_$name"
  else
    # The function runs in $(...), where set -e does not reach: a failed sbatch must stop
    # the script, or the next job would be queued without its dependency.
    local j; j=$("${args[@]}") || { echo "  $name: sbatch failed; nothing after it queued" >&2; exit 1; }
    [ -n "$j" ] || { echo "  $name: no job id; nothing after it queued" >&2; exit 1; }
    echo "  $name -> $j" >&2; echo "$j"
  fi
}

jt=$(submit train_smoke "" \
     "$($FLAGS train time=01:00:00 gres=gpu:8 cpus-per-task=208 mem=0)" \
     "torchrun --standalone --nproc-per-node=8 -m privbn_lowbit train $BB --workers $WORKERS --prefetch 1") || exit 1
submit extract_smoke "$jt" \
  "$($FLAGS extract time=01:00:00 gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=$EVAL_MEM)" \
  "python -u -m privbn_lowbit extract $BB --model student --ranges observers --eval-dir eval_obs --workers $EVAL_WORKERS --prefetch 1" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

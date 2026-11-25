#!/usr/bin/env bash
# Published Merlin vs the private-BN RSQR student, down to W2A4. Prints the sbatch commands;
# --submit queues them. SMOKE=1: a few steps and scans into <out>/smoke/ (plumbing and
# throughput only).
#
#   bash addons/privbn_lowbit/submit.sh [--submit]
#   SMOKE=1 bash addons/privbn_lowbit/submit.sh [--submit]
#   EVAL_ONLY=1 bash addons/privbn_lowbit/submit.sh [--submit]   # reuse <out>/train/
#
# Evaluation outputs go to <out>/eval_qw/ (histograms recorded with the cell's quantized
# weights). EVAL_ONLY=1 queues no training: the student's branch starts at once from the
# existing <out>/train/checkpoint_best.pt (or <out>/smoke/train/ with SMOKE=1).
#
# Before, once (CPU, seconds): the scan and condition lists (README.md, "Run").
#
# Jobs (all afterok):
#   train            student (1 GPU)  ─> select_student ─> extract_student ─┐
#   select_teacher   (1 GPU)          ─> extract_teacher ──────────────────┴─> probe (CPU)
# The teacher branch needs nothing from training and runs beside it.
#
# Resources. Loading a Merlin scan is CPU-bound (~4.2 s single-threaded, 84 % of it
# decompressing and reading the NIfTI; profiled 2026-11-18). The BN pilot's 24 workers on
# 28 CPUs fed ~0.31 s/scan, so its 2.7 s steps waited on data; the GPU part of a step is
# 1.6 s with the MSE weight clip (bench job 541199). Training therefore gets 48 workers on
# 56 CPUs (~0.16 s/scan expected, i.e. GPU-bound) and more memory for them; the smoke run
# measures s/step and MaxRSS. Override with TRAIN_CPUS / TRAIN_WORKERS / TRAIN_MEM.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=${OUT:-$R/runs/privbn_lowbit}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
SM=""; TAG=""
TT=06:00:00; ST=02:00:00; ET=10:00:00; PT=04:00:00
if [ "${SMOKE:-0}" = 1 ]; then
  SM="--smoke"; TAG="_smoke"; TT=01:00:00; ST=00:45:00; ET=00:45:00; PT=00:30:00
fi
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in scans.json conditions.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: run the scans step first (README)"; exit 1; }
done
EVAL_ONLY=${EVAL_ONLY:-0}
TRAINED=$OUT${SM:+/smoke}/train/checkpoint_best.pt
if [ "$EVAL_ONLY" = 1 ]; then
  [ -f "$TRAINED" ] || { echo "EVAL_ONLY=1 but no $TRAINED"; exit 1; }
fi
EVAL=$OUT${SM:+/smoke}/eval_qw
for f in features/teacher.npz features/student.npz; do
  [ -f "$EVAL/$f" ] && { echo "$EVAL/$f exists (extract would skip it); move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pbl_$name"
              "--output=$LOGS/pbl_$name-%j.out" "--error=$LOGS/pbl_$name-%j.out")
  [ -n "$dep" ] && args+=("--dependency=afterok:$dep")
  # shellcheck disable=SC2206
  args+=($res "--wrap=$ACT $body")
  if [ "$DRY" = 1 ]; then
    printf '\n# %s%s\n' "$name" "${dep:+   [afterok:$dep]}" >&2
    printf '%q ' "${args[@]}" >&2; printf '\n' >&2
    echo "PENDING_$name"
  else
    local j; j=$("${args[@]}"); echo "  $name -> $j" >&2; echo "$j"
  fi
}

GPU_EVAL="gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G"
jt=""
if [ "$EVAL_ONLY" != 1 ]; then
  jt=$(submit "train$TAG" "" \
       "$($FLAGS train time=$TT gres=gpu:1 cpus-per-task=$TRAIN_CPUS mem=$TRAIN_MEM)" \
       "$RUN train --out $OUT --workers $TRAIN_WORKERS $SM")
else
  echo "# EVAL_ONLY: no training job; the student is $TRAINED" >&2
fi
jst=$(submit "select_teacher$TAG" "" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select --out $OUT --model teacher --workers $EVAL_WORKERS $SM")
jet=$(submit "extract_teacher$TAG" "$jst" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $OUT --model teacher --workers $EVAL_WORKERS $SM")
jss=$(submit "select_student$TAG" "$jt" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select --out $OUT --model student --workers $EVAL_WORKERS $SM")
jes=$(submit "extract_student$TAG" "$jss" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $OUT --model student --workers $EVAL_WORKERS $SM")
submit "probe$TAG" "$jet:$jes" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS $SM" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

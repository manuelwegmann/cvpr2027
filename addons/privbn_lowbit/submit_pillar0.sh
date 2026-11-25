#!/usr/bin/env bash
# Published Pillar-0 vs the RSQR student (BN frozen), down to W2A4: the Merlin experiment
# (submit.sh) on Pillar-0, same jobs. Prints the sbatch commands; --submit queues them.
# SMOKE=1: a few steps and scans into <out>/smoke/ (plumbing, memory, s/step).
#
#   bash addons/privbn_lowbit/submit_pillar0.sh [--submit]
#   SMOKE=1 bash addons/privbn_lowbit/submit_pillar0.sh [--submit]
#
# Before, once (CPU, seconds): Merlin's scan and condition lists, checked to be identical
# (README.md, "Pillar-0").
#
# Jobs (all afterok), as submit.sh:
#   train            student (1 GPU)  ─> select_student ─> extract_student ─┐
#   select_teacher   (1 GPU)          ─> extract_teacher ──────────────────┴─> probe (CPU)
# The teacher branch needs nothing from training and runs beside it.
#
# Differences from submit.sh (README.md, "Pillar-0"): --backbone pillar0, outputs in
# runs/lowbit_pillar0, logs in logs/lowbit_pillar0; longer time limits (fp32 forward
# ~1.6 s, histograms ~73 s per scan); loader workers and memory sized for 2.5 GB scans
# (16 training workers already feed ~0.45 s/scan, below the ~1.4 s GPU step; prefetch 1).
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=${OUT:-$R/runs/lowbit_pillar0}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
SM=""; TAG=""
TT=20:00:00; ST=12:00:00; ET=36:00:00; PT=04:00:00
if [ "${SMOKE:-0}" = 1 ]; then
  SM="--smoke"; TAG="_smoke"; TT=02:00:00; ST=02:00:00; ET=02:00:00; PT=00:30:00
fi
TRAIN_CPUS=${TRAIN_CPUS:-24}; TRAIN_WORKERS=${TRAIN_WORKERS:-16}; TRAIN_MEM=${TRAIN_MEM:-192G}
EVAL_CPUS=10; EVAL_WORKERS=8; EVAL_MEM=96G; PROBE_CPUS=64; PREFETCH=1
for f in scans.json conditions.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: run the scans step first (README)"; exit 1; }
done
EVAL=$OUT${SM:+/smoke}/eval_qw
for f in features/teacher.npz features/student.npz; do
  [ -f "$EVAL/$f" ] && { echo "$EVAL/$f exists (extract would skip it); move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/lowbit_pillar0
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
BB="--backbone pillar0 --out $OUT"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=lp0_$name"
              "--output=$LOGS/lp0_$name-%j.out" "--error=$LOGS/lp0_$name-%j.out")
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

GPU_EVAL="gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=$EVAL_MEM"
EV="--workers $EVAL_WORKERS --prefetch $PREFETCH $SM"
jt=$(submit "train$TAG" "" \
     "$($FLAGS train time=$TT gres=gpu:1 cpus-per-task=$TRAIN_CPUS mem=$TRAIN_MEM)" \
     "$RUN train $BB --workers $TRAIN_WORKERS --prefetch $PREFETCH $SM")
jst=$(submit "select_teacher$TAG" "" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select $BB --model teacher $EV")
jet=$(submit "extract_teacher$TAG" "$jst" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract $BB --model teacher $EV")
jss=$(submit "select_student$TAG" "$jt" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select $BB --model student $EV")
jes=$(submit "extract_student$TAG" "$jss" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract $BB --model student $EV")
submit "probe$TAG" "$jet:$jes" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe $BB --jobs $PROBE_CPUS $SM" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

#!/usr/bin/env bash
# ImageNet ResNet-18 on CIFAR-10: no-update mirror and RSQR student with private BN.
# Prints the sbatch commands; --submit queues them.
#
#   EPOCHS=20 bash addons/privbn_cifar/submit_cifar.sh [--submit]
#   SMOKE=1 EPOCHS=2 bash addons/privbn_cifar/submit_cifar.sh [--submit]   # 40 steps/epoch
#
# Output: runs/privbn_cifar10_e$EPOCHS (override with OUT). Before, once (CPU, seconds):
#   cd addons/privbn_cifar && PYTHONPATH=.:../privbn_lowbit:../.. \
#     ../../.venv/bin/python -m privbn_cifar split --out ../../runs/privbn_cifar10_e$EPOCHS
#
# Jobs (all afterok):
#   train_student  (1 GPU) ─> extract_student ──┐
#   train_noupdate (1 GPU) ─> extract_noupdate ─┴─> probe (CPU) ─> summary.md
# The reference is the no-update mirror (its fp features are the teacher's, bitwise). The
# published teacher under calibrated PTQ is not run; `select` and `extract --model teacher`
# remain available by hand.
#
# Training time is not yet measured on Gefion; the limit is TRAIN_MIN_PER_EPOCH (default
# 45) minutes per epoch plus an hour. The smoke run's status.json has s_per_step.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
[ -n "${EPOCHS:-}" ] || { echo "set EPOCHS (passes over the 45,000 training images)"; exit 1; }
OUT=${OUT:-$R/runs/privbn_cifar10_e$EPOCHS}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
SM=""; TAG=""
TMIN=$(( EPOCHS * ${TRAIN_MIN_PER_EPOCH:-45} + 60 ))
TT=$(printf '%02d:%02d:00' $((TMIN / 60)) $((TMIN % 60))); ET=02:00:00; PT=04:00:00
if [ "${SMOKE:-0}" = 1 ]; then
  SM="--smoke"; TAG="_smoke"; TT=01:00:00; ET=00:30:00; PT=00:30:00
fi
GPU_CPUS=16; WORKERS=12; PROBE_CPUS=64
[ -f "$OUT/split.json" ] || { echo "no $OUT/split.json: run the split step first (header)"; exit 1; }
ROOT=$OUT${SM:+/smoke}
for m in student noupdate; do
  [ -f "$ROOT/$m/train/checkpoint_best.pt" ] && { echo "$ROOT/$m/train/checkpoint_best.pt exists; move it first"; exit 1; }
done
for m in student noupdate; do
  [ -f "$ROOT/eval/features/$m.npz" ] && { echo "$ROOT/eval/features/$m.npz exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$R/addons/privbn_lowbit:$R $THREADS &&"
LOGS=$R/logs/privbn_cifar
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_cifar"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pbc_$name"
              "--output=$LOGS/pbc_$name-%j.out" "--error=$LOGS/pbc_$name-%j.out")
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

GPU="gres=gpu:1 cpus-per-task=$GPU_CPUS mem=64G"
jts=$(submit "train_student$TAG" "" "$($FLAGS train time=$TT $GPU)" \
      "$RUN train --out $OUT --model student --epochs $EPOCHS --workers $WORKERS $SM")
jtn=$(submit "train_noupdate$TAG" "" "$($FLAGS train time=$TT $GPU)" \
      "$RUN train --out $OUT --model noupdate --epochs $EPOCHS --workers $WORKERS $SM")
jes=$(submit "extract_student$TAG" "$jts" "$($FLAGS extract time=$ET $GPU)" \
      "$RUN extract --out $OUT --model student --workers $WORKERS $SM")
jen=$(submit "extract_noupdate$TAG" "$jtn" "$($FLAGS extract time=$ET $GPU)" \
      "$RUN extract --out $OUT --model noupdate --workers $WORKERS $SM")
submit "probe$TAG" "$jes:$jen" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS $SM" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

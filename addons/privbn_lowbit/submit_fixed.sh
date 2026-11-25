#!/usr/bin/env bash
# Ablation (2026-11-20): the Merlin private-BN student trained at a fixed W2A4 on every
# step instead of a cell sampled from the 35-cell grid. Everything else is submit.sh's
# run: same scans, seed, lr, steps, MSE weight clip, private BN, evaluation and probe.
# Prints the sbatch commands; --submit queues them.
#
#   bash addons/privbn_lowbit/submit_fixed.sh [--submit]
#
# Only the student's branch runs (train -> select_student -> extract_student -> probe).
# The teacher's evaluation does not depend on the student, so its outputs are copies of
# runs/privbn_lowbit/eval_qw/ (selection.teacher.json, calib/teacher.*, features/teacher.*),
# and training reuses runs/privbn_lowbit/train/teacher_cache.pt: its key covers the
# teacher, the scans, the seed and the precision, not the bit widths, so fit accepts it.
# README.md, "Ablation: fixed W2A4", has the one-off copy commands.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
CELL_W=2; CELL_A=4
OUT=${OUT:-$R/runs/privbn_lowbit_fixed_w${CELL_W}a${CELL_A}}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
TT=06:00:00; ST=02:00:00; ET=10:00:00; PT=04:00:00
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
EVAL=$OUT/eval_qw
for f in scans.json conditions.json train/teacher_cache.pt train/teacher_cache.pt.key \
         eval_qw/selection.teacher.json eval_qw/features/teacher.npz \
         eval_qw/calib/teacher.w2a4.npz; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: copy it first (README, 'Ablation: fixed W2A4')"; exit 1; }
done
for f in train/checkpoint_best.pt eval_qw/features/student.npz; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
TAG=fixed_w${CELL_W}a${CELL_A}

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pbl_${TAG}_$name"
              "--output=$LOGS/pbl_${TAG}_$name-%j.out" "--error=$LOGS/pbl_${TAG}_$name-%j.out")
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
jt=$(submit train "" \
     "$($FLAGS train time=$TT gres=gpu:1 cpus-per-task=$TRAIN_CPUS mem=$TRAIN_MEM)" \
     "$RUN train --out $OUT --workers $TRAIN_WORKERS --train-cell $CELL_W $CELL_A")
jss=$(submit select_student "$jt" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select --out $OUT --model student --workers $EVAL_WORKERS")
jes=$(submit extract_student "$jss" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $OUT --model student --workers $EVAL_WORKERS")
submit probe "$jes" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

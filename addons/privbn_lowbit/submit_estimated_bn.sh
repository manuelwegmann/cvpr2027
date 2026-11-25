#!/usr/bin/env bash
# Follow-up (agreed 2026-11-23): the fixed-W2A4 student with private BN statistics for its
# untrained evaluation cells, estimated after training the way training set them
# (`bnstats`: per cell, from the published statistics, 54 momentum-0.1 updates of 8
# training scans in training mode, training quantizer, observers frozen at the
# checkpoint's, bf16 autocast, no optimizer step).
#
#   bash addons/privbn_lowbit/submit_estimated_bn.sh [--submit]
#
# Jobs:
#   bnstats_sampled  the main run's student, all four eval cells: estimates compared with
#                    its trained statistics (check (a); logs and train/bnstats.json only,
#                    not evaluated)
#   bnstats_fixed    the fixed student, all four eval cells: W2A4 compared with its trained
#                    statistics (check (b)); W8A8/W4A4/W2A8 are the ones evaluated
#   select -> extract -> probe   the fixed student with --bn-from w8a8=estimated
#                    w4a4=estimated w2a8=estimated (W2A4 keeps its trained statistics),
#                    into runs/privbn_lowbit_fixed_w2a4/eval_qw_estimated_bn/
# The evaluation waits for bnstats_fixed only. Teacher files: copies of eval_qw/'s
# (README, "Follow-up: estimated private statistics").
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
SAMPLED=$R/runs/privbn_lowbit
OUT=$R/runs/privbn_lowbit_fixed_w2a4
EDIR=eval_qw_estimated_bn
CELLS="w8a8 w4a4 w2a8 w2a4"
MAP="w8a8=estimated w4a4=estimated w2a8=estimated"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
BT=01:00:00; ST=02:00:00; ET=10:00:00; PT=04:00:00
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in $SAMPLED/train/checkpoint_best.pt $OUT/train/checkpoint_best.pt $OUT/conditions.json \
         $OUT/scans.json $OUT/$EDIR/selection.teacher.json $OUT/$EDIR/features/teacher.npz \
         $OUT/$EDIR/calib/teacher.w2a4.npz; do
  [ -f "$f" ] || { echo "no $f (README, 'Follow-up: estimated private statistics')"; exit 1; }
done
for f in $SAMPLED/train/bnstats.pt $OUT/train/bnstats.pt $OUT/$EDIR/selection.student.json \
         $OUT/$EDIR/features/student.npz; do
  [ -f "$f" ] && { echo "$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
TAG=estbn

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
submit bnstats_sampled "" "$($FLAGS extract time=$BT $GPU_EVAL)" \
  "$RUN bnstats --out $SAMPLED --workers $EVAL_WORKERS --cells $CELLS" >/dev/null
jb=$(submit bnstats_fixed "" "$($FLAGS extract time=$BT $GPU_EVAL)" \
     "$RUN bnstats --out $OUT --workers $EVAL_WORKERS --cells $CELLS")
jss=$(submit select_student "$jb" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select --out $OUT --model student --workers $EVAL_WORKERS --eval-dir $EDIR --bn-from $MAP")
jes=$(submit extract_student "$jss" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $OUT --model student --workers $EVAL_WORKERS --eval-dir $EDIR --bn-from $MAP")
submit probe "$jes" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS --eval-dir $EDIR" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

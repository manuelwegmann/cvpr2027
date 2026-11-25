#!/usr/bin/env bash
# Follow-up to the fixed-W2A4 ablation (2026-11-20): evaluate that student at W2A8 with its
# W2A4 private BN statistics instead of the published ones. In the fixed run only W2A4's
# statistics were trained, so its W2A8 column was "W2A4 weights + published BN". The
# weights at W2A8 and W2A4 are the same (2 bit), only the activation bits differ.
#
#   bash addons/privbn_lowbit/submit_fixed_w2a8bn.sh [--submit]
#
# Student only, no training: select -> extract -> probe, with --bn-from w2a8=w2a4, into
# runs/privbn_lowbit_fixed_w2a4/eval_qw_w2a8_from_w2a4/. All four cells are rerun; only
# w2a8 changes, so fp/w8a8/w4a4/w2a4 should reproduce eval_qw/. The teacher's files are
# copies of eval_qw/'s (README, "Follow-up: W2A8 with W2A4's statistics").
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_fixed_w2a4
EDIR=eval_qw_w2a8_from_w2a4
MAP="w2a8=w2a4"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
ST=02:00:00; ET=10:00:00; PT=04:00:00
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in train/checkpoint_best.pt conditions.json scans.json $EDIR/selection.teacher.json \
         $EDIR/features/teacher.npz $EDIR/calib/teacher.w2a4.npz; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f (README, 'Follow-up: W2A8 with W2A4's statistics')"; exit 1; }
done
for f in $EDIR/selection.student.json $EDIR/features/student.npz; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
TAG=fixed_w2a4_w2a8bn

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
jss=$(submit select_student "" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select --out $OUT --model student --workers $EVAL_WORKERS --eval-dir $EDIR --bn-from $MAP")
jes=$(submit extract_student "$jss" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $OUT --model student --workers $EVAL_WORKERS --eval-dir $EDIR --bn-from $MAP")
submit probe "$jes" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS --eval-dir $EDIR" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

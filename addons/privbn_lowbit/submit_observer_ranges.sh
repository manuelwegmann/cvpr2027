#!/usr/bin/env bash
# Follow-up (agreed 2026-11-25): both students evaluated with the activation ranges they
# trained with, i.e. their checkpoint's EMA observers, frozen, the same for every cell
# (`extract --ranges observers`). No histograms and no clip selection, so no `select` job.
# Weights (MSE clip per bit width, stem at 8 bit), BN statistics and probe as before. The
# teacher stays calibrated as in eval_qw/ (its files are copies; only its probe rows are
# refit).
#
#   bash addons/privbn_lowbit/submit_observer_ranges.sh [--submit]
#
# Jobs (the two chains are independent):
#   extract_sampled -> probe_sampled   the main run's student (its own private statistics),
#                    into runs/privbn_lowbit/eval_qw_obs_ranges/
#   extract_fixed   -> probe_fixed     the fixed-W2A4 student with --bn-from w8a8=estimated
#                    w4a4=estimated w2a8=estimated (W2A4 its trained statistics), as
#                    eval_qw_estimated_bn/, into
#                    runs/privbn_lowbit_fixed_w2a4/eval_qw_obs_ranges_estimated_bn/
# README, "Follow-up: activation ranges from training".
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
SAMPLED=$R/runs/privbn_lowbit
FIXED=$R/runs/privbn_lowbit_fixed_w2a4
ED_S=eval_qw_obs_ranges
ED_F=eval_qw_obs_ranges_estimated_bn
MAP="w8a8=estimated w4a4=estimated w2a8=estimated"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
ET=04:00:00; PT=02:00:00
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in $SAMPLED/train/checkpoint_best.pt $FIXED/train/checkpoint_best.pt $FIXED/train/bnstats.pt \
         $SAMPLED/conditions.json $SAMPLED/scans.json $FIXED/conditions.json $FIXED/scans.json \
         $SAMPLED/$ED_S/features/teacher.npz $SAMPLED/$ED_S/selection.teacher.json \
         $FIXED/$ED_F/features/teacher.npz $FIXED/$ED_F/selection.teacher.json; do
  [ -f "$f" ] || { echo "no $f (README, 'Follow-up: activation ranges from training')"; exit 1; }
done
for f in $SAMPLED/$ED_S/features/student.npz $SAMPLED/$ED_S/selection.student.json \
         $FIXED/$ED_F/features/student.npz $FIXED/$ED_F/selection.student.json; do
  [ -f "$f" ] && { echo "$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
TAG=obsr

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
PROBE="cpus-per-task=$PROBE_CPUS mem=64G"
jes=$(submit extract_sampled "" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $SAMPLED --model student --workers $EVAL_WORKERS --eval-dir $ED_S --ranges observers")
submit probe_sampled "$jes" "$($FLAGS analyze time=$PT $PROBE)" \
  "$RUN probe --out $SAMPLED --jobs $PROBE_CPUS --eval-dir $ED_S" >/dev/null
jef=$(submit extract_fixed "" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $FIXED --model student --workers $EVAL_WORKERS --eval-dir $ED_F --ranges observers --bn-from $MAP")
submit probe_fixed "$jef" "$($FLAGS analyze time=$PT $PROBE)" \
  "$RUN probe --out $FIXED --jobs $PROBE_CPUS --eval-dir $ED_F" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

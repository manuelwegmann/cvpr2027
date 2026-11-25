#!/usr/bin/env bash
# Follow-up (agreed 2026-11-25): the teacher run through the sampled student's training with
# no weight updates (`train --no-weight-updates`), then evaluated exactly as the students
# are now (`extract --ranges observers`, probe). Everything is submit.sh's training run (same
# scans in the same order, seed, steps, sampled cells, private BN in training mode, observer
# updates, validation, final checkpoint) except that the optimizer's step is removed: the
# private statistics and activation ranges form as the student's did, the weights stay the
# teacher's (checked bitwise; a changed weight fails the train job and stops the chain).
#
#   bash addons/privbn_lowbit/submit_teacher_noupdate.sh [--submit]
#
# Jobs: train -> extract -> probe, into runs/privbn_lowbit_teacher_noupdate/. Training reuses
# the main run's train/teacher_cache.pt (copied, sha256-checked; its key covers the teacher,
# scans, seed and precision). The published teacher's evaluation files are copies of
# runs/privbn_lowbit/eval_qw_obs_ranges/ (themselves copies of eval_qw/); only its probe
# rows are refit. README, "Follow-up: the teacher run through training without weight updates".
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_teacher_noupdate
ED=eval_qw_obs_ranges
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
TT=06:00:00; ET=04:00:00; PT=02:00:00
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in scans.json conditions.json train/teacher_cache.pt train/teacher_cache.pt.key \
         $ED/selection.teacher.json $ED/features/teacher.npz $ED/features/teacher.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f (README, 'Follow-up: the teacher run through training without weight updates')"; exit 1; }
done
for f in train/checkpoint_best.pt train/status.json $ED/features/student.npz \
         $ED/selection.student.json; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
TAG=tnoupd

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

jt=$(submit train "" \
     "$($FLAGS train time=$TT gres=gpu:1 cpus-per-task=$TRAIN_CPUS mem=$TRAIN_MEM)" \
     "$RUN train --out $OUT --workers $TRAIN_WORKERS --no-weight-updates")
je=$(submit extract "$jt" "$($FLAGS extract time=$ET gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G)" \
     "$RUN extract --out $OUT --model student --workers $EVAL_WORKERS --eval-dir $ED --ranges observers")
submit probe "$je" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS --eval-dir $ED" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

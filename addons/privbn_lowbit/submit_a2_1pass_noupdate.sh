#!/usr/bin/env bash
# The teacher run through the a2_1pass student's training with no weight updates (`train
# --no-weight-updates --setup a2_1pass`), then evaluated as that student is (`extract --ranges
# observers`, probe): the a2_1pass counterpart of submit_teacher_noupdate.sh. Everything is
# submit_a2_1pass.sh's training run (same scans in the same order, seed, 1,896 steps, one cell
# per step from the 49 of w 2-8 x a 2-8, private BN in training mode, observer updates by every
# quantized pass including A2/A3, validation on the 392 es scans, final checkpoint) except that
# the optimizer's step is removed: the private statistics and activation ranges form as the
# student's did, the weights stay the teacher's (checked bitwise; a changed weight fails the
# train job and stops the chain). Cell draws are unseeded (as in every run): the same
# distribution as the student's, not the same sequence.
#
#   bash addons/privbn_lowbit/submit_a2_1pass_noupdate.sh [--submit]
#
# Before, once, from rsqr_gefion/: the a2_1pass run's lists, teacher cache (same scans, seed and
# es, so the same key) and published teacher's evaluation, copied (this script checks each copy
# byte for byte against its source):
#   S=runs/privbn_lowbit_a2_1pass D=runs/privbn_lowbit_a2_1pass_noupdate
#   mkdir -p $D/train $D/eval_qw_obs_ranges/features
#   cp -p $S/scans.json $S/conditions.json $D/
#   cp -p $S/train/teacher_cache.pt $S/train/teacher_cache.pt.key $D/train/
#   cp -p $S/eval_qw/selection.teacher.json $D/eval_qw_obs_ranges/
#   cp -p $S/eval_qw/features/teacher.npz $S/eval_qw/features/teacher.json \
#       $D/eval_qw_obs_ranges/features/
#
# Jobs: train -> extract -> probe, into runs/privbn_lowbit_a2_1pass_noupdate/eval_qw_obs_ranges/
# (fp + 8 cells; the published teacher's rows refit on the copied features). Afterwards,
# `report --compare a2_1pass=...` in that folder sets the a2_1pass student against it (README,
# "Runs"). Time limits: the main-grid no-update training took 1.7 h, the a2_1pass student's
# extract (9 columns) 1.9 h.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_a2_1pass_noupdate
SRC=$R/runs/privbn_lowbit_a2_1pass
ED=eval_qw_obs_ranges
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
TT=06:00:00; ET=06:00:00; PT=04:00:00
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for p in scans.json:scans.json conditions.json:conditions.json \
         train/teacher_cache.pt:train/teacher_cache.pt \
         train/teacher_cache.pt.key:train/teacher_cache.pt.key \
         $ED/selection.teacher.json:eval_qw/selection.teacher.json \
         $ED/features/teacher.npz:eval_qw/features/teacher.npz \
         $ED/features/teacher.json:eval_qw/features/teacher.json; do
  d=${p%%:*} s=${p#*:}
  [ -f "$OUT/$d" ] || { echo "no $OUT/$d: copy it (header of this script)"; exit 1; }
  cmp -s "$OUT/$d" "$SRC/$s" || { echo "$OUT/$d differs from $SRC/$s"; exit 1; }
done
grep -q '"setup": "a2_1pass"' "$OUT/scans.json" || { echo "$OUT/scans.json is not setup a2_1pass"; exit 1; }
for f in train/checkpoint_best.pt train/status.json $ED/features/student.npz \
         $ED/selection.student.json; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
TAG=a2_1pass_tnoupd
S="--setup a2_1pass --out $OUT"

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
     "$RUN train $S --workers $TRAIN_WORKERS --no-weight-updates")
je=$(submit extract "$jt" "$($FLAGS extract time=$ET gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G)" \
     "$RUN extract $S --model student --workers $EVAL_WORKERS --eval-dir $ED --ranges observers")
submit probe "$je" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe $S --jobs $PROBE_CPUS --eval-dir $ED" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

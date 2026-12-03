#!/usr/bin/env bash
# The sampled student of submit.sh (w 2-8 x a 4-8, 35 cells, private BN per cell) trained for
# 3 passes over official train (5,688 steps) instead of 1: the budget of submit_a2.sh, so the
# two differ in the activation grid only. `--setup main3` on every step; scans, es, seed, lr
# and everything else as submit.sh's run. Evaluated as the students are now: its training
# activation ranges (`extract --ranges observers`), at fp, W8A8, W4A4, W2A8, W2A4. README, "Runs".
# Prints the sbatch commands; --submit queues them.
#
#   bash addons/privbn_lowbit/submit_main3.sh [--submit]
#
# Before, once. The lists (CPU, seconds; from addons/privbn_lowbit with the PYTHONPATH of the
# jobs below), checked identical to the main run's:
#   python -m privbn_lowbit scans --setup main3 --out runs/privbn_lowbit_main3 \
#       --same-as runs/privbn_lowbit/scans.json
# Then the teacher's files, from rsqr_gefion/. The teacher, its scans and cells are the main
# run's, so its cache and evaluation are copied, not recomputed (this script checks each copy
# byte for byte against its source):
#   S=runs/privbn_lowbit D=runs/privbn_lowbit_main3
#   mkdir -p $D/train $D/eval_qw/features
#   cp -p $S/train/teacher_cache.pt $S/train/teacher_cache.pt.key $D/train/
#   cp -p $S/eval_qw_obs_ranges/selection.teacher.json $D/eval_qw/
#   cp -p $S/eval_qw_obs_ranges/features/teacher.npz $S/eval_qw_obs_ranges/features/teacher.json \
#       $D/eval_qw/features/
#
# Jobs, into runs/privbn_lowbit_main3/eval_qw/: train -> extract_student -> probe (refits the
# teacher's rows too, on the copied features).
# Time limits: 1 pass took 1.7 h of steps (2.5 h with the teacher cache), so 3 passes get 12 h.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_main3
SRC=$R/runs/privbn_lowbit
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
TT=12:00:00; ET=04:00:00; PT=02:00:00
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in scans.json conditions.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: run the scans step first (header of this script)"; exit 1; }
done
grep -q '"setup": "main3"' "$OUT/scans.json" || { echo "$OUT/scans.json is not setup main3"; exit 1; }
cmp -s "$OUT/conditions.json" "$SRC/conditions.json" || { echo "$OUT/conditions.json differs from $SRC's"; exit 1; }
for p in train/teacher_cache.pt:train/teacher_cache.pt \
         train/teacher_cache.pt.key:train/teacher_cache.pt.key \
         eval_qw/selection.teacher.json:eval_qw_obs_ranges/selection.teacher.json \
         eval_qw/features/teacher.npz:eval_qw_obs_ranges/features/teacher.npz \
         eval_qw/features/teacher.json:eval_qw_obs_ranges/features/teacher.json; do
  d=${p%%:*} s=${p#*:}
  [ -f "$OUT/$d" ] || { echo "no $OUT/$d: copy it (header of this script)"; exit 1; }
  cmp -s "$OUT/$d" "$SRC/$s" || { echo "$OUT/$d differs from $SRC/$s"; exit 1; }
done
for f in train/checkpoint_best.pt train/status.json eval_qw/features/student.npz \
         eval_qw/selection.student.json; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
S="--setup main3 --out $OUT"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pbl_main3_$name"
              "--output=$LOGS/pbl_main3_$name-%j.out" "--error=$LOGS/pbl_main3_$name-%j.out")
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
     "$RUN train $S --workers $TRAIN_WORKERS")
je=$(submit extract_student "$jt" "$($FLAGS extract time=$ET gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G)" \
     "$RUN extract $S --model student --workers $EVAL_WORKERS --ranges observers")
submit probe "$je" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe $S --jobs $PROBE_CPUS" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

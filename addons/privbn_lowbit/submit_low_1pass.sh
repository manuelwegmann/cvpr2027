#!/usr/bin/env bash
# The Merlin student sampled from low bit widths only: w 2-4 x a 2-4 (9 cells, private BN per
# cell), one pass over official train (1,896 steps, main's budget; ~211 draws per cell).
# `--setup low_1pass` on every step; scans, seed, lr, range rule and everything else as
# submit_a2_1pass.sh's run, except es: 72 scans (9 cells x 8), the first 72 of main's es.
# Evaluated with its training ranges (`extract --ranges observers`) at fp, W4A4, W2A4, W4A2,
# W2A2, W3A3. README, "Runs".
# Prints the sbatch commands; --submit queues them.
#
#   bash addons/privbn_lowbit/submit_low_1pass.sh [--submit]
#
# Before, once. The lists (CPU, seconds; from addons/privbn_lowbit with the PYTHONPATH of the
# jobs below), checked against the main run's (es inside main's, the rest identical):
#   python -m privbn_lowbit scans --setup low_1pass --out runs/privbn_lowbit_low_1pass \
#       --same-as runs/privbn_lowbit/scans.json
# Then the published teacher's evaluation, from rsqr_gefion/. Its calibration and selection
# scans and its procedure are the a2_1pass run's, and that run evaluated it at these five
# cells (and three more, which probe and report skip), so it is copied, not recomputed (this
# script checks each copy byte for byte against its source):
#   S=runs/privbn_lowbit_a2_1pass/eval_qw D=runs/privbn_lowbit_low_1pass/eval_qw
#   mkdir -p $D/features
#   cp -p $S/selection.teacher.json $D/
#   cp -p $S/features/teacher.npz $S/features/teacher.json $D/features/
# The teacher cache is NOT copied: its key covers the es scans (72 here), so train builds it.
#
# Jobs, into runs/privbn_lowbit_low_1pass/eval_qw/: train -> extract_student -> probe (refits
# the teacher's rows too, on the copied features).
# Time limits: the a2_1pass student took 2.5 h with its cache, so 6 h; its extract (9 columns)
# 1.9 h, so 4 h for 6 columns.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_low_1pass
SRC=$R/runs/privbn_lowbit_a2_1pass
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
TT=06:00:00; ET=04:00:00; PT=04:00:00
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in scans.json conditions.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: run the scans step first (header of this script)"; exit 1; }
done
grep -q '"setup": "low_1pass"' "$OUT/scans.json" || { echo "$OUT/scans.json is not setup low_1pass"; exit 1; }
cmp -s "$OUT/conditions.json" "$SRC/conditions.json" || { echo "$OUT/conditions.json differs from $SRC's"; exit 1; }
for p in eval_qw/selection.teacher.json:eval_qw/selection.teacher.json \
         eval_qw/features/teacher.npz:eval_qw/features/teacher.npz \
         eval_qw/features/teacher.json:eval_qw/features/teacher.json; do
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
S="--setup low_1pass --out $OUT"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pbl_low_1pass_$name"
              "--output=$LOGS/pbl_low_1pass_$name-%j.out" "--error=$LOGS/pbl_low_1pass_$name-%j.out")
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

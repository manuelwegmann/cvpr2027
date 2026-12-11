#!/usr/bin/env bash
# The Merlin private-BN student trained at a fixed W2A2 on every step (agreed 2026-12-10),
# compared with the low_1pass student (sampled from w,a in 2-4, same budget). Everything as
# submit_fixed.sh's fixed-W2A4 run (lr, 1 pass = 1,896 steps of 8, seed, MSE weight clip,
# private BN, range rule) except the cell, and the setup: `--setup low_1pass` on every step,
# because the student needs private BN sets for low_1pass's evaluation cells (the main grid
# has no A2/A3 cells). Under that setup the train/val/test/calib/select lists are main's;
# es is low_1pass's 72 scans, all validated at W2A2 (logging only).
#
# Evaluation at low_1pass's cells (fp, W4A4, W2A4, W4A2, W2A2, W3A3), activation ranges from
# training (`extract --ranges observers`, as low_1pass). W2A2 keeps its trained private
# statistics; the four cells it did not train get theirs from `bnstats` (per cell, from the
# published statistics, round(1,896 / 9) = 211 momentum-0.1 updates of 8 training scans in
# training mode, training quantizer, observers frozen at the checkpoint's: what a low_1pass
# cell got on average). bnstats also estimates W2A2, to compare with its trained statistics
# (train/bnstats.json); that estimate is not evaluated.
# Prints the sbatch commands; --submit queues them.
#
#   bash addons/privbn_lowbit/submit_fixed_w2a2.sh [--submit]
#
# Before, once, from rsqr_gefion/ (this script checks each copy byte for byte):
#   S=runs/privbn_lowbit_low_1pass D=runs/privbn_lowbit_fixed_w2a2 E=eval_qw_estimated_bn
#   mkdir -p $D/train $D/$E/features
#   cp -p $S/scans.json $S/conditions.json $D/
#   cp -p $S/train/teacher_cache.pt $S/train/teacher_cache.pt.key $D/train/
#   cp -p $S/eval_qw/selection.teacher.json $D/$E/
#   cp -p $S/eval_qw/features/teacher.npz $S/eval_qw/features/teacher.json $D/$E/features/
# The teacher cache's key covers the seed, the train and es scans and the precision, not the
# bit widths, so low_1pass's matches. The published teacher's evaluation is low_1pass's.
#
# Jobs, into runs/privbn_lowbit_fixed_w2a2/eval_qw_estimated_bn/:
#   train -> bnstats -> extract_student -> probe
# Time limits: fixed W2A4 trained in 1.6 h with its cache; bnstats ~175 s per cell per 54
# updates, so ~12 min per cell here, 5 cells; low_1pass's extract (6 columns) under 4 h.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_fixed_w2a2
SRC=$R/runs/privbn_lowbit_low_1pass
EDIR=eval_qw_estimated_bn
CELLS="w4a4 w2a4 w4a2 w2a2 w3a3"
MAP="w4a4=estimated w2a4=estimated w4a2=estimated w3a3=estimated"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
TT=06:00:00; BT=03:00:00; ET=04:00:00; PT=04:00:00
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for p in scans.json:scans.json conditions.json:conditions.json \
         train/teacher_cache.pt:train/teacher_cache.pt \
         train/teacher_cache.pt.key:train/teacher_cache.pt.key \
         $EDIR/selection.teacher.json:eval_qw/selection.teacher.json \
         $EDIR/features/teacher.npz:eval_qw/features/teacher.npz \
         $EDIR/features/teacher.json:eval_qw/features/teacher.json; do
  d=${p%%:*} s=${p#*:}
  [ -f "$OUT/$d" ] || { echo "no $OUT/$d: copy it (header of this script)"; exit 1; }
  cmp -s "$OUT/$d" "$SRC/$s" || { echo "$OUT/$d differs from $SRC/$s"; exit 1; }
done
grep -q '"setup": "low_1pass"' "$OUT/scans.json" || { echo "$OUT/scans.json is not setup low_1pass"; exit 1; }
for f in train/checkpoint_best.pt train/status.json train/bnstats.pt \
         $EDIR/features/student.npz; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
S="--setup low_1pass --out $OUT"
TAG=fixed_w2a2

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
     "$RUN train $S --workers $TRAIN_WORKERS --train-cell 2 2")
jb=$(submit bnstats "$jt" "$($FLAGS extract time=$BT $GPU_EVAL)" \
     "$RUN bnstats $S --workers $EVAL_WORKERS --cells $CELLS")
je=$(submit extract_student "$jb" "$($FLAGS extract time=$ET $GPU_EVAL)" \
     "$RUN extract $S --model student --workers $EVAL_WORKERS --ranges observers --eval-dir $EDIR --bn-from $MAP")
submit probe "$je" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe $S --jobs $PROBE_CPUS --eval-dir $EDIR" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

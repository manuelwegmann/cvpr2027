#!/usr/bin/env bash
# The existing fixed-W2A4 student (runs/privbn_lowbit_fixed_w2a4, trained under setup main)
# evaluated at low_1pass's cells (fp, W4A4, W2A4, W4A2, W2A2, W3A3), exactly as the fixed-W2A2
# student is (submit_fixed_w2a2.sh): `--setup low_1pass`, activation ranges from training
# (`extract --ranges observers`), W2A4 with its trained private statistics, the four cells
# it did not train with statistics from `bnstats` (211 updates per cell, as for fixed W2A2;
# bnstats also estimates W2A4, compared with its trained statistics, not evaluated).
# No training. The checkpoint holds private BN sets for the main grid (a 4-8) only; `load`
# adds low_1pass's A2/A3 cells at the published statistics, and select/extract refuse to
# evaluate any of them without --bn-from <cell>=estimated.
# Prints the sbatch commands; --submit queues them.
#
#   bash addons/privbn_lowbit/submit_fixed_w2a4_low.sh [--submit]
#
# Before, once, from rsqr_gefion/ (this script checks each copy byte for byte). The lists
# are low_1pass's (train/val/test/calib/select identical to main's; es is not used here):
#   S=runs/privbn_lowbit_low_1pass F=runs/privbn_lowbit_fixed_w2a4
#   D=runs/privbn_lowbit_fixed_w2a4_low E=eval_qw_estimated_bn
#   mkdir -p $D/train $D/$E/features
#   cp -p $S/scans.json $S/conditions.json $D/
#   cp -p $F/train/checkpoint_best.pt $F/train/status.json $F/train/private_drift.json $D/train/
#   cp -p $S/eval_qw/selection.teacher.json $D/$E/
#   cp -p $S/eval_qw/features/teacher.npz $S/eval_qw/features/teacher.json $D/$E/features/
#
# Jobs, into runs/privbn_lowbit_fixed_w2a4_low/eval_qw_estimated_bn/:
#   bnstats -> extract_student -> probe
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_fixed_w2a4_low
SRC=$R/runs/privbn_lowbit_low_1pass
FIX=$R/runs/privbn_lowbit_fixed_w2a4
EDIR=eval_qw_estimated_bn
CELLS="w4a4 w2a4 w4a2 w2a2 w3a3"
MAP="w4a4=estimated w4a2=estimated w2a2=estimated w3a3=estimated"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
BT=03:00:00; ET=04:00:00; PT=04:00:00
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for p in scans.json:$SRC/scans.json conditions.json:$SRC/conditions.json \
         train/checkpoint_best.pt:$FIX/train/checkpoint_best.pt \
         train/status.json:$FIX/train/status.json \
         train/private_drift.json:$FIX/train/private_drift.json \
         $EDIR/selection.teacher.json:$SRC/eval_qw/selection.teacher.json \
         $EDIR/features/teacher.npz:$SRC/eval_qw/features/teacher.npz \
         $EDIR/features/teacher.json:$SRC/eval_qw/features/teacher.json; do
  d=${p%%:*} s=${p#*:}
  [ -f "$OUT/$d" ] || { echo "no $OUT/$d: copy it (header of this script)"; exit 1; }
  cmp -s "$OUT/$d" "$s" || { echo "$OUT/$d differs from $s"; exit 1; }
done
grep -q '"setup": "low_1pass"' "$OUT/scans.json" || { echo "$OUT/scans.json is not setup low_1pass"; exit 1; }
for f in train/bnstats.pt $EDIR/features/student.npz; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
S="--setup low_1pass --out $OUT"
TAG=fixed_w2a4_low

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
jb=$(submit bnstats "" "$($FLAGS extract time=$BT $GPU_EVAL)" \
     "$RUN bnstats $S --workers $EVAL_WORKERS --cells $CELLS")
je=$(submit extract_student "$jb" "$($FLAGS extract time=$ET $GPU_EVAL)" \
     "$RUN extract $S --model student --workers $EVAL_WORKERS --ranges observers --eval-dir $EDIR --bn-from $MAP")
submit probe "$je" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe $S --jobs $PROBE_CPUS --eval-dir $EDIR" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

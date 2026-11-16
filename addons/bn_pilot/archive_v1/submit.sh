#!/usr/bin/env bash
# BatchNorm pilot (bn_pilot.py). Three modes, each printing its sbatch commands unless
# --submit is given:
#
#   MODE=train    (default) one job per arm in $ARMS, in parallel, then one eval job after all
#                 of them (afterany: an arm that aborts on the drift guard is a result).
#                 ARMS="" submits the eval alone: the published model with and without
#                 per-cell BN re-estimation, no training.
#   MODE=memprobe one job: peak memory and step time per real batch size, per arm in $ARMS.
#
#   bash addons/bn_pilot/submit.sh                      # print the sbatch commands only
#   bash addons/bn_pilot/submit.sh --submit             # queue them
#   SMOKE=1 bash addons/bn_pilot/submit.sh --submit     # 4 steps per arm on a 4-cell grid
#                                                       # + a 4-scan eval, into <OUT>/smoke/
#
# Before (CPU, once; uses runs/backbone_compare/quant/scans.json for the calibration list):
#   (cd addons/bn_pilot && PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
#      ../../.venv/bin/python -m bn_pilot scans --out ../../runs/bn_pilot)
#
# Knobs: OUT=runs/bn_pilot  ARMS="frozen fixnorm privbn" (folded available)  LR=3e-6
#   BATCH=n (privbn's real batch; default 8)  STEPS=n  VAL_EVERY=n (defaults: one pass over
#   the 1,600 training scans, 16 rounds at batch 1, 8 when batched)
#   TRAIN_TIME=04:00:00  EVAL_TIME=06:00:00  BATCHES=1,2,4,8,12,16 (memprobe)
#   SUBDIR=name (outputs under <OUT>/name/, job names tagged with it; e.g. one per LR)
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$(cd "$R" && realpath -m "${OUT:-runs/bn_pilot}")
MODE=${MODE:-train}
ARMS=${ARMS-"frozen fixnorm privbn"}   # folded: same flat direction as frozen, plus free biases
SMOKE=${SMOKE:-0}
TRAIN_TIME=${TRAIN_TIME:-04:00:00}
EVAL_TIME=${EVAL_TIME:-06:00:00}
LR=${LR:-3e-6}
BATCH=${BATCH:-}
STEPS=${STEPS:-}
VAL_EVERY=${VAL_EVERY:-}
BATCHES=${BATCHES:-1,2,4,8,12,16}
SUBDIR=${SUBDIR:-}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
SM=""; TAG=""
if [ "$SMOKE" = 1 ]; then SM="--smoke"; TAG="_smoke"; TRAIN_TIME=01:00:00; EVAL_TIME=01:00:00; fi
[ -n "$SUBDIR" ] && { SM="$SM --subdir $SUBDIR"; TAG="${TAG}_$SUBDIR"; }
TRAIN_X="--lr $LR"
[ -n "$STEPS" ] && TRAIN_X="$TRAIN_X --steps $STEPS"
[ -n "$VAL_EVERY" ] && TRAIN_X="$TRAIN_X --val-every $VAL_EVERY"

[ -f "$OUT/scans.json" ] || { echo "no $OUT/scans.json: run the scans step first"; exit 1; }
[ -d "$B/.pylib" ] || { echo "no $B/.pylib: run addons/backbone_compare/install.sh first"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/bn_pilot
mkdir -p "$LOGS"
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=bnp_$name"
              "--output=$LOGS/bnp_$name-%j.out" "--error=$LOGS/bnp_$name-%j.out")
  [ -n "$dep" ] && args+=("--dependency=afterany:$dep")
  # shellcheck disable=SC2206
  args+=($res "--wrap=$ACT $body")
  if [ "$DRY" = 1 ]; then
    printf '\n# %s%s\n' "$name" "${dep:+   [afterany:$dep]}" >&2
    printf '%q ' "${args[@]}" >&2; printf '\n' >&2
    echo "PENDING_$name"
  else
    local j; j=$("${args[@]}"); echo "  $name -> $j" >&2; echo "$j"
  fi
}

case $MODE in
  memprobe)
    body=""
    for arm in $ARMS; do
      [ "$arm" = folded ] && continue
      body="$body${body:+ && }python -u -m bn_pilot memprobe --out $OUT --arm $arm --batches $BATCHES $SM"
    done
    [ -n "$body" ] || { echo "no arms to probe"; exit 1; }
    submit "memprobe$TAG" "" "$($FLAGS mem_probe time=01:00:00 gres=gpu:1 cpus-per-task=4 mem=64G)" \
      "$body && python -u -m bn_pilot report --out $OUT $SM" >/dev/null
    ;;
  train)
    # Merlin is feed-bound (0.29 s/scan for two forwards with 28 CPUs, bbc.quant 2026-11-13):
    # 24 workers.
    deps=()
    for arm in $ARMS; do
      x=$TRAIN_X; [ "$arm" = privbn ] && [ -n "$BATCH" ] && x="$x --batch-size $BATCH"
      j=$(submit "train_$arm$TAG" "" "$($FLAGS train time=$TRAIN_TIME gres=gpu:1 cpus-per-task=28 mem=128G)" \
          "python -u -m bn_pilot train --out $OUT --arm $arm $x $SM")
      deps+=("$j")
    done
    dep=$(IFS=:; echo "${deps[*]:-}")
    submit "eval$TAG" "$dep" "$($FLAGS extract time=$EVAL_TIME gres=gpu:1 cpus-per-task=28 mem=128G)" \
      "python -u -m bn_pilot eval --out $OUT --arms $ARMS $SM" >/dev/null
    ;;
  *) echo "MODE must be train or memprobe"; exit 1;;
esac
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

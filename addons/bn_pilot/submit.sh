#!/usr/bin/env bash
# Private-BN pilot: train `shared` and `private` in parallel (one H100 each), then one eval
# job (features + probes + summary.md) after both. Prints the sbatch commands; --submit
# queues them. SMOKE=1: a few steps and scans, into <out>/smoke/ (plumbing only).
#
#   bash addons/bn_pilot/submit.sh [--submit]
#   SMOKE=1 bash addons/bn_pilot/submit.sh [--submit]
#
# Before, once (CPU): see README.md ("Run").
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/bn_pilot2
SM=""; TAG=""; TT=05:00:00; ET=04:00:00
[ "${SMOKE:-0}" = 1 ] && { SM="--smoke"; TAG="_smoke"; TT=01:00:00; ET=01:00:00; }
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
[ -f "$OUT/scans.json" ] || { echo "no $OUT/scans.json: run the scans step first (README)"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/bn_pilot2
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=bnp2_$name"
              "--output=$LOGS/bnp2_$name-%j.out" "--error=$LOGS/bnp2_$name-%j.out")
  [ -n "$dep" ] && args+=("--dependency=afterany:$dep")
  # shellcheck disable=SC2206
  args+=($res "--wrap=$ACT $body")
  if [ "$DRY" = 1 ]; then
    printf '\n# %s\n' "$name" >&2; printf '%q ' "${args[@]}" >&2; printf '\n' >&2
    echo "PENDING_$name"
  else
    local j; j=$("${args[@]}"); echo "  $name -> $j" >&2; echo "$j"
  fi
}

GPU="gres=gpu:1 cpus-per-task=28 mem=128G"
j1=$(submit "train_shared$TAG" "" "$($FLAGS train time=$TT $GPU)" \
     "python -u -m bn_pilot train --out $OUT --arm shared $SM")
j2=$(submit "train_private$TAG" "" "$($FLAGS train time=$TT $GPU)" \
     "python -u -m bn_pilot train --out $OUT --arm private $SM")
submit "eval$TAG" "$j1:$j2" "$($FLAGS extract time=$ET $GPU)" \
  "python -u -m bn_pilot eval --out $OUT $SM" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

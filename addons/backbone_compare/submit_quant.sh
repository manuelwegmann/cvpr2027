#!/usr/bin/env bash
# Published Pillar-0 and Merlin at W4A4 (bbc/quant.py): one GPU extract job per model
# (FP and W4A4 features on the same scans, val + test), then one CPU probe job after both.
#
#   bash addons/backbone_compare/submit_quant.sh            # print the sbatch commands only
#   bash addons/backbone_compare/submit_quant.sh --submit   # queue them
#
# Before: install.sh, the comparison's scans.json + conditions.json (README step 1), and
#   (cd addons/backbone_compare && PYTHONPATH=.:.pylib:../.. ../../.venv/bin/python \
#      -m bbc.quant scans --out ../../runs/backbone_compare)
#
# Knobs: OUT=runs/backbone_compare  MODELS="pillar0 merlin"  MAX_SCANS=N (smoke: N val,
#   N test, N calibration scans, into quant/features_smoke/, no probe job)
#   EXTRACT_TIME=HH:MM:SS (default per model, below)  PROBE_TIME=04:00:00  PROBE_CPUS=64
#   BITS=w4a4 (comma list, e.g. w3a3,w2a4: all computed in one pass)
#   SKIP_FP=1 (quantized features only; FP is taken from the default run's <model>.npz)
# The probe job probes every finished feature file of every model, so its summary.md
# covers everything done by the time it runs.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$(cd "$R" && realpath -m "${OUT:-runs/backbone_compare}")
MODELS=${MODELS:-"pillar0 merlin"}
MAX_SCANS=${MAX_SCANS:--1}
EXTRACT_TIME=${EXTRACT_TIME:-}
PROBE_TIME=${PROBE_TIME:-04:00:00}
PROBE_CPUS=${PROBE_CPUS:-64}
BITS=${BITS:-w4a4}
SKIP_FP=${SKIP_FP:-0}
XARGS="--bits $BITS"; [ "$SKIP_FP" = 1 ] && XARGS="$XARGS --skip-fp"
TAG=""; [ "$BITS" = w4a4 ] && [ "$SKIP_FP" = 0 ] || TAG="_${BITS//,/_}"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

[ -f "$OUT/quant/scans.json" ] && [ -f "$OUT/conditions.json" ] || {
  echo "no $OUT/quant/scans.json or $OUT/conditions.json: run the scans step first"; exit 1; }
[ -d "$A/.pylib" ] || { echo "no $A/.pylib: run install.sh first"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$A/.pylib:$R $THREADS &&"
LOGS=$R/logs/backbone_compare
mkdir -p "$LOGS"
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"

# 10,100 scans per model (5,018 val + 5,082 test). Loader and FP timings as in submit.sh
# (Gefion smoke 2026-11-11): Pillar-0 1.99 s/scan wall with two networks on two GPUs,
# Merlin 0.77 s/scan, feed-bound. The W4A4 copy adds fake-quant work whose cost on these
# models has not been measured, so the caps are generous (a cap, not a reservation); the
# job resumes from <model>.partial.npz if it hits one. Run the MAX_SCANS smoke first to
# read the real s/scan from its log.
#   pillar0: FP on cuda:0, W4A4 on cuda:1, concurrently.  merlin: both on one GPU.
res_for() {
  case $1 in
    pillar0) echo "16 1 $($FLAGS extract time=${EXTRACT_TIME:-24:00:00} gres=gpu:2 cpus-per-task=20 mem=160G)";;
    merlin)  echo "24 2 $($FLAGS extract time=${EXTRACT_TIME:-16:00:00} gres=gpu:1 cpus-per-task=28 mem=128G)";;
  esac
}

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=bbcq_$name"
              "--output=$LOGS/bbcq_$name-%j.out" "--error=$LOGS/bbcq_$name-%j.out")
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

deps=()
for m in $MODELS; do
  read -r workers prefetch res <<<"$(res_for "$m")"
  j=$(submit "extract_$m$TAG" "" "$res" \
      "python -u -m bbc.quant extract --model $m --out $OUT $XARGS --workers $workers --prefetch $prefetch --max-scans $MAX_SCANS")
  deps+=("$j")
done

if [ "$MAX_SCANS" -gt 0 ]; then
  echo "# smoke (MAX_SCANS=$MAX_SCANS): no probe job" >&2
else
  dep=$(IFS=:; echo "${deps[*]}")
  submit "probe$TAG" "$dep" "$($FLAGS analyze time=$PROBE_TIME cpus-per-task=$PROBE_CPUS mem=64G)" \
    "python -u -m bbc.quant probe --out $OUT --jobs $PROBE_CPUS" >/dev/null
fi
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

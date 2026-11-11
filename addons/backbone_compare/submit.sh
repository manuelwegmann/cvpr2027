#!/usr/bin/env bash
# The backbone comparison as Slurm jobs: one GPU extract job per backbone (pretrained +
# random init in the same pass), then one CPU probe job after all four succeed.
#
#   bash addons/backbone_compare/submit.sh            # print the sbatch commands only
#   bash addons/backbone_compare/submit.sh --submit   # queue them
#
# Before: install.sh, fetch_weights.sh, and the scan/condition lists (README, step 1).
#
# Knobs:
#   OUT=runs/backbone_compare   output dir (must hold scans.json + conditions.json)
#   MODELS="pillar0 merlin nnfoundation_cnn nnfoundation_vit"
#   SEEDS=0                     random-init seeds, comma list (one run = one seed)
#   MAX_SCANS=N                 smoke: only the first N scans, no probe job
#   EXTRACT_TIME=HH:MM:SS (default: per-model caps, see res_for)  PROBE_TIME=04:00:00
#   PROBE_CPUS=64
#
# Raw sbatch --wrap with resources from the project's cluster profile (RSQR_CLUSTER,
# default gefion here), as in examples/*.sh.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$(cd "$R" && realpath -m "${OUT:-runs/backbone_compare}")
MODELS=${MODELS:-"pillar0 merlin nnfoundation_cnn nnfoundation_vit"}
SEEDS=${SEEDS:-0}
MAX_SCANS=${MAX_SCANS:--1}
EXTRACT_TIME=${EXTRACT_TIME:-}        # empty = per-model caps in res_for below
# Probe: 184 nested probes; the worst cell (3,366 scans x 2048-d) timed at ~2 min on one
# core (login node, 2026-11-11), so tens of minutes on 64 cores; 4 h leaves room for slow
# lbfgs convergence on real features.
PROBE_TIME=${PROBE_TIME:-04:00:00}
PROBE_CPUS=${PROBE_CPUS:-64}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

[ -f "$OUT/scans.json" ] && [ -f "$OUT/conditions.json" ] || {
  echo "no $OUT/scans.json / conditions.json: run step 1 (README) first"; exit 1; }
[ -d "$A/.pylib" ] || { echo "no $A/.pylib: run install.sh first"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$A/.pylib $THREADS &&"
LOGS=$R/logs/backbone_compare
mkdir -p "$LOGS"
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"

# "workers prefetch sbatch-flags" per backbone, sized from measurements:
# - Gefion loader bench (logs/smoke, job 538572, Pillar-0): 16 workers feed 0.51 s/scan,
#   32 -> 0.45, 64 -> 0.42 (the node's read ceiling, ~2.4 scans/s); ~4 GB host RAM per
#   worker at prefetch 1 (each in-flight Pillar-0 input is 11 x 384^3 fp32 = 2.5 GB).
# - Login node, single thread (2026-11-11): preprocessing 12 s/scan Pillar-0, 6 s Merlin,
#   9 s nnFoundation, so 16-24 workers reach that ceiling for all four.
# - Pillar-0 bf16 forward 0.33 s on an H100 (gpu_smoke, job 538571); fp32 with TF32 off
#   is several times slower, so Pillar-0 and the much larger nnFoundation ViT are
#   GPU-bound: they get 2 GPUs, pretrained on one and random on the other, run
#   concurrently (bbc/extract.py). Merlin and the CNN are feed-bound: 1 GPU, more workers.
# Total: 6 GPUs (account limit 8 on one node), 96 CPUs.
#
# Wall-time caps (a cap, not a reservation: a job ends when done) are ~2x the full-run
# projection from the 50-scan Gefion smoke (jobs 538827-538830, 2026-11-11; s/scan wall x
# 5,082 scans, an upper bound since it includes worker start-up):
#   pillar0 1.99 s/scan -> <= 2.8 h, cap 6 h      merlin 0.77 -> <= 1.1 h, cap 3 h
#   nnfoundation_cnn 0.35 -> 0.5 h, cap 2 h       nnfoundation_vit 4.24 -> 6.0 h, cap 10 h
# Worst case 2x6 + 3 + 2 + 2x10 = 37 GPU-hours; expected ~20. A job that hits its cap
# keeps its partial file and resumes when resubmitted. EXTRACT_TIME overrides all four.
res_for() {
  case $1 in
    pillar0)          echo "16 1 $($FLAGS extract time=${EXTRACT_TIME:-06:00:00} gres=gpu:2 cpus-per-task=20 mem=160G)";;
    merlin)           echo "24 2 $($FLAGS extract time=${EXTRACT_TIME:-03:00:00} gres=gpu:1 cpus-per-task=28 mem=128G)";;
    nnfoundation_cnn) echo "24 2 $($FLAGS extract time=${EXTRACT_TIME:-02:00:00} gres=gpu:1 cpus-per-task=28 mem=160G)";;
    nnfoundation_vit) echo "16 2 $($FLAGS extract time=${EXTRACT_TIME:-10:00:00} gres=gpu:2 cpus-per-task=20 mem=128G)";;
  esac
}

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=bbc_$name"
              "--output=$LOGS/bbc_$name-%j.out" "--error=$LOGS/bbc_$name-%j.out")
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
  j=$(submit "extract_$m" "" "$res" \
      "python -u -m bbc.extract --model $m --out $OUT --random-seeds $SEEDS --workers $workers --prefetch $prefetch --max-scans $MAX_SCANS")
  deps+=("$j")
done

if [ "$MAX_SCANS" -gt 0 ]; then
  echo "# smoke (MAX_SCANS=$MAX_SCANS): no probe job" >&2
else
  dep=$(IFS=:; echo "${deps[*]}")
  submit probe "$dep" "$($FLAGS analyze time=$PROBE_TIME cpus-per-task=$PROBE_CPUS mem=64G)" \
    "python -u -m bbc.probe --out $OUT --jobs $PROBE_CPUS" >/dev/null
fi
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

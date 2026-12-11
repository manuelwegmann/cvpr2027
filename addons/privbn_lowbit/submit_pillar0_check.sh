#!/usr/bin/env bash
# Pillar-0, stage 1 of the staged path: the 2-GPU check (dist_check.py) before any 8-GPU job.
# One job, 2 GPUs, ~15 min expected (limit 1h30): A) the several-GPU pieces on GPU against one
# GPU; B) Pillar-0 trained 8 steps on 2 GPUs with every private BN update recomputed
# independently, then 4 steps of the no-update mirror; C) extraction cost per scan on 1 GPU.
# Prints the sbatch command; --submit queues it. Report: <out>/dist_check/report.json.
#
#   bash addons/privbn_lowbit/submit_pillar0_check.sh [--submit]
#
# Before, once (CPU, seconds): Merlin's scan and condition lists, checked to be identical:
#   (cd addons/privbn_lowbit && PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
#    ../../.venv/bin/python -m privbn_lowbit scans --backbone pillar0 --out ../../runs/privbn_pillar0 \
#    --same-as ../../runs/privbn_lowbit/scans.json)
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=${OUT:-$R/runs/privbn_pillar0}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
WORKERS=${WORKERS:-12}                      # loader workers per GPU
[ -f "$OUT/scans.json" ] || { echo "no $OUT/scans.json: run the scans step first (header)"; exit 1; }
[ -e "$OUT/dist_check" ] && { echo "$OUT/dist_check exists; move it first"; exit 1; }

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_pillar0
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RES=$($FLAGS train time=01:30:00 gres=gpu:2 cpus-per-task=32 mem=384G)
args=(sbatch --parsable --job-name=pp0_dist_check "--output=$LOGS/pp0_dist_check-%j.out"
      "--error=$LOGS/pp0_dist_check-%j.out")
# shellcheck disable=SC2206
args+=($RES "--wrap=$ACT torchrun --standalone --nproc-per-node=2 dist_check.py --out $OUT --workers $WORKERS")
if [ "$DRY" = 1 ]; then
  printf '%q ' "${args[@]}"; printf '\n# dry run: nothing submitted (pass --submit)\n'
else
  echo "  dist_check -> $("${args[@]}")"
fi

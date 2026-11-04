#!/usr/bin/env bash
# Stage 2+3 for the seed replicates: features across the quant grid, then the endpoint.
#
#   bash examples/pillar0_seeds_extract.sh            # print the chain, submit nothing
#   bash examples/pillar0_seeds_extract.sh --submit   # queue it
#
# One extract job per replicate, covering that replicate's teacher, student AND the three
# random-init floor nets (METHOD D6, fp only) in a single pass, followed by an afterok
# analyze job that writes its tables. Per replicate this produces both METHOD D5 endpoints
# (DiD and quantized gap) at w4a4 (primary) and w3a4 (secondary), nested AUROC for every
# cell, signal retained above the floor, and endpoints.csv for the cross-replicate report.
#
# ── why one job per replicate, and never one job across replicates ──────────
#
# The teacher and the student of a replicate must be extracted TOGETHER: they are compared
# scan for scan, and low-bit extraction is not bitwise reproducible across GPU
# architectures (CLAUDE.md), so splitting them across jobs risks comparing them through
# different numerics. Different replicates, by contrast, must never share a job -- they
# hold different holdouts, and `extract` would refuse anyway, because T* and the student
# carry the split_id they were built under.
#
# For the same reason all replicates are pinned to ONE gpu type ($X_GPU). Each replicate's
# DiD is internally consistent whatever card it ran on, but keeping the five comparable
# costs nothing here: extract needs ~6 GB.
#
# ── knobs ───────────────────────────────────────────────────────────────────
#
#   REPLICATES="2 3 4 5"   which to run; a replicate with no trained student is skipped
#   CONFIGS=...            default is the METHOD D3 grid
#   FLOOR=0                leave out the three random-init floor nets (on by default, D6)
#   ANALYZE=0              extract only, no endpoint job
#
# RESUMABLE: a replicate whose grid/features.npz exists is skipped.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
D=${D:-$R/runs/pillar0_seeds}
REPLICATES=${REPLICATES:-"1 2 3 4 5"}
STUDENT=${STUDENT:-s_rand_lr3e-5}
CONFIGS=${CONFIGS:-fp,w8a8,w6a6,w4a4,w3a4,w3a3}
FLOOR=${FLOOR:-1}
X_GPU=${X_GPU:-a40}
ANALYZE=${ANALYZE:-1}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

NO_BF16="hendrixgpu05fl,hendrixgpu06fl,hendrixgpu09fl,hendrixgpu10fl,hendrixgpu11fl,\
hendrixgpu12fl,hendrixgpu13fl,hendrixgpu17fl,hendrixgpu18fl,hendrixgpu19fl,hendrixgpu20fl"
THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1"
ACT="source $R/.venv/bin/activate && cd $R && $THREADS"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

# 40 h, not the 24 h in _slurm.py: a 2500-scan Pillar-0 pass is dataloader-bound at ~1 s a
# scan and the E2 policy search runs a grid per (model, config) before it. An extract job
# has already been lost to a 24 h limit once.
X_RES="--gres=gpu:$X_GPU:1 --mem=96G --cpus-per-task=6 --time=40:00:00 --exclude=$NO_BF16"
CPU_RES="--mem=32G --cpus-per-task=32 --time=08:00:00"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=rsqr_$name"
              "--output=$LOGS/rsqr_$name-%j.out" "--error=$LOGS/rsqr_$name-%j.out")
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

for r in $REPLICATES; do
  RD=$D/r$r
  if [ ! -f "$RD/$STUDENT/checkpoint_best.pt" ]; then
    echo "# r$r: no trained student yet, skipping" >&2
    continue
  fi
  if [ -f "$RD/grid/features.npz" ]; then
    echo "# r$r: reusing $RD/grid/features.npz (no extract job)" >&2
    continue
  fi
  [ -f "$RD/T_star.pt" ] || { echo "missing $RD/T_star.pt"; exit 1; }

  CKPTS="--ckpt teacher=$RD/T_star.pt --ckpt $STUDENT=$RD/$STUDENT/checkpoint_best.pt"
  # Floor nets: untrained, T*'s architecture (BatchNorm folded), extracted at fp only.
  [ "$FLOOR" = 1 ] && for s in 0 1 2; do
    CKPTS="$CKPTS --ckpt rand_s$s=random@$RD/T_star.pt#$s"
  done

  J_X=$(submit "seedx_r$r" "" "$X_RES" \
    "python -u -m rsqr_eval.extract --model pillar0 --split $RD/ptq_split.json \
$CKPTS --configs $CONFIGS --feature-set holdout --out $RD/grid")

  [ "$ANALYZE" = 1 ] && submit "seeda_r$r" "$J_X" "$CPU_RES" \
    "python -u -m rsqr_eval.analyze --features $RD/grid/features.npz \
--conditions $D/conditions.json --out $RD/grid/report" >/dev/null
done

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: nothing submitted. Re-run with --submit to queue." >&2
fi

#!/usr/bin/env bash
# Stage 2+3 for the seed replicates: features across the quant grid, then the endpoint.
#
#   bash examples/pillar0_seeds_extract.sh            # print the chain, submit nothing
#   bash examples/pillar0_seeds_extract.sh --submit   # queue it
#
# One extract job per replicate, covering that replicate's teacher, student AND the three
# random-init floor nets (METHOD D6, fp only), followed by an afterok analyze job that writes
# its tables. The extract job runs two extractions back to back on the same card (METHOD A9):
#
#   1. official test -> $RD/grid      (`--feature-set holdout`; calibrates on calib, selects
#                                      the PTQ policies on dev, extracts)
#   2. official val  -> $RD/grid_val  (`--feature-set val`), reusing the SAME calibration and
#                                      selected policies: grid's ptq_split.json,
#                                      ptq_selected.json and calibration/ are COPIED into
#                                      grid_val first, and extract runs with --skip-selection.
#                                      extract then calibrates nothing (every calibration file
#                                      is present) and searches nothing; the floor nets are
#                                      rebuilt from (T*, seed), which is deterministic.
#
# The probes are fit on val and scored on test (METHOD D4, 2026-11-11), so analyze gets both
# files. Per replicate this produces both METHOD D5 endpoints (DiD and quantized gap) at w4a4
# (primary) and w3a4 (secondary), test AUROC for every cell, signal retained above the
# floor, and endpoints.csv for the cross-replicate report.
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
# Replicates may run on different card types (METHOD A9, 2026-11-09): each replicate's
# endpoints compare models extracted in its own single job, so they are internally
# consistent whatever card it ran on; the card is recorded in extract_provenance.json.
#
# ── knobs ───────────────────────────────────────────────────────────────────
#
#   REPLICATES="2 3"       which to run; a replicate with no trained student is skipped
#   CONFIGS=...            default is the METHOD D3 grid
#   FLOOR=0                leave out the three random-init floor nets (on by default, D6)
#   ANALYZE=0              extract only, no endpoint job
#   EXTRACT_TIME=HH:MM:SS  the extract job's wall time (default: the profile's 40 h, sized
#                          for a 2,500-scan holdout; the job now extracts test AND val, so
#                          size it for both passes)
#
# RESUMABLE: a replicate is complete, and skipped, only when BOTH grid/features.npz and
# grid_val/features.npz exist. Otherwise its whole extract job runs again (both passes, one
# card), reusing whatever calibration grid/ already holds.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
D=${D:-$R/runs/pillar0_seeds}
REPLICATES=${REPLICATES:-"1 2 3"}        # METHOD D5: n = 3 (2026-11-09)
STUDENT=${STUDENT:-s_rand_lr3e-5}
CONFIGS=${CONFIGS:-fp,w8a8,w6a6,w4a4,w3a4,w3a3}
FLOOR=${FLOOR:-1}
ANALYZE=${ANALYZE:-1}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

# ITK (SimpleITK, in the official Pillar-0 preprocessing) sizes its pool from the node, not the cpuset
THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
# `export`, not a `VAR=x cmd` prefix: the extract body chains two extractions with &&,
# and a prefix would pin threads for the first one only.
ACT=". $R/.venv/bin/activate && cd $R && export $THREADS &&"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

# Resources come from the cluster profile (rsqr_eval/_slurm.py, RSQR_CLUSTER); this call
# imports only the standard library, so it does not stall on the login node, and any
# Python 3 will do when the venv does not exist yet.
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
SLURM_FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"
# extract: any bf16-capable GPU (the profile's "any" kind, METHOD A9) and 40 h -- a
# 2500-scan Pillar-0 pass is dataloader-bound at ~1 s a scan, and an extract job was once
# lost to a 24 h limit.
X_RES=$($SLURM_FLAGS extract ${EXTRACT_TIME:+time=$EXTRACT_TIME})
CPU_RES=$($SLURM_FLAGS analyze)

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
  if [ -f "$RD/grid/features.npz" ] && [ -f "$RD/grid_val/features.npz" ]; then
    echo "# r$r: reusing $RD/grid/features.npz and $RD/grid_val/features.npz (no extract job)" >&2
    continue
  fi
  [ -f "$RD/T_star.pt" ] || { echo "missing $RD/T_star.pt"; exit 1; }

  CKPTS="--ckpt teacher=$RD/T_star.pt --ckpt $STUDENT=$RD/$STUDENT/checkpoint_best.pt"
  # Floor nets: untrained, T*'s architecture (BatchNorm folded), extracted at fp only.
  [ "$FLOOR" = 1 ] && for s in 0 1 2; do
    CKPTS="$CKPTS --ckpt rand_s$s=random@$RD/T_star.pt#$s"
  done

  # Test, then val in the same job (one card, METHOD A9). The copies (not symlinks) make
  # grid_val a self-contained record of the calibration and policies its features used.
  J_X=$(submit "seedx_r$r" "" "$X_RES" \
    "python -u -m rsqr_eval.extract --model pillar0 --split $RD/ptq_split.json \
$CKPTS --configs $CONFIGS --feature-set holdout --out $RD/grid \
&& mkdir -p $RD/grid_val/calibration \
&& cp $RD/grid/ptq_split.json $RD/grid/ptq_selected.json $RD/grid_val/ \
&& cp -R $RD/grid/calibration/. $RD/grid_val/calibration/ \
&& python -u -m rsqr_eval.extract --model pillar0 --split $RD/ptq_split.json \
$CKPTS --configs $CONFIGS --skip-selection --feature-set val --out $RD/grid_val")

  [ "$ANALYZE" = 1 ] && submit "seeda_r$r" "$J_X" "$CPU_RES" \
    "python -u -m rsqr_eval.analyze --features $RD/grid/features.npz \
--fit-features $RD/grid_val/features.npz \
--conditions $D/conditions.json --out $RD/grid/report" >/dev/null
done

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: nothing submitted. Re-run with --submit to queue." >&2
fi

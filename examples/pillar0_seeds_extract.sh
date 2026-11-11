#!/usr/bin/env bash
# Stage 2+3 for the seed replicates whose students exist: features across the quant grid,
# then the endpoint. For reruns and late replicates; examples/pillar0_seeds.sh already
# queues all of this behind the fold and the training.
#
#   bash examples/pillar0_seeds_extract.sh            # print the chain, submit nothing
#   bash examples/pillar0_seeds_extract.sh --submit   # queue it
#
# Per replicate, the jobs of examples/lib/pillar0_extract.sh (its header has the details
# and the wall-time arithmetic):
#
#   seedxt_r<i>  teacher + three floor nets -> grid_parts/teacher/{grid,grid_val}
#   seedxs_r<i>  student                    -> grid_parts/<student>/{grid,grid_val}
#   seedm_r<i>   merge per feature set      -> grid (test), grid_val (val)   afterok both
#   seeda_r<i>   analyze                    -> grid/report                    afterok merge
#
# Each part job extracts official test into grid/ (calibration on calib, PTQ policy search
# on dev), then official val into grid_val/ with grid's calibration and policies copied in
# and --skip-selection. The probes are fit on val and scored on test (METHOD D4,
# 2026-11-11), so analyze gets both merged files. Per replicate this produces both METHOD D5
# endpoints (DiD and quantized gap) at w4a4 (primary) and w3a4 (secondary), test AUROC for
# every cell, signal retained above the floor, and endpoints.csv for the cross-replicate
# report.
#
# ── one GPU type per replicate, never one job across replicates ─────────────
#
# The teacher and the student of a replicate are compared scan for scan, and low-bit
# features are not bitwise reproducible across GPU architectures. Since 2026-11-11 (METHOD
# A9) they may come from two jobs, on one GPU type, enforced: every part records its GPU
# (extract_provenance.json), merge_features refuses parts from different GPU types, and
# analyze refuses val and test files from different ones. Different replicates must never
# share a job -- they hold different calib/dev, and `extract` would refuse anyway, because T*
# and the student carry the split_id they were built under. Replicates may run on
# different card types (METHOD A9, 2026-11-09).
#
# ── knobs ───────────────────────────────────────────────────────────────────
#
#   REPLICATES="2 3"       which to run; a replicate whose student has not finished
#                          training (results.json marked completed) is skipped
#   CONFIGS, FLOOR, ANALYZE, EXTRACT_TEACHER_TIME, EXTRACT_STUDENT_TIME
#                          see examples/lib/pillar0_extract.sh
#
# RESUMABLE: a replicate is complete, and skipped, when BOTH grid/features.npz and
# grid_val/features.npz exist (merged, or from an earlier single-job extraction). Otherwise
# a part whose test and val features both exist is reused (no job), so an existing teacher
# part is never re-extracted; a part missing either reruns as a whole (both passes, one
# card), reusing whatever calibration its grid/ already holds. The merge skips a feature
# set already merged.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
D=${D:-$R/runs/pillar0_seeds}
REPLICATES=${REPLICATES:-"1 2 3"}        # METHOD D5: n = 3 (2026-11-09)
STUDENT=${STUDENT:-s_rand_lr3e-5}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

# ITK (SimpleITK, in the official Pillar-0 preprocessing) sizes its pool from the node, not the cpuset
THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
# `export`, not a `VAR=x cmd` prefix: the extract bodies chain two extractions with &&,
# and a prefix would pin threads for the first one only.
ACT=". $R/.venv/bin/activate && cd $R && export $THREADS &&"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

# Resources come from the cluster profile (rsqr_eval/_slurm.py, RSQR_CLUSTER); this call
# imports only the standard library, so it does not stall on the login node, and any
# Python 3 will do when the venv does not exist yet.
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
SLURM_FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"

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

# The extraction jobs, shared with examples/pillar0_seeds.sh.
. "$R/examples/lib/pillar0_extract.sh"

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
  # rsqr.fit writes checkpoint_best.pt and results.json at every new best, so both exist
  # while the student is still training; only `completed` says it has finished.
  if ! "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('completed') else 1)" \
       "$RD/$STUDENT/results.json" 2>/dev/null; then
    echo "# r$r: $RD/$STUDENT has not finished training (results.json not marked completed), skipping" >&2
    continue
  fi
  [ -f "$RD/T_star.pt" ] || { echo "missing $RD/T_star.pt"; exit 1; }

  queue_extraction "$r" "$RD" "" ""
done

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: nothing submitted. Re-run with --submit to queue." >&2
fi

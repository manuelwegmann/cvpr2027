#!/usr/bin/env bash
# One Pillar-0 seed replicate on an L40S, in its OWN run folder, then extract and analyze.
#
#   bash examples/pillar0_seed_l40s.sh            # stage the inputs, print the jobs
#   bash examples/pillar0_seed_l40s.sh --submit   # stage the inputs, queue the jobs
#
# A separate, self-contained copy of a replicate: runs/pillar0_seeds_l40s/r<N>/ gets copies
# of the replicate's inputs from runs/pillar0_seeds/ (T*, its record, both splits, plus the
# condition list and the splits manifest) and holds every output (student, grid, report).
# Nothing under runs/pillar0_seeds/ is read after staging or ever written, so this runs in
# parallel with that folder's own (H100) train of the same replicate. Same T*, split, seed,
# lr, epochs and early stopping; only the card and the dataloader differ. Jobs are named
# rsqr_*_r<N>_l40s.
#
# The teacher cache is NOT copied: it is recomputed on this card (~1-1.5 h at 6 workers),
# so the run shares no computed file with the H100 one. (Copying it would be accepted --
# the cache key is content-based and card-blind -- but it was computed on the H100.)
#
# Why (2026-11-10): r1's H100 train, job 408, was killed by the host-RAM limit (160 GB) at
# its first post-training validation, with 12 workers each queueing two 2.49 GB volumes
# plus a pinned copy of each, and the one H100 node was then full for ~1.5 days. Here: 6
# workers, one queued volume per worker (--prefetch-factor 1), no pinned copy
# (--no-pin-memory). None of the three changes the result (rsqr.fit docstring);
# results.json records them. Card type is free per replicate (METHOD A9); the folded W4A4
# step peaks at 40.1 GiB, within the L40S's 48 GB.
#
# Expected RAM: 6 workers x (~5.5 GB while building + 2.49 GB queued) + ~15-20 GB for the
# main process ~ 65-70 GB, hence 96G. Expected time: preprocessing caps 6 workers at
# ~2.5 s/scan, so an epoch (1,827 train + 2 x 203 val scans) is ~1.6 h and 20 epochs ~31 h
# plus the teacher pass, less with early stopping (earliest stop: epoch 8).
#
# Afterwards (afterok): the replicate's extract (profile `extract` resources, any card,
# teacher + student + 1 floor net in one job, METHOD A9/D6; test into grid/, then val into
# grid_val/ with grid's calibration and policies) and analyze (fit on val, scored on test,
# METHOD D4). This Hendrix copy keeps the single extract job the Gefion chains used before
# 2026-11-11 (they now split it into a teacher part and a student part, merged:
# examples/lib/pillar0_extract.sh): Hendrix's cards are mixed, and one job is one card by
# construction. Its outputs are the same files either way.
#
# ── knobs ───────────────────────────────────────────────────────────────────
#   REP=1             the replicate
#   SRC=runs/pillar0_seeds          where the replicate's inputs come from
#   D=runs/pillar0_seeds_l40s       this run's folder
#   WORKERS=6         dataloader workers; the job asks for WORKERS + 2 CPUs
#   TRAIN_MEM=96G     host RAM for the train job
#   TRAIN_GRES=gpu:l40s:1
#   FLOOR=0           leave out the floor nets;   ANALYZE=0   no analyze job
#
# Staging copies a file only if it is missing, and refuses if a copy already there differs
# from its source. Refuses if this folder's replicate already has a student results.json or
# a grid, or if an L40S train job for the replicate is queued or running.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
SRC=${SRC:-$R/runs/pillar0_seeds}
D=${D:-$R/runs/pillar0_seeds_l40s}
REP=${REP:-1}
STUDENT=s_rand_lr3e-5
WORKERS=${WORKERS:-6}
TRAIN_MEM=${TRAIN_MEM:-96G}
TRAIN_GRES=${TRAIN_GRES:-gpu:l40s:1}
CONFIGS=${CONFIGS:-fp,w8a8,w6a6,w4a4,w3a4,w3a3}
FLOOR=${FLOOR:-1}
ANALYZE=${ANALYZE:-1}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

[ "$(cd "$SRC" && pwd)" != "$(mkdir -p "$D" && cd "$D" && pwd)" ] || {
  echo "refusing: D and SRC are the same folder ($D)"; exit 1; }
RS=$SRC/r$REP
RD=$D/r$REP

if [ -e "$RD/$STUDENT/results.json" ]; then
  echo "refusing: $RD/$STUDENT already holds results.json. Move it aside to rerun r$REP."
  exit 1
fi
if [ -e "$RD/grid/features.npz" ]; then
  echo "refusing: $RD/grid/features.npz exists. Move it aside to re-extract r$REP."
  exit 1
fi
# SKIP_QUEUE_CHECK=1 is for the tests only.
if [ "${SKIP_QUEUE_CHECK:-0}" != 1 ] && command -v squeue >/dev/null; then
  OTHER=$(squeue -h -u "$USER" -n "rsqr_seed_train_r${REP}_l40s" -o "%i %j %T" || true)
  if [ -n "$OTHER" ]; then
    echo "refusing: an L40S train job for r$REP is already queued or running:"
    echo "$OTHER"
    exit 1
  fi
fi

# ── stage the inputs: copy what is missing, refuse a copy that differs ──────
stage() {   # stage SRC_FILE DST_FILE
  local s=$1 d=$2
  [ -f "$s" ] || { echo "missing $s"; exit 1; }
  if [ -e "$d" ]; then
    cmp -s "$s" "$d" || { echo "refusing: $d differs from $s"; exit 1; }
  else
    cp -p "$s" "$d"
    echo "# staged $d" >&2
  fi
}
mkdir -p "$RD"
for f in conditions.json splits_manifest.json; do stage "$SRC/$f" "$D/$f"; done
for f in T_star.pt T_star.json split.json ptq_split.json; do stage "$RS/$f" "$RD/$f"; done
[ -e "$D/README" ] || printf '%s\n' \
  "Self-contained L40S runs (examples/pillar0_seed_l40s.sh). Inputs copied from" \
  "$SRC on $(date +%F); everything else computed here." > "$D/README"

# ITK (SimpleITK, in the official Pillar-0 preprocessing) sizes its pool from the node, not the cpuset
THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
# `export`, not a `VAR=x cmd` prefix: the extract body chains two extractions with &&,
# and a prefix would pin threads for the first one only.
ACT=". $R/.venv/bin/activate && cd $R && export $THREADS &&"
ALLOC="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

# Resources come from the cluster profile (rsqr_eval/_slurm.py, RSQR_CLUSTER); standard
# library only, so no login-node stall.
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
SLURM_FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"
TRAIN_RES=$($SLURM_FLAGS train gres=$TRAIN_GRES cpus-per-task=$((WORKERS + 2)) mem=$TRAIN_MEM)
X_RES=$($SLURM_FLAGS extract)
CPU_RES=$($SLURM_FLAGS analyze)

# The replicate's own seed, as the splits CLI recorded it (see pillar0_seeds.sh).
SEED=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['seed'])" "$RD/split.json")

# submit NAME DEPENDENCY RESOURCES BODY  ->  echoes the job id (dry run: a placeholder)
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

J_T=$(submit "seed_train_r${REP}_l40s" "" "$TRAIN_RES" \
  "$ALLOC python -u -m rsqr_eval.train --model pillar0 --ckpt $RD/T_star.pt \
--split $RD/ptq_split.json --seed $SEED \
--w-bits 4 8 --a-bits 4 8 --epochs 20 --lr 3e-5 --batch-size 1 --val-window 3 --patience 5 \
--workers $WORKERS --prefetch-factor 1 --no-pin-memory \
--teacher-cache $RD/teacher_cache.pt --out $RD/$STUDENT")

CKPTS="--ckpt teacher=$RD/T_star.pt --ckpt $STUDENT=$RD/$STUDENT/checkpoint_best.pt"
# Floor nets: untrained, T*'s architecture (BatchNorm folded), extracted at fp only.
if [ "$FLOOR" = 1 ]; then
  for s in 0; do CKPTS="$CKPTS --ckpt rand_s$s=random@$RD/T_star.pt#$s"; done     # METHOD D6: one
fi

J_X=$(submit "seedx_r${REP}_l40s" "$J_T" "$X_RES" \
  "python -u -m rsqr_eval.extract --model pillar0 --split $RD/ptq_split.json \
$CKPTS --configs $CONFIGS --feature-set holdout --out $RD/grid \
&& mkdir -p $RD/grid_val/calibration \
&& cp $RD/grid/ptq_split.json $RD/grid/ptq_selected.json $RD/grid_val/ \
&& cp -R $RD/grid/calibration/. $RD/grid_val/calibration/ \
&& python -u -m rsqr_eval.extract --model pillar0 --split $RD/ptq_split.json \
$CKPTS --configs $CONFIGS --skip-selection --feature-set val --out $RD/grid_val")

if [ "$ANALYZE" = 1 ]; then
  submit "seeda_r${REP}_l40s" "$J_X" "$CPU_RES" \
    "python -u -m rsqr_eval.analyze --features $RD/grid/features.npz \
--fit-features $RD/grid_val/features.npz \
--conditions $D/conditions.json --out $RD/grid/report" >/dev/null
fi

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: inputs staged, no job submitted. Re-run with --submit to queue." >&2
fi

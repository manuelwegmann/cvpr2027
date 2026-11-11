#!/usr/bin/env bash
# Seed replication of Pillar-0 RSQR training: independent (split, T*, student) triples (3, METHOD D5).
#
#   bash examples/pillar0_seeds.sh            # print the chain, submit nothing
#   bash examples/pillar0_seeds.sh --submit   # queue it
#
# The replicate design of METHOD C8 on Merlin's official split (METHOD A3, 2026-11-11): test
# and val are Merlin's and the same for every replicate. Each replicate re-draws what the
# seed fixes -- calib/dev from official train, T*'s BatchNorm statistics, the 1,000-scan
# early-stopping subset of official val and the batch order -- and keeps the
# hyperparameters frozen at the pilot's (lr 3e-5, bs 1, w,a in [4,8]) and its budget: 36,540
# optimizer steps (20 x 1,827), the cosine stepped after every step (METHOD A4, C2b). Early
# stopping is on, where the pilot ran the full budget: validation every 3,654 steps on the
# 1,000 early-stopping scans, window 3 / patience 3 rounds, earliest stop round 6 of 10
# (METHOD C5).
# The per-step bit-width draw is deliberately NOT seeded; see rsqr.fit's `seed` docstring.
#
# ── step 0 is yours, and it is deliberately not in here ─────────────────────
#
# Draw the base splits first, on the login node (CPU, seconds), and read the manifest
# before any GPU time is spent -- it lists the per-condition counts on official val and
# test and the conditions admitted on both (METHOD A5):
#
#   python -m rsqr_eval.splits --official --replicates 3 --out runs/pillar0_seeds
#
# which also writes runs/pillar0_seeds/conditions.json, the admitted condition list every
# analysis stage reads (METHOD A5; universe = the Merlin scan index under RSQR_DATA).
#
# ── per replicate, the whole chain in one --submit ──────────────────────────
#
#   fold     T* with BatchNorm recalibrated on THIS replicate's calib scans   ~25 min
#   train    s_rand_lr3e-5 distilled from that T*: teacher cache over 14,663 + 1,000 scans,
#            36,540 steps at ~1.36 s, 10 validation rounds of 2 x 1,000 scans; ~20-25 h
#            estimated on a Gefion H100 at 16+ workers (smoke 538571, loader bench 538572)
#                                                                         afterok fold
#   seedxt   teacher + 1 floor net, test and val features    ~26-31 h      afterok fold,
#                                                                         beside train
#   seedxs   the student, test and val features              ~31-36 h      afterok train
#   seedm    merge per feature set + agreement (CPU)                       afterok both
#   seeda    analyze: fit on val, scored on test (CPU)                     afterok merge
#
# The extraction is split in two jobs on one GPU type (METHOD A9, 2026-11-11) so that only
# the student's share follows training; the jobs, their bodies and the wall-time
# arithmetic are in examples/lib/pillar0_extract.sh, shared with
# examples/pillar0_seeds_extract.sh (which queues the same jobs for students that exist).
#
# Everything a replicate needs later sits in its own directory, and every later stage
# refuses inputs from a different one (split_id stamps; see rsqr_eval/splits.py):
#
#   runs/pillar0_seeds/r<i>/
#       split.json          base partition: holdout 5082 (test) | val 5018 (early stop
#                           1000 of it) | fit 15175 (official train)
#       ptq_split.json      derived: calib 256 | dev 256 | train 14663  <- pass THIS onward
#       T_star.pt, T_star.json
#       teacher_cache.pt(.key)
#       s_rand_lr3e-5/      checkpoint_best.pt, results.json, training_split.json
#       grid_parts/teacher/{grid,grid_val}        teacher + floor nets, one extract job
#       grid_parts/s_rand_lr3e-5/{grid,grid_val}  the student, one extract job
#       grid/, grid_val/    the merged test and val grids every analysis reads
#
# Downstream stages take r<i>/ptq_split.json as --split. Handing them the base split.json
# also works, but only with the matching --split-seed; the derived file cannot be wrong.
#
# RESUMABLE: a replicate whose T_star.pt exists skips its fold job (its teacher extract
# then starts at once), and a complete teacher part (test and val features) gets no job.
# Refused rather than overwritten: a student directory that already holds results.json; a
# student part or a merged grid/grid_val (they describe an earlier student); a teacher part
# when T* is about to be re-folded (it describes an earlier T*).
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
D=${D:-$R/runs/pillar0_seeds}
REPLICATES=${REPLICATES:-"1 2 3"}        # METHOD D5: n = 3 (2026-11-09)
STUDENT=s_rand_lr3e-5
# 48 GB or more: the folded W4A4 training step peaks at 40.1 GiB (smoke 9875/9876), the
# profile's "large" GPU kind (A40, L40S or H100 on Hendrix). Overrides, any cluster:
#   TRAIN_GRES / FOLD_GRES   e.g. gpu:h100:1     TRAIN_TIME   e.g. 60:00:00
# Dataloader workers and their host RAM (throughput and memory only; no result depends on
# them): the official preprocessing costs ~15 s of CPU per scan, and each prepared volume is
# 2.49 GB. Job 408 (Hendrix, 12 workers, PyTorch's prefetch 2 and pinned copies, 160 GB) was
# killed by the host-RAM limit. The Gefion loader bench (job 538572: prefetch 1, no pinning)
# was GPU-bound from ~16 workers. So by default: 16 workers, one queued volume each, no
# pinned copy -- ~16 x 2 x 2.49 GB ~ 80 GB in use; the train job asks for WORKERS + 2 CPUs
# and max(128, 8 * WORKERS + 64) GB (192 GB at 16).
#   WORKERS      default 16 (use 6 on an L40S node: 8 CPUs and ~57 GB per GPU)
#   PREFETCH     default 1 (volumes queued per worker; PyTorch's default is 2)
#   PIN          default 0 (1 = pinned host copies, PyTorch's default; doubles queued RAM)
#   TRAIN_MEM    e.g. 200G to override the memory rule
# (r1's fold, job 8454, drew a node whose CUDA driver failed and died on the wall clock;
# fold_bn now refuses to run without a GPU.)
WORKERS=${WORKERS:-16}
PREFETCH=${PREFETCH:-1}
PIN=${PIN:-0}
PIN_FLAG=""; [ "$PIN" = 0 ] && PIN_FLAG="--no-pin-memory"
TRAIN_MEM=${TRAIN_MEM:-$(( WORKERS * 8 + 64 > 128 ? WORKERS * 8 + 64 : 128 ))G}
# The training budget (METHOD A4, C2b, C5; agreed 2026-11-11). Set from METHOD, never ad hoc:
#   MAX_STEPS default 36540 (the Hendrix pilot's optimizer steps)
#   VAL_EVERY default 3654  (10 validation rounds)
#   N_TRAIN   unset = every scan of the replicate's train pool; N = the first N of it (the
#             train list is already in the split's random order, so that is a random
#             subset; train.py --max-samples; recorded in training_split.json)
# On Gefion: RSQR_CLUSTER=gefion, and TRAIN_TIME to fit the budget (the profile's 48 h is
# Hendrix's; defq has no limit but defaults to 8 h, so a time is always passed).
# The extraction knobs (CONFIGS, FLOOR, ANALYZE, EXTRACT_TEACHER_TIME, EXTRACT_STUDENT_TIME)
# are documented in examples/lib/pillar0_extract.sh.
MAX_STEPS=${MAX_STEPS:-36540}
VAL_EVERY=${VAL_EVERY:-3654}
N_TRAIN=${N_TRAIN:-}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

# ITK (SimpleITK, in the official Pillar-0 preprocessing) sizes its pool from the node, not the cpuset
THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
# `export`, not a `VAR=x cmd` prefix: the extract bodies chain two extractions with &&,
# and a prefix would pin threads for the first one only.
ACT=". $R/.venv/bin/activate && cd $R && export $THREADS &&"
ALLOC="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

# Resources come from the cluster profile (rsqr_eval/_slurm.py, RSQR_CLUSTER); this call
# imports only the standard library, so it does not stall on the login node, and any
# Python 3 will do when the venv does not exist yet.
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
SLURM_FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"
FOLD_RES=$($SLURM_FLAGS fold_bn ${FOLD_GRES:+gres=$FOLD_GRES})
TRAIN_RES=$($SLURM_FLAGS train cpus-per-task=$((WORKERS + 2)) mem=$TRAIN_MEM \
  ${TRAIN_GRES:+gres=$TRAIN_GRES} ${TRAIN_TIME:+time=$TRAIN_TIME})

[ -f "$D/splits_manifest.json" ] || {
  echo "no $D/splits_manifest.json -- draw the splits first (step 0 in this file's header)"
  exit 1; }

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

# The extraction jobs (two parts, merge, analyze), shared with pillar0_seeds_extract.sh.
. "$R/examples/lib/pillar0_extract.sh"

for r in $REPLICATES; do
  RD=$D/r$r
  [ -f "$RD/split.json" ] || { echo "missing $RD/split.json"; exit 1; }
  # The replicate's own seed, as the splits CLI recorded it: a rejected draw shifts it off
  # the replicate number, and the calib/dev carve and the training run follow the SAME
  # seed so a replicate is described by one number.
  SEED=$("$R/.venv/bin/python" -c "import json,sys; print(json.load(open(sys.argv[1]))['seed'])" \
         "$RD/split.json")
  if [ -e "$RD/$STUDENT/results.json" ]; then
    echo "refusing: $RD/$STUDENT already holds results.json. Move it aside to rerun r$r."
    exit 1
  fi
  for f in "$RD/grid_parts/$STUDENT" "$RD/grid/features.npz" "$RD/grid_val/features.npz"; do
    if [ -e "$f" ]; then
      echo "refusing: $f exists and describes an earlier student. Move it aside to rerun r$r."
      exit 1
    fi
  done
  if [ ! -f "$RD/T_star.pt" ] && [ -e "$RD/grid_parts/teacher" ]; then
    echo "refusing: $RD/grid_parts/teacher exists but T_star.pt does not: it describes an"
    echo "earlier T*, and the fold would make a new one. Move it aside to rerun r$r."
    exit 1
  fi

  J_FOLD=""
  if [ -f "$RD/T_star.pt" ]; then
    echo "# r$r: reusing $RD/T_star.pt (no fold job)" >&2
  else
    J_FOLD=$(submit "seed_fold_r$r" "" "$FOLD_RES" \
      "$(ct r$r/seed_fold)python -u -m rsqr_eval.fold_bn --model pillar0 --split $RD/split.json \
--split-seed $SEED --n-calib 256 --n-dev 256 --out $RD")
  fi

  J_TRAIN=$(submit "seed_train_r$r" "$J_FOLD" "$TRAIN_RES" \
    "$ALLOC $(ct r$r/seed_train)python -u -m rsqr_eval.train --model pillar0 --ckpt $RD/T_star.pt \
--split $RD/ptq_split.json --seed $SEED \
--w-bits 4 8 --a-bits 4 8 --max-steps $MAX_STEPS --val-every $VAL_EVERY --lr 3e-5 --batch-size 1 \
--val-window 3 --patience 3 \
--workers $WORKERS --prefetch-factor $PREFETCH $PIN_FLAG ${N_TRAIN:+--max-samples $N_TRAIN} \
--teacher-cache $RD/teacher_cache.pt --out $RD/$STUDENT")

  # Teacher part afterok the fold (at once if T* exists), student part afterok training.
  queue_extraction "$r" "$RD" "$J_FOLD" "$J_TRAIN"
done

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: nothing submitted. Re-run with --submit to queue." >&2
fi

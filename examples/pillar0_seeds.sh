#!/usr/bin/env bash
# Seed replication of Pillar-0 RSQR training: five independent (split, T*, student) triples.
#
#   bash examples/pillar0_seeds.sh            # print the chain, submit nothing
#   bash examples/pillar0_seeds.sh --submit   # queue it
#
# The replicate design of PROTOCOL.md §2 (five full re-partitions, each with its own T* and student). Each
# replicate re-draws EVERYTHING the seed-0 pilot fixed once -- holdout, calib/dev, train
# pool, T*'s BatchNorm statistics, the label-free 90/10 split and the batch order -- and
# keeps the hyperparameters frozen at the pilot's (lr 3e-5, 20 epochs, bs 1, w,a in [4,8]).
# One deliberate difference: early stopping is now on (METHOD C5; train.py's default, window
# 3 and patience 10 until the budget is set), where the pilot ran the full budget.
# The per-step bit-width draw is deliberately NOT seeded; see rsqr.fit's `seed` docstring.
#
# ── step 0 is yours, and it is deliberately not in here ─────────────────────
#
# Draw the base splits first, on the login node (CPU, seconds), and read the manifest
# before any GPU time is spent -- it lists every replicate's per-condition counts and the
# conditions admitted over all of them (draws are purely random; none is rejected):
#
#   python -m rsqr_eval.splits --n-holdout 2500 --replicates 5 --out runs/pillar0_seeds
#
# which also writes runs/pillar0_seeds/conditions.json, the admitted condition list every
# analysis stage reads (METHOD A5; universe = the Merlin scan index under RSQR_DATA).
#
# ── per replicate, one afterok pair ─────────────────────────────────────────
#
#   fold   T* with BatchNorm recalibrated on THIS replicate's calib scans   ~25 min, A100
#   train  s_rand_lr3e-5 distilled from that T*                            ~30 h,   A40
#
# Everything a replicate needs later sits in its own directory, and every later stage
# refuses inputs from a different one (split_id stamps; see rsqr_eval/splits.py):
#
#   runs/pillar0_seeds/r<i>/
#       split.json          base partition: holdout 2500 | fit 2542
#       ptq_split.json      derived: calib 256 | dev 256 | train 2030   <- pass THIS onward
#       T_star.pt, T_star.json
#       teacher_cache.pt(.key)
#       s_rand_lr3e-5/      checkpoint_best.pt, results.json, training_split.json
#
# Downstream stages take r<i>/ptq_split.json as --split. Handing them the base split.json
# also works, but only with the matching --split-seed; the derived file cannot be wrong.
#
# RESUMABLE: a replicate whose T_star.pt exists skips its fold job; one whose student
# directory already holds results.json is refused rather than overwritten.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
D=${D:-$R/runs/pillar0_seeds}
REPLICATES=${REPLICATES:-"1 2 3 4 5"}
STUDENT=s_rand_lr3e-5
# 48 GB. Quantized Pillar-0 training peaks at 42.11 GB, and every Pillar-0 student so far
# ran on an A40 or L40S. NEVER gpu:a100 -- 40 GB and 80 GB cards share that gres type here.
TRAIN_GPU=${TRAIN_GPU:-a40}
# The fold needs ~6 GB, so the card does not matter -- but the NODE does. r1's fold (job
# 8454) drew an a100 node whose CUDA driver failed to initialise, fell back to CPU and died
# on the wall clock 7 h later. fold_bn now refuses to run without a GPU; a40 is also the
# larger, healthier pool here.
FOLD_GPU=${FOLD_GPU:-a40}
# The four completed trains took 40:05-40:15 against a 40:00:00 request -- they finished
# inside the grace period, with no margin at all. 48 h costs nothing if unused.
TRAIN_TIME=${TRAIN_TIME:-48:00:00}
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

NO_BF16="hendrixgpu05fl,hendrixgpu06fl,hendrixgpu09fl,hendrixgpu10fl,hendrixgpu11fl,\
hendrixgpu12fl,hendrixgpu13fl,hendrixgpu17fl,hendrixgpu18fl,hendrixgpu19fl,hendrixgpu20fl"
THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1"
ACT="source $R/.venv/bin/activate && cd $R && $THREADS"
ALLOC="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

FOLD_RES="--gres=gpu:$FOLD_GPU:1 --mem=128G --cpus-per-task=6 --time=06:00:00 --exclude=$NO_BF16"
TRAIN_RES="--gres=gpu:$TRAIN_GPU:1 --mem=128G --cpus-per-task=6 --time=$TRAIN_TIME"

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

  J_FOLD=""
  if [ -f "$RD/T_star.pt" ]; then
    echo "# r$r: reusing $RD/T_star.pt (no fold job)" >&2
  else
    J_FOLD=$(submit "seed_fold_r$r" "" "$FOLD_RES" \
      "python -u -m rsqr_eval.fold_bn --model pillar0 --split $RD/split.json \
--split-seed $SEED --n-calib 256 --n-dev 256 --out $RD")
  fi

  submit "seed_train_r$r" "$J_FOLD" "$TRAIN_RES" \
    "$ALLOC python -u -m rsqr_eval.train --model pillar0 --ckpt $RD/T_star.pt \
--split $RD/ptq_split.json --seed $SEED \
--w-bits 4 8 --a-bits 4 8 --epochs 20 --lr 3e-5 --batch-size 1 \
--teacher-cache $RD/teacher_cache.pt --out $RD/$STUDENT" >/dev/null
done

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: nothing submitted. Re-run with --submit to queue." >&2
fi

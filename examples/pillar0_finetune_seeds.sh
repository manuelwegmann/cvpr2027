#!/usr/bin/env bash
# The QAT-initialization arm, replicated: every seed replicate x every condition.
#
#   bash examples/pillar0_finetune_seeds.sh            # print the chain, submit nothing
#   bash examples/pillar0_finetune_seeds.sh --submit   # queue it
#
# The pilot (runs/pillar0_ft/v3, seed 0, renal_cyst) is one split and one training run per
# arm, and its interval resamples scans only. This runs the identical chain on each of the
# PROTOCOL §2 replicates -- fresh holdout, fresh calib/dev/train carve, its own T* and its
# own s_rand_lr3e-5 -- so the across-replicate spread measures what the pilot could not.
# Every finetune hyperparameter is the pilot's v3 value, frozen, not re-tuned.
#
# Per replicate rN:
#
#   ftfeat_rN        extract --feature-set fit, fp + BITS             ~6h a40   (once)
#   per condition C:
#     fthead_rN_C    fit_head on train_names                          minutes CPU
#     [ft1_rN_C      FP finetune from T* (the FP ceiling)  CEIL_REPS only,  ~10-23h a40]
#     ft2_rN_C_*     QAT from T* and from the student, per BITS       ~7-16h a40 each,
#                    scaling with the condition's labelled train scans (pilot: 835 -> ~11h)
#     ftrep_rN_C     analyze_ft: the paired endpoint for this cell     minutes CPU
#   ftseeds          ft_seeds_report across everything above  (afterany, so a crashed arm
#                    is reported as missing instead of cancelling it)
#
# ── Stage 1 is a ceiling, not a gate ────────────────────────────────────────
#
# Stage 1 (FP finetune vs its own frozen head) passed on the pilot, +0.045 [+0.026,
# +0.066], and is assumed to transfer to the other conditions (user's call, 2026-10-02).
# As a gate it only ever saved compute -- the QAT comparison is valid without it, since
# both arms are scored against each other -- and it is the slowest job (it ran its full
# budget). What it is still wanted for is the FP-finetune CEILING, so it runs on
# CEIL_REPS (default r1) for every condition, in PARALLEL with Stage 2: nothing waits on
# it, and a run that fails to beat its frozen head is reported, not acted on.
# GATE=1 restores the old behaviour: Stage 1 on every replicate, blocking Stage 2.
#
# ── why the holdout half of Stage 0 is NOT re-extracted ─────────────────────
#
# The pilot's Stage 0 extracted both partitions in one job because the only holdout file it
# had was a merge across an A100-40GB and an A100-80GB. Here every replicate already has
# rN/grid/features.npz: holdout, ptq_best, fp..w2a4, one job, on an A40, under the policy
# in rN/grid/ptq_selected.json and the activation ranges in rN/grid/calibration/ -- also
# chosen on an A40. The fit pass reuses exactly those two (--skip-selection, calibration
# copied in), runs on an A40, and the finetunes run on A40s. On matched hardware the
# pipeline reproduces bitwise, so head, floor and finetune all see one numerical regime.
# fit_head refuses the pair if their split_ids differ; finetune's step-0 check re-scores
# the head in-run and aborts if it misses the floor by more than FLOOR_TOL.
#
# ── conditions ──────────────────────────────────────────────────────────────
#
# Chosen by label counts only, never by a result (user's rule, 2026-10-02): the three
# conditions with the largest minority class over all 5042 scans --
#   atelectasis 909, surgically_absent_gallbladder 820, renal_cyst 551
# (next: pleural_effusion 531, anasarca 348). Counting all labelled scans instead would
# pick pancreatic_atrophy / splenomegaly, ~96% negative, ~13-15 val positives per
# replicate -- too few to early-stop on. atelectasis is included as the rule gives it:
# its masked -1 rows hide affirmative findings (PROTOCOL §3), which makes its ABSOLUTE
# AUROC optimistic, but both arms train and test on the identical scans, so the paired
# endpoint is not biased by it.
#
# ── knobs ───────────────────────────────────────────────────────────────────
#
#   CONDS="atelectasis surgically_absent_gallbladder renal_cyst"
#   REPLICATES="1 2 3 4 5"
#   BITS="w4a4"              the paper's claim is W4A4, inside the student's [4,8] range
#   CEIL_REPS="1"            replicates that get the FP ceiling ("" = none)
#   GATE=0                   1 = Stage 1 on every replicate, blocking Stage 2
#   EXCLUDE_NODES=hendrixgpu22fl
#                            nodes kept out of every GPU job, on top of the no-bf16 list.
#                            hendrixgpu22fl: jobs 6237/6238/6248 (2026-10-05/06) all died
#                            on it reading files that existed -- an intermittent NFS
#                            fault, while other jobs on the same node succeeded. It is 4
#                            of the 13 A40s; EXCLUDE_NODES="" gives them back.
#   FT_GPU=a40               48 GB. a40 or l40s, never a100 (40 GB cards share its gres)
#   FLOOR_TOL=0.03           step-0 reproduction tolerance (same hardware -> expect ~0)
#   REPORT=1                 queue the cross-seed report at the end
#   STAGE2=1                 0 = heads + FP ceiling only, no QAT arms and no cell report.
#                            PROTOCOL §11 step 2 measures the ceiling BEFORE a condition is
#                            admitted to QAT, so the ceiling has to run on its own:
#                              CONDS="splenomegaly cardiomegaly renal_hypodensities" \
#                              REPLICATES=1 STAGE2=0 REPORT=0 EARLY_OFFSETS=2,4 \
#                              bash examples/pillar0_finetune_seeds.sh
#   EARLY_OFFSETS=""         e.g. "2,4": finetune --early-offsets, a DIAGNOSTIC only --
#                            also scores the weights 2 and 4 evaluations before the
#                            val-selected checkpoint (diagnostic_early.json). Never an
#                            endpoint; results.json is unchanged by it.
#
# RESUMABLE. A job whose output already exists is not resubmitted: the fit features
# (features.npz), a head set (heads.csv), a finetune (results.json), a cell report
# (paired_delta.csv). With GATE=1, a condition whose gate FAILED gets no Stage 2.
# The fit features cover fp + BITS only; adding a bit-width later needs a re-extract. A finetune
# dir that exists without results.json (a crashed job) is refused, not overwritten:
# move it aside first.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
D=${D:-$R/runs/pillar0_seeds}
REPLICATES=${REPLICATES:-"1 2 3 4 5"}
CONDS=${CONDS:-"atelectasis surgically_absent_gallbladder renal_cyst"}
CEIL_REPS=${CEIL_REPS-1}
BITS=${BITS:-w4a4}
GATE=${GATE:-0}
STUDENT=${STUDENT:-s_rand_lr3e-5}
FT_GPU=${FT_GPU:-a40}
FLOOR_TOL=${FLOOR_TOL:-0.03}
REPORT=${REPORT:-1}
STAGE2=${STAGE2:-1}
EARLY_OFFSETS=${EARLY_OFFSETS:-}
# Selection: the pilot's v3 values. Do not change them per replicate or per condition.
PHASE2_EPOCHS=15; PATIENCE=10; WINDOW=5; MIN_EPOCHS=2
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
FIT_CONFIGS="fp,$(echo $BITS | tr ' ' ',')"

NO_BF16="hendrixgpu05fl,hendrixgpu06fl,hendrixgpu09fl,hendrixgpu10fl,hendrixgpu11fl,\
hendrixgpu12fl,hendrixgpu13fl,hendrixgpu17fl,hendrixgpu18fl,hendrixgpu19fl,hendrixgpu20fl"
THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1"
ACT="source $R/.venv/bin/activate && cd $R && $THREADS"
FT_ENV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

EXCLUDE_NODES=${EXCLUDE_NODES-hendrixgpu22fl}
EXCL="$NO_BF16${EXCLUDE_NODES:+,$EXCLUDE_NODES}"
FT_RES="--gres=gpu:$FT_GPU:1 --mem=128G --cpus-per-task=6 --time=40:00:00 --exclude=$EXCL"
X_RES="--gres=gpu:a40:1 --mem=96G --cpus-per-task=6 --time=30:00:00 --exclude=$EXCL"
CPU_RES="--mem=32G --cpus-per-task=8 --time=02:00:00"

# submit NAME DEPENDENCY RESOURCES BODY  ->  echoes the job id (dry run: a placeholder).
# DEPENDENCY is a full slurm spec ("afterok:1:2", "afterany:3") or empty.
submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=rsqr_$name"
              "--output=$LOGS/rsqr_$name-%j.out" "--error=$LOGS/rsqr_$name-%j.out")
  [ -n "$dep" ] && args+=("--dependency=$dep")
  # shellcheck disable=SC2206
  args+=($res "--wrap=$ACT $body")
  if [ "$DRY" = 1 ]; then
    printf '\n# %s%s\n' "$name" "${dep:+   [$dep]}" >&2
    printf '%q ' "${args[@]}" >&2; printf '\n' >&2
    echo "PENDING_$name"
  else
    local j; j=$("${args[@]}"); echo "  $name -> $j" >&2; echo "$j"
  fi
}
dep() { [ -n "$1" ] && echo "afterok:${1#:}" || true; }   # ":1:2" -> "afterok:1:2"

# A finetune dir is done (results.json), absent, or debris from a crash -- refuse the last.
# Call it as an assignment (X=$(ft_state d)), so set -e sees the refusal's exit status.
# A dir holding train_state.pt finished training and crashed while scoring the holdout;
# resubmitting the same command makes finetune score it without retraining.
ft_state() {
  if [ -f "$1/results.json" ]; then echo done
  elif [ -f "$1/train_state.pt" ]; then
    echo "# $1: training saved, resubmitting to score the holdout only" >&2; echo resume
  elif [ -e "$1" ]; then echo "refusing: $1 exists without results.json (crashed run?). \
Move it aside and re-run." >&2; exit 1
  else echo todo; fi
}

ALL=""       # every job id, for the report's afterany
for r in $REPLICATES; do
  RD=$D/r$r; FT=$RD/ft
  for f in T_star.pt ptq_split.json "$STUDENT/checkpoint_best.pt" grid/features.npz \
           grid/ptq_selected.json grid/calibration/teacher.npz "grid/calibration/$STUDENT.npz"; do
    [ -e "$RD/$f" ] || { echo "missing $RD/$f"; exit 1; }
  done
  # The finetune seed is the replicate seed (the pilot used 0), read from the split itself.
  SEED=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['seed'])" \
         "$RD/ptq_split.json")

  # ── Stage 0a: the fit partition, under the grid's own policy ──────────────
  J_FEAT=""
  if [ -f "$FT/stage0_fit/features.npz" ]; then
    echo "# r$r: reusing $FT/stage0_fit/features.npz" >&2
  else
    J_FEAT=$(submit "ftfeat_r$r" "" "$X_RES" \
      "mkdir -p $FT/stage0_fit && cp $RD/grid/ptq_selected.json $FT/stage0_fit/ \
&& cp -r $RD/grid/calibration $FT/stage0_fit/ && cp $RD/grid/ptq_split.json $FT/stage0_fit/ \
&& python -u -m rsqr_eval.extract --model pillar0 --split $RD/ptq_split.json \
--ckpt teacher=$RD/T_star.pt --ckpt $STUDENT=$RD/$STUDENT/checkpoint_best.pt \
--configs $FIT_CONFIGS --schemes ptq_best --feature-set fit --skip-selection \
--out $FT/stage0_fit")
    ALL="$ALL:$J_FEAT"
  fi

  COMMON="--model pillar0 --split $RD/ptq_split.json --scope full \
--phase1-epochs 1 --phase2-epochs $PHASE2_EPOCHS --lr 1e-5 --head-lr 1e-3 \
--eval-every 0.25 --window $WINDOW --patience $PATIENCE --min-epochs $MIN_EPOCHS \
--batch-size 1 --accum-steps 8 --seed $SEED --ptq-dir $FT/stage0_fit --floor-tol $FLOOR_TOL\
${EARLY_OFFSETS:+ --early-offsets $EARLY_OFFSETS}"

  for C in $CONDS; do
    O=$FT/$C

    # ── Stage 0b: heads + floors on train_names ─────────────────────────────
    J_HEAD=""
    if [ -f "$O/stage0/heads.csv" ]; then
      echo "# r$r $C: reusing heads in $O/stage0" >&2
    else
      J_HEAD=$(submit "fthead_r${r}_$C" "$(dep "$J_FEAT")" "$CPU_RES" \
        "python -u -m rsqr_eval.fit_head --split $RD/ptq_split.json \
--fit-features $FT/stage0_fit/features.npz --holdout-features $RD/grid/features.npz \
--condition $C --out $O/stage0")
      ALL="$ALL:$J_HEAD"
    fi

    # ── Stage 1: the gate ───────────────────────────────────────────────────
    # \$(cat ...) is escaped: the floor files are read on the compute node.
    J_GATE=""
    S1=off
    [ "$GATE" = 1 ] && S1=$(ft_state "$O/stage1")
    if [ "$S1" = off ]; then
      J_GATE=$J_HEAD          # Stage 2 waits on the heads only
      # The ceiling: same command as the gate, but nothing depends on it.
      if [[ " $CEIL_REPS " == *" $r "* ]]; then
        SC=$(ft_state "$O/stage1")
        if [ "$SC" = done ]; then
          echo "# r$r $C: FP ceiling exists" >&2
        else
          J=$(submit "ft1_r${r}_$C" "$(dep "$J_HEAD")" "$FT_RES" \
            "$FT_ENV python -u -m rsqr_eval.finetune $COMMON --condition $C --w-bits fp --a-bits fp \
--init $RD/T_star.pt --head-init $O/stage0/head_teacher_fp.npz \
--floor \$(cat $O/stage0/floor_teacher_fp.txt) --gate --out $O/stage1")
          ALL="$ALL:$J"
        fi
      fi
    elif [ "$S1" = done ]; then
      if python3 -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))['passed'] else 1)" \
           "$O/stage1/gate.json"; then
        echo "# r$r $C: Stage-1 gate already PASSED" >&2
      else
        echo "# r$r $C: Stage-1 gate FAILED -- no Stage 2 for this cell" >&2
        continue
      fi
    else
      J_GATE=$(submit "ft1_r${r}_$C" "$(dep "$J_HEAD")" "$FT_RES" \
        "$FT_ENV python -u -m rsqr_eval.finetune $COMMON --condition $C --w-bits fp --a-bits fp \
--init $RD/T_star.pt --head-init $O/stage0/head_teacher_fp.npz \
--floor \$(cat $O/stage0/floor_teacher_fp.txt) --gate --out $O/stage1")
      ALL="$ALL:$J_GATE"
    fi

    [ "$STAGE2" = 1 ] || continue

    # ── Stage 2: the comparison ─────────────────────────────────────────────
    DEPS=""; RUNS=""
    for B in $BITS; do
      W=${B:1:1}; A=${B:3:1}
      for ARM in teacher student; do
        if [ "$ARM" = teacher ]; then CKPT=$RD/T_star.pt; CELL=teacher
        else CKPT=$RD/$STUDENT/checkpoint_best.pt; CELL=$STUDENT; fi
        Q=$O/qat_${B}_$ARM; RUNS="$RUNS $Q"
        S2=$(ft_state "$Q")
        [ "$S2" = done ] && continue
        J=$(submit "ft2_r${r}_${C}_${B}_$ARM" "$(dep "$J_GATE")" "$FT_RES" \
          "$FT_ENV python -u -m rsqr_eval.finetune $COMMON --condition $C --w-bits $W --a-bits $A \
--init $CKPT --head-init $O/stage0/head_${CELL}_$B.npz \
--floor \$(cat $O/stage0/floor_${CELL}_$B.txt) --out $Q")
        DEPS="$DEPS:$J"; ALL="$ALL:$J"
      done
    done

    # ── the cell's paired endpoint ──────────────────────────────────────────
    if [ -z "$DEPS" ] && [ -f "$O/report/paired_delta.csv" ]; then
      echo "# r$r $C: report exists" >&2
    else
      J=$(submit "ftrep_r${r}_$C" "$(dep "$DEPS")" "--mem=16G --cpus-per-task=4 --time=01:00:00" \
        "python -u -m rsqr_eval.analyze_ft --runs$RUNS --reference teacher --out $O/report")
      ALL="$ALL:$J"
    fi
  done
done

# ── across replicates ─────────────────────────────────────────────────────
# afterany, not afterok: one failed gate or one crashed arm must not cancel the summary;
# ft_seeds_report counts what is missing and prints n everywhere.
if [ "$REPORT" = 1 ]; then
  submit ftseeds "${ALL:+afterany:${ALL#:}}" "--mem=16G --cpus-per-task=4 --time=01:00:00" \
    "python -u -m rsqr_eval.ft_seeds_report --root $D --out $D/ft_report" > /dev/null
fi

echo >&2
if [ "$DRY" = 1 ]; then
  echo "DRY RUN -- nothing submitted. Re-run with --submit to queue the chain." >&2
else
  echo "submitted. squeue -u \$USER --format='%.8i %.26j %.9T %.10M %R'" >&2
fi
echo "per cell: $D/rN/ft/<condition>/report/paired_delta.csv   across seeds: $D/ft_report/" >&2

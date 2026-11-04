#!/usr/bin/env bash
# STL-10 (METHOD F0-F2): per backbone and replicate, train -> extract -> the standard
# analyses, then the descriptive cross-seed report. Decomposition tracking on replicate 1.
#
#   bash examples/stl10_seeds.sh            # print the jobs, submit nothing
#   bash examples/stl10_seeds.sh --submit   # queue them (afterok chains)
#
# ── step 0 is yours, and it is deliberately not in here ─────────────────────
#
# Draw the replicate splits first (CPU, seconds): the fixed 8,000-image holdout, and
# calib/dev/train carved from the 5,000 training images with seed i for replicate i:
#
#   python -m rsqr_eval.stl10_splits --model stl10_resnet18 --out runs/stl10_resnet18
#   python -m rsqr_eval.stl10_splits --model stl10_vit_b16  --out runs/stl10_vit_b16
#
# ── per backbone and replicate ──────────────────────────────────────────────
#
#   train     the RSQR student, w,a in [4,8], lr 1e-4, bs 16, early stopping (C5); on
#             the DECOMP_REPS replicates also the decomposition tracking (F1, holdout)
#   extract   teacher + student over the D3 grid, ptq_best; no floor nets (F0)
#   analysis  one CPU job: analyze_cls -> spectrum -> probe_rank_cls -> marginals
#   decomp    figures + CSV from the student's decomp.npz (DECOMP_REPS only)
#
# then one seeds_report_cls job per backbone over every replicate (mean +/- s.d.).
#
# ── knobs ───────────────────────────────────────────────────────────────────
#
#   ARCHS="resnet18 vit_b16"   backbones
#   REPLICATES="1 2 3 4 5"
#   EPOCHS=50                  the training budget is OPEN (METHOD open question 2, data
#                              talk); 50 is the archive's STL-10 value
#   DECOMP_REPS="1"            replicates that also track the decomposition
#   REPORT=1                   queue the cross-seed report at the end
#
# RESUMABLE: a replicate whose student finished (results.json marked completed) is not
# retrained; a student whose results.json is NOT marked completed was cut off (rsqr.fit
# writes results.json at every new best) and is refused -- move it aside to retrain. A
# grid with features.npz is not re-extracted, and each analysis step is left out when its
# own output exists.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
ARCHS=${ARCHS:-"resnet18 vit_b16"}
REPLICATES=${REPLICATES:-"1 2 3 4 5"}
EPOCHS=${EPOCHS:-50}
DECOMP_REPS=${DECOMP_REPS:-1}
REPORT=${REPORT:-1}
STUDENT=s_rand
CONFIGS=fp,w8a8,w6a6,w4a4,w3a4,w3a3
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1"
ACT="source $R/.venv/bin/activate && cd $R && $THREADS"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

# Resources come from the cluster profile (rsqr_eval/_slurm.py, RSQR_CLUSTER); this call
# imports only the standard library, so it does not stall on the login node, and any
# Python 3 will do when the venv does not exist yet. STL-10 is far lighter than Pillar-0
# (224 px images, batch 16), so memory and time are cut here.
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
SLURM_FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"
TRAIN_RES=$($SLURM_FLAGS train mem=32G time=24:00:00)
X_RES=$($SLURM_FLAGS extract mem=32G time=12:00:00)
ARM_RES=$($SLURM_FLAGS analyze_cls time=16:00:00)
DEC_RES=$($SLURM_FLAGS decomp)
REP_RES=$($SLURM_FLAGS seeds_report_cls)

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

for ARCH in $ARCHS; do
  MODEL=stl10_$ARCH
  D=$R/runs/stl10_$ARCH
  [ -f "$D/splits_manifest.json" ] || {
    echo "no $D/splits_manifest.json -- draw the splits first (step 0 in this file's header)"
    exit 1; }
  GRIDS=() ALL=""
  for r in $REPLICATES; do
    RD=$D/r$r
    [ -f "$RD/ptq_split.json" ] || { echo "missing $RD/ptq_split.json"; exit 1; }
    S=$RD/$STUDENT

    J_TRAIN=""
    if [ -f "$S/results.json" ]; then
      if ! $PY -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('completed') else 1)" \
           "$S/results.json"; then
        echo "refusing: $S/results.json is not marked completed (a cut-off run?). Move it aside to retrain $ARCH r$r."
        exit 1
      fi
      echo "# $ARCH r$r: reusing $S (no train job)" >&2
    else
      DEC=""
      case " $DECOMP_REPS " in *" $r "*) DEC="--decomp --decomp-probe holdout";; esac
      J_TRAIN=$(submit "stl_train_${ARCH}_r$r" "" "$TRAIN_RES" \
        "python -u -m rsqr_eval.train --model $MODEL --split $RD/ptq_split.json --seed $r \
--w-bits 4 8 --a-bits 4 8 --epochs $EPOCHS --lr 1e-4 --batch-size 16 $DEC \
--teacher-cache $S/teacher_cache.pt --out $S")
      ALL="$ALL:$J_TRAIN"
      if [ -n "$DEC" ]; then
        J=$(submit "stl_decomp_${ARCH}_r$r" "$J_TRAIN" "$DEC_RES" \
          "python -u -m rsqr_eval.decomp --npz $S/decomp.npz --out $S/decomp")
        ALL="$ALL:$J"
      fi
    fi

    J_X=""
    if [ -f "$RD/grid/features.npz" ]; then
      echo "# $ARCH r$r: reusing $RD/grid/features.npz (no extract job)" >&2
    else
      J_X=$(submit "stl_extract_${ARCH}_r$r" "$J_TRAIN" "$X_RES" \
        "python -u -m rsqr_eval.extract --model $MODEL --split $RD/ptq_split.json \
--ckpt teacher --ckpt $STUDENT=$S/checkpoint_best.pt --configs $CONFIGS \
--out $RD/grid")
      ALL="$ALL:$J_X"
    fi

    F=$RD/grid/features.npz O=$RD/grid/report
    GRIDS+=("$RD/grid")
    steps=()
    [ -f "$O/accuracy.csv" ] || steps+=(
      "python -u -m rsqr_eval.analyze_cls --features $F --out $O")
    [ -f "$O/spectrum/spectrum_summary.csv" ] || steps+=(
      "python -u -m rsqr_eval.spectrum --features $F --out $O/spectrum")
    [ -f "$O/probe_rank_cls/probe_rank_cls_mean.csv" ] || steps+=(
      "python -u -m rsqr_eval.probe_rank_cls --features $F --out $O/probe_rank_cls")
    [ -f "$O/marginals/marginals_summary.csv" ] || steps+=(
      "python -u -m rsqr_eval.marginals --features $F --out $O/marginals \
--configs all --student $STUDENT")
    if [ ${#steps[@]} = 0 ]; then
      echo "# $ARCH r$r: every analysis output exists (no analysis job)" >&2
    else
      body=${steps[0]}
      for s in "${steps[@]:1}"; do body="$body && $s"; done
      J=$(submit "stl_arms_${ARCH}_r$r" "$J_X" "$ARM_RES" "$body")
      ALL="$ALL:$J"
    fi
  done

  if [ "$REPORT" = 1 ]; then
    submit "stl_report_$ARCH" "${ALL#:}" "$REP_RES" \
      "python -u -m rsqr_eval.seeds_report_cls --replicates ${GRIDS[*]} \
--student $STUDENT --out $D/report --label 'STL-10 $ARCH'" >/dev/null
  fi
done

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: nothing submitted. Re-run with --submit to queue." >&2
fi

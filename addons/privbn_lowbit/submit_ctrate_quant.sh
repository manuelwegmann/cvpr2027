#!/usr/bin/env bash
# The no-update teacher (runs/privbn_lowbit_teacher_noupdate) and the 3-pass student
# (runs/privbn_lowbit_main3) on CT-RATE at W8A8, W4A4 and W2A4 (no fp): each cell exactly as
# in the model's Merlin evaluation (MSE weight clip, stem at 8 bit; the training observers'
# activation ranges, frozen; the cell's private BN statistics), nothing estimated on CT-RATE.
# Probes refit on CT-RATE as in submit_ctrate.sh. METHOD §6 "CT-RATE"; README, "CT-RATE".
#
# Uses the lists of the teacher fp run (runs/privbn_lowbit_ctrate/scans.json,
# conditions.json); its outputs are not touched. Outputs go to runs/privbn_lowbit_ctrate/quant/.
#
#   bash addons/privbn_lowbit/submit_ctrate_quant.sh [--submit]
#   PROBE_ONLY=1 bash addons/privbn_lowbit/submit_ctrate_quant.sh [--submit]   # features exist
#
# Jobs: extract noupdate, extract main3 (1 GPU each, in parallel) -> probe (CPU, both models).
# The probe is 6 feature sets x 18 conditions = 108 single-threaded probes; each is 12 C x 25
# CV fits of a logistic regression on 4,000 x 2,048, up to ~30 min (the teacher fp run's
# slowest). 112 CPUs run them in one wave.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_ctrate
ED=quant
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
ET=04:00:00; PT=03:00:00
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=112
for f in scans.json conditions.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: run the scans step first (submit_ctrate.sh header)"; exit 1; }
done
for f in runs/privbn_lowbit_teacher_noupdate/train/checkpoint_best.pt \
         runs/privbn_lowbit_main3/train/checkpoint_best.pt; do
  [ -f "$R/$f" ] || { echo "no $R/$f"; exit 1; }
done
PROBE_ONLY=${PROBE_ONLY:-0}
if [ "$PROBE_ONLY" = 1 ]; then
  for f in features/noupdate.npz features/main3.npz; do
    [ -f "$OUT/$ED/$f" ] || { echo "no $OUT/$ED/$f: run the extracts first"; exit 1; }
  done
  PRE=probe_results.csv
else
  PRE="features/noupdate.npz features/main3.npz probe_results.csv"
fi
for f in $PRE; do
  [ -f "$OUT/$ED/$f" ] && { echo "$OUT/$ED/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m ctrate"
TAG=ctrate_quant

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pbl_${TAG}_$name"
              "--output=$LOGS/pbl_${TAG}_$name-%j.out" "--error=$LOGS/pbl_${TAG}_$name-%j.out")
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

DEP=""
if [ "$PROBE_ONLY" != 1 ]; then
  EX="$($FLAGS extract time=$ET gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G)"
  j1=$(submit extract_noupdate "" "$EX" \
       "$RUN extract --out $OUT --eval-dir $ED --model noupdate --workers $EVAL_WORKERS")
  j2=$(submit extract_main3 "" "$EX" \
       "$RUN extract --out $OUT --eval-dir $ED --model main3 --workers $EVAL_WORKERS")
  DEP="$j1:$j2"
fi
submit probe "$DEP" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=128G)" \
  "$RUN probe --out $OUT --eval-dir $ED --jobs $PROBE_CPUS" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

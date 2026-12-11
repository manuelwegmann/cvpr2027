#!/usr/bin/env bash
# The published Merlin teacher at fp on CT-RATE (chest CT from another site): features, then
# probes refit on CT-RATE (fit on 5,000 official-train patients, scored on 1,203
# official-valid patients). Merlin's own preprocessing and the published BN statistics,
# unchanged. METHOD §6 "CT-RATE"; README, "CT-RATE".
#
# Before: the data (data/ctrate -> /dcai/projects/iu_0122/data/ctrate, data/README.md §5)
# and the lists, once, on the login node (CPU, a few seconds):
#   cd addons/privbn_lowbit && PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
#     ../../.venv/bin/python -m ctrate scans --out ../../runs/privbn_lowbit_ctrate
#
#   bash addons/privbn_lowbit/submit_ctrate.sh [--submit]
#
# Jobs: extract (1 GPU) -> probe (CPU), into runs/privbn_lowbit_ctrate/.
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_ctrate
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
ET=04:00:00; PT=01:00:00
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in scans.json conditions.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: run the scans step first (header)"; exit 1; }
done
for f in features/teacher.npz probe_results.csv; do
  [ -f "$OUT/$f" ] && { echo "$OUT/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m ctrate"
TAG=ctrate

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

je=$(submit extract "" "$($FLAGS extract time=$ET gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G)" \
     "$RUN extract --out $OUT --model teacher --workers $EVAL_WORKERS")
submit probe "$je" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

#!/usr/bin/env bash
# The a2 student (w 2-8 x a 2-8, 49 cells, private BN per cell) for ONE pass over official train
# (1,896 steps, main's budget), so it differs from submit.sh's student in the activation grid
# only. Evaluated at fp, W8A8, W4A4, W2A8, W2A4, W8A2, W4A2, W2A2, W3A3. `--setup a2_1pass` on
# every step; everything else as submit_a2.sh (lists, es of 392, range rule, the student with
# its training ranges, the teacher calibrated). README, "Runs".
# Prints the sbatch commands; --submit queues them. SMOKE=1: a few steps and scans into
# <out>/smoke/ (plumbing and throughput only).
#
#   bash addons/privbn_lowbit/submit_a2_1pass.sh [--submit]
#
# Before, once (CPU, seconds), the lists, checked against the main run's:
#   python -m privbn_lowbit scans --setup a2_1pass --out runs/privbn_lowbit_a2_1pass \
#       --same-as runs/privbn_lowbit/scans.json
#
# Jobs, into runs/privbn_lowbit_a2_1pass/eval_qw/:
#   train (builds its own teacher cache: 15,168 train + 392 es scans) -> extract_student
#   (--ranges observers) -> probe
#   select_teacher -> extract_teacher (calibrated, 8 cells; beside training) -> probe
# Time limits: main's 1-pass training took 2.5 h with its cache, so 6 h; select and extract
# as submit_a2.sh (8 cells).
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
OUT=$R/runs/privbn_lowbit_a2_1pass
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
SM=""; TAG=""
TT=06:00:00; ST=04:00:00; ET=10:00:00; PT=04:00:00
if [ "${SMOKE:-0}" = 1 ]; then
  SM="--smoke"; TAG="_smoke"; TT=01:30:00; ST=01:00:00; ET=01:00:00; PT=00:30:00
fi
TRAIN_CPUS=${TRAIN_CPUS:-56}; TRAIN_WORKERS=${TRAIN_WORKERS:-48}; TRAIN_MEM=${TRAIN_MEM:-384G}
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in scans.json conditions.json; do
  [ -f "$OUT/$f" ] || { echo "no $OUT/$f: run the scans step first (header of this script)"; exit 1; }
done
grep -q '"setup": "a2_1pass"' "$OUT/scans.json" || { echo "$OUT/scans.json is not setup a2_1pass"; exit 1; }
EVAL=$OUT${SM:+/smoke}/eval_qw
for f in train/checkpoint_best.pt train/status.json; do
  [ -f "$OUT${SM:+/smoke}/$f" ] && { echo "$OUT${SM:+/smoke}/$f exists; move it first"; exit 1; }
done
for f in features/teacher.npz features/student.npz selection.teacher.json; do
  [ -f "$EVAL/$f" ] && { echo "$EVAL/$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
S="--setup a2_1pass --out $OUT"

submit() {
  local name=$1 dep=$2 res=$3 body=$4
  local args=(sbatch --parsable "--job-name=pbl_a2_1pass_$name"
              "--output=$LOGS/pbl_a2_1pass_$name-%j.out" "--error=$LOGS/pbl_a2_1pass_$name-%j.out")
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

GPU_EVAL="gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G"
jt=$(submit "train$TAG" "" \
     "$($FLAGS train time=$TT gres=gpu:1 cpus-per-task=$TRAIN_CPUS mem=$TRAIN_MEM)" \
     "$RUN train $S --workers $TRAIN_WORKERS $SM")
jst=$(submit "select_teacher$TAG" "" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select $S --model teacher --workers $EVAL_WORKERS $SM")
jet=$(submit "extract_teacher$TAG" "$jst" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract $S --model teacher --workers $EVAL_WORKERS $SM")
jes=$(submit "extract_student$TAG" "$jt" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract $S --model student --workers $EVAL_WORKERS --ranges observers $SM")
submit "probe$TAG" "$jet:$jes" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe $S --jobs $PROBE_CPUS $SM" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

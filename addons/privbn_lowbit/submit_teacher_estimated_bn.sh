#!/usr/bin/env bash
# Follow-up (agreed 2026-11-24): the published teacher with private BN statistics at every
# evaluation cell, estimated exactly as for the fixed-W2A4 student (`bnstats`: per cell,
# from the published statistics, 54 momentum-0.1 updates of 8 training scans in training
# mode, training quantizer, bf16, no optimizer step). The teacher has no trained
# observers: they are seeded as rsqr.fit seeds them before training (the students' 256
# seeding scans, FP), then frozen. Weights stay the published ones; fp keeps the
# published statistics.
#
#   bash addons/privbn_lowbit/submit_teacher_estimated_bn.sh [--submit]
#
# Jobs (one chain):
#   bnstats   --model teacher_est, all four eval cells -> <out>/bnstats/bnstats.pt, .json
#             (with the seeded observers' summary beside the training run's round 0)
#   select -> extract   teacher_est with --bn-from <every cell>=estimated, into <out>/eval_qw/
#   probe     --models teacher teacher_est; the report sets the sampled student (eval_qw)
#             and the fixed student with estimated BN (eval_qw_estimated_bn) beside them
# <out> = runs/privbn_lowbit_teacher_estbn: scans.json, conditions.json and the teacher's
# eval files are copies of runs/privbn_lowbit's (README, "Follow-up: the teacher with
# estimated private statistics").
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
B=$R/addons/backbone_compare
P=$R/addons/bn_pilot
export RSQR_CLUSTER=${RSQR_CLUSTER:-gefion}
SAMPLED=$R/runs/privbn_lowbit
FIXED=$R/runs/privbn_lowbit_fixed_w2a4
OUT=$R/runs/privbn_lowbit_teacher_estbn
M=teacher_est
CELLS="w8a8 w4a4 w2a8 w2a4"
MAP="w8a8=estimated w4a4=estimated w2a8=estimated w2a4=estimated"
CMP="sampled_student=$SAMPLED/eval_qw/probe_results.csv fixed_W2A4_student_estimated_BN=$FIXED/eval_qw_estimated_bn/probe_results.csv"
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0
BT=01:00:00; ST=02:00:00; ET=10:00:00; PT=04:00:00
EVAL_CPUS=28; EVAL_WORKERS=24; PROBE_CPUS=64
for f in $OUT/scans.json $OUT/conditions.json $OUT/eval_qw/selection.teacher.json \
         $OUT/eval_qw/features/teacher.npz $OUT/eval_qw/calib/teacher.w2a4.npz \
         $SAMPLED/train/results.json $SAMPLED/eval_qw/probe_results.csv \
         $FIXED/eval_qw_estimated_bn/probe_results.csv; do
  [ -f "$f" ] || { echo "no $f (README, 'Follow-up: the teacher with estimated private statistics')"; exit 1; }
done
for f in $OUT/bnstats/bnstats.pt $OUT/eval_qw/selection.$M.json $OUT/eval_qw/features/$M.npz \
         $OUT/eval_qw/probe_results.csv; do
  [ -f "$f" ] && { echo "$f exists; move it first"; exit 1; }
done

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
ACT=". $R/.venv/bin/activate && cd $A && export PYTHONPATH=$A:$P:$B:$B/.pylib:$R $THREADS &&"
LOGS=$R/logs/privbn_lowbit
mkdir -p "$LOGS"
FLAGS="env PYTHONPATH=$R $R/.venv/bin/python -m rsqr_eval._slurm flags"
RUN="python -u -m privbn_lowbit"
TAG=testbn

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

GPU_EVAL="gres=gpu:1 cpus-per-task=$EVAL_CPUS mem=128G"
jb=$(submit bnstats_teacher "" "$($FLAGS extract time=$BT $GPU_EVAL)" \
     "$RUN bnstats --out $OUT --model $M --workers $EVAL_WORKERS --cells $CELLS --obs-ref $SAMPLED/train/results.json")
jss=$(submit select_$M "$jb" "$($FLAGS extract time=$ST $GPU_EVAL)" \
      "$RUN select --out $OUT --model $M --workers $EVAL_WORKERS --bn-from $MAP")
jes=$(submit extract_$M "$jss" "$($FLAGS extract time=$ET $GPU_EVAL)" \
      "$RUN extract --out $OUT --model $M --workers $EVAL_WORKERS --bn-from $MAP")
submit probe "$jes" "$($FLAGS analyze time=$PT cpus-per-task=$PROBE_CPUS mem=64G)" \
  "$RUN probe --out $OUT --jobs $PROBE_CPUS --models teacher $M --compare $CMP" >/dev/null
[ "$DRY" = 1 ] && echo -e "\n# dry run: nothing submitted (pass --submit)" >&2 || true

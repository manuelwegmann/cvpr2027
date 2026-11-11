#!/usr/bin/env bash
# The standard analyses per seed replicate, then the cross-seed report.
#
#   bash examples/pillar0_seeds_report.sh            # print the jobs, submit nothing
#   bash examples/pillar0_seeds_report.sh --submit   # queue them
#
# Per replicate with grid/features.npz and grid_val/features.npz (pillar0_seeds.sh and
# pillar0_seeds_extract.sh write both, merged from the teacher and student extract jobs,
# and their analyze job writes the probe tables), ONE CPU job running in sequence:
#
#   spectrum          rho_k in the teacher-FP PC basis           report/spectrum/
#   probe_rank_grid   probes on the top-k teacher-FP PCs, every   report/probe_rank_grid/
#                     config, fit on val (grid_val) and scored on
#                     test, basis from test (METHOD D4/D7)
#   marginals         density panels per config + the summary     report/marginals/
#                     table seeds_report averages
#
# then one afterok job running rsqr_eval.seeds_report over every replicate, which writes
# runs/pillar0_seeds/report/. The report tolerates missing inputs and prints n everywhere,
# so it can also be run on its own before the per-replicate jobs finish.
#
# ── knobs ───────────────────────────────────────────────────────────────────
#
#   REPLICATES="2 3"       which to run; a replicate without both feature files is skipped
#   CONFIGS=all            probe_rank_grid grid; 'all' = every config in the file (D3)
#   REPORT=0               per-replicate jobs only, no seeds_report job
#
# RESUMABLE: each step is left out when its own output already exists, and a replicate
# with nothing left to do gets no job. Re-run after r1's extract lands to pick it up.
#
# Raw sbatch --wrap, not --submit: the login-node import stalls on NFS.
set -euo pipefail
cd "$(dirname "$0")/.."

R=$PWD
D=${D:-$R/runs/pillar0_seeds}
REPLICATES=${REPLICATES:-"1 2 3"}        # METHOD D5: n = 3 (2026-11-09)
STUDENT=${STUDENT:-s_rand_lr3e-5}
CONFIGS=${CONFIGS:-all}
REPORT=${REPORT:-1}
# The random-init floor is per replicate (METHOD D6): the floor nets sit in each grid's own
# features.npz, analyze turns them into report/signal_retained.csv, and seeds_report refuses
# a replicate without them. There is no fallback floor.
DRY=1; [ "${1:-}" = "--submit" ] && DRY=0

THREADS="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1"
# `export`, not a `VAR=x cmd` prefix: the body chains several commands with &&, and a
# prefix would pin threads for the first one only -- the wheel's OpenBLAS thrashes 140x on
# a small cpuset otherwise (CLAUDE.md).
ACT=". $R/.venv/bin/activate && cd $R && export $THREADS &&"
# Energy and emissions: ct() and the CARBON knobs (examples/lib/carbon.sh).
. "$R/examples/lib/carbon.sh"
LOGS=$R/logs/paper
mkdir -p "$LOGS"

# Resources come from the cluster profile (rsqr_eval/_slurm.py, RSQR_CLUSTER); this call
# imports only the standard library, so it does not stall on the login node, and any
# Python 3 will do when the venv does not exist yet.
PY=$R/.venv/bin/python; [ -x "$PY" ] || PY=python3
SLURM_FLAGS="env PYTHONPATH=$R $PY -m rsqr_eval._slurm flags"
# One job per replicate runs spectrum -> probe_rank_grid -> marginals; probe_rank_grid
# dominates (2 models x 6 configs + 1 floor fp cell), so it gets that stage's resources.
ARM_RES=$($SLURM_FLAGS probe_rank_grid)
REP_RES=$($SLURM_FLAGS seeds_report)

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

JOBS=()
GRIDS=()
for r in $REPLICATES; do
  G=$D/r$r/grid
  F=$G/features.npz
  FV=$D/r$r/grid_val/features.npz
  if [ ! -f "$F" ] || [ ! -f "$FV" ]; then
    echo "# r$r: no $F and $FV yet, skipping" >&2
    continue
  fi
  GRIDS+=("$G")
  O=$G/report
  steps=()
  [ -f "$O/spectrum/spectrum_summary.csv" ] || steps+=(
    "$(ct r$r/seedr)python -u -m rsqr_eval.spectrum --features $F --out $O/spectrum")
  [ -f "$O/probe_rank_grid/probe_rank_grid_mean.csv" ] || steps+=(
    "$(ct r$r/seedr)python -u -m rsqr_eval.probe_rank_grid --features $F --fit-features $FV \
--out $O/probe_rank_grid --conditions $D/conditions.json --configs $CONFIGS \
--plot-models $STUDENT")
  [ -f "$O/marginals/marginals_summary.csv" ] || steps+=(
    "$(ct r$r/seedr)python -u -m rsqr_eval.marginals --features $F --out $O/marginals \
--student $STUDENT --configs all --label 'Pillar-0 r$r'")
  if [ ${#steps[@]} -eq 0 ]; then
    echo "# r$r: every arm already written, no job" >&2
    continue
  fi
  body=$(printf ' && %s' "${steps[@]}"); body=${body# && }
  JOBS+=("$(submit "seedr_r$r" "" "$ARM_RES" "$body")")
done

if [ "$REPORT" = 1 ] && [ ${#GRIDS[@]} -gt 0 ]; then
  dep=$(IFS=:; echo "${JOBS[*]:-}")
  submit "seeds_report" "$dep" "$REP_RES" \
    "$(ct seeds_report)python -u -m rsqr_eval.seeds_report --replicates ${GRIDS[*]} --student $STUDENT \
--out $D/report --label Pillar-0" >/dev/null
fi

if [ "$DRY" = 1 ]; then
  echo >&2
  echo "# dry run: nothing submitted. Re-run with --submit to queue." >&2
fi

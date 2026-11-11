# Sourced by the Pillar-0 chains (needs $R, the repo root).
#
# Energy and emissions: every Python command of every Pillar-0 job (training chain,
# extraction, merge, analysis, report chain) runs under the carbontracker CLI
# (installed in .venv), which measures the job's GPU through NVML, models the CPU, uses
# Denmark's average grid intensity, and passes the command's exit code through, so afterok
# chains are unchanged (logs/energy_smoke, job 539024). Measurement only: it watches the
# process from outside and changes no result. One folder per replicate and job, so
#   .venv/bin/carbontracker report logs/carbon/r1
# sums a replicate (add --csv for one row per run).
#   CARBON=0           run the jobs without it
#   CARBON_DIR=...     default logs/carbon
CARBON=${CARBON:-1}
CARBON_DIR=${CARBON_DIR:-$R/logs/carbon}
ct() {   # ct <replicate>/<job>  ->  the command prefix (empty with CARBON=0)
  [ "$CARBON" = 1 ] && printf 'carbontracker --country DK --log-dir %s/%s ' "$CARBON_DIR" "$1"
  return 0
}

#!/usr/bin/env bash
# ONE-OFF (not in the paper): old nested 5x5 CV probe on the teacher's holdout features.
#   NODE=dgx154 bash addons/old_cv_probe/submit.sh [r1]
# Everything (log + results) stays in addons/old_cv_probe/; delete the folder afterwards.
R=$(cd "$(dirname "$0")/../.." && pwd)
A=$R/addons/old_cv_probe
REP=${1:-r1}
sbatch --job-name=oldcv_$REP --partition=defq --account=iu_0122 \
  --cpus-per-task=64 --mem=64G --time=08:00:00 ${NODE:+--nodelist=$NODE} \
  --output="$A/oldcv_$REP-%j.out" \
  --wrap=". $R/.venv/bin/activate && cd $R && export PYTHONPATH=$R \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 && \
python -u $A/old_cv_probe.py --replicate $REP --n-jobs 64"

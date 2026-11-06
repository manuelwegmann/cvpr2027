#!/usr/bin/env bash
# Create the project environment: .venv with the pinned packages, this repo installed
# editable, an import check and the fast tests.
#
#   bash scripts/setup_env.sh                       # Python 3.12, CUDA 13.0 torch wheels
#   bash scripts/setup_env.sh --python /path/to/python3.12 \
#        --torch-index https://download.pytorch.org/whl/cu126 --full-tests
#
# Options:
#   --python PY        interpreter for the venv (must be 3.12; default python3.12)
#   --torch-index URL  PyTorch wheel index matching the cluster's CUDA driver
#                      (default https://download.pytorch.org/whl/cu130)
#   --venv DIR         where to create it (default .venv in the repo)
#   --full-tests       run the whole suite (~20 min) instead of the fast subset
#   --no-tests         skip the tests
#
# Run on a login node with internet access. Nothing is submitted to Slurm.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=python3.12
TORCH_INDEX=https://download.pytorch.org/whl/cu130
VENV=.venv
TESTS=fast
while [ $# -gt 0 ]; do
  case $1 in
    --python) PYTHON=$2; shift 2;;
    --torch-index) TORCH_INDEX=$2; shift 2;;
    --venv) VENV=$2; shift 2;;
    --full-tests) TESTS=full; shift;;
    --no-tests) TESTS=none; shift;;
    *) echo "unknown option $1 (see the header of $0)"; exit 2;;
  esac
done

"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
  || { echo "need Python 3.12 (got $("$PYTHON" --version 2>&1)); pass --python"; exit 1; }
[ -e "$VENV" ] && { echo "$VENV exists; remove it or pass --venv elsewhere"; exit 1; }

"$PYTHON" -m venv "$VENV"
PIP="$VENV/bin/python -m pip"
$PIP install --upgrade pip
TORCH_PINS=$(grep -E '^torch(vision)?==' requirements.txt)
# shellcheck disable=SC2086
$PIP install --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple $TORCH_PINS
$PIP install -r requirements.txt
# Pillar-0's official preprocessing (METHOD A7), at the commit the archive verified; its
# runtime dependencies are pinned in requirements.txt.
$PIP install --no-deps "rad-vision-engine @ https://github.com/YalaLab/rave/archive/20adeb873021c864e9410fae8898b0c8da309769.zip"
$PIP install --no-deps -e .

"$VENV/bin/python" - <<'PY'
import torch, torchvision, transformers, timm, nibabel, openpyxl, sklearn, scipy, pandas
import rsqr, rsqr_eval, rsqr_eval.data.paths, rsqr_eval.models.pillar0
from rsqr_eval.models.pillar0 import _rave
_rave()                                  # rave + SimpleITK importable (official preprocessing)
print(f"[setup] torch {torch.__version__} (CUDA build {torch.version.cuda}, "
      f"GPU visible: {torch.cuda.is_available()}), transformers {transformers.__version__}, "
      f"timm {timm.__version__}")
PY

case $TESTS in
  fast) "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_ptq.py \
          tests/test_coverage_guard.py tests/test_data_layer.py tests/test_chains.py \
          tests/test_seed_replication.py tests/test_pillar0_preprocessing.py;;
  full) "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/;;
esac
echo "[setup] done: source $VENV/bin/activate. Next: data (data/README.md), then"
echo "        python -m rsqr_eval.check_data"

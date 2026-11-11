#!/usr/bin/env bash
# Install the add-on's two extra packages into addons/backbone_compare/.pylib (--no-deps),
# leaving the project's .venv untouched, then check that everything imports.
#
#   bash addons/backbone_compare/install.sh
#
# Run on a login node with internet. Jobs put .pylib on PYTHONPATH (submit.sh does).
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
[ -e "$A/.pylib" ] && { echo "$A/.pylib exists; remove it to reinstall"; exit 1; }
"$R/.venv/bin/python" -m pip install --no-deps --target "$A/.pylib" -r "$A/requirements.txt"
cd "$A"
PYTHONPATH="$A:$A/.pylib" "$R/.venv/bin/python" - <<'PY'
import monai, dynamic_network_architectures, timm
from bbc import models
from bbc.models.nnfoundation import RopeCat3D
RopeCat3D(44, in_pixels=False, feat_shape=(24, 24, 24), ref_feat_shape=(24, 24, 24))
print(f"[install] ok: monai {monai.__version__}, timm {timm.__version__}, "
      f"models {', '.join(models.NAMES)}")
PY

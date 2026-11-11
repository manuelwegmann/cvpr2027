#!/usr/bin/env bash
# Download the Merlin and nnFoundation weights (public, no token) at pinned revisions into
# data/checkpoints/ (or $RSQR_DATA/checkpoints/), then verify them. Pillar-0 is already
# there (data/README.md).
#
#   bash addons/backbone_compare/fetch_weights.sh
set -euo pipefail
A=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$A/../.." && pwd)
D=${RSQR_DATA:-$R/data}/checkpoints
"$R/.venv/bin/python" - "$D" <<'PY'
import sys
from huggingface_hub import hf_hub_download
d = sys.argv[1]
for repo, rev, files, sub in [
    ("stanfordmimi/Merlin", "66dd07585de79e4d8d70d67806da88f3ccaa5a0c",
     ["i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt",
      "README.md", "config.json"], "Merlin"),
    ("MIC-DKFZ/nnFoundationCNN", "f443c09319988e833b3d9589bf95909e4443d7b2",
     ["checkpoint_final.pth", "adaptation_plan.json", "README.md", "config.json"],
     "nnFoundationCNN"),
    ("MIC-DKFZ/nnFoundationViT", "c691f2115140458ec64017712eb8ebbc8dde6ae4",
     ["checkpoint_final.pth", "adaptation_plan.json", "README.md", "config.json"],
     "nnFoundationViT"),
]:
    for f in files:
        print(hf_hub_download(repo, f, revision=rev, local_dir=f"{d}/{sub}", token=False))
PY
cd "$D" && sha256sum -c "$A/checkpoints.sha256"

"""The one place that knows where the input data lives.

Everything the code reads as input sits under one directory with the layout of
`data/README.md`: `$RSQR_DATA` if set, else `data/` at the repository root. No other module
holds a data path, so moving the data (a scratch filesystem, a symlink farm) is one
environment variable.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def root() -> Path:
    return Path(os.environ.get("RSQR_DATA") or REPO_ROOT / "data")


def merlin() -> Path:
    return root() / "merlin"


def merlin_volumes() -> Path:
    """One CT volume per scan, `<study id>.nii.gz` (or `.nii`)."""
    return merlin() / "merlin_data"


def merlin_reports() -> Path:
    return merlin() / "reports_final.xlsx"


def merlin_labels() -> Path:
    return merlin() / "zero_shot_findings_disease_cls.csv"


def merlin_metadata() -> Path:
    return merlin() / "metadata.csv"


def ctrate() -> Path:
    """CT-RATE as downloaded by `scripts/ctrate/download.py`: repository paths below it
    (`dataset/valid_fixed/...`, `dataset/multi_abnormality_labels/...`)."""
    return root() / "ctrate"


def stl10() -> Path:
    """torchvision's STL-10 root (it holds `stl10_binary/`)."""
    return root() / "stl10"


def pillar0_checkpoint() -> Path:
    """The pinned Hugging Face snapshot, model code included."""
    return root() / "checkpoints" / "Pillar0-AbdomenCT"


def torch_home() -> Path:
    """`TORCH_HOME` for the torchvision ImageNet weights (`hub/checkpoints/` below it)."""
    return root() / "torch_home"

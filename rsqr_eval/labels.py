"""Merlin labels, shared by every backbone.

The scans and their labels are the same whichever model reads them, so this lives outside
the per-model files. Lifted unchanged from the extract stage.

Label semantics, established against the report text rather than taken from the dataset
README (`rsqr_eval/audit_labels.py`): `1` positive, `0` negative, `-1` **not** simply
missing. `-1` contains affirmative findings in 49.1% of atelectasis scans and 1.5-7.9%
elsewhere, so it is masked at probe time and never folded into the negative class. Labels
are silver-standard — machine-extracted from report findings by prompt matching, not
radiologist annotation.
"""

import os
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd


MISSING = -1.0


def load(names: Sequence[str], labels_csv: str = None
         ) -> Tuple[np.ndarray, List[str]]:
    """Return `([N, C] float32, C condition names)` aligned to `names`.

    A scan absent from the CSV is all -1, so it drops out of every condition rather than
    being silently treated as negative. A blank or non-numeric cell is -1 too (METHOD A6:
    a missing label is masked); left as NaN it would pass the `!= -1` mask every probe
    applies. Any other value outside {-1, 0, 1} is refused: it is not a label this
    project knows how to read.
    """
    if labels_csv is None:
        from rsqr_eval.data import paths
        labels_csv = str(paths.merlin_labels())
    df = pd.read_csv(labels_csv)
    id_col = next(c for c in ["VolumeName", "study id", "StudyInstanceUID"]
                  if c in df.columns)
    condition_names = [c for c in df.columns if c != id_col]
    # Ids normalised exactly as the scan index normalises them (strip, no .nii suffix), so
    # "has a label row" means the same thing in both places.
    from rsqr_eval.data.merlin_index import volume_name
    lut = {volume_name(r[id_col]): pd.to_numeric(r[condition_names], errors="coerce")
           .to_numpy(np.float32) for _, r in df.iterrows()}
    unlabelled = np.full(len(condition_names), MISSING, dtype=np.float32)
    matrix = np.stack([lut.get(n, unlabelled) for n in names])
    n_blank = int(np.isnan(matrix).sum())
    if n_blank:
        print(f"[labels] {n_blank} blank/non-numeric label cells stored as -1")
        matrix = np.where(np.isnan(matrix), np.float32(MISSING), matrix)
    bad = sorted(set(np.unique(matrix).tolist()) - {MISSING, 0.0, 1.0})
    if bad:
        raise SystemExit(f"[labels] {labels_csv} holds label values {bad[:5]}; only "
                         f"-1 / 0 / 1 (or blank) are valid")
    n_missing = sum(1 for n in names if n not in lut)
    if n_missing:
        print(f"[labels] {n_missing}/{len(names)} scans have no label row (stored as -1)")
    return matrix, condition_names


def counts(labels: np.ndarray, condition_names: Sequence[str]) -> pd.DataFrame:
    """Per-condition positive/negative counts after masking -1."""
    rows = []
    for i, name in enumerate(condition_names):
        y = labels[:, i]
        m = y != MISSING
        yy = y[m].astype(int)
        rows.append({"condition": name, "index": i, "n_labelled": int(m.sum()),
                     "n_pos": int((yy == 1).sum()), "n_neg": int((yy == 0).sum())})
    return pd.DataFrame(rows)


# ── the condition list (METHOD A5) ────────────────────────────────────────
#
# Inclusion is by label count only, decided once by `python -m rsqr_eval.splits`, which
# writes the admitted list to `conditions.json`. Every analysis stage reads that one file;
# the list may not be re-derived from anything measured on the test scans. The archive's
# frozen 15 (fixed on its 5,042-scan universe) is retired with it.

def resolve_conditions(spec: str) -> List[str]:
    """The admitted list from a `conditions.json` written by `rsqr_eval.splits`, or an
    explicit comma-separated list (tests, ad-hoc looks)."""
    if spec.strip().endswith(".json"):
        import json
        if not os.path.exists(spec):
            raise SystemExit(f"[labels] no condition file {spec}")
        with open(spec) as fh:
            return list(json.load(fh)["admitted"])
    return [c.strip() for c in spec.split(",") if c.strip()]

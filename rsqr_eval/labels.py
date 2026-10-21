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

DEFAULT_LABELS = os.path.join(
    os.environ.get("CTCLIP_DIR", "/home/nlr950/Dir/CT-CLIP"),
    "data", "zero_shot_findings_disease_cls.csv")

MISSING = -1.0


def load(names: Sequence[str], labels_csv: str = DEFAULT_LABELS
         ) -> Tuple[np.ndarray, List[str]]:
    """Return `([N, C] float32, C condition names)` aligned to `names`.

    A scan absent from the CSV is all -1, so it drops out of every condition rather than
    being silently treated as negative.
    """
    df = pd.read_csv(labels_csv)
    id_col = next(c for c in ["VolumeName", "study id", "StudyInstanceUID"]
                  if c in df.columns)
    condition_names = [c for c in df.columns if c != id_col]
    lut = {str(r[id_col]): pd.to_numeric(r[condition_names], errors="coerce")
           .to_numpy(np.float32) for _, r in df.iterrows()}
    unlabelled = np.full(len(condition_names), MISSING, dtype=np.float32)
    matrix = np.stack([lut.get(n, unlabelled) for n in names])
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


# ── frozen condition lists (PROTOCOL.md §4) ────────────────────────────────
#
# Inclusion is by label count only. Neither list may be re-derived from AUROC measured on
# the test scans — that is the whole point of freezing them, and re-selecting per backbone
# would quietly reintroduce the selection bias the protocol was written to exclude.
#
# PRIMARY: n_pos >= 50 and n_neg >= 50 after masking -1, on the 2500-scan holdout. Carries
# the inference. Verified against `counts()` on the Pillar-0 and CT-CLIP feature files:
# exactly these 15 of 30 clear the rule, and the two backbones share the split, so the list
# is identical for both.
PROTOCOL_15 = [
    "anasarca", "pleural_effusion", "atelectasis", "hiatal_hernia", "ascites",
    "renal_cyst", "pancreatic_atrophy", "cardiomegaly", "submucosal_edema", "fracture",
    "gallstones", "surgically_absent_gallbladder", "splenomegaly", "prostatomegaly",
    "renal_hypodensities",
]

# SECONDARY, DESCRIPTIVE: the above with teacher FP AUROC > 0.60, a value measured in prior
# CT-CLIP runs and frozen by name. It does NOT carry inference — selection is on teacher FP
# AUROC, which is also the teacher's own baseline in the difference-in-differences, so the
# estimate is biased upward. Reported because the effect is sharper there and because it
# continues the earlier analyses.
#
# Note these names were frozen from CT-CLIP's teacher. Applying them unchanged to another
# backbone keeps the two comparable and avoids a fresh selection, but it is NOT a claim that
# these are the conditions the other backbone happens to have signal on.
PROTOCOL_8 = [
    "anasarca", "pleural_effusion", "atelectasis", "hiatal_hernia", "ascites",
    "renal_cyst", "pancreatic_atrophy", "cardiomegaly",
]

CONDITION_SETS = {"protocol15": PROTOCOL_15, "protocol8": PROTOCOL_8}


def resolve_conditions(spec: str) -> List[str]:
    """Expand a named frozen set, or parse a comma-separated override.

    Named sets exist so the two analysis entry points cannot drift apart by pasting the
    list twice, and so the submitted command stays readable.
    """
    key = spec.strip().lower()
    if key in CONDITION_SETS:
        return list(CONDITION_SETS[key])
    return [c.strip() for c in spec.split(",") if c.strip()]

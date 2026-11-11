"""Step 1: fix the scan list and the condition list, from metadata and label counts only.

    python -m bbc.scans --out runs/backbone_compare

Scans: the project's Merlin scan index (rsqr_eval.data.merlin_index; METHOD A2's
25,275) restricted to Merlin's OFFICIAL test split (`Split == "test"` in
reports_final.xlsx). Merlin's image encoder was trained on the train split and selected
on the validation split, so only test scans are out-of-sample for all four backbones.
Pillar-0 never saw Merlin (PROTOCOL 5.1), and nnFoundation's pretraining corpus lists no
Merlin source and was hash-deduplicated against its downstream sets (arXiv 2609.26924,
Sec. 4.1 and Table 8).

Conditions: those with at least MIN_POS positives and MIN_NEG negatives among the test
scans after masking -1 (METHOD A6). The same threshold as METHOD A5 (50/50), applied to
this scan set. Decided from label counts alone, before any feature exists.

Writes scans.json (names, sorted) and conditions.json ({"admitted": [...], "counts": ...},
the format rsqr_eval.labels.resolve_conditions reads).
"""

import argparse
import json
import os
from typing import Dict, List

MIN_POS = 50
MIN_NEG = 50
SPLIT = "test"


def split_of() -> Dict[str, str]:
    import pandas as pd
    from rsqr_eval.data import merlin_index, paths
    rep = pd.read_excel(paths.merlin_reports())
    return {merlin_index.volume_name(n): str(s).strip().lower()
            for n, s in zip(rep["study id"], rep["Split"])
            if merlin_index.volume_name(n) is not None}


def test_names() -> List[str]:
    from rsqr_eval.data import merlin_index
    split = split_of()
    return sorted(n for n in merlin_index.build().names if split.get(n) == SPLIT)


def admit(names, labels_csv=None, min_pos=MIN_POS, min_neg=MIN_NEG):
    from rsqr_eval import labels
    Y, conds = labels.load(names, labels_csv)
    c = labels.counts(Y, conds)
    ok = c[(c.n_pos >= min_pos) & (c.n_neg >= min_neg)]
    return list(ok.condition), c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None, help="label CSV (default: data/merlin/...)")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    for f in ("scans.json", "conditions.json"):
        if os.path.exists(os.path.join(args.out, f)):
            raise SystemExit(f"[scans] {args.out}/{f} exists; the scan and condition lists "
                             f"are fixed once. Remove it deliberately to redo.")
    names = test_names()
    admitted, counts = admit(names, args.labels)
    json.dump({"split": SPLIT, "n": len(names), "names": names},
              open(os.path.join(args.out, "scans.json"), "w"), indent=1)
    json.dump({"rule": f"n_pos >= {MIN_POS} and n_neg >= {MIN_NEG} on the {SPLIT} scans, "
                       f"-1 masked", "admitted": admitted,
               "counts": counts.to_dict(orient="records")},
              open(os.path.join(args.out, "conditions.json"), "w"), indent=1)
    print(f"[scans] {len(names)} {SPLIT}-split scans; {len(admitted)}/{len(counts)} "
          f"conditions admitted: {', '.join(admitted)}")


if __name__ == "__main__":
    main()

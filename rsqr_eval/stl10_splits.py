"""STL-10 replicate splits (METHOD F1): one fixed holdout, calib/dev/train re-drawn per seed.

    python -m rsqr_eval.stl10_splits --model stl10_resnet18 --out runs/stl10_resnet18

writes

    <out>/split.json             base: the 8,000-image test split is the holdout, the
                                 5,000 training images the fit pool (fixed, unstamped)
    <out>/r<i>/ptq_split.json    replicate i: calib / dev / train carved from the fit pool
                                 with seed i, stamped with its split_id (METHOD H)
    <out>/splits_manifest.json

before any training, so `train --split <out>/r<i>/ptq_split.json --seed <i>` and every later
stage read the same partition. Replicate i's seed is i. The holdout is the same scans for
every replicate, as F1 fixes it; only the training-side carve and the training seed change.
"""

import argparse
import json
import os

from rsqr_eval import models, splits


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="an STL-10 adapter, e.g. stl10_resnet18")
    ap.add_argument("--out", required=True)
    ap.add_argument("--replicates", type=int, default=5, choices=range(1, 101), metavar="N")
    ap.add_argument("--n-calib", type=int, default=512, help="METHOD A3 (OPEN, data talk)")
    ap.add_argument("--n-dev", type=int, default=512, help="METHOD A3 (OPEN, data talk)")
    args = ap.parse_args(argv)

    backbone = models.load(args.model)
    if not hasattr(backbone, "write_split"):
        raise SystemExit(f"[stl10_splits] {args.model} has no write_split (not a vision "
                         f"adapter)")
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, "split.json")
    blob = backbone.write_split(base)
    print(f"[stl10_splits] {base}: holdout {len(blob['holdout_names'])}, "
          f"fit pool {len(blob['fit_names'])}")

    manifest = {"model": args.model, "base": base, "n_calib": args.n_calib,
                "n_dev": args.n_dev, "replicates": []}
    for i in range(1, args.replicates + 1):
        rdir = os.path.join(args.out, f"r{i}")
        os.makedirs(rdir, exist_ok=True)
        split = splits.make_ptq_split(base, args.n_calib, args.n_dev, seed=i)
        path = os.path.join(rdir, "ptq_split.json")
        splits.write_ptq_split(split, path)
        print(f"[stl10_splits] r{i}: seed {i}, split_id {split['split_id']}, "
              f"train {len(split['train_names'])}")
        manifest["replicates"].append({"replicate": i, "seed": i, "path": path,
                                       "split_id": split["split_id"]})
    with open(os.path.join(args.out, "splits_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)


if __name__ == "__main__":
    main()

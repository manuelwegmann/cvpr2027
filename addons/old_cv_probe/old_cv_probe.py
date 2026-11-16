"""ONE-OFF, not in the paper: the retired D4 estimator on the teacher's holdout features.

Nested CV inside official test (the pre-2026-11-11 Pillar-0 probe): per condition, stratified
5-fold x 5-repeat outer folds over the test scans; inside each outer training fold, C is chosen
by 5-fold CV (mean per-fold AUROC over the C grid), the probe refit with that C and scored on
the outer held-out fold; AUROC is pooled out-of-fold per repeat, then averaged over repeats.
Outer folds seeded seed + 1000 * condition index (shared by every cell), inner folds seed +
1000 * condition index + repeat. Uses rsqr_eval.probing unchanged.

Delete the whole addons/old_cv_probe/ folder afterwards; it writes nowhere else.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from rsqr_eval import probing

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def one(X, y, folds, inner_folds, seed):
    a, _ = probing.nested_auc(X, y, [folds], inner_folds, seed)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate", default="r1")
    ap.add_argument("--features", default=None)
    ap.add_argument("--conditions", default=os.path.join(REPO, "runs/pillar0_seeds/conditions.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=0)
    ap.add_argument("--only-conditions", default=None, help="comma list (smoke test)")
    ap.add_argument("--only-cells", default=None, help="comma list of npz keys (smoke test)")
    ap.add_argument("--max-rows", type=int, default=0, help="subsample scans (smoke test)")
    args = ap.parse_args()

    feats = args.features or os.path.join(
        REPO, f"runs/pillar0_seeds/{args.replicate}/grid_parts/teacher/grid/features.npz")
    out = args.out or os.path.join(HERE, "out", args.replicate)
    os.makedirs(out, exist_ok=True)

    z = np.load(feats, allow_pickle=False)
    if str(z["feature_set"]) != "holdout":
        raise SystemExit(f"{feats} is {str(z['feature_set'])!r}, not holdout")
    names = [str(s) for s in z["label_names"]]
    cells = [str(c).split("|") for c in z["cells"]]          # model, config, scheme, key
    if args.only_cells:
        keep = set(args.only_cells.split(","))
        cells = [c for c in cells if c[3] in keep]
    conds = json.load(open(args.conditions))["admitted"]
    if args.only_conditions:
        conds = [c for c in conds if c in set(args.only_conditions.split(","))]
    labels = z["labels"]
    X_all = {c[3]: np.asarray(z[c[3]], dtype=np.float64) for c in cells}
    rows_idx = np.arange(len(labels))
    if args.max_rows:
        rows_idx = np.random.default_rng(0).choice(len(labels), args.max_rows, replace=False)
    n_jobs = args.n_jobs or (os.cpu_count() or 1)
    print(f"[old_cv] {feats}\n[old_cv] split_id {str(z['split_id'])} | {len(rows_idx)} scans | "
          f"{len(cells)} cells | {len(conds)} conditions | {args.folds}x{args.repeats}, "
          f"{args.inner_folds} inner | {n_jobs} workers", flush=True)

    rows = []
    t0 = time.time()
    for cond in conds:
        ci = names.index(cond)
        y_all = labels[rows_idx, ci]
        m = y_all != -1
        y = y_all[m].astype(int)
        s = args.seed + 1000 * ci
        fold_sets = probing.folds_for(y, args.folds, args.repeats, s)
        jobs = [(c, r) for c in cells for r in range(args.repeats)]
        res = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(one)(X_all[c[3]][rows_idx][m], y, fold_sets[r], args.inner_folds, s + r)
            for c, r in jobs)
        for (c, r), a in zip(jobs, res):
            rows.append(dict(condition=cond, model=c[0], config=c[1], scheme=c[2], repeat=r,
                             n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()), auc=a))
        print(f"[old_cv] {cond:32s} done ({time.time() - t0:7.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, "per_repeat.csv"), index=False)

    df = pd.DataFrame(rows)
    per = (df.groupby(["condition", "model", "config"], sort=False)
             .agg(n_pos=("n_pos", "first"), n_neg=("n_neg", "first"),
                  auc=("auc", "mean"), auc_sd=("auc", "std")).reset_index())
    per.to_csv(os.path.join(out, "per_condition.csv"), index=False)
    wide = per.pivot_table(index="condition", columns=["model", "config"], values="auc",
                           sort=False)
    order = list(dict.fromkeys(f"{c[0]}|{c[1]}" for c in cells))
    summ = (per.assign(cell=per.model + "|" + per.config).groupby("cell")["auc"]
               .agg(["mean", "std", "count"]).reindex(order))
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        txt = (f"OLD nested 5x5 CV inside official test (one-off, not in the paper)\n"
               f"features {feats}\nsplit_id {str(z['split_id'])}\n\n"
               f"Mean AUROC over {len(conds)} conditions (std over conditions):\n"
               f"{summ.to_string(float_format=lambda v: f'{v:.4f}')}\n\n"
               f"Per condition (mean over {args.repeats} repeats):\n"
               f"{wide.to_string(float_format=lambda v: f'{v:.4f}')}\n")
        fh.write(txt)
    print("\n" + txt)
    print(f"[old_cv] wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

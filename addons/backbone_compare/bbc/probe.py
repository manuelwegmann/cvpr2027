"""Step 3: linear probes on every (backbone, init) feature matrix, and the comparison table.

    python -m bbc.probe --out runs/backbone_compare [--jobs 32]

The probe is the project's own (rsqr_eval.probing, METHOD D4): L2 logistic regression,
scaler inside the pipeline, class-balanced, C chosen by inner stratified CV over the
12-point grid, so a cell's AUROC never sees the scores used to pick its C (`nested_auc`).
Per condition, scans with label -1 are dropped; the outer stratified folds are seeded by
the condition and shared by every cell, so all eight cells of a condition are scored on
identical splits (paired comparison).

Writes, in <out>:
    probe_results.csv   model, init, condition, n_pos, n_neg, auroc, auroc_sd (repeats)
    summary.csv         per (model, init): mean / median AUROC over the admitted conditions
    gain.csv            per model: pretrained - random, mean over conditions, bootstrap 95%
                        CI over conditions, and in how many conditions pretrained > random
    summary.md          the two tables above, for pasting
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

SEED = 20261111
N_BOOT = 10000


def load_cells(out):
    names = json.load(open(os.path.join(out, "scans.json")))["names"]
    cells = []
    for f in sorted(glob.glob(os.path.join(out, "features", "*.npz"))):
        if f.endswith(".partial.npz"):
            continue
        z = np.load(f)
        model = os.path.basename(f)[:-4]
        if list(z["names"]) != names:
            raise SystemExit(f"[probe] {f}: scan order differs from scans.json")
        for k in sorted(z.files):
            if not k.startswith("X_"):
                continue
            X = z[k].astype(np.float64)
            if not np.isfinite(X).all():
                raise SystemExit(f"[probe] {f}:{k} has non-finite features; not probing it")
            cells.append((model, k[2:], X))
    if not cells:
        raise SystemExit(f"[probe] no finished feature files in {out}/features")
    return names, cells


def _one(X, y, folds, inner, seed):
    from threadpoolctl import threadpool_limits
    from rsqr_eval.probing import folds_for, nested_auc
    with threadpool_limits(1):
        return nested_auc(X, y, folds_for(y, folds[0], folds[1], seed), inner, seed)


def run(out, labels_csv=None, n_folds=5, inner=5, repeats=1, jobs=1):
    from joblib import Parallel, delayed
    from rsqr_eval import labels as L

    names, cells = load_cells(out)
    admitted = L.resolve_conditions(os.path.join(out, "conditions.json"))
    Y, conds = L.load(names, labels_csv)
    tasks, meta = [], []
    for ci, c in enumerate(admitted):
        y_all = Y[:, conds.index(c)]
        m = y_all != L.MISSING
        y = y_all[m].astype(int)
        seed = SEED + 1000 * ci                      # per condition, shared by all cells
        for model, init, X in cells:
            tasks.append(delayed(_one)(X[m], y, (n_folds, repeats), inner, seed))
            meta.append({"model": model, "init": init, "condition": c,
                         "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())})
    print(f"[probe] {len(cells)} cells x {len(admitted)} conditions = {len(tasks)} probes, "
          f"{n_folds}-fold outer x {repeats} repeat(s), {inner}-fold inner, {jobs} jobs",
          flush=True)
    res = Parallel(n_jobs=jobs, verbose=5)(tasks)
    df = pd.DataFrame(meta)
    df["auroc"] = [r[0] for r in res]
    df["auroc_sd"] = [r[1] for r in res]
    df.to_csv(os.path.join(out, "probe_results.csv"), index=False)
    return report(out, df)


def _md(df) -> str:
    """A GitHub markdown table (pandas' to_markdown needs tabulate, not in the venv)."""
    fmt = lambda v: f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(map(str, df.columns)) + " |",
             "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |"
              for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _init_kind(init):
    return "pretrained" if init == "pretrained" else "random"


def report(out, df):
    df = df.assign(kind=df["init"].map(_init_kind))
    # Several random seeds, if any, are averaged per condition before anything else.
    per = (df.groupby(["model", "kind", "condition"], as_index=False)["auroc"].mean())
    summ = (per.groupby(["model", "kind"])["auroc"]
            .agg(mean_auroc="mean", median_auroc="median", n_conditions="count")
            .reset_index().sort_values(["kind", "mean_auroc"], ascending=[True, False]))
    summ.to_csv(os.path.join(out, "summary.csv"), index=False)

    wide = per.pivot_table(index=["model", "condition"], columns="kind", values="auroc")
    rng = np.random.default_rng(SEED)
    rows = []
    for model, g in wide.groupby(level=0):
        if not {"pretrained", "random"} <= set(g.columns) or g.isna().any().any():
            continue
        d = (g["pretrained"] - g["random"]).to_numpy()
        boot = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(1)
        rows.append({"model": model, "pretrained": g["pretrained"].mean(),
                     "random": g["random"].mean(), "gain": d.mean(),
                     "gain_ci_lo": np.percentile(boot, 2.5),
                     "gain_ci_hi": np.percentile(boot, 97.5),
                     "n_pretrained_better": int((d > 0).sum()), "n_conditions": len(d)})
    gain = pd.DataFrame(rows).sort_values("gain", ascending=False)
    gain.to_csv(os.path.join(out, "gain.csv"), index=False)

    per_cond = wide.unstack(level=0)
    per_cond.columns = [f"{m}:{k}" for k, m in per_cond.columns]
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("## Pretrained vs random init (mean AUROC over conditions)\n\n")
        fh.write(_md(gain) + "\n\n## Per condition\n\n")
        fh.write(_md(per_cond.reset_index()) + "\n")
    print(gain.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return gain


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1,
                    help="outer-CV repeats (different fold draws); 1 = one run")
    ap.add_argument("--jobs", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = ap.parse_args(argv)
    run(a.out, a.labels, a.folds, a.inner_folds, a.repeats, a.jobs)


if __name__ == "__main__":
    main()

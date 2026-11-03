"""Stage 3 for STL-10: linear probes, top-1 accuracy (METHOD F2, descriptive).

    python -m rsqr_eval.analyze_cls --features runs/<backbone>/<rN>/grid/features.npz \\
        --out runs/<backbone>/<rN>/grid/report

`analyze.py` is built for the CT tables -- rare, imbalanced, partly-unlabelled findings
scored one at a time by AUROC. STL-10 is the opposite: ten mutually exclusive classes,
exactly balanced, fully labelled, and reported as top-1 accuracy. Forcing it through the
per-condition AUROC machinery would answer a question nobody asked, so this is a separate
stage rather than a branch.

**The probe is D4's, in its multiclass form** (`probing.pipeline`: scaler + balanced
multinomial logistic regression over `probing.C_GRID`), on Pillar-0's scheme: stratified
5-fold CV repeated 5 times over the holdout, the fold sets built once from the labels and
shared by every cell, so teacher and student at a given config are paired on identical
splits. Two estimators per cell:

  * **nested C** (`acc_nested`, the PRIMARY estimator): C chosen by 5-fold CV inside each
    outer training split, so it never sees the fold it is scored on;
  * **swept C** (`acc`, descriptive and optimistic): the best repeat-averaged accuracy over
    the grid, with the whole curve kept beside it (`acc_C<c>`).

**Where the probe's training data comes from matters more than the probe class.** It is
drawn entirely from the evaluation holdout, never from the RSQR-train images: the student
was fitted to reproduce teacher features on exactly those, so its features there are fitted
rather than representative and would bias the comparison in its own favour.

Outputs, per replicate. STL-10 is descriptive (METHOD F0, F2): plain numbers, no
within-replicate interval, no random-init floor, no verdict.

  accuracy.csv    one row per (model, config): both estimators, the C curve, the drop
                  from the model's own FP
  endpoints.csv   per student, at each `--endpoint-configs` config (w4a4, w3a4): the
                  difference-in-differences (T_fp - T_q) - (S_fp - S_q) and the quantized
                  gap S_q - T_q, on both estimators (long form: student, config,
                  estimator, endpoint, value)
  summary.json    the arguments, classes and per-cell rows

`seeds_report_cls` combines the replicates as mean +/- s.d.
"""

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from rsqr_eval import _slurm, figures, probing
from rsqr_eval._analysis import open_features                 # noqa: E402

ENDPOINT_CONFIGS = "w4a4,w3a4"


def class_index(labels: np.ndarray) -> np.ndarray:
    """`[N, K]` one-hot to `[N]` class indices, refusing anything that is not one-hot.

    Silently `argmax`-ing a multi-label table would produce a plausible number for the
    wrong question.
    """
    if labels.ndim != 2 or not (labels.sum(1) == 1).all():
        sys.exit("[analyze_cls] labels are not one-hot; this stage is for mutually "
                 "exclusive classes. Use analyze.py instead.")
    return labels.argmax(1).astype(int)


def select(payload, teacher: str, scheme: str) -> List[Dict]:
    """The cells to probe, one per (model, config), in the extract stage's order.

    Full-precision cells carry scheme `fp`; every quantized cell must carry `scheme` (D1:
    `ptq_best` is the only one). Floor nets (the `floor_models` stamp) are left out: STL-10
    has no random-init floor (METHOD F0). Refuses a config the shared ordering does not know,
    a second cell for one (model, config), and a file without the teacher's fp cell.
    """
    floors = {str(f) for f in payload.get("floor_models", [])}
    if teacher in floors:
        sys.exit(f"[analyze_cls] the teacher {teacher!r} is stamped as a floor net")
    cells, seen = [], set()
    for entry in (str(x) for x in payload["cells"]):
        model, config, sch, key = entry.split("|")
        if model in floors:
            continue
        if config not in figures.CONFIG_ORDER:
            sys.exit(f"[analyze_cls] config {config!r} is not in figures.CONFIG_ORDER")
        if config != "fp" and sch != scheme:
            sys.exit(f"[analyze_cls] {model}/{config} carries scheme {sch!r}, not "
                     f"{scheme!r} (METHOD D1: ptq_best is the only scheme)")
        if (model, config) in seen:
            sys.exit(f"[analyze_cls] two cells for {model}/{config}")
        seen.add((model, config))
        cells.append(dict(model=model, config=config, scheme=sch, key=key))
    if floors:
        print(f"[analyze_cls] left out the stamped floor nets {sorted(floors)}: STL-10 has "
              f"no random-init floor (METHOD F0)")
    if (teacher, "fp") not in seen:
        sys.exit(f"[analyze_cls] no {teacher}/fp cell in the features file")
    return cells


def _swept(X, y, fold_sets, C, i):
    """One (cell, C) job: out-of-fold top-1 once per repeat."""
    return "swept", i, C, [float((probing.oof_predictions(X, y, C, folds) == y).mean())
                           for folds in fold_sets]


def _nested(X, y, folds, inner_folds, seed, i, r):
    """One (cell, repeat) job. `seed + r` with a one-element fold list is exactly what
    `probing.nested_accuracy` uses for repeat r of the full list, so splitting the work
    per repeat changes nothing."""
    acc, _ = probing.nested_accuracy(X, y, [folds], inner_folds, seed + r)
    return "nested", i, r, acc


def _sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def probe(payload, cells, y, *, folds, repeats, inner_folds, seed, n_jobs,
          c_grid=probing.C_GRID) -> pd.DataFrame:
    """Both estimators for every cell, on one set of fold partitions.

    C for the swept estimator is chosen once per cell from the repeat-averaged curve, not
    once per repeat -- the rule `probing.evaluate_cell` follows for AUROC.
    """
    fold_sets = probing.folds_for(y, folds, repeats, seed)
    Xs = [np.asarray(payload[c["key"]], dtype=np.float64) for c in cells]
    jobs = [delayed(_swept)(X, y, fold_sets, C, i)
            for i, X in enumerate(Xs) for C in c_grid]
    jobs += [delayed(_nested)(X, y, fold_sets[r], inner_folds, seed, i, r)
             for i, X in enumerate(Xs) for r in range(repeats)]
    print(f"[analyze_cls] {len(jobs)} jobs ({len(cells)} cells x ({len(c_grid)} C swept + "
          f"{repeats} nested repeats)) over {n_jobs} workers")
    out = Parallel(n_jobs=n_jobs, prefer="processes")(jobs)

    curve: Dict[int, Dict[float, List[float]]] = {i: {} for i in range(len(cells))}
    nested: Dict[int, Dict[int, float]] = {i: {} for i in range(len(cells))}
    for kind, i, at, value in out:
        (curve if kind == "swept" else nested)[i][at] = value

    rows = []
    for i, cell in enumerate(cells):
        means = [float(np.mean(curve[i][C])) for C in c_grid]
        best = int(np.argmax(means))
        n_acc = [nested[i][r] for r in range(repeats)]
        rows.append(dict(model=cell["model"], config=cell["config"], scheme=cell["scheme"],
                         acc_nested=float(np.mean(n_acc)), acc_nested_sd=_sd(n_acc),
                         acc=means[best], acc_sd=_sd(curve[i][c_grid[best]]),
                         best_C=float(c_grid[best]),
                         **{f"acc_C{C:g}": m for C, m in zip(c_grid, means)}))
    return pd.DataFrame(rows)


def add_drops(df: pd.DataFrame) -> pd.DataFrame:
    """`drop_from_own_fp[_nested]` = acc[fp] - acc[config] of the same model; NaN only
    where a model has no fp cell."""
    df = df.copy()
    for col, name in (("acc_nested", "drop_from_own_fp_nested"),
                      ("acc", "drop_from_own_fp")):
        fp = df[df.config == "fp"].set_index("model")[col]
        df[name] = df.model.map(fp) - df[col]
    return df


def endpoints(df: pd.DataFrame, teacher: str, configs: List[str]) -> pd.DataFrame:
    """DiD and quantized gap per student at each config, on both estimators (F2, D5).

    DiD = (T_fp - T_q) - (S_fp - S_q): positive means the student degrades less. The gap =
    S_q - T_q: positive means the student is better under quantization. A config absent from
    the grid, or a student without its fp cell, contributes no row.
    """
    rows = []
    for est, col in (("nested", "acc_nested"), ("swept", "acc")):
        piv = df.pivot(index="model", columns="config", values=col)
        if "fp" not in piv.columns or teacher not in piv.index:
            continue
        for student in [m for m in piv.index if m != teacher]:
            for cfg in configs:
                if cfg not in piv.columns:
                    continue
                t_fp, t_q = piv.loc[teacher, "fp"], piv.loc[teacher, cfg]
                s_fp, s_q = piv.loc[student, "fp"], piv.loc[student, cfg]
                for endpoint, v in (("did", (t_fp - t_q) - (s_fp - s_q)),
                                    ("gap", s_q - t_q)):
                    if np.isfinite(v):
                        rows.append(dict(student=student, config=cfg, estimator=est,
                                         endpoint=endpoint, value=float(v)))
    return pd.DataFrame(rows, columns=["student", "config", "estimator", "endpoint",
                                       "value"])


def _order(df: pd.DataFrame) -> List[str]:
    return [c for c in figures.CONFIG_ORDER if c in set(df.config)]


def report(df: pd.DataFrame, ends: pd.DataFrame, teacher: str) -> str:
    order = _order(df)
    lines = []
    for col, title in (("acc_nested", "top-1 accuracy, nested C (PRIMARY estimator)"),
                       ("acc", "top-1 accuracy, swept C (descriptive, optimistic)"),
                       ("drop_from_own_fp_nested",
                        "drop from own FP, nested C (positive = worse quantized)")):
        piv = df.pivot(index="model", columns="config", values=col)[order]
        lines += [f"\n=== {title} ===", piv.to_string(float_format="%.4f")]
    for est in ("nested", "swept"):
        e = ends[ends.estimator == est]
        if e.empty:
            continue
        lines.append(f"\n=== vs {teacher}, {est} C: DiD (positive = student degrades less) "
                     f"and quantized gap (student - teacher) ===")
        for (student, cfg), g in e.groupby(["student", "config"], sort=False):
            v = dict(zip(g.endpoint, g.value))
            lines.append(f"  {student:>16s} {cfg:>5s}: DiD {v.get('did', np.nan):+.4f}   "
                         f"gap {v.get('gap', np.nan):+.4f}")
    gap = (df.acc - df.acc_nested)
    lines.append(f"\n  optimism of the swept C over {len(gap)} cells: mean {gap.mean():+.4f} "
                 f"(quote acc_nested for absolute values)")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--scheme", default="ptq_best")
    ap.add_argument("--endpoint-configs", default=ENDPOINT_CONFIGS,
                    help="configs written to endpoints.csv (METHOD F2: w4a4 and w3a4)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for the shared outer folds; must match probe_rank_cls")
    ap.add_argument("--n-jobs", type=int, default=0, help="0 = the allocated cores")
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
    if _slurm.handle(args, "analyze_cls"):
        return

    from rsqr_eval._probe_rank import n_workers

    os.makedirs(args.out, exist_ok=True)
    blob = open_features(args.features, allow_pickle=True)
    y = class_index(blob["labels"])
    classes = [str(c) for c in blob["label_names"]]
    cells = select(blob, args.teacher, args.scheme)
    print(f"[analyze_cls] {len(y)} samples, {len(classes)} classes, {len(cells)} cells")
    print(f"[analyze_cls] class balance: {np.bincount(y).tolist()}")
    print(f"[analyze_cls] D4 probe: {args.folds} folds x {args.repeats} repeats, "
          f"{args.inner_folds} inner folds, C grid {probing.C_GRID[0]:g}..{probing.C_GRID[-1]:g}")

    df = probe(blob, cells, y, folds=args.folds, repeats=args.repeats,
               inner_folds=args.inner_folds, seed=args.seed, n_jobs=n_workers(args.n_jobs))
    df = add_drops(df)
    configs = [c.strip() for c in args.endpoint_configs.split(",") if c.strip()]
    absent = [c for c in configs if c not in set(df.config)]
    if absent:
        print(f"[analyze_cls] WARNING: endpoint configs {absent} are not in this grid; "
              f"endpoints.csv has no rows for them")
    ends = endpoints(df, args.teacher, configs)
    print(report(df, ends, args.teacher))

    df.to_csv(os.path.join(args.out, "accuracy.csv"), index=False)
    ends.to_csv(os.path.join(args.out, "endpoints.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"classes": classes, "n": int(len(y)), "config": vars(args),
                   "descriptive": True, "rows": df.to_dict("records")}, fh, indent=2,
                  default=str)
    print(f"\n[analyze_cls] wrote {args.out}/(accuracy.csv, endpoints.csv, summary.json)")


if __name__ == "__main__":
    main()

"""Rank sweep for STL-10: top-1 accuracy in the teacher-FP top-k subspace.

    python -m rsqr_eval.probe_rank_cls --features runs/<backbone>/<rN>/grid/features.npz \
        --out runs/<backbone>/<rN>/grid/report/probe_rank_cls

**Descriptive (METHOD F2, D7).** The multiclass sibling of `probe_rank_grid`, and a
separate entry point for the same reason `analyze_cls` is separate from `analyze`: the CT
stages score rare, imbalanced, partly-unlabelled findings one at a time by AUROC, and STL-10
is ten mutually exclusive classes, exactly balanced and fully labelled, reported as top-1
accuracy.

What differs from `probe_rank_grid`, and each changes a number:

  * **top-1 accuracy, not AUROC**, from `probing.oof_predictions`. Same estimator --
    `LogisticRegression` is multinomial on a multiclass `y` with no change -- so only what
    is read off the fitted model differs (`predict` here, `decision_function` there).
  * **accuracy against k only: no retention** (METHOD F2, decided 2026-11-02). STL-10 has no
    random-init floor (F0) and retention is not measured above chance either. Chance (1/K)
    is only the lower bound of the accuracy axis.
  * **there is no condition axis.** One label vector, so the spread that the CT figures draw
    across conditions is replaced by the spread across fold-partition repeats.
  * **the jobs are cut finer.** One fit at k=768 on 8000 samples takes ~13 s, so a whole
    (cell, k) probe over the C grid and 5 repeats is ~65 min and would set the makespan on
    its own. Jobs are therefore one `(cell, k, C)` each, so the workers actually fill.

Everything else is `probe_rank_grid`: ONE basis, the raw (unstandardised) teacher-FP
principal components -- the basis `spectrum.py` measures rho in -- onto which every cell is
projected unchanged, so a given k means the same directions for teacher and student; probes
on the components through `probing.unscaled`; and every cell's own anchor row, the same
unscaled probe on its unprojected features. Projecting onto all D components is a rotation
of the cell's own centred features, so k=D reproduces that anchor for EVERY cell, up to
solver convergence (lbfgs at large C on unnormalised post-ReLU features: ~1e-3 measured on
the archive's STL-10 ResNet18 features, against ~6e-5 on Pillar-0), and the tolerance
check applies to the whole grid.

**Every model is PROBED; `--plot-models` only narrows the figures** (default: all), and the
CSV carries every model. Floor nets, if a file is stamped with any, are left out.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from rsqr_eval import _slurm, figures, probing, spectrum
from rsqr_eval._analysis import load_features
from rsqr_eval._probe_rank import (
    DEFAULT_KS, PCA, RAW, cumulative_variance, diagnostics_note, draw_variance,
    endpoint_gap, legend, n_workers, parse_ks, twin_axes)
from rsqr_eval.probe_rank_grid import select_cells

BY = ("model", "config")
KEYS = ["model", "config", "probe", "k"]

STUDENT_COLOR = figures.PALETTE[0]
STUDENT_MARKER = figures.MARKERS[2]


def class_index(labels: np.ndarray) -> np.ndarray:
    """`[N, K]` one-hot to `[N]` class indices, asserting it really is one-hot.

    STL-10's table is one row per image with exactly one 1. Anything else means the file is
    not the balanced-classification shape this stage assumes, and silently `argmax`-ing a
    multi-label table would produce a plausible number for the wrong question.
    """
    if labels.ndim != 2:
        sys.exit(f"[probe_rank_cls] labels must be [N, K] one-hot, got {labels.shape}")
    per_row = labels.sum(1)
    if not np.all(per_row == 1):
        sys.exit(f"[probe_rank_cls] labels are not one-hot: rows sum to "
                 f"{np.unique(per_row)[:5]}. This stage is for mutually exclusive classes; "
                 f"use probe_rank_grid for the per-condition binary tables.")
    return labels.argmax(1).astype(int)


def _acc(P, k, y, fold_sets, C, estimator, tag: Dict) -> Dict:
    """One `(cell, k, C)` job: out-of-fold top-1, once per repeat.

    `P` arrives whole and is sliced here rather than by the caller, so joblib memmaps one
    array per cell and shares it across that cell's jobs instead of pickling a fresh
    `[N, k]` copy for each of them.
    """
    Z = P if k is None else P[:, :k]
    accs = [float((probing.oof_predictions(Z, y, C, folds, estimator) == y).mean())
            for folds in fold_sets]
    return dict(tag, C=float(C), acc=float(np.mean(accs)),
                acc_sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0)


def collapse(rows: List[Dict], c_grid: Sequence[float]) -> pd.DataFrame:
    """One row per (cell, probe, k): the best C and the whole C curve beside it.

    C is chosen once from the repeat-averaged accuracy, not once per repeat -- picking per
    repeat would maximize over exactly the noise the repeats exist to average away, the same
    rule `probing.evaluate_cell` follows.
    """
    df = pd.DataFrame(rows)
    out = []
    for _, g in df.groupby(KEYS, sort=False):
        best = g.loc[g.acc.idxmax()]
        rec = {k: best[k] for k in KEYS}
        rec.update(scheme=best.scheme, n_dims=int(best.n_dims), cum_var=best.cum_var,
                   best_C=float(best.C), acc=float(best.acc), acc_sd=float(best.acc_sd))
        by_c = dict(zip(g.C, g.acc))
        rec.update({f"acc_C{c:g}": float(by_c.get(c, np.nan)) for c in c_grid})
        out.append(rec)
    return pd.DataFrame(out)


def sweep(payload, cells, ks, *, teacher, folds, repeats, seed, n_jobs, c_grid):
    """Every (cell, k, C) through ONE basis, the raw teacher-FP principal components."""
    T = np.asarray(payload[f"feat_{teacher}__fp"], dtype=np.float64)
    Vt, eigenvalues = spectrum.reference_basis(T)
    cum_var = cumulative_variance(eigenvalues)

    y = class_index(payload["labels"])
    fold_sets = probing.folds_for(y, folds, repeats, seed)
    D = T.shape[1]

    jobs = []
    for cell in cells:
        X = np.asarray(payload[cell["key"]], dtype=np.float64)
        P = spectrum.project(X, Vt)            # centred by its OWN mean, as spectrum.py does
        tag = {"model": cell["model"], "config": cell["config"], "scheme": cell["scheme"]}
        for k in ks:
            t = dict(tag, probe=PCA, k=int(k), n_dims=int(k),
                     cum_var=float(cum_var[k - 1]))
            jobs += [delayed(_acc)(P, int(k), y, fold_sets, C, probing.unscaled, t)
                     for C in c_grid]
        t = dict(tag, probe=RAW, k=D, n_dims=D, cum_var=np.nan)
        jobs += [delayed(_acc)(X, None, y, fold_sets, C, probing.unscaled, t)
                 for C in c_grid]

    print(f"[probe_rank_cls] {len(jobs)} (cell, k, C) jobs over {n_jobs} workers")
    rows = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(jobs)
    return collapse(rows, c_grid), cum_var, len(np.unique(y))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per (model, config, k): top-1 accuracy and its spread across fold partitions.

    No retention (METHOD F2): the accuracy itself is the reported quantity.
    """
    s = df[df.probe == PCA]
    return s[["model", "config", "k", "cum_var", "acc", "acc_sd"]] \
        .sort_values(["config", "model", "k"]).reset_index(drop=True)


def claim(s: pd.DataFrame, teacher: str, student: str, config: str) -> str:
    ks = sorted(s.k.unique())
    picks = [k for k in (10, 50) if k in ks] or ks[:1]
    parts = []
    for k in picks:
        t = s[(s.model == teacher) & (s.k == k)].acc
        u = s[(s.model == student) & (s.k == k)].acc
        if len(t) and len(u):
            parts.append(f"at k={k}, {teacher} {float(t.iloc[0]):.3f} vs {student} "
                         f"{float(u.iloc[0]):.3f}")
    return (f"Top-1 accuracy at {config}: " + "; ".join(parts) + ".") if parts else ""


def draw(s, teacher, student, config, out, head, note, chance):
    """Two probe lines plus the one variance curve, with a repeat-spread band.

    The band is the sd across fold partitions, which is what an error bar can mean when
    there is no condition axis to average over. It is partition noise on a fixed set of
    images, not a sampling interval. Both axes span their full attainable range; the
    accuracy axis starts at chance, which is an axis bound and nothing more.
    """
    t = s[(s.model == teacher) & (s.config == config)].sort_values("k")
    u = s[(s.model == student) & (s.config == config)].sort_values("k")
    ks = list(t.k)
    fig, ax, ax2, x = twin_axes(
        f"Top-1 accuracy in the {teacher}-FP top-k subspace - {config}", "top-1 accuracy",
        ks, left=(chance, 1.0, np.linspace(chance, 1.0, 6)),
        right=(0.0, 1.0, np.linspace(0.0, 1.0, 6)))
    for frame, color, dash, marker, face, label in (
            (t, figures.TEACHER_COLOR, figures.TEACHER_DASH, figures.MARKERS[0],
             figures.SURFACE, f"{teacher} ({config}, reference)"),
            (u, STUDENT_COLOR, "-", STUDENT_MARKER, STUDENT_COLOR, f"{student} ({config})")):
        v, e = frame.acc.to_numpy(), frame.acc_sd.to_numpy()
        ax.fill_between(x, v - e, v + e, color=color, alpha=0.12, linewidth=0, zorder=2)
        ax.plot(x, v, color=color, linewidth=2.4 if dash == "-" else 1.8, linestyle=dash,
                marker=marker, markersize=6, markerfacecolor=face, markeredgecolor=color,
                markeredgewidth=1.4, zorder=4 if dash == "-" else 3, label=label)
    draw_variance(ax2, x, t.cum_var.to_numpy())
    legend(ax, ax2)
    figures._finish(fig, os.path.join(out, f"fig_{config}_{student}_acc.png"),
                    head + "Both axes span their full attainable range and are NOT fitted "
                           "to the data, so the gap between the curves is not an authored "
                           "quantity; the accuracy axis starts at chance. Bands are +/-1 sd "
                           "across fold partitions. " + note)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher", help="supplies the basis")
    ap.add_argument("--models", default="",
                    help="comma-separated; default every model in the features file except "
                         "stamped floor nets")
    ap.add_argument("--plot-models", default="all",
                    help="students to draw, comma-separated; 'all' (default) draws every "
                         "one. Every model is probed either way; a narrower choice is made "
                         "after seeing the results, so the captions label it as selection.")
    ap.add_argument("--configs", default="all",
                    help="'all' (default): every config in the file, i.e. the D3 grid; or a "
                         "comma-separated list")
    ap.add_argument("--scheme", default="ptq_best")
    ap.add_argument("--ks", default=DEFAULT_KS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="must match analyze_cls")
    ap.add_argument("--n-jobs", type=int, default=0, help="0 = the allocated cores")
    ap.add_argument("--figures-only", action="store_true")
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
    if _slurm.handle(args, "probe_rank_cls"):
        return

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "probe_rank_cls.csv")
    prov_path = os.path.join(args.out, "probe_rank_cls_provenance.json")

    if args.figures_only:
        if not os.path.exists(csv_path):
            sys.exit(f"[probe_rank_cls] --figures-only needs an existing {csv_path}")
        df = pd.read_csv(csv_path)
        with open(prov_path) as fh:
            prov = json.load(fh)
        if not str(prov.get("basis", "")).startswith(f"{args.teacher}/fp (raw"):
            sys.exit(f"[probe_rank_cls] {prov_path} records basis {prov.get('basis')!r}: "
                     f"these probes were not made on the raw teacher-FP basis (METHOD D7), "
                     f"so they cannot be drawn under its captions. Re-run without "
                     f"--figures-only.")
        n_classes = prov["n_classes"]
        print(f"[probe_rank_cls] --figures-only: reusing {len(df)} probes")
    else:
        d = load_features(args.features, args.teacher)
        if f"feat_{args.teacher}__fp" not in d:
            sys.exit(f"[probe_rank_cls] no feat_{args.teacher}__fp in the features file")

        all_models, seen = [], set()
        for entry in (str(x) for x in d["cells"]):
            m = entry.split("|")[0]
            if m not in seen:
                seen.add(m)
                all_models.append(m)
        # STL-10 has no random-init floor (METHOD F0): a stamped floor net is not probed.
        floors = {str(f) for f in d.get("floor_models", [])}
        models = ([x.strip() for x in args.models.split(",") if x.strip()]
                  or [m for m in all_models if m not in floors])
        missing = [m for m in models if m not in seen]
        if missing:
            sys.exit(f"[probe_rank_cls] models absent from the features file: {missing}")

        # 'all' from the cells themselves: with several --features files the payload's own
        # `configs` index is the first file's only.
        configs = (list(dict.fromkeys(str(e).split("|")[1] for e in d["cells"]))
                   if args.configs.strip().lower() == "all"
                   else [c.strip() for c in args.configs.split(",") if c.strip()])
        cells = select_cells(d, models, configs, args.scheme, args.teacher)
        if not cells:
            sys.exit("[probe_rank_cls] no cells matched --models/--configs/--scheme")
        D = int(d[f"feat_{args.teacher}__fp"].shape[1])
        ks = parse_ks(args.ks, D)
        print(f"[probe_rank_cls] {len(cells)} cells, k in {ks}, "
              f"basis = {args.teacher}/fp (D={D})")

        df, cum_var, n_classes = sweep(d, cells, ks, teacher=args.teacher,
                                       folds=args.folds, repeats=args.repeats,
                                       seed=args.seed, n_jobs=n_workers(args.n_jobs),
                                       c_grid=probing.C_GRID)
        df.to_csv(csv_path, index=False)
        with open(prov_path, "w") as fh:
            json.dump({"features": list(args.features), "teacher": args.teacher,
                       "basis": f"{args.teacher}/fp (raw, unstandardised)",
                       "models": list(models), "configs": configs, "scheme": args.scheme,
                       "n_classes": n_classes, "ks": [int(k) for k in ks], "D": D,
                       "folds": args.folds, "repeats": args.repeats, "seed": args.seed,
                       "endpoint_gap_max": endpoint_gap(df, BY, col="acc"),
                       "cum_var_at_k": {str(int(k)): float(cum_var[k - 1]) for k in ks},
                       "descriptive": True}, fh, indent=2)

    chance = 1.0 / n_classes
    s = summarize(df)
    s.to_csv(os.path.join(args.out, "probe_rank_cls_mean.csv"), index=False)

    print(f"\n=== top-1 accuracy in the {args.teacher}-FP top-k subspace ===")
    print(s.pivot_table(index=["config", "model"], columns="k",
                        values="acc").round(4).to_string())

    note = diagnostics_note(df, BY, col="acc")
    print("\n" + note)

    probed = [m for m in s.model.unique() if m != args.teacher]
    students = probed
    wanted = [x.strip() for x in args.plot_models.split(",") if x.strip()]
    if wanted and wanted != ["all"]:
        unknown = [w for w in wanted if w not in probed]
        if unknown:
            sys.exit(f"[probe_rank_cls] --plot-models names models that were not probed "
                     f"as students: {unknown}")
        students = [m for m in probed if m in wanted]
    selected = len(students) < len(probed) or bool(args.models.strip())
    print(f"[probe_rank_cls] drawing {len(students)} students: {', '.join(students)}")

    for config in s.config.unique():
        if s[(s.model == args.teacher) & (s.config == config)].empty:
            continue
        for student in students:
            if s[(s.model == student) & (s.config == config)].empty:
                continue
            head = (f"Descriptive (METHOD F2). Every cell projected onto ONE fixed basis -- "
                    f"the raw {args.teacher}-FP principal components -- and probes refit on "
                    f"the leading k components, without a scaler on the components. Top-1 "
                    f"accuracy over {n_classes} balanced classes. "
                    + ("This student was chosen for drawing after seeing the results; "
                       "every model probed is in probe_rank_cls.csv. " if selected else "")
                    + f"{claim(s[s.config == config], args.teacher, student, config)} ")
            draw(s, args.teacher, student, config, args.out, head, note, chance)

    print(f"\n[probe_rank_cls] wrote {args.out}")


if __name__ == "__main__":
    main()

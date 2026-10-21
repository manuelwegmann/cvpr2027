"""How many principal components of one representation does the downstream probe need?

    python -m rsqr_eval.probe_rank \
        --features runs/pillar0_paper/grid_all/features.npz \
        --out runs/pillar0_paper/grid_all/report/probe_rank --submit

**EXPLORATORY, not in `PROTOCOL.md`** -- chosen after seeing a result, and it carries that
label wherever it appears beside the pre-registered endpoint.

One PCA of the teacher's full-precision matrix over every scan, then the probe refit on the
leading k components for a handful of k. Nothing quantized is touched: this is a statement
about the representation, not about RSQR. It exists because `spectrum.py` reports rho@10 --
how well a cell's coordinates along the teacher's top 10 PCs track the teacher's own -- and
nothing else says whether those 10 directions are where the *labels* live. On Pillar-0 the
top 10 PCs carry 29% of the variance, so a cell could preserve them perfectly and still lose
the probe, or wreck them and keep it. This measures which.

Measured answer on Pillar-0 teacher FP, 15 protocol conditions: **k=10 recovers 94.8% of the
full-feature probe on 29.1% of the variance**; k=100 gives 98.9% on 56.2%. The probe is
finished long before the variance is, which is what licenses reading a small leading
subspace at all -- and `probe_rank_grid` then reads quantized cells through exactly that
subspace.

Everything about how the probe is fitted, and the two findings that decide whether the
curve means anything, lives in `_probe_rank.py`. In short: the components are NOT
standardized before the probe (that would whiten them and manufacture a collapse), and
retention is measured against a probe on the unprojected features, never against k=D.

`--submit` builds the sbatch itself; on a contended NFS home the login-node import can take
minutes before it reaches `sbatch`, in which case issue the equivalent `sbatch --wrap`
directly.
"""

import argparse
import json
import os
import sys
from typing import Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _probe_rank, _slurm, figures, spectrum       # noqa: E402
from rsqr_eval._analysis import check_conditions, load_features    # noqa: E402
from rsqr_eval._probe_rank import (                                # noqa: E402,F401
    AUROC_LEFT, AUROC_RIGHT, DEFAULT_KS, ENDPOINT_TOL, PCA, RAW, RETENTION_LIM,
    cumulative_variance, diagnostics_note, draw_variance, endpoint_gap, legend, n_workers,
    parse_ks, pin_rate, probe_curve, standardize, twin_axes)
from rsqr_eval.labels import MISSING, resolve_conditions           # noqa: E402

PROBE_COLOR = figures.PALETTE[0]


def sweep(X, labels, names: Sequence[str], conditions: Sequence[str], ks: Sequence[int],
          *, folds: int, repeats: int, seed: int, n_jobs: int):
    """Project once, probe every (condition, k). Returns `(tidy frame, cum_var)`.

    Takes explicit keywords rather than an argparse Namespace so it is testable without
    building a fake one.
    """
    B = standardize(X)
    Vt, eigenvalues = spectrum.reference_basis(B)
    cum_var = cumulative_variance(eigenvalues)
    P_all = spectrum.project(B, Vt)

    rows = []
    for cond in conditions:
        ci = names.index(cond)
        y_all = labels[:, ci]
        m = y_all != MISSING
        y = y_all[m].astype(int)
        # `seed + 1000 * ci` matches `_analysis.probe_grid`, so these folds are the ones
        # behind probe_results.csv and the numbers are pairable with it scan for scan.
        fold_sets = _probe_rank.probing.folds_for(y, folds, repeats, seed + 1000 * ci)
        rows.extend(probe_curve(P_all[m], X[m], y, fold_sets, ks, cum_var,
                                {"condition": cond}, n_jobs))
        print(f"[probe_rank] probed {cond:32s} ({len(ks)} ranks + anchor, {n_jobs} workers)")

    return pd.DataFrame(rows), cum_var


def _wide(df: pd.DataFrame):
    """`(pca AUROC by condition x k, anchor AUROC by condition)`."""
    pca = df[df.probe == PCA].pivot_table(index="condition", columns="k", values="auc")
    raw = df[df.probe == RAW].set_index("condition")["auc"]
    return pca, raw


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per rank: variance explained, mean AUROC, and retention across conditions.

    Retention is each condition's own `(auc_k - 0.5) / (auc_anchor - 0.5)`, averaged AFTER
    the ratio. A ratio of the two condition-means would instead weight conditions by how far
    their own probe sits above chance, which has nothing to do with the question.
    """
    pca, raw = _wide(df)
    ret = pca.sub(0.5).div(raw - 0.5, axis=0)
    cum = df[df.probe == PCA].groupby("k")["cum_var"].first()
    return pd.DataFrame({"cum_var": cum, "auc_mean": pca.mean(), "ret_mean": ret.mean(),
                         "ret_min": ret.min(), "ret_max": ret.max()}).sort_index()


def anchor_auc(df: pd.DataFrame) -> float:
    return float(df[df.probe == RAW].auc.mean())


def claim(s: pd.DataFrame) -> str:
    """The numeric sentence the captions carry, built from the measured table.

    The finding is a comparison between two curves, and on a twin axis a visual gap is only
    as trustworthy as the ranging. Stating it in numbers means it does not rest on the
    picture at all.
    """
    ks = list(s.index)
    picks = [k for k in (10, 100) if k in ks] or [ks[0], ks[-1]][:2]
    return "; ".join(f"k={k} recovers {s.ret_mean[k] * 100:.1f}% of the full-feature probe "
                     f"on {s.cum_var[k] * 100:.1f}% of the variance" for k in picks) + "."


def draw_auroc(s: pd.DataFrame, anchor: float, path: str, caption: str):
    """Absolute AUROC against variance explained, both axes pinned to their full range.

    This deliberately diverges from `figures.series_lines`, which fits its limits and says
    so; that is right for several series in the SAME units on one axis, where relative
    movement is the subject. The moment two axes exist, "range chosen by the data" means
    "gap chosen by the author": padding the left axis to a 0.041 movement would blow it up
    to fill the panel and manufacture a dramatic rise competing with the variance curve.
    Pinned, the AUROC series occupies ~8% of its axis and reads as nearly flat, which is the
    honest reading -- the probe is finished almost immediately and the variance is not.
    """
    ks = list(s.index)
    fig, ax, ax2, x = twin_axes(
        "Probe AUROC against the number of principal components kept",
        "mean AUROC over conditions", ks, left=AUROC_LEFT, right=AUROC_RIGHT,
        left_color=PROBE_COLOR)

    ax.axhline(anchor, color=figures.INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
               zorder=1)
    ax.annotate("probe on the unprojected features", (x[0], anchor), xytext=(0, 5),
                textcoords="offset points", color=figures.INK_MUTED, fontsize=8, va="bottom")
    ax.plot(x, s.auc_mean.to_numpy(), color=PROBE_COLOR, linewidth=2.4,
            marker=figures.MARKERS[0], markersize=6, zorder=4, label="probe AUROC")
    draw_variance(ax2, x, s.cum_var.to_numpy())
    legend(ax, ax2)
    figures._finish(fig, path, caption)


def draw_retention(s: pd.DataFrame, path: str, caption: str):
    """Retention against variance explained, on ONE shared scale.

    Both are fractions in which 1.0 means "everything", so both axes get identical limits
    and identical ticks and the twin transform is the identity. A twin whose two scales are
    the same cannot manufacture or hide a separation: the vertical gap between the curves is
    the arithmetic difference between the two numbers. `tests/test_probe_rank.py` asserts
    the two limits are equal, which turns "dual axes can lie" into a checked invariant.

    The 1.08 headroom exists because mean retention passes 1.0 -- the anchor is itself a
    measurement carrying fold noise, not a ceiling.
    """
    ks = list(s.index)
    fig, ax, ax2, x = twin_axes(
        "Probe signal recovered against the number of principal components kept",
        "probe signal retained above chance\n(vs a probe on the unprojected features)",
        ks, left=RETENTION_LIM, right=RETENTION_LIM, left_color=PROBE_COLOR)

    ax.axhline(1.0, color=figures.INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.fill_between(x, s.ret_min.to_numpy(), s.ret_max.to_numpy(), color=PROBE_COLOR,
                    alpha=0.10, linewidth=0, zorder=2)
    ax.plot(x, s.ret_mean.to_numpy(), color=PROBE_COLOR, linewidth=2.4,
            marker=figures.MARKERS[0], markersize=6, zorder=4,
            label="probe signal retained (mean, band = min-max)")
    draw_variance(ax2, x, s.cum_var.to_numpy())
    legend(ax, ax2)
    figures._finish(fig, path, caption)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", action="append", required=True,
                    help="features.npz from stage 2. Repeatable; merged by _analysis.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher",
                    help="model whose full-precision cell is decomposed and probed. This "
                         "stage is about one representation; probing a grid of cells is "
                         "probe_rank_grid, not a flag here.")
    ap.add_argument("--conditions", default="protocol15")
    ap.add_argument("--ks", default=DEFAULT_KS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0,
                    help="must match the analyze stage's seed for the folds to be the same "
                         "ones probe_results.csv used")
    ap.add_argument("--n-jobs", type=int, default=0, help="0 = the allocated cores")
    ap.add_argument("--figures-only", action="store_true",
                    help="rebuild the figures and the mean table from an existing "
                         "probe_rank.csv without refitting.")
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
    if _slurm.handle(args, "probe_rank"):
        return

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "probe_rank.csv")

    if args.figures_only:
        if not os.path.exists(csv_path):
            sys.exit(f"[probe_rank] --figures-only needs an existing {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"[probe_rank] --figures-only: reusing {len(df)} probes from {csv_path}")
    else:
        d = load_features(args.features, args.teacher)
        key = f"feat_{args.teacher}__fp"
        if key not in d:
            sys.exit(f"[probe_rank] no cell {key} in the features file")
        X = np.asarray(d[key], dtype=np.float64)
        names = [str(s) for s in d["label_names"]]
        conditions = check_conditions(resolve_conditions(args.conditions), d)
        ks = parse_ks(args.ks, X.shape[1])
        print(f"[probe_rank] {args.teacher}/fp: {X.shape[0]} scans, D={X.shape[1]}, "
              f"{len(conditions)} conditions, k in {ks}")

        df, cum_var = sweep(X, d["labels"], names, conditions, ks, folds=args.folds,
                            repeats=args.repeats, seed=args.seed,
                            n_jobs=n_workers(args.n_jobs))
        df.to_csv(csv_path, index=False)

        with open(os.path.join(args.out, "probe_rank_provenance.json"), "w") as fh:
            json.dump({"features": list(args.features), "teacher": args.teacher,
                       "config": "fp", "conditions": list(conditions),
                       "ks": [int(k) for k in ks], "n_scans": int(X.shape[0]),
                       "D": int(X.shape[1]), "folds": args.folds, "repeats": args.repeats,
                       "seed": args.seed, "c_grid_pin_rate": pin_rate(df),
                       "endpoint_gap_max": endpoint_gap(df),
                       "cum_var_at_k": {str(int(k)): float(cum_var[k - 1]) for k in ks},
                       "exploratory": True}, fh, indent=2)

    s = summary(df)
    s.to_csv(os.path.join(args.out, "probe_rank_mean.csv"))
    anchor = anchor_auc(df)

    print("\n=== per rank, mean over conditions ===")
    print(s.round(4).to_string())
    print(f"   anchor (probe on the unprojected features)  auc={anchor:.4f}")
    note = diagnostics_note(df)
    print("\n" + note)

    head = (f"EXPLORATORY, not pre-registered. One PCA of the standardized {args.teacher} "
            f"fp matrix, fit label-free over every scan and outside the folds; probes refit "
            f"per (condition, k) on the leading k components, without a scaler on the "
            f"components. {claim(s)} ")
    draw_auroc(s, anchor, os.path.join(args.out, "fig_probe_rank_auroc.png"),
               head + "Both axes span their full attainable range and are NOT fitted to the "
                      "data, so the gap between the curves is not an authored quantity; "
                      "gridlines are shared. C is selected on the reported metric, so "
                      "absolute AUROC is optimistic -- uniformly across k, so the shape is "
                      "sound. " + note)
    draw_retention(s, os.path.join(args.out, "fig_probe_rank_retention.png"),
                   head + "Both axes carry ONE identical 0-1 scale, so the vertical gap is "
                          "the arithmetic difference between the two fractions. Retention "
                          "is measured above chance against a probe on the unprojected "
                          "features, never against k=D. " + note)

    print(f"\n[probe_rank] wrote {args.out}")


if __name__ == "__main__":
    main()

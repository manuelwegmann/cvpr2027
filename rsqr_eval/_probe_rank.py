"""Rank-probe machinery for `subspace`: linear probes on the first k principal components.

`val_fit_curve` fits each probe on official val and scores it on official test;
`probe_curve` is its cross-validated sibling for a single labelled set. Two properties
carry the reading of every curve:

  * **projections go through `probing.unscaled`.** `probing.pipeline` standardizes its input,
    which on PCA coordinates whitens them -- a component holding 1e-6 of the leading
    eigenvalue is divided up to unit variance and handed PC1's weight. Measured on Pillar-0
    `cardiomegaly`, the full 1152-component projection reads 0.543 through `pipeline` against
    0.800 unrotated: a collapse produced entirely by the scaler.
  * **the anchor is the same unscaled probe on the UNPROJECTED features.** It is the
    denominator for retention; anchoring on the largest k instead would let one point of
    the curve define 100% for every other point.

The projection is onto the raw (unstandardised) teacher-FP principal components, the basis
`spectrum.py` measures rho in. Projecting a cell onto all D components is a rotation of its
own centred features, L2 logistic regression is invariant under a rotation, and the
centring is absorbed by the intercept, so k=D reproduces the anchor exactly (up to solver
tolerance) for EVERY cell; `endpoint_gap` checks it.
"""
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from rsqr_eval import figures, probing

# Values of the `probe` column: which estimator produced the row. Naming the module's
# load-bearing asymmetry in the data beats leaving it in prose, and it keeps `k` an honest
# integer rather than smuggling the string "raw" into it.
PCA, RAW = "pca", "raw"

# Above this, k=D and the anchor disagree by more than solver tolerance can explain: the
# identity is exact for a rotation. A warning, never an exit: the CSV is the expensive part
# and the failing gap is the evidence worth keeping.
ENDPOINT_TOL = 0.01

VAR_COLOR, VAR_DASH = figures.PALETTE[1], (0, (5, 3))


def parse_ks(spec: str, D: int) -> List[int]:
    """`--ks` into a sorted list of component counts, `full` meaning D."""
    out = set()
    for tok in spec.replace(",", " ").split():
        k = D if tok.strip().lower() == "full" else int(tok)
        if not 1 <= k <= D:
            sys.exit(f"[probe_rank] k={k} outside 1..{D}")
        out.add(k)
    return sorted(out)


def n_workers(requested: int) -> int:
    """Cores actually available to this process.

    `os.cpu_count()` reports the MACHINE, not the cgroup, so under Slurm it returned 56 on a
    `--cpus-per-task=32` allocation and joblib oversubscribed by ~1.75x. `sched_getaffinity`
    respects the cpuset Slurm sets. Same class of problem as the OpenBLAS `NO_AFFINITY`
    finding in CLAUDE.md, and the reason `_slurm.submit` pins the BLAS thread counts.
    """
    if requested:
        return requested
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                            # not Linux
        return os.cpu_count() or 1


def cumulative_variance(eigenvalues: np.ndarray) -> np.ndarray:
    return np.cumsum(eigenvalues) / eigenvalues.sum()


def _cell(P, y, fold_sets, estimator, tag: Dict) -> Dict:
    """One probe. The joblib payload."""
    res, _ = probing.evaluate_cell(P, y, fold_sets, estimator=estimator)
    curve = res.pop("curve")
    return dict(**tag, n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
                **res, **{f"auc_C{c}": v for c, v in curve.items()})


def probe_curve(P, X, y, fold_sets, ks: Sequence[int], cum_var: np.ndarray,
                tag: Dict, n_jobs: int) -> List[Dict]:
    """One PCA row per k plus the anchor row, for one labelled subset of one cell.

    `P` is already projected and already masked -- each k is a column slice, so the SVD and
    the matmul are paid once by the caller rather than once per k. `X` is the same rows
    unprojected, for the anchor. `tag` is merged into every row: the grid caller passes
    `condition`/`model`/`config`/`scheme`, and a single representation needs only
    `{"condition": c}`, without this function changing.
    """
    jobs = [delayed(_cell)(P[:, :k], y, fold_sets, probing.unscaled,
                           dict(tag, probe=PCA, k=int(k), n_dims=int(k),
                                cum_var=float(cum_var[k - 1])))
            for k in ks]
    jobs.append(delayed(_cell)(X, y, fold_sets, probing.unscaled,
                               dict(tag, probe=RAW, k=int(X.shape[1]),
                                    n_dims=int(X.shape[1]), cum_var=np.nan)))
    return Parallel(n_jobs=n_jobs, prefer="processes")(jobs)


def _val_fit_cell(Pv, yv, Pt, yt, fold_sets, estimator, tag: Dict) -> Dict:
    """One val-fit, test-scored probe (`probing.val_fit_auc`). The joblib payload."""
    res, _ = probing.val_fit_auc(Pv, yv, Pt, yt, fold_sets, estimator=estimator)
    curve = res.pop("curve")
    return dict(**tag, n_pos=int((yt == 1).sum()), n_neg=int((yt == 0).sum()),
                n_pos_val=int((yv == 1).sum()), n_neg_val=int((yv == 0).sum()),
                **res, **{f"cv_auc_C{c}": v for c, v in curve.items()})


def val_fit_curve(Pv, Xv, yv, Pt, Xt, yt, fold_sets, ks: Sequence[int],
                  cum_var: np.ndarray, tag: Dict, n_jobs: int) -> List[Dict]:
    """`probe_curve` with the probe fit on val and scored on test: one PCA row per k
    plus the anchor row, each FIT on val and SCORED on test.

    `Pv`/`Pt` are the val and test rows already projected onto the one basis and already
    masked; `Xv`/`Xt` the same rows unprojected, for the anchor. For every k and for the
    anchor, C is chosen by the val cross-validation in `fold_sets` (the same folds for
    every k and every cell), the probe is refit on all of val and scored once on test,
    always through `probing.unscaled`. `auc` is the test AUROC; `cv_auc` the val-CV mean at
    the chosen C. `tag` is merged into every row, as in `probe_curve`.
    """
    jobs = [delayed(_val_fit_cell)(Pv[:, :k], yv, Pt[:, :k], yt, fold_sets, probing.unscaled,
                                   dict(tag, probe=PCA, k=int(k), n_dims=int(k),
                                        cum_var=float(cum_var[k - 1])))
            for k in ks]
    jobs.append(delayed(_val_fit_cell)(Xv, yv, Xt, yt, fold_sets, probing.unscaled,
                                       dict(tag, probe=RAW, k=int(Xt.shape[1]),
                                            n_dims=int(Xt.shape[1]), cum_var=np.nan)))
    return Parallel(n_jobs=n_jobs, prefer="processes")(jobs)


# ── diagnostics ────────────────────────────────────────────────────────────

def pin_rate(df: pd.DataFrame) -> float:
    """Fraction of probes whose chosen C sits on either end of the grid.

    Summed across the two ends, never tested against the threshold one end at a time -- that
    is the bug that let a 22% pin rate print no warning at all (the CT-CLIP-era protocol's §8).
    """
    ends = {probing.C_GRID[0], probing.C_GRID[-1]}
    return float(df.best_C.isin(ends).mean())


def endpoint_gap(df: pd.DataFrame, by: Sequence[str] = ("condition",),
                 col: str = "auc") -> float:
    """Worst `|auc(k=D) - auc(anchor)|` over `by` -- the correctness check.

    `by` is the key each anchor belongs to: one condition for a single cell, or
    `(condition, model, config)` for a grid, where every cell has its own anchor and every
    one of them must be met.
    """
    pca = df[df.probe == PCA]
    if pca.empty:
        return float("nan")
    full = pca[pca.k == pca.k.max()].set_index(list(by))[col]
    raw = df[df.probe == RAW].set_index(list(by))[col]
    return float((full - raw).abs().max())


def diagnostics_note(df: pd.DataFrame, by: Sequence[str] = ("condition",),
                     col: str = "auc") -> str:
    """The line printed and appended to every caption.

    The endpoint tolerance applies to every anchor in `df`: on the raw basis, k=D is a
    rotation of each cell's own centred features, so the identity holds for all of them.
    """
    rate = pin_rate(df)
    gap = endpoint_gap(df, by, col)
    return (f"C-grid endpoint pin rate {rate:.1%}"
            + ("  ** ABOVE the 10% threshold: the grid, not the data, is the "
               "binding constraint -- extend probing.C_GRID and rerun **"
               if rate > 0.10 else "")
            + f"; worst k=D vs anchor gap {gap:.4f}"
            + (f"  ** ABOVE the {ENDPOINT_TOL:.2f} tolerance: a full-rank projection should "
               "reproduce the unrotated probe, so this says the estimator on the components "
               "is not the one intended **" if gap > ENDPOINT_TOL else ""))

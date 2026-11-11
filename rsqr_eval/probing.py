"""Linear-probe primitives.

The probe is an L2-regularized logistic regression on the feature vectors — mathematically
an `nn.Linear(D, 1)` trained with BCE and weight decay, solved to the exact global optimum
of a convex objective by lbfgs. It is preferred over a gradient-trained layer because it
removes learning rate, epochs, batch size and init seed as knobs that could differ between
the cells being compared: two cells must differ by their features, not by optimization luck.

`C` cannot be left alone — pooled out-of-fold AUROC varies with it by up to 0.139, far more
than the effects being measured — and it cannot be fixed globally, since the optimum moves
between FP and W4A4 within a single condition. So every cell gets its own, searched over a
grid wide enough to bracket the optimum: a diagnostic sweep found 10/120 cells wanting
C < 1e-5 and 3/120 wanting C > 1e3, which the original grid clipped.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MAX_ITER = 5000
C_GRID: List[float] = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0,
                       1000.0, 1e4]


def pipeline(C: float) -> Pipeline:
    """Scaler inside the pipeline, so a tuning fold never sees held-out statistics."""
    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=MAX_ITER, class_weight="balanced")),
    ])


def unscaled(C: float) -> Pipeline:
    """The same estimator with the scaler removed — for inputs already in a basis whose
    coordinate scales carry meaning.

    Standardizing PCA coordinates whitens them, which is not a reparameterization but a
    different estimator: it divides each component up to unit variance, so a direction
    holding 1e-6 of the leading eigenvalue is given equal weight with the first PC.
    Measured on Pillar-0 `cardiomegaly`, probing the full 1152-component projection through
    `pipeline` reads **0.543** against **0.800** on the same features unrotated — the
    apparent collapse is entirely the scaler. L2 logistic regression is invariant under an
    orthogonal map, so with the scaler removed a full-rank projection reproduces the
    unrotated probe exactly, which is what makes a rank sweep's endpoint interpretable.
    """
    return Pipeline([
        ("clf", LogisticRegression(C=C, max_iter=MAX_ITER, class_weight="balanced")),
    ])


def auc(y, s) -> float:
    """Rank-based AUROC; NaN for a single-class input rather than an exception.

    Ties get averaged ranks, so tied scores can neither inflate nor deflate the estimate.
    """
    y = np.asarray(y)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1)
    s_sorted = np.asarray(s)[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def folds_for(y: np.ndarray, n_folds: int, repeats: int, seed: int) -> List[list]:
    """Stratified folds, one set per repeat.

    Seeded by (condition, repeat) upstream and reused across every cell, so all
    model/config comparisons are paired on identical splits.
    """
    return [list(StratifiedKFold(n_folds, shuffle=True, random_state=seed + r)
                 .split(np.zeros(len(y)), y))
            for r in range(repeats)]


def oof_scores(X, y, C, folds, estimator=pipeline) -> np.ndarray:
    s = np.zeros(len(y))
    for tr, te in folds:
        s[te] = estimator(C).fit(X[tr], y[tr]).decision_function(X[te])
    return s


def oof_predictions(X, y, C, folds, estimator=pipeline) -> np.ndarray:
    """Out-of-fold class predictions -- the multiclass sibling of `oof_scores`.

    `LogisticRegression` is multinomial on a multiclass `y` without any change of estimator,
    so the balanced-accuracy path and the binary AUROC path differ only in what is read off
    the fitted model: `predict` here, `decision_function` there.
    """
    p = np.zeros(len(y), dtype=int)
    for tr, te in folds:
        p[te] = estimator(C).fit(X[tr], y[tr]).predict(X[te])
    return p


def nested_auc(X, y, fold_sets, inner_folds: int, seed: int) -> Tuple[float, float]:
    """AUROC with C chosen by inner-fold CV — never sees the scores it is judged on."""
    aucs = []
    for i, folds in enumerate(fold_sets):
        s = np.zeros(len(y))
        for tr, te in folds:
            k = int(min(inner_folds, np.bincount(y[tr]).min()))
            if k < 2:
                C = C_GRID[len(C_GRID) // 2]
            else:
                inner = list(StratifiedKFold(k, shuffle=True,
                                             random_state=seed + i).split(X[tr], y[tr]))
                means = [np.mean([auc(y[tr][b], pipeline(c).fit(X[tr][a], y[tr][a])
                                      .decision_function(X[tr][b])) for a, b in inner])
                         for c in C_GRID]
                C = C_GRID[int(np.argmax(means))]
            s[te] = pipeline(C).fit(X[tr], y[tr]).decision_function(X[te])
        aucs.append(auc(y, s))
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0


def evaluate_cell(X, y, fold_sets, C_grid: Sequence[float] = C_GRID,
                  estimator=pipeline):
    """Best achievable AUROC for one cell: sweep C, keep the best.

    C is chosen once per cell from the repeat-averaged curve, not once per repeat — picking
    per repeat would maximize over exactly the noise the repeats exist to average away.

    Selecting C on the reported metric is optimistic in absolute terms. The bias lands on
    every cell alike, so paired differences largely cancel it, and `nested_auc` gives the
    unbiased number where it matters.
    """
    curve, scores_at = {}, {}
    for C in C_grid:
        aucs, scores = [], []
        for folds in fold_sets:
            s = oof_scores(X, y, C, folds, estimator)
            scores.append(s)
            aucs.append(auc(y, s))
        curve[C] = (float(np.mean(aucs)),
                    float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0)
        scores_at[C] = scores

    best_C = max(curve, key=lambda c: curve[c][0])
    mean, sd = curve[best_C]
    return {"best_C": best_C, "auc": mean, "auc_sd": sd,
            "curve": {f"{c:g}": v[0] for c, v in curve.items()}}, scores_at[best_C]


def val_fit_auc(Xv, yv, Xt, yt, fold_sets, C_grid: Sequence[float] = C_GRID,
                estimator=pipeline) -> Tuple[Dict, np.ndarray]:
    """The Pillar-0 probe (METHOD D4, decided 2026-11-11): C chosen on val, fit on val,
    scored once on test.

    1. **Choose C on val only.** `fold_sets` are stratified folds over the VAL labels
       (`folds_for(yv, 5, 5, seed)`: 5 folds x 5 repeats, built once per condition by the
       caller and shared by every cell). For each C, the probe is fit on each training fold
       and scored on its held-out fold; the score of that C is the MEAN of the per-fold
       AUROCs over all 25 held-out folds (per-fold AUROC, not one pooled out-of-fold
       AUROC). C is the grid value with the highest mean; a tie goes to the first value in
       `C_grid` order. No 1-SE rule.
    2. **Refit on all of val** with that C.
    3. **Score test once.** That test AUROC is the estimator. Test labels enter nothing but
       this last AUROC, so the test set chooses nothing, not even inside a fold.

    `-1` labels are the caller's to mask, on val and on test separately. `estimator` is
    `pipeline` for the headline probe and `unscaled` for the PCA-truncated probes (D7).

    Returns `(result, test_scores)`: `result` holds `best_C`, `auc` (the test AUROC),
    `cv_auc` (the val-CV mean AUROC at `best_C`) and `curve` (the val-CV mean per C, keyed
    `f"{C:g}"`); `test_scores` are the refit probe's decision values on the test rows.
    """
    Xv, Xt = np.asarray(Xv), np.asarray(Xt)
    yv, yt = np.asarray(yv), np.asarray(yt)
    means = []
    for C in C_grid:
        per_fold = [auc(yv[te], estimator(C).fit(Xv[tr], yv[tr]).decision_function(Xv[te]))
                    for folds in fold_sets for tr, te in folds]
        if not np.all(np.isfinite(per_fold)):
            raise ValueError("a held-out val fold holds a single class, so its AUROC is "
                             "undefined; the condition has too few val positives or "
                             "negatives for the fold count")
        means.append(float(np.mean(per_fold)))
    best = int(np.argmax(means))                  # first maximum: ties go to C_grid order
    best_C = C_grid[best]
    scores = estimator(best_C).fit(Xv, yv).decision_function(Xt)
    return ({"best_C": best_C, "auc": auc(yt, scores), "cv_auc": means[best],
             "curve": {f"{c:g}": m for c, m in zip(C_grid, means)}}, scores)


def nested_accuracy(X, y, fold_sets, inner_folds: int, seed: int) -> Tuple[float, float]:
    """Top-1 accuracy of a multinomial linear probe, `C` chosen by inner-fold CV.

    The binary `nested_auc` above is the right endpoint for the CT tables, where classes are
    rare, wildly imbalanced and partly unlabelled. STL-10 is none of those: exactly balanced,
    fully labelled, ten mutually exclusive natural-image classes, and top-1 accuracy is the
    metric it is reported with.

    Same estimator as the binary path -- scaler inside the pipeline, lbfgs to the global
    optimum of a convex objective, `C` never chosen on the fold it is scored on -- so the
    two endpoints differ only in the metric, not in how the probe is fitted.
    """
    accs = []
    for i, folds in enumerate(fold_sets):
        pred = np.zeros(len(y), dtype=int)
        for tr, te in folds:
            k = int(min(inner_folds, np.bincount(y[tr]).min()))
            if k < 2:
                C = C_GRID[len(C_GRID) // 2]
            else:
                inner = list(StratifiedKFold(k, shuffle=True,
                                             random_state=seed + i).split(X[tr], y[tr]))
                means = [np.mean([(pipeline(c).fit(X[tr][a], y[tr][a]).predict(X[tr][b])
                                   == y[tr][b]).mean() for a, b in inner])
                         for c in C_GRID]
                C = C_GRID[int(np.argmax(means))]
            pred[te] = pipeline(C).fit(X[tr], y[tr]).predict(X[te])
        accs.append(float((pred == y).mean()))
    return float(np.mean(accs)), float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0

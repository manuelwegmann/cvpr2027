"""The Pillar-0 probe (METHOD D4, decided 2026-11-11): C on val, fit on val, scored on test.

`probing.val_fit_auc` is the one place the estimator lives. What would make it plausible
and wrong, and is pinned here:

  * C chosen with the test set's help (a test fold, a test score, a pooled test curve):
    then the test features or labels could move `best_C`. They must not; val must;
  * the final probe fit on a training fold instead of on all of val;
  * test labels reaching any fit;
  * C chosen on a pooled out-of-fold AUROC instead of the mean of the 25 per-fold
    AUROCs, or a tie broken by anything but C_GRID order.
"""

import numpy as np
import pytest

from rsqr_eval import probing
from rsqr_eval.probing import C_GRID, folds_for, val_fit_auc


def _data(n=160, d=6, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([1, 0] * (n // 2))
    X = rng.normal(size=(n, d))
    X[:, 0] += signal * y
    return X, y


def _reference_curve(Xv, yv, folds, C_grid=C_GRID):
    """The val-CV score of each C written out longhand: mean per-fold AUROC."""
    return [np.mean([probing.auc(yv[te], probing.pipeline(C).fit(Xv[tr], yv[tr])
                                 .decision_function(Xv[te]))
                     for fs in folds for tr, te in fs]) for C in C_grid]


# ── (a) C is chosen on val only ──────────────────────────────────────────────

def test_c_is_the_argmax_of_the_val_curve_and_nothing_on_test_moves_it():
    """A strong signal planted ONLY in test, or test labels permuted, changes the test AUROC
    and leaves best_C and the val curve bit-for-bit unchanged. A C chosen with any test
    information would move."""
    Xv, yv = _data(signal=0.4, seed=1)                  # weak on val
    Xt, yt = _data(signal=0.4, seed=2)
    folds = folds_for(yv, 5, 5, 0)
    res, _ = val_fit_auc(Xv, yv, Xt, yt, folds)
    ref = _reference_curve(Xv, yv, folds)
    assert list(res["curve"].values()) == pytest.approx(ref, abs=1e-12)
    assert res["best_C"] == C_GRID[int(np.argmax(ref))]
    assert res["cv_auc"] == pytest.approx(max(ref), abs=1e-12)

    Xs, ys = _data(signal=6.0, seed=2)                  # planted only in test
    strong, _ = val_fit_auc(Xv, yv, Xs, ys, folds)
    permuted, _ = val_fit_auc(Xv, yv, Xt, np.random.default_rng(3).permutation(yt), folds)
    for other in (strong, permuted):
        assert other["best_C"] == res["best_C"]
        assert other["cv_auc"] == res["cv_auc"]
        assert other["curve"] == res["curve"]
    assert strong["auc"] > res["auc"] + 0.1
    assert permuted["auc"] != res["auc"]


def test_the_val_labels_do_move_the_choice():
    """The other direction: C follows val. With val labels permuted (no signal left to
    fit) the curve changes, and so does the chosen C on this fixture."""
    Xv, yv = _data(signal=1.5, seed=4)
    Xt, yt = _data(signal=1.5, seed=5)
    folds = folds_for(yv, 5, 5, 0)
    res, _ = val_fit_auc(Xv, yv, Xt, yt, folds)
    yp = np.random.default_rng(0).permutation(yv)
    perm, _ = val_fit_auc(Xv, yp, Xt, yt, folds_for(yp, 5, 5, 0))
    assert perm["curve"] != res["curve"]
    assert perm["best_C"] != res["best_C"]
    assert perm["cv_auc"] < res["cv_auc"] - 0.1


# ── (b) refit on ALL of val, (c) scored on test only ─────────────────────────

class _Recorder:
    """`probing.pipeline` that records every fit's rows and labels."""

    def __init__(self):
        self.fits = []

    def __call__(self, C):
        rec, est = self, probing.pipeline(C)

        class Wrapped:
            def fit(self, X, y):
                rec.fits.append((C, np.array(X, copy=True), np.array(y, copy=True)))
                est.fit(X, y)
                return self

            def decision_function(self, X):
                return est.decision_function(X)
        return Wrapped()


def test_the_final_probe_is_refit_on_all_of_val_and_scores_test():
    Xv, yv = _data(seed=6)
    Xt, yt = _data(n=100, seed=7)
    folds = folds_for(yv, 5, 5, 0)
    rec = _Recorder()
    res, scores = val_fit_auc(Xv, yv, Xt, yt, folds, estimator=rec)
    assert len(rec.fits) == len(C_GRID) * 25 + 1          # 25 CV fits per C, one refit
    C, X, y = rec.fits[-1]
    assert C == res["best_C"]
    assert np.array_equal(X, Xv) and np.array_equal(y, yv)    # ALL of val, in order
    for _, X, _ in rec.fits[:-1]:
        assert len(X) < len(Xv)                               # every other fit is a fold
    want = probing.pipeline(res["best_C"]).fit(Xv, yv).decision_function(Xt)
    assert np.array_equal(scores, want) and len(scores) == len(yt)
    assert res["auc"] == probing.auc(yt, scores)


def test_no_test_row_or_label_reaches_any_fit():
    Xv, yv = _data(seed=8)
    Xt, yt = _data(n=100, seed=9)
    Xt = Xt + 1000.0                                      # test rows are recognisable
    rec = _Recorder()
    val_fit_auc(Xv, yv, Xt, yt, folds_for(yv, 5, 5, 0), estimator=rec)
    val_rows = {r.tobytes() for r in Xv}
    for _, X, y in rec.fits:
        assert {r.tobytes() for r in X} <= val_rows
        assert (np.abs(X) < 500).all()


# ── (e) the mean over the 25 folds, ties in C_GRID order ─────────────────────

def _fake(behaviour):
    """An estimator family whose decision values are scripted per C: column 0 of X is the
    label, column 1 a fold-identifying offset."""
    class Est:
        def __init__(self, C):
            self.C = C

        def fit(self, X, y):
            return self

        def decision_function(self, X):
            return behaviour(self.C, X)
    return Est


def test_c_is_scored_by_the_mean_of_per_fold_aurocs_not_a_pooled_auroc():
    """C = 1.0 ranks every held-out fold perfectly but shifts each fold by its own constant,
    so its POOLED out-of-fold AUROC is poor; C = 1e-2 is a steady 0.75 in every fold. The
    mean of per-fold AUROCs (D4) picks 1.0; a pooled curve would pick 1e-2."""
    n = 200
    y = np.array([1, 0] * (n // 2))
    rng = np.random.default_rng(0)
    X = np.column_stack([y, rng.normal(size=n), np.arange(n)])
    noise = rng.normal(size=n)

    def behaviour(C, Xf):
        lab, ids = Xf[:, 0], Xf[:, 2].astype(int)
        if C == 1.0:
            return lab + 50.0 * np.sin(ids.min())         # perfect within, shifted per fold
        if C == 1e-2:
            return lab * 0.95 + noise[ids]
        return noise[ids]                                 # chance

    folds = folds_for(y, 5, 5, 0)
    res, _ = val_fit_auc(X, y, X, y, folds, estimator=_fake(behaviour))
    assert res["best_C"] == 1.0 and res["cv_auc"] == pytest.approx(1.0)
    pooled = {}
    for C in (1.0, 1e-2):
        aucs = []
        for fs in folds:
            s = np.zeros(n)
            for tr, te in fs:
                s[te] = behaviour(C, X[te])
            aucs.append(probing.auc(y, s))
        pooled[C] = np.mean(aucs)
    assert pooled[1e-2] > pooled[1.0]                     # pooled would have chosen 1e-2


def test_a_tie_goes_to_the_first_value_in_grid_order():
    """Two C values tie at the top: the one listed first in the grid wins, whatever its
    size. No 1-SE rule: a strictly better C is never passed over for a simpler one."""
    n = 100
    y = np.array([1, 0] * (n // 2))
    X = np.column_stack([y, np.random.default_rng(1).normal(size=n)])

    def behaviour(C, Xf):
        return Xf[:, 0] if C in (1e-2, 10.0) else Xf[:, 1]

    folds = folds_for(y, 5, 5, 0)
    res, _ = val_fit_auc(X, y, X, y, folds, estimator=_fake(behaviour))
    assert res["best_C"] == 1e-2                          # first of the two in C_GRID
    rev, _ = val_fit_auc(X, y, X, y, folds, C_grid=C_GRID[::-1], estimator=_fake(behaviour))
    assert rev["best_C"] == 10.0                          # first of the two, reversed grid

    def slightly(C, Xf):                                  # 1e4 better by a hair: it wins
        return Xf[:, 0] + (0.0 if C == 1e4 else 0.3 * Xf[:, 1])
    res, _ = val_fit_auc(X, y, X, y, folds, estimator=_fake(slightly))
    assert res["best_C"] == 1e4


def test_a_single_class_val_fold_is_an_error_not_a_nan():
    y = np.array([1] * 3 + [0] * 30)
    X = np.random.default_rng(0).normal(size=(len(y), 3))
    folds = [[(np.arange(3, 33), np.arange(0, 3)), (np.arange(0, 30), np.arange(30, 33))]]
    with pytest.raises(ValueError, match="single class"):
        val_fit_auc(X, y, X, y, folds, estimator=_fake(lambda C, Xf: Xf[:, 0]))

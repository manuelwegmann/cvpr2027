"""The shared rank-sweep machinery (`_probe_rank`): does the curve mean what it claims.

Three properties carry the whole reading of the figures, and each is cheap to plant:

  * the k=D endpoint must reproduce an unrotated probe, which is what stops the far end of
    the curve being an artifact of the estimator rather than a statement about rank;
  * neither row may go through a scaler -- projections and the anchor (on the unprojected
    features) both use the unscaled probe (METHOD D7, question 6), so k=D is exactly a
    rotation of the anchor;
  * the twin axes are pinned to their full ranges, so the gap between the curves is not
    an authored quantity.

What retention is measured against is the grid stage's business and is tested there
(`tests/test_probe_rank_grid.py`).

The first failed in development. Standardizing PC coordinates whitens them, and the sweep
read 0.543 at k=1152 against 0.800 unrotated on real Pillar-0 features -- a clean-looking
collapse produced entirely by the scaler.
"""

import numpy as np
import pandas as pd
import pytest

from rsqr_eval import probing, spectrum
from rsqr_eval._probe_rank import (AUROC_LEFT, AUROC_RIGHT, PCA, RAW, cumulative_variance,
                                   parse_ks, pin_rate, probe_curve, twin_axes)
from rsqr_eval.probe_rank_grid import sweep_grid


def planted(n=600, d=60, rank=3, noise=0.4, seed=0, sample=None):
    """Features whose label depends only on the leading `rank` directions.

    The signal sits in the high-variance block and the rest is noise at a smaller scale, so
    the PCA basis orders the informative directions first. `noise` sets the width of the
    spectrum, which is what decides whether whitening the tail is harmless or fatal.
    `sample` draws other scans from the same structure (the val side of the same model).
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    if sample is None:
        latent = rng.standard_normal((n, d))
        latent[:, :rank] *= 6.0
        latent[:, rank:] *= noise
        y = (latent[:, :rank] @ rng.standard_normal(rank) > 0).astype(int)
        return latent @ Q.T, y
    # The same label direction as the `sample=None` draw (the draw after Q and the
    # latents), applied to latents drawn from `sample`.
    ref = np.random.default_rng(seed)
    ref.standard_normal((d, d)), ref.standard_normal((n, d))
    w = ref.standard_normal(rank)
    latent = np.random.default_rng(sample).standard_normal((n, d))
    latent[:, :rank] *= 6.0
    latent[:, rank:] *= noise
    return latent @ Q.T, (latent[:, :rank] @ w > 0).astype(int)


def teacher_only(X, labels, names):
    """A features payload holding one teacher/fp cell, as `sweep_grid` reads it."""
    return {"labels": labels, "label_names": np.array(names),
            "feat_teacher__fp": X}


TEACHER_FP = [dict(model="teacher", config="fp", scheme="fp", key="feat_teacher__fp")]


# ── the endpoint identity ──────────────────────────────────────────────────

def test_full_rank_projection_matches_unrotated_probe():
    """L2 logistic regression is invariant under an orthogonal map, so with no scaler on
    the components k=D must reproduce the probe on the unrotated (centred) features."""
    X, y = planted()
    folds = probing.folds_for(y, 5, 1, 0)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)

    rotated, _ = probing.evaluate_cell(Xc @ Vt.T, y, folds, estimator=probing.unscaled)
    plain, _ = probing.evaluate_cell(Xc, y, folds, estimator=probing.unscaled)
    assert rotated["auc"] == pytest.approx(plain["auc"], abs=5e-3)


def test_whitening_the_tail_is_what_breaks_the_endpoint():
    """The failure this module exists to avoid, planted rather than asserted in prose.

    Reproduced in the regime that produced it: more dimensions than labelled rows, so the
    trailing components carry ~0 variance and a scaler divides by it. That is exactly
    `cardiomegaly` (201 labelled scans, D=1152), and the planted number lands where the real
    one did -- 0.542 here against 0.543 measured on Pillar-0. In a narrow spectrum the same
    comparison costs under 0.01, which is why this specifies the shape rather than calling
    the pipeline wrong in general.
    """
    X, y = planted(n=300, d=600, noise=0.02)
    folds = probing.folds_for(y, 5, 1, 0)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    P = Xc @ Vt.T

    unscaled, _ = probing.evaluate_cell(P, y, folds, estimator=probing.unscaled)
    whitened, _ = probing.evaluate_cell(P, y, folds, estimator=probing.pipeline)
    assert unscaled["auc"] > whitened["auc"] + 0.20


# ── the two estimators, and that they are not swapped ──────────────────────

def test_both_rows_use_the_unscaled_probe():
    """On features whose per-dimension scales differ wildly the unscaled and the
    standardising estimator genuinely disagree, so this pins that the anchor is the
    unscaled one (D7, question 6) and the projections too."""
    rng = np.random.default_rng(3)
    X, y = planted(n=400, d=40)
    X = X * rng.uniform(0.01, 100.0, size=X.shape[1])       # wreck the per-dim scales
    D = X.shape[1]
    folds = probing.folds_for(y, 5, 1, 0)
    Vt, eigenvalues = spectrum.reference_basis(X)
    P = spectrum.project(X, Vt)

    df = pd.DataFrame(probe_curve(P, X, y, folds, [D], cumulative_variance(eigenvalues),
                                  {"condition": "planted"}, 1))

    want_raw, _ = probing.evaluate_cell(X, y, folds, estimator=probing.unscaled)
    got_raw = df[df.probe == RAW].auc.iloc[0]
    assert got_raw == pytest.approx(want_raw["auc"], abs=1e-12)
    scaled, _ = probing.evaluate_cell(X, y, folds, estimator=probing.pipeline)
    assert scaled["auc"] != pytest.approx(want_raw["auc"], abs=1e-6)   # non-vacuous

    want_pca, _ = probing.evaluate_cell(P, y, folds, estimator=probing.unscaled)
    got_pca = df[(df.probe == PCA) & (df.k == D)].auc.iloc[0]
    assert got_pca == pytest.approx(want_pca["auc"], abs=1e-12)


def test_fold_seeds_match_the_analyze_stage_scheme():
    """`seed + 1000 * condition_index` on the VAL labels is what makes these numbers
    pairable with probe_results.csv (METHOD D4: C by CV inside val), and nothing else in the
    tree tests that contract."""
    X, y = planted(n=400, d=40)
    Xv, yv = planted(n=400, d=40, sample=50)
    # Two conditions; the one under test sits at index 1, so a plain `seed` would be wrong.
    labels = np.column_stack([1 - y, y]).astype(np.float32)
    labels_v = np.column_stack([1 - yv, yv]).astype(np.float32)
    names = ["other", "planted"]

    df, _ = sweep_grid(teacher_only(X, labels, names), teacher_only(Xv, labels_v, names),
                       TEACHER_FP, ["planted"], [10],
                       teacher="teacher", folds=5, repeats=1, seed=7, n_jobs=1)
    got = df[df.probe == PCA].iloc[0]

    right = probing.folds_for(yv, 5, 1, 7 + 1000 * 1)
    wrong = probing.folds_for(yv, 5, 1, 7)
    # Non-vacuous: the two partitions really are different.
    assert not np.array_equal(right[0][0][1], wrong[0][0][1])

    Vt, _ = spectrum.reference_basis(X)                   # basis from the TEST features
    P, Pv = spectrum.project(X, Vt)[:, :10], spectrum.project(Xv, Vt)[:, :10]
    want, _ = probing.val_fit_auc(Pv, yv, P, y, right, estimator=probing.unscaled)
    assert (got.auc, got.cv_auc) == pytest.approx((want["auc"], want["cv_auc"]), abs=1e-12)
    curve = [got[f"cv_auc_C{c}"] for c in want["curve"]]
    assert curve == pytest.approx(list(want["curve"].values()), abs=1e-12)
    other, _ = probing.val_fit_auc(Pv, yv, P, y, wrong, estimator=probing.unscaled)
    assert curve != pytest.approx(list(other["curve"].values()), abs=1e-12)  # non-vacuous


# ── the shape of the curve ─────────────────────────────────────────────────

def test_sweep_recovers_the_planted_rank():
    """AUROC must climb to the planted rank and saturate there, through the module."""
    rank = 3
    X, y = planted(rank=rank)
    Xv, yv = planted(rank=rank, sample=50)
    names = ["planted"]
    D = X.shape[1]

    df, _ = sweep_grid(teacher_only(X, y.astype(np.float32).reshape(-1, 1), names),
                       teacher_only(Xv, yv.astype(np.float32).reshape(-1, 1), names),
                       TEACHER_FP, names, [1, rank, D],
                       teacher="teacher", folds=5, repeats=1, seed=0, n_jobs=1)
    auc = df[df.probe == PCA].set_index("k").auc
    assert auc[1] < auc[rank]
    assert auc[rank] >= 0.95 * auc[D]


# ── diagnostics ────────────────────────────────────────────────────────────

def test_pin_rate_sums_both_ends():
    """The recorded bug (CT-CLIP-era protocol §8): testing each endpoint separately against the
    threshold let a 22% pin rate print nothing."""
    lo, hi, mid = probing.C_GRID[0], probing.C_GRID[-1], 1.0
    picks = [lo, lo, hi, hi, mid, mid, mid, mid, mid, mid]
    df = pd.DataFrame([dict(best_C=c) for c in picks])
    assert pin_rate(df) == pytest.approx(0.4)          # 0.2 + 0.2, not max(0.2, 0.2)


# ── helpers ────────────────────────────────────────────────────────────────

def test_parse_ks_expands_full_and_rejects_out_of_range():
    assert parse_ks("5, 20 , full", 100) == [5, 20, 100]
    assert parse_ks("20,5,20", 100) == [5, 20]         # sorted and de-duplicated
    with pytest.raises(SystemExit):
        parse_ks("5,200", 100)
    with pytest.raises(SystemExit):
        parse_ks("0", 100)


def test_cumulative_variance_is_a_normalised_running_sum():
    cv = cumulative_variance(np.array([4.0, 3.0, 2.0, 1.0]))
    assert cv[0] == pytest.approx(0.4)
    assert cv[-1] == pytest.approx(1.0)
    assert np.all(np.diff(cv) >= 0)


# ── the twin axes ──────────────────────────────────────────────────────────

@pytest.fixture
def twin():
    """A twin panel on the AUROC ranges, closed afterwards."""
    fig, ax, ax2, x = twin_axes("t", "y", [5, 10, 1152], left=AUROC_LEFT, right=AUROC_RIGHT)
    yield fig, ax, ax2, x
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_twin_axis_limits_are_fixed_not_fitted(twin):
    """Both axes span their full attainable range before any data is drawn, so the gap
    between the curves is not an authored quantity; and one grid serves both."""
    _, ax, ax2, _ = twin
    ax.plot([5, 10, 1152], [0.51, 0.52, 0.53])               # a narrow series
    assert ax.get_ylim() == pytest.approx((0.5, 1.0))
    assert ax2.get_ylim() == pytest.approx((0.0, 1.0))
    assert len(ax.get_yticks()) == len(ax2.get_yticks())


def test_x_axis_is_log_with_ticks_at_the_actual_ks(twin):
    _, ax, _, x = twin
    assert ax.get_xscale() == "log"
    assert list(ax.get_xticks()) == [5.0, 10.0, 1152.0]
    assert list(x) == [5.0, 10.0, 1152.0]

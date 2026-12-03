"""The rank-sweep machinery (`_probe_rank`): does the curve mean what it claims.

  * the k=D endpoint must reproduce an unrotated probe, which is what stops the far end of
    the curve being an artifact of the estimator rather than a statement about rank;
  * neither row may go through a scaler -- projections and the anchor (on the unprojected
    features) both use the unscaled probe, so k=D is exactly a rotation of the anchor.

The first failed in development. Standardizing PC coordinates whitens them, and the sweep
read 0.543 at k=1152 against 0.800 unrotated on real Pillar-0 features -- a clean-looking
collapse produced entirely by the scaler.
"""

import numpy as np
import pandas as pd
import pytest

from rsqr_eval import probing, spectrum
from rsqr_eval._probe_rank import (PCA, RAW, cumulative_variance, parse_ks, pin_rate,
                                   probe_curve)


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

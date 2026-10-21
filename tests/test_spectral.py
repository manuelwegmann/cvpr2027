"""Tests for the spectral feature-agreement metrics in rsqr_eval.extract.

These are validated against the closed-form values the definitions force (a flat
spectrum of k directions must give exactly k, a rank-1 matrix must give 1) and against
the ordering the Renyi family guarantees, not against a stored expected number.
"""

import numpy as np
import pytest

from rsqr_eval.extract import (_centred, effective_rank, rankme, rankme_centred)


def _flat(n, d, k, seed=0):
    """n x d matrix whose centred spectrum has exactly k equal nonzero directions."""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(d, k)))[0]          # d x k orthonormal
    # Include the ones-vector in the QR and drop it, so the k kept columns are orthogonal
    # to it -- i.e. already zero-mean, which makes centring a no-op and the spectrum
    # exactly flat. Orthonormalising without this leaves centring to perturb it.
    q = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, k))]))[0]
    return (q[:, 1:k + 1] * np.sqrt(n)) @ basis.T


@pytest.mark.parametrize("k", [1, 2, 5, 17])
def test_both_measures_give_k_on_a_flat_spectrum(k):
    """alpha is irrelevant when the spectrum is flat: every Renyi order returns k."""
    X = _flat(200, 64, k)
    assert effective_rank(X) == pytest.approx(k, rel=1e-6)
    assert rankme_centred(X) == pytest.approx(k, rel=1e-3)


def test_collapse_reads_as_one():
    """A representation carrying no scan-to-scan variance must not look high-rank."""
    X = np.tile(np.linspace(0, 1, 32), (500, 1))              # every row identical
    assert rankme(X) == pytest.approx(1.0, abs=1e-3)
    assert effective_rank(X + 1e-12) < 2.0


def test_rankme_exceeds_participation_ratio_on_a_decaying_spectrum():
    """alpha=1 credits the small-eigenvalue tail that alpha=2 discounts."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 64)) * (np.arange(1, 65) ** -1.0)   # power-law spectrum
    assert rankme_centred(X) > effective_rank(X)


def test_all_measures_are_scale_invariant():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 32))
    for fn in (effective_rank, rankme, rankme_centred):
        assert fn(X * 1e4) == pytest.approx(fn(X), rel=1e-6)


def test_centring_is_what_separates_rankme_from_rankme_centred():
    """On data with a large shared mean, the uncentred number is dominated by it."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 32)) * 0.01 + np.full(32, 5.0)   # tiny spread, big mean
    assert rankme(X) < 1.5                     # one direction: the mean
    assert rankme_centred(X) > 20              # the actual variation is near-isotropic
    assert rankme_centred(X) == pytest.approx(rankme(_centred(X)), rel=1e-9)


def test_matches_published_rankme_formula():
    """Independent re-derivation of exp(H) over sigma / ||sigma||_1, as published."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 20))
    s = np.linalg.svd(X, compute_uv=False)
    p = s / s.sum() + 1e-7
    assert rankme(X) == pytest.approx(float(np.exp(-(p * np.log(p)).sum())), rel=1e-12)

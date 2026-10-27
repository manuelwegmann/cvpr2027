"""Tests for the spectral feature-agreement metric in rsqr_eval.extract.

These are validated against the closed-form values the definition forces (a flat
spectrum of k directions must give exactly k, a matrix with no scan-to-scan variance
must not read high-rank), not against a stored expected number.
"""

import numpy as np
import pytest

from rsqr_eval.extract import effective_rank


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
def test_effective_rank_gives_k_on_a_flat_spectrum(k):
    X = _flat(200, 64, k)
    assert effective_rank(X) == pytest.approx(k, rel=1e-6)


def test_effective_rank_is_the_participation_ratio():
    """(sum s^2)^2 / sum s^4 on a non-flat spectrum. A flat one reads k for every Renyi
    order, so only an uneven spectrum pins alpha=2 and the squaring of s."""
    rng = np.random.default_rng(2)
    n, d = 200, 16
    s = np.linspace(1.0, 10.0, d)
    q = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, d))]))[0][:, 1:]
    v = np.linalg.qr(rng.normal(size=(d, d)))[0]
    X = (q * s) @ v.T                       # zero-mean columns, singular values exactly s
    lam = s ** 2
    assert effective_rank(X) == pytest.approx(lam.sum() ** 2 / (lam ** 2).sum(), rel=1e-9)


def test_effective_rank_ignores_the_shared_mean():
    """A large common offset is one direction to an uncentred spectrum (it would read ~1);
    centred, the near-isotropic scan-to-scan variation is what gets counted."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 32)) * 0.01 + 5.0
    assert effective_rank(X) > 20


def test_collapse_does_not_read_high_rank():
    """A representation carrying no scan-to-scan variance must not look high-rank."""
    X = np.tile(np.linspace(0, 1, 32), (500, 1))              # every row identical
    assert effective_rank(X + 1e-12) < 2.0


def test_effective_rank_is_scale_invariant():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 32))
    assert effective_rank(X * 1e4) == pytest.approx(effective_rank(X), rel=1e-6)

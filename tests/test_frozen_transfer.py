"""Guards for `spectrum.summarize`, the rho@k helper behind the geometry endpoint.

Variance share along the reference's leading directions rises when isotropic noise is added,
so a cell can look MORE concentrated on the teacher's axes while it has stopped tracking the
teacher scan-for-scan. That is planted here explicitly, because the wrong reading is the
intuitive one.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import spectrum
from rsqr_eval.spectrum import Cell


# ── spectrum.summarize: share rises under noise, rho does not ────────────────

def _summary_for(X_ref, X_cell):
    """Run the real projection/correlation path over two cells and return the cell's row."""
    ref = Cell("teacher", "fp", "fp", "k_ref")
    cell = Cell("cell", "w4a4", "ptq_best", "k_cell")
    V, _ = spectrum.reference_basis(X_ref)
    P = {ref: spectrum.project(X_ref, V), cell: spectrum.project(X_cell, V)}
    lam = {c: P[c].var(0) for c in (ref, cell)}
    res = {"lambda": lam,
           "r": {"teacher": {}, "own": {}},
           "rho": {"teacher": {c: spectrum.correlate(P[ref], P[c]) for c in (ref, cell)},
                   "own": {}}}
    rows = spectrum.summarize([ref, cell], res, ks=(1, 10))
    return rows[1]


def test_share_rises_under_isotropic_noise_while_rho_falls():
    """The exact wrong reading this summary is built to prevent.

    Adding isotropic noise destroys the per-scan correspondence with the reference, but it
    also inflates variance in the leading directions, so `share` goes UP. Anyone reading
    share alone concludes the representation was preserved. `rho` is the number that says
    otherwise, which is why the two are written and printed adjacent.
    """
    rng = np.random.default_rng(0)
    # A steep spectrum, so the leading directions genuinely dominate the reference.
    X = rng.normal(size=(400, 32)) * (np.arange(1, 33) ** -1.5)
    noisy = X + rng.normal(size=X.shape) * X.std() * 6.0

    clean = _summary_for(X, X)
    dirty = _summary_for(X, noisy)

    assert clean["rho_teacher_at_10"] == pytest.approx(1.0, abs=1e-9)
    assert dirty["rho_teacher_at_10"] < 0.5              # correspondence is gone
    assert dirty["share_at_10"] < clean["share_at_10"]   # ...and share alone says "spread"


def test_share_is_scale_free_but_total_var_is_not():
    """`share` is what makes cells comparable when the backbone does not l2-norm."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 16)) * (np.arange(1, 17) ** -1.0)

    base = _summary_for(X, X)
    scaled = _summary_for(X, X * 20.0)

    assert scaled["share_at_10"] == pytest.approx(base["share_at_10"], rel=1e-9)
    assert scaled["rho_teacher_at_10"] == pytest.approx(1.0, abs=1e-9)
    assert scaled["total_var"] == pytest.approx(base["total_var"] * 400.0, rel=1e-9)


def test_summarize_keeps_the_sign_of_rho():
    """An anti-aligned cell must read negative, not be hidden behind an absolute value."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 16)) * (np.arange(1, 17) ** -1.0)
    flipped = _summary_for(X, -X)
    assert flipped["rho_teacher_at_10"] == pytest.approx(-1.0, abs=1e-9)

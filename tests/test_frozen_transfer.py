"""Guards for the frozen-basis transfer stages (`embed_cls`, `spectrum.summarize`).

Both stages exist to measure "did the geometry move", and both have a confound that would
produce a plausible-looking table pointing the wrong way:

  * a strictly-frozen multiclass head charges a cell for its overall feature SCALE, which is
    not geometry — so a student whose features are simply larger looks damaged at full
    precision, before quantization is involved;
  * variance share along the reference's leading directions rises when isotropic noise is
    added, so a cell can look MORE concentrated on the teacher's axes while it has stopped
    tracking the teacher scan-for-scan.

Each is planted here explicitly, because in both cases the wrong reading is the intuitive
one.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import embed_cls, probing, spectrum
from rsqr_eval.spectrum import Cell


def _classes(n=600, d=24, k=6, seed=0, sep=2.5):
    """Balanced k-class features with a genuine linear class structure."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(k), n // k)
    centres = rng.normal(size=(k, d)) * sep
    return centres[y] + rng.normal(size=(n, d)), y


# ── embed_cls: the scale confound the two readings exist to separate ──────────

REPARAM = {
    # name: (transform, does `strict` survive it?). Every one of these is an invertible
    # per-dimension affine map, so the class geometry is IDENTICAL in all of them and
    # `rescaled` must read the reference's own accuracy throughout.
    "global_x20": (lambda X, d, rng: X * 20.0, True),
    "global_x0.05": (lambda X, d, rng: X * 0.05, False),
    "mean_shift": (lambda X, d, rng: X + 50.0, False),
    "per_dim_scale": (lambda X, d, rng: X * np.exp(rng.normal(size=d) * 2.0), False),
    "per_dim_affine": (lambda X, d, rng: X * np.exp(rng.normal(size=d) * 2.0)
                       + rng.normal(size=d) * 30, False),
}


@pytest.mark.parametrize("name", list(REPARAM))
def test_rescaled_frozen_head_is_immune_to_reparameterization(name):
    """Geometry-preserving reparameterizations must not move the PRIMARY number.

    `strict` is a different matter, and the pattern is not the intuitive one: a head is
    transferred with the reference's mean and std, so a cell with a different mean or a
    different per-dimension scale gets a per-class constant added to its logits. Amplifying
    the features swamps that constant and `strict` survives; shrinking them, shifting the
    mean, or rescaling anisotropically lets it dominate and `strict` collapses. "Large row
    norms break the frozen head" is therefore wrong as stated — the direction matters — and
    this parametrization pins the actual pattern so the docstring cannot drift from it.
    """
    transform, strict_survives = REPARAM[name]
    X, y = _classes()
    rng = np.random.default_rng(3)
    folds = probing.folds_for(y, 3, 1, 0)[0]
    cells = {("teacher", "fp"): X, ("cell", "fp"): transform(X, X.shape[1], rng)}

    res, _ = embed_cls.transfer(cells, X, y, folds, inner_folds=2, seed=0)
    ref_strict, _, ref_resc, _ = res[("teacher", "fp")]
    strict, _, resc, _ = res[("cell", "fp")]

    assert ref_strict == pytest.approx(ref_resc, abs=1e-9)   # reference: same by definition
    assert resc == pytest.approx(ref_resc, abs=1e-9)         # rescaled sees pure geometry
    if strict_survives:
        assert strict == pytest.approx(ref_strict, abs=1e-9)
    else:
        assert strict < ref_strict - 0.1


def test_frozen_head_collapses_on_a_rotation_but_refit_would_not():
    """The floor that makes a frozen collapse readable.

    A random rotation preserves every distance and angle exactly, so no information is lost
    — yet the transferred head collapses on it. This is why `frozen` must be read against
    the controls and never against 1/n_classes.

    Note where it lands: **far below chance**, not at it. A transferred head does not guess
    randomly on a rotated basis, it commits to a consistently wrong class, so 1/n_classes is
    not a floor for this statistic the way 0.5 is for AUROC. Anything reading the chance line
    in `frozen_accuracy.png` as a floor is reading it wrong.
    """
    X, y = _classes()
    folds = probing.folds_for(y, 3, 1, 0)[0]
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((X.shape[1], X.shape[1])))

    res, _ = embed_cls.transfer({("t", "fp"): X, ("rot", "fp"): X @ Q}, X, y, folds, 2, 0)
    _, _, ref_resc, _ = res[("t", "fp")]
    _, _, rot_resc, _ = res[("rot", "fp")]

    assert ref_resc > 0.8
    assert rot_resc < 1.0 / len(np.unique(y))        # collapsed, and below chance at that
    # ...while a probe REFIT on the rotated cell recovers the reference exactly.
    assert probing.nested_accuracy(X @ Q, y, [folds], 2, 0)[0] == pytest.approx(
        probing.nested_accuracy(X, y, [folds], 2, 0)[0], abs=0.02)


def test_transfer_never_lets_a_cell_see_its_own_labels():
    """Shuffled labels must land at chance: the rescaling is unsupervised, not a refit."""
    X, y = _classes()
    rng = np.random.default_rng(1)
    folds = probing.folds_for(y, 3, 1, 0)[0]
    shuffled = X[rng.permutation(len(X))]

    res, _ = embed_cls.transfer({("s", "fp"): shuffled}, X, y, folds, 2, 0)
    _, _, resc, _ = res[("s", "fp")]
    assert abs(resc - 1.0 / len(np.unique(y))) < 0.08


def test_pooled_predictions_equal_the_fold_mean():
    """The docstring's claim that the binary pooling trap does not apply here.

    Each argmax is taken inside its own fold with its own head, so the reported mean over
    folds is the pooled out-of-fold accuracy whenever the folds are equal-sized. If this
    ever stops holding, the two numbers stop being interchangeable and the docstring lies.
    """
    X, y = _classes(n=600, k=6)
    folds = probing.folds_for(y, 3, 1, 0)[0]
    assert len({len(te) for _, te in folds}) == 1, "precondition: equal-sized folds"

    res, Cs = embed_cls.transfer({("t", "fp"): X}, X, y, folds, 2, 0)
    _, _, mean_over_folds, _ = res[("t", "fp")]

    pred = np.zeros(len(y), dtype=int)
    for i, (tr, te) in enumerate(folds):
        pipe = probing.pipeline(Cs[i]).fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
    assert (pred == y).mean() == pytest.approx(mean_over_folds, abs=1e-9)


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

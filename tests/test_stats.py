"""Tests for the probe fitting and the statistics built on top of it.

The statistics are validated against scipy/sklearn reference implementations rather than
against themselves, because these are the functions the paper's claims are made with.
"""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from rsqr_eval.probing import auc as _auc, pipeline
from rsqr_eval.stats import (benjamini_hochberg, bootstrap_indices,
                             bootstrap_mean_over_conditions, sign_test, wilcoxon)


# ── AUROC ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("seed", range(5))
def test_auc_matches_sklearn(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 200)
    s = rng.normal(size=200) + y * 0.7
    assert _auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_auc_handles_ties_by_averaging_ranks():
    """Tied scores must not inflate or deflate the estimate; a constant score is 0.5."""
    y = np.array([0, 0, 1, 1])
    assert _auc(y, np.zeros(4)) == pytest.approx(0.5)
    y = np.array([0, 1, 1, 0, 1])
    s = np.array([1.0, 1.0, 2.0, 0.0, 2.0])
    assert _auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_auc_is_nan_for_single_class_rather_than_raising():
    assert np.isnan(_auc(np.ones(10), np.arange(10)))


# ── paired tests ───────────────────────────────────────────────────────────

def test_sign_test_against_known_values():
    # All-positive on n: exact two-sided p = 2/2^n.
    assert sign_test(np.ones(13))["p"] == pytest.approx(2 / 2 ** 13)
    assert sign_test(np.ones(6))["p"] == pytest.approx(2 / 2 ** 6)
    # Even split is maximally unsurprising.
    assert sign_test(np.array([1, 1, -1, -1]))["p"] == pytest.approx(1.0)
    # Zeros are dropped, not counted.
    assert sign_test(np.array([1.0, 0.0, 1.0]))["n"] == 2


def test_sign_test_floor_is_a_design_property():
    """n=15 all-positive cannot beat 6.1e-5 however large the effect is."""
    assert sign_test(np.ones(15))["p"] == pytest.approx(6.1e-5, rel=0.02)


def test_wilcoxon_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for n in (6, 10, 15, 19):
        d = rng.normal(0.3, 1.0, n)
        mine = wilcoxon(d)
        ref = scipy_stats.wilcoxon(d, mode="exact")
        assert mine["W"] == pytest.approx(ref.statistic)
        assert mine["p"] == pytest.approx(ref.pvalue, rel=1e-6)


def test_wilcoxon_large_n_uses_normal_approximation():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    d = rng.normal(0.4, 1.0, 40)
    mine = wilcoxon(d)
    ref = scipy_stats.wilcoxon(d, mode="approx", correction=False)
    assert mine["p"] == pytest.approx(ref.pvalue, rel=0.05)


def test_benjamini_hochberg_matches_scipy():
    scipy_stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    for trial in range(20):
        # A mix of nulls and real effects, so the step-up boundary actually moves.
        p = np.concatenate([rng.uniform(0, 1, 12), rng.uniform(0, 0.01, 4)])
        mine = benjamini_hochberg(p, q=0.05)
        ref = scipy_stats.false_discovery_control(p, method="bh") <= 0.05
        assert list(mine) == list(ref), f"trial {trial}: {p}"


def test_benjamini_hochberg_step_up_pulls_in_earlier_hypotheses():
    """The defining property: a later p-value clearing its threshold rejects everything
    below it, even values that fail their own individual threshold."""
    p = np.array([0.04, 0.04, 0.04])          # only i=3 clears 3*0.05/3 = 0.05
    assert list(benjamini_hochberg(p, q=0.05)) == [True, True, True]
    assert not benjamini_hochberg(np.array([0.5, 0.6, 0.7]), q=0.05).any()


# ── bootstrap ──────────────────────────────────────────────────────────────

def test_bootstrap_is_stratified_so_auroc_is_always_defined():
    y = np.array([1] * 5 + [0] * 95)
    idx = bootstrap_indices(y, n_boot=200, seed=0)
    assert idx.shape == (200, 100)
    for row in idx:
        yy = y[row]
        assert (yy == 1).sum() == 5 and (yy == 0).sum() == 95


def test_bootstrap_indices_are_reproducible():
    y = np.array([1] * 10 + [0] * 10)
    assert np.array_equal(bootstrap_indices(y, 50, seed=3),
                          bootstrap_indices(y, 50, seed=3))


def test_condition_bootstrap_ci_covers_the_truth():
    """A coverage check: nominal 95% intervals should cover the true mean ~95% of the time."""
    rng = np.random.default_rng(0)
    true_mean, covered, trials = 0.05, 0, 300
    for t in range(trials):
        d = rng.normal(true_mean, 0.08, 15)
        _, lo, hi = bootstrap_mean_over_conditions(d, n_boot=800, seed=t)
        covered += lo <= true_mean <= hi
    rate = covered / trials
    assert 0.88 <= rate <= 0.99, f"coverage {rate:.2%} is far from nominal 95%"


def test_condition_bootstrap_ci_excludes_zero_for_a_clear_effect():
    d = np.full(15, 0.09) + np.random.default_rng(0).normal(0, 0.01, 15)
    mean, lo, hi = bootstrap_mean_over_conditions(d)
    assert mean > 0 and lo > 0 and hi > lo


# ── C selection ────────────────────────────────────────────────────────────

def _planted(n=400, dim=64, strength=1.0, seed=0):
    """Features with a known linear signal in the first few dimensions."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, dim))
    X[:, :3] += strength * y[:, None]
    return X, y


def test_swept_C_lands_on_a_grid_value_and_beats_the_grid_ends():
    """The sweep must find an interior optimum on data with real signal; an optimum at a
    grid end means the grid, not the data, is binding."""
    from rsqr_eval.probing import C_GRID, evaluate_cell, folds_for
    X, y = _planted(n=300, strength=1.0)
    res, scores = evaluate_cell(X, y, folds_for(y, 5, 1, 0))
    assert res["best_C"] in C_GRID
    assert res["best_C"] not in (C_GRID[0], C_GRID[-1]), "optimum pinned to a grid end"
    assert len(scores) == 1 and len(scores[0]) == len(y)


def test_nested_auc_is_not_above_the_swept_best():
    """Nested CV never sees the scores it is judged on, so it cannot beat the sweep that
    selects on them. If it does, the sweep is not actually sweeping."""
    from rsqr_eval.probing import evaluate_cell, folds_for, nested_auc
    X, y = _planted(n=300, strength=1.0)
    folds = folds_for(y, 5, 1, 0)
    best, _ = evaluate_cell(X, y, folds)
    nested, _ = nested_auc(X, y, folds, inner_folds=5, seed=0)
    assert nested <= best["auc"] + 1e-9


# ── end-to-end on planted signal ───────────────────────────────────────────

def test_probe_recovers_planted_signal_and_rejects_noise():
    X, y = _planted(strength=1.2)
    est = pipeline(0.01).fit(X, y)
    assert _auc(y, est.decision_function(X)) > 0.85

    rng = np.random.default_rng(0)
    Xn = rng.normal(size=X.shape)
    from sklearn.model_selection import StratifiedKFold
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xn, y):
        s[te] = pipeline(0.01).fit(Xn[tr], y[tr]).decision_function(Xn[te])
    assert 0.35 < _auc(y, s) < 0.65, "pure noise must probe at chance out-of-fold"

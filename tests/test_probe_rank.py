"""The rank sweep: does the curve mean what the module claims it means.

Four properties carry the whole reading of the figures, and each is cheap to plant:

  * the k=D endpoint must reproduce an unrotated probe, which is what stops the far end of
    the curve being an artifact of the estimator rather than a statement about rank;
  * retention must be anchored on a probe of the unprojected features, so a pathological
    endpoint cannot define 100%;
  * the two estimators must not be swapped -- projections unscaled, anchor through the
    published pipeline;
  * the retention figure's two axes must carry one identical scale, so the gap between the
    curves is arithmetic rather than authored.

The first failed in development. Standardizing PC coordinates whitens them, and the sweep
read 0.543 at k=1152 against 0.800 unrotated on real Pillar-0 features -- a clean-looking
collapse produced entirely by the scaler.
"""

import numpy as np
import pandas as pd
import pytest

from rsqr_eval import figures, probing, spectrum
from rsqr_eval.probe_rank import (PCA, RAW, anchor_auc, claim, cumulative_variance,
                                  draw_auroc, draw_retention, endpoint_gap, parse_ks,
                                  pin_rate, standardize, summary, sweep)


def planted(n=600, d=60, rank=3, noise=0.4, seed=0):
    """Features whose label depends only on the leading `rank` directions.

    The signal sits in the high-variance block and the rest is noise at a smaller scale, so
    the PCA basis orders the informative directions first. `noise` sets the width of the
    spectrum, which is what decides whether whitening the tail is harmless or fatal.
    """
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    latent = rng.standard_normal((n, d))
    latent[:, :rank] *= 6.0
    latent[:, rank:] *= noise
    y = (latent[:, :rank] @ rng.standard_normal(rank) > 0).astype(int)
    return latent @ Q.T, y


def one_condition(X, y, name="planted"):
    """`(labels matrix, names)` for a single fully-labelled condition."""
    return y.astype(np.float32).reshape(-1, 1), [name]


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


def test_endpoint_gap_is_small_through_the_module():
    """The runtime correctness check, end to end through `sweep`."""
    X, y = planted(n=400, d=40)
    labels, names = one_condition(X, y)
    df, _ = sweep(X, labels, names, names, [5, 40], folds=5, repeats=1, seed=0, n_jobs=1)
    assert endpoint_gap(df) < 0.01


# ── the two estimators, and that they are not swapped ──────────────────────

def test_projections_are_unscaled_and_the_anchor_is_not():
    """On features whose per-dimension scales differ wildly the two estimators genuinely
    disagree, so this pins which row was produced by which. A swap fails both assertions."""
    rng = np.random.default_rng(3)
    X, y = planted(n=400, d=40)
    X = X * rng.uniform(0.01, 100.0, size=X.shape[1])       # wreck the per-dim scales
    labels, names = one_condition(X, y)
    D = X.shape[1]

    df, _ = sweep(X, labels, names, names, [D], folds=5, repeats=1, seed=0, n_jobs=1)
    folds = probing.folds_for(y, 5, 1, 0)

    want_raw, _ = probing.evaluate_cell(X, y, folds, estimator=probing.pipeline)
    got_raw = df[df.probe == RAW].auc.iloc[0]
    assert got_raw == pytest.approx(want_raw["auc"], abs=1e-12)

    B = standardize(X)
    Vt, _ = spectrum.reference_basis(B)
    want_pca, _ = probing.evaluate_cell(spectrum.project(B, Vt), y, folds,
                                        estimator=probing.unscaled)
    got_pca = df[(df.probe == PCA) & (df.k == D)].auc.iloc[0]
    assert got_pca == pytest.approx(want_pca["auc"], abs=1e-12)


def test_fold_seeds_match_the_analyze_stage_scheme():
    """`seed + 1000 * condition_index` is what makes these numbers pairable with
    probe_results.csv, and nothing else in the tree tests that contract."""
    X, y = planted(n=400, d=40)
    # Two conditions; the one under test sits at index 1, so a plain `seed` would be wrong.
    labels = np.column_stack([1 - y, y]).astype(np.float32)
    names = ["other", "planted"]

    df, _ = sweep(X, labels, names, ["planted"], [10], folds=5, repeats=1, seed=7, n_jobs=1)
    got = df[df.probe == PCA].auc.iloc[0]

    right = probing.folds_for(y, 5, 1, 7 + 1000 * 1)
    wrong = probing.folds_for(y, 5, 1, 7)
    # Non-vacuous: the two partitions really are different.
    assert not np.array_equal(right[0][0][1], wrong[0][0][1])

    B = standardize(X)
    Vt, _ = spectrum.reference_basis(B)
    P = spectrum.project(B, Vt)[:, :10]
    want, _ = probing.evaluate_cell(P, y, right, estimator=probing.unscaled)
    assert got == pytest.approx(want["auc"], abs=1e-12)


# ── the shape of the curve ─────────────────────────────────────────────────

def test_sweep_recovers_the_planted_rank():
    """AUROC must climb to the planted rank and saturate there, through the module."""
    rank = 3
    X, y = planted(rank=rank)
    labels, names = one_condition(X, y)
    D = X.shape[1]

    df, _ = sweep(X, labels, names, names, [1, rank, D],
                  folds=5, repeats=1, seed=0, n_jobs=1)
    auc = df[df.probe == PCA].set_index("k").auc
    assert auc[1] < auc[rank]
    assert auc[rank] >= 0.95 * auc[D]


# ── retention, and what it is measured against ─────────────────────────────

def _frame(rows):
    return pd.DataFrame(rows)


def test_retention_anchors_on_the_raw_probe_not_the_largest_k():
    """Anchoring on k=D would let a pathological endpoint define 100%.

    Here k=50 is deliberately worse than k=10. Retention at k=10 must be measured against
    the anchor, so it exceeds 1.0 and does NOT move when the k=50 row is made worse still.
    Both assertions fail if the denominator is the largest k.
    """
    rows = [
        dict(condition="a", probe=PCA, k=10, auc=0.80, cum_var=0.3, best_C=1.0),
        dict(condition="a", probe=PCA, k=50, auc=0.60, cum_var=0.9, best_C=1.0),
        dict(condition="a", probe=RAW, k=50, auc=0.70, cum_var=np.nan, best_C=1.0),
    ]
    before = summary(_frame(rows))
    assert before.ret_mean[10] == pytest.approx((0.80 - 0.5) / (0.70 - 0.5))
    assert before.ret_mean[10] > 1.0

    worse = [dict(r, auc=0.52) if r["probe"] == PCA and r["k"] == 50 else r for r in rows]
    after = summary(_frame(worse))
    assert after.ret_mean[10] == pytest.approx(before.ret_mean[10])


def test_retention_is_measured_above_chance():
    """A condition whose anchor sits at 0.60 must not be credited 83% for a probe at
    chance; above chance it scores 0."""
    rows = [
        dict(condition="a", probe=PCA, k=10, auc=0.50, cum_var=0.3, best_C=1.0),
        dict(condition="a", probe=RAW, k=10, auc=0.60, cum_var=np.nan, best_C=1.0),
    ]
    assert summary(_frame(rows)).ret_mean[10] == pytest.approx(0.0)


def test_summary_averages_ratios_not_a_ratio_of_means():
    """Conditions are weighted equally, which a ratio of the two condition-means is not."""
    rows = [
        dict(condition="a", probe=PCA, k=10, auc=0.90, cum_var=0.3, best_C=1.0),
        dict(condition="a", probe=RAW, k=10, auc=0.90, cum_var=np.nan, best_C=1.0),
        dict(condition="b", probe=PCA, k=10, auc=0.55, cum_var=0.3, best_C=1.0),
        dict(condition="b", probe=RAW, k=10, auc=0.60, cum_var=np.nan, best_C=1.0),
    ]
    s = summary(_frame(rows))
    assert s.ret_mean[10] == pytest.approx((1.0 + 0.5) / 2)          # mean of ratios
    assert s.ret_mean[10] != pytest.approx((0.725 - 0.5) / (0.75 - 0.5))
    assert s.ret_min[10] == pytest.approx(0.5)
    assert s.ret_max[10] == pytest.approx(1.0)


def test_anchor_auc_reads_the_raw_rows_only():
    rows = [
        dict(condition="a", probe=PCA, k=10, auc=0.99, cum_var=0.3, best_C=1.0),
        dict(condition="a", probe=RAW, k=10, auc=0.70, cum_var=np.nan, best_C=1.0),
        dict(condition="b", probe=RAW, k=10, auc=0.80, cum_var=np.nan, best_C=1.0),
    ]
    assert anchor_auc(_frame(rows)) == pytest.approx(0.75)


# ── diagnostics ────────────────────────────────────────────────────────────

def test_pin_rate_sums_both_ends():
    """The recorded bug (CT-CLIP-era protocol §8): testing each endpoint separately against the
    threshold let a 22% pin rate print nothing."""
    lo, hi, mid = probing.C_GRID[0], probing.C_GRID[-1], 1.0
    df = _frame([dict(best_C=c) for c in [lo, lo, hi, hi, mid, mid, mid, mid, mid, mid]])
    assert pin_rate(df) == pytest.approx(0.4)          # 0.2 + 0.2, not max(0.2, 0.2)


# ── helpers ────────────────────────────────────────────────────────────────

def test_standardize_survives_a_dead_dimension():
    X = np.array([[1.0, 5.0, 7.0], [3.0, 5.0, 1.0], [5.0, 5.0, 4.0]])
    B = standardize(X)
    assert np.allclose(B[:, 1], X[:, 1])               # zero-spread column left alone
    assert B[:, 0].std() == pytest.approx(1.0)
    assert B[:, 2].std() == pytest.approx(1.0)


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


# ── the figures ────────────────────────────────────────────────────────────

@pytest.fixture
def drawn(monkeypatch):
    """Capture the figure instead of letting `_finish` save and close it."""
    seen = {}

    def fake_finish(fig, path, caption, h_pad=None):
        seen["fig"], seen["caption"] = fig, caption

    monkeypatch.setattr(figures, "_finish", fake_finish)
    yield seen
    if "fig" in seen:
        import matplotlib.pyplot as plt
        plt.close(seen["fig"])


def _summary_frame(ret=(0.86, 0.95, 1.00), var=(0.22, 0.29, 1.00),
                   auc=(0.758, 0.779, 0.799), ks=(5, 10, 1152)):
    return pd.DataFrame({"cum_var": var, "auc_mean": auc, "ret_mean": ret,
                         "ret_min": [r - 0.1 for r in ret],
                         "ret_max": [r + 0.05 for r in ret]}, index=list(ks))


def test_retention_figure_shares_one_scale_across_both_axes(drawn):
    """The twin-cannot-lie invariant: identical limits mean the vertical gap between the
    curves is the arithmetic difference between the two fractions and nothing else."""
    draw_retention(_summary_frame(), "unused.png", "caption")
    ax, ax2 = drawn["fig"].axes[0], drawn["fig"].axes[1]
    assert ax.get_ylim() == ax2.get_ylim()
    assert list(ax.get_yticks()) == list(ax2.get_yticks())


def test_auroc_figure_limits_are_fixed_not_fitted(drawn):
    """Both axes span their full attainable range, so the gap is not an authored quantity.
    Non-vacuous: shifting and narrowing the series must not move the limits."""
    draw_auroc(_summary_frame(), 0.7985, "unused.png", "caption")
    ax, ax2 = drawn["fig"].axes[0], drawn["fig"].axes[1]
    assert ax.get_ylim() == pytest.approx((0.5, 1.0))
    assert ax2.get_ylim() == pytest.approx((0.0, 1.0))
    # Shared gridlines: one grid, drawn from the left axis, serves both.
    assert len(ax.get_yticks()) == len(ax2.get_yticks())

    import matplotlib.pyplot as plt
    plt.close(drawn["fig"])
    draw_auroc(_summary_frame(auc=(0.51, 0.52, 0.53)), 0.53, "unused.png", "caption")
    assert drawn["fig"].axes[0].get_ylim() == pytest.approx((0.5, 1.0))


def test_every_labelled_series_carries_a_marker(drawn):
    """The house rule -- identity never rests on colour alone -- enforced mechanically."""
    for draw in (draw_retention, lambda s, p, c: draw_auroc(s, 0.8, p, c)):
        draw(_summary_frame(), "unused.png", "caption")
        fig = drawn["fig"]
        labelled = [ln for ax in fig.axes for ln in ax.lines
                    if ln.get_label() and not ln.get_label().startswith("_")]
        assert labelled
        for ln in labelled:
            assert ln.get_marker() not in (None, "None", "")
        import matplotlib.pyplot as plt
        plt.close(fig)


def test_x_axis_is_log_with_ticks_at_the_actual_ks(drawn):
    draw_retention(_summary_frame(), "unused.png", "caption")
    ax = drawn["fig"].axes[0]
    assert ax.get_xscale() == "log"
    assert list(ax.get_xticks()) == [5.0, 10.0, 1152.0]


def test_claim_states_the_numbers_so_the_finding_is_not_the_picture():
    s = _summary_frame(ret=(0.864, 0.948, 1.002), var=(0.217, 0.291, 1.0))
    text = claim(s)
    assert "94.8%" in text and "29.1%" in text

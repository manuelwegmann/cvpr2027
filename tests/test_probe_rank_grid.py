"""The grid stage: every cell read through ONE fixed teacher-FP basis (METHOD D7).

Three properties decide whether the two-line figures mean anything, and each is planted:

  * the teacher-FP cell must be exactly the single-representation sweep (`val_fit_curve` on
    the teacher's own raw, unstandardised basis, computed on TEST; val projected onto it,
    fit on val, scored on test, METHOD D4/D7 2026-11-11), which is what lets its numbers be
    quoted as the teacher's curve rather than as one more cell;
  * EVERY cell must meet its own anchor at k=D: the anchor is the same unscaled probe on
    the unprojected features and the projection onto all D components is a rotation, so
    the identity is exact grid-wide;
  * retention must use ONE common denominator (teacher FP) and the replicate's own floor
    nets, as a ratio of means over conditions, with no chance fallback (METHOD D6, D7).
"""

import json

import numpy as np
import pandas as pd
import pytest

from rsqr_eval import figures, probing, spectrum
from rsqr_eval._probe_rank import (PCA, RAW, cumulative_variance, endpoint_gap,
                                   val_fit_curve)
from rsqr_eval.probe_rank_grid import (BY, claim, denominator, draw_pair, floor_anchor,
                                       select_cells, summarize, sweep_grid)


def planted(n=400, d=40, rank=3, noise=0.4, seed=0, sample=None):
    """`seed` fixes the structure (rotation, label direction); `sample` draws other scans
    from the same structure -- the val side of the same model."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    w = rng.standard_normal(rank)
    if sample is not None:
        rng = np.random.default_rng(sample)
    latent = rng.standard_normal((n, d))
    latent[:, :rank] *= 6.0
    latent[:, rank:] *= noise
    y = (latent[:, :rank] @ w > 0).astype(int)
    return latent @ Q.T, y


def payload(cells: dict, y, cond="planted"):
    """A minimal features payload: `{key: matrix}` plus the index the stage reads."""
    out = {"labels": y.astype(np.float32).reshape(-1, 1),
           "label_names": np.array([cond]),
           "cells": np.array(list(cells.keys()))}
    for entry in cells:
        out[entry.split("|")[3]] = cells[entry]
    return out


def two_model_payload(seed=0, sample=None):
    X, y = planted(seed=seed, sample=sample)
    rng = np.random.default_rng(seed + 1 if sample is None else sample + 1)
    student = X + 0.05 * rng.standard_normal(X.shape)
    quant = X + 0.40 * rng.standard_normal(X.shape)
    return payload({
        "teacher|fp|fp|feat_teacher__fp": X,
        "s1|fp|fp|feat_s1__fp": student,
        "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": quant,
    }, y), y


def two_model_payloads(seed=0):
    """`(test, val, y_test, y_val)`: the same models on two disjoint draws of scans."""
    d, y = two_model_payload(seed)
    dv, yv = two_model_payload(seed, sample=seed + 100)
    return d, dv, y, yv


# ── the two stages are one analysis ────────────────────────────────────────

def test_teacher_fp_cell_reproduces_the_single_cell_sweep():
    """`probe_rank_grid`'s teacher/fp rows must equal the single-representation sweep.

    That sweep is `val_fit_curve` on the teacher's own raw basis from the TEST features,
    with val and test projected onto it and the analyze stage's val fold seed. The grid
    builds its fixed basis from the same matrix, so this is an identity rather than an
    approximation.
    """
    d, dv, y, yv = two_model_payloads()
    ks = [5, 40]
    cells = [dict(model="teacher", config="fp", scheme="fp", key="feat_teacher__fp")]
    grid, _ = sweep_grid(d, dv, cells, ["planted"], ks, teacher="teacher",
                         folds=5, repeats=1, seed=0, n_jobs=1)

    X, Xv = d["feat_teacher__fp"], dv["feat_teacher__fp"]
    Vt, eigenvalues = spectrum.reference_basis(X)
    folds = probing.folds_for(yv, 5, 1, 0 + 1000 * 0)
    single = pd.DataFrame(val_fit_curve(spectrum.project(Xv, Vt), Xv, yv,
                                        spectrum.project(X, Vt), X, y, folds, ks,
                                        cumulative_variance(eigenvalues),
                                        {"condition": "planted"}, 1))

    for col in ("auc", "best_C", "cv_auc"):
        g = grid.sort_values(["probe", "k"])[col].to_numpy()
        s = single.sort_values(["probe", "k"])[col].to_numpy()
        assert g == pytest.approx(s, abs=1e-12), col


def test_every_cell_meets_its_own_anchor_at_full_rank():
    """With the raw basis and the unscaled anchor, k=D is a rotation of each cell's own
    centred features, so it reproduces that cell's anchor -- for the student and the
    quantized cell as well as the reference (it did not, under the old standardised map).
    Val and test are each centred by their own mean: the probe is fit on val and scored on
    test, and a constant shift of the test scores leaves AUROC unchanged."""
    d, dv, y, yv = two_model_payloads()
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _ = sweep_grid(d, dv, cells, ["planted"], [5, 40], teacher="teacher",
                       folds=5, repeats=1, seed=0, n_jobs=1)
    assert len(cells) == 3
    assert endpoint_gap(df, BY) < 1e-3
    full = df[(df.probe == PCA) & (df.k == 40)].set_index(list(BY))
    raw = df[df.probe == RAW].set_index(list(BY))
    assert (full.best_C == raw.best_C.reindex(full.index)).all()


def test_rows_are_val_fit_and_test_scored():
    """Every row carries the test AUROC, the chosen C, the val-CV mean at that C, the val
    curve and both sides' label counts; the anchor is the unprojected probe."""
    d, dv, y, yv = two_model_payloads()
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _ = sweep_grid(d, dv, cells, ["planted"], [5], teacher="teacher",
                       folds=5, repeats=1, seed=0, n_jobs=1)
    curve = [f"cv_auc_C{c:g}" for c in probing.C_GRID]
    assert set(curve) <= set(df.columns) and "auc_sd" not in df.columns
    assert not [c for c in df.columns if c.startswith("auc_C")]
    for _, r in df.iterrows():
        assert r.cv_auc == pytest.approx(r[f"cv_auc_C{r.best_C:g}"])
    assert set(df.n_pos + df.n_neg) == {len(y)}
    assert set(df.n_pos_val + df.n_neg_val) == {len(yv)}
    # The anchor is `val_fit_auc` with the unscaled probe on the raw features.
    X, Xv = d["feat_s1__w4a4__ptq_best"], dv["feat_s1__w4a4__ptq_best"]
    want, _ = probing.val_fit_auc(Xv, yv, X, y, probing.folds_for(yv, 5, 1, 0),
                                  estimator=probing.unscaled)
    got = df[(df.probe == RAW) & (df.model == "s1") & (df.config == "w4a4")].iloc[0]
    assert (got.auc, got.best_C) == pytest.approx((want["auc"], want["best_C"]))


def test_the_basis_comes_from_the_test_teacher_features_only():
    """(g) METHOD D7 2026-11-11: the teacher-FP PCA basis is computed on TEST. Changing the
    val teacher features leaves the basis (cum_var, and every projection's map) unchanged;
    changing the test ones changes it. Both sides are projected onto that one basis."""
    d, dv, y, yv = two_model_payloads()
    cells = [dict(model="teacher", config="fp", scheme="fp", key="feat_teacher__fp")]
    _, base = sweep_grid(d, dv, cells, ["planted"], [5], teacher="teacher",
                         folds=5, repeats=1, seed=0, n_jobs=1)
    rng = np.random.default_rng(11)
    dv2 = dict(dv, feat_teacher__fp=dv["feat_teacher__fp"] * rng.uniform(0.1, 10, 40))
    _, same = sweep_grid(d, dv2, cells, ["planted"], [5], teacher="teacher",
                         folds=5, repeats=1, seed=0, n_jobs=1)
    assert np.array_equal(same, base)
    d2 = dict(d, feat_teacher__fp=d["feat_teacher__fp"] * rng.uniform(0.1, 10, 40))
    _, moved = sweep_grid(d2, dv, cells, ["planted"], [5], teacher="teacher",
                          folds=5, repeats=1, seed=0, n_jobs=1)
    assert not np.allclose(moved, base)
    Vt, eig = spectrum.reference_basis(d["feat_teacher__fp"])
    assert base == pytest.approx(cumulative_variance(eig))


def test_val_projections_use_the_test_basis(monkeypatch):
    """(g) The val rows reach the probe projected onto the TEST teacher-FP basis (each set
    centred by its own mean), never onto a basis of their own."""
    from rsqr_eval import probe_rank_grid as prg
    d, dv, y, yv = two_model_payloads()
    seen = []
    monkeypatch.setattr(prg, "val_fit_curve",
                        lambda Pv, Xv, yv_, Pt, Xt, *a, **k: seen.append((Pv, Xv, Pt, Xt)) or [])
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    sweep_grid(d, dv, cells, ["planted"], [5, 40], teacher="teacher", folds=5, repeats=1,
               seed=0, n_jobs=1)
    Vt, _ = spectrum.reference_basis(d["feat_teacher__fp"])
    Vv, _ = spectrum.reference_basis(dv["feat_teacher__fp"])
    assert len(seen) == 3
    for Pv, Xv, Pt, Xt in seen:
        assert np.allclose(Pv @ Vt, Xv - Xv.mean(0), atol=1e-8)
        assert np.allclose(Pt @ Vt, Xt - Xt.mean(0), atol=1e-8)
        assert not np.allclose(Pv, spectrum.project(Xv, Vv), atol=1e-6)


# ── the fixed map ──────────────────────────────────────────────────────────

def test_a_cell_is_projected_through_the_teachers_map_not_its_own():
    """The whole point: one basis for every cell. A student's projection must use the
    teacher's raw components, so it does NOT equal its own PCA."""
    d, y = two_model_payload()
    T, S = d["feat_teacher__fp"], d["feat_s1__w4a4__ptq_best"]

    Vt, _ = spectrum.reference_basis(T)
    through_teacher = spectrum.project(S, Vt)
    Vt_own, _ = spectrum.reference_basis(S)
    through_own = spectrum.project(S, Vt_own)
    assert not np.allclose(through_teacher, through_own, atol=1e-6)


def test_the_basis_is_the_raw_teacher_fp_one_not_a_standardised_one():
    """D7: the same basis `spectrum.py` measures rho in. A standardised map would change the
    teacher/fp projection, so the planted per-dimension scales must matter."""
    d, dv, y, yv = two_model_payloads()
    rng = np.random.default_rng(5)
    scale = rng.uniform(0.1, 10.0, size=d["feat_teacher__fp"].shape[1])
    for k in ("feat_teacher__fp", "feat_s1__fp", "feat_s1__w4a4__ptq_best"):
        d[k] = d[k] * scale
        dv[k] = dv[k] * scale
    cells = [dict(model="teacher", config="fp", scheme="fp", key="feat_teacher__fp")]
    grid, cum_var = sweep_grid(d, dv, cells, ["planted"], [5], teacher="teacher",
                               folds=5, repeats=1, seed=0, n_jobs=1)
    X = d["feat_teacher__fp"]
    _, eig_raw = spectrum.reference_basis(X)
    _, eig_std = spectrum.reference_basis(X / X.std(0))
    assert cum_var == pytest.approx(cumulative_variance(eig_raw))
    assert not np.allclose(cumulative_variance(eig_raw), cumulative_variance(eig_std))


def test_select_cells_forces_the_teacher_fp_cell_in():
    """It is the retention denominator, so a --configs that omits fp must not drop it."""
    d, _ = two_model_payload()
    cells = select_cells(d, ["s1"], ["w4a4"], "ptq_best", "teacher")
    keys = {c["key"] for c in cells}
    assert "feat_teacher__fp" in keys
    assert "feat_s1__w4a4__ptq_best" in keys


def test_select_cells_honours_the_scheme_but_not_for_fp():
    d, _ = two_model_payload()
    assert not [c for c in select_cells(d, ["s1"], ["w4a4"], "scheme_b", "teacher")
                if c["config"] == "w4a4"]
    # fp cells carry scheme "fp" and must survive any --scheme.
    assert [c for c in select_cells(d, ["s1"], ["fp"], "scheme_b", "teacher")
            if c["model"] == "s1"]


# ── retention: one common denominator, the replicate's floor, a ratio of means ──

FLOOR = ["rand_s0"]


def _grid_frame():
    """Two models at one config, with deliberately different anchors, and a floor net."""
    rows = []
    for model, auc_k, auc_raw in (("teacher", 0.70, 0.80), ("s1", 0.75, 0.90)):
        rows.append(dict(condition="a", model=model, config="w4a4", probe=PCA, k=10,
                         auc=auc_k, cum_var=0.3, best_C=1.0))
        rows.append(dict(condition="a", model=model, config="w4a4", probe=RAW, k=40,
                         auc=auc_raw, cum_var=np.nan, best_C=1.0))
    rows.append(dict(condition="a", model="teacher", config="fp", probe=RAW, k=40,
                     auc=0.80, cum_var=np.nan, best_C=1.0))
    rows.append(dict(condition="a", model="rand_s0", config="fp", probe=RAW, k=40,
                     auc=0.60, cum_var=np.nan, best_C=1.0))
    return pd.DataFrame(rows)


def test_retention_uses_the_teacher_fp_denominator_for_every_model():
    """Both lines are divided by the SAME number. Dividing each by its own anchor would
    pin every line to 1.0 at k=D."""
    s = summarize(_grid_frame(), "teacher", FLOOR)
    got = s.set_index(["model", "config", "k"]).ret_mean
    assert got[("teacher", "w4a4", 10)] == pytest.approx((0.70 - 0.60) / (0.80 - 0.60))
    assert got[("s1", "w4a4", 10)] == pytest.approx((0.75 - 0.60) / (0.80 - 0.60))
    # Its own anchor (0.90) would have given this instead:
    assert got[("s1", "w4a4", 10)] != pytest.approx((0.75 - 0.60) / (0.90 - 0.60))
    assert "rand_s0" not in set(s.model)                    # a floor is not summarised


def test_denominator_is_the_teacher_fp_anchor_row():
    ref = denominator(_grid_frame(), "teacher")
    assert ref["a"] == pytest.approx(0.80)


def test_retention_anchors_on_the_raw_probe_not_the_teachers_largest_k():
    """Anchoring on the teacher's k=D projection would let a pathological endpoint define
    100%. With a deliberately worse teacher/fp k=D row present, the denominator must still
    be the unprojected probe, and making that row worse still must not move retention."""
    df = pd.concat([_grid_frame(), pd.DataFrame([dict(
        condition="a", model="teacher", config="fp", probe=PCA, k=40, auc=0.60,
        cum_var=1.0, best_C=1.0)])], ignore_index=True)
    assert denominator(df, "teacher")["a"] == pytest.approx(0.80)

    before = summarize(df, "teacher", FLOOR).set_index(["model", "config", "k"]).ret_mean
    worse = df.copy()
    worse.loc[(worse.config == "fp") & (worse.probe == PCA), "auc"] = 0.52
    after = summarize(worse, "teacher", FLOOR).set_index(["model", "config", "k"]).ret_mean
    key = ("s1", "w4a4", 10)
    assert before[key] == pytest.approx((0.75 - 0.60) / (0.80 - 0.60))
    assert after[key] == pytest.approx(before[key])


def test_denominator_refuses_when_the_reference_is_absent():
    df = _grid_frame()
    with pytest.raises(SystemExit):
        denominator(df[df.config != "fp"], "teacher")


def test_retention_is_a_ratio_of_means_not_a_mean_of_ratios():
    """D7: (mean AUC - mean floor) / (mean teacher FP - mean floor). Here that is
    (0.725 - 0.5) / (0.75 - 0.5) = 0.90, where averaging per-condition ratios gives 0.75."""
    rows = []
    for cond, auc_k, ref in (("a", 0.90, 0.90), ("b", 0.55, 0.60)):
        rows.append(dict(condition=cond, model="s1", config="w4a4", probe=PCA, k=10,
                         auc=auc_k, cum_var=0.3, best_C=1.0))
        rows.append(dict(condition=cond, model="teacher", config="fp", probe=RAW, k=40,
                         auc=ref, cum_var=np.nan, best_C=1.0))
        rows.append(dict(condition=cond, model="rand_s0", config="fp", probe=RAW, k=40,
                         auc=0.50, cum_var=np.nan, best_C=1.0))
    s = summarize(pd.DataFrame(rows), "teacher", FLOOR).set_index(["model", "config", "k"])
    assert s.ret_mean[("s1", "w4a4", 10)] == pytest.approx(0.90)


# ── the figures ────────────────────────────────────────────────────────────

@pytest.fixture
def drawn(monkeypatch):
    seen = []

    def fake_finish(fig, path, caption, h_pad=None):
        seen.append((fig, path, caption))

    monkeypatch.setattr(figures, "_finish", fake_finish)
    yield seen
    import matplotlib.pyplot as plt
    for fig, _, _ in seen:
        plt.close(fig)


def _summary_two_lines():
    rows = []
    for model, ret in (("teacher", (0.70, 0.80, 0.85)), ("s1", (0.85, 0.92, 0.95))):
        for k, r, cv in zip((5, 10, 40), ret, (0.2, 0.3, 1.0)):
            rows.append(dict(model=model, config="w4a4", k=k, cum_var=cv,
                             auc_mean=0.5 + r * 0.3, ret_mean=r))
    return pd.DataFrame(rows)


def _labelled(fig):
    return [ln for ax in fig.axes for ln in ax.lines
            if ln.get_label() and not ln.get_label().startswith("_")]


def test_draw_pair_writes_both_figures_with_marked_series(drawn, tmp_path):
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note",
              floor=0.6)
    assert len(drawn) == 2
    assert {p.split("/")[-1] for _, p, _ in drawn} == {
        "fig_w4a4_s1_auroc.png", "fig_w4a4_s1_retention.png"}

    for fig, _, _ in drawn:
        labelled = _labelled(fig)
        for ln in labelled:                     # identity never rests on colour alone
            assert ln.get_marker() not in (None, "None", "")
        # The teacher is a reference: grey, dashed, hollow marker.
        teacher = [ln for ln in labelled if "teacher" in ln.get_label()][0]
        assert teacher.get_linestyle() != "-"
        assert teacher.get_markerfacecolor() == figures.SURFACE


def test_without_a_floor_only_the_auroc_figure_is_drawn(drawn, tmp_path):
    """No floor nets, no retention: there is no chance-level fallback to draw."""
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note")
    assert [p.split("/")[-1] for _, p, _ in drawn] == ["fig_w4a4_s1_auroc.png"]


def test_variance_is_on_the_auroc_panel_only(drawn, tmp_path):
    """The retention panel carries the two probe lines and nothing else.

    Variance explained is the same curve in both panels, and on the retention panel it
    needs a second axis to live on -- a scale the panel makes no claim about. Repeating it
    spends the reader's attention twice for one fact, so it stays where the comparison
    against absolute AUROC is actually being made.
    """
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note",
              floor=0.6)
    by_name = {p.split("/")[-1]: f for f, p, _ in drawn}

    auroc = by_name["fig_w4a4_s1_auroc.png"]
    assert len(auroc.axes) == 2                                     # twin present
    assert any("variance" in ln.get_label() for ln in _labelled(auroc))

    ret = by_name["fig_w4a4_s1_retention.png"]
    assert len(ret.axes) == 1                                       # no twin at all
    labels = [ln.get_label() for ln in _labelled(ret)]
    assert not any("variance" in x for x in labels)
    assert len(labels) == 2                                         # teacher + student


def test_retention_figure_keeps_its_fixed_zero_to_one_scale(drawn, tmp_path):
    """The axis must be the fixed 0-1 retention range rather than one fitted to the data."""
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note",
              floor=0.6)
    fig = [f for f, p, _ in drawn if p.endswith("retention.png")][0]
    assert fig.axes[0].get_ylim() == pytest.approx((0.0, 1.08))


def test_auroc_figure_limits_are_fixed_not_fitted(drawn, tmp_path):
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note")
    fig = [f for f, p, _ in drawn if p.endswith("auroc.png")][0]
    assert fig.axes[0].get_ylim() == pytest.approx((0.5, 1.0))
    assert fig.axes[1].get_ylim() == pytest.approx((0.0, 1.0))


def test_claim_names_both_models_and_their_numbers():
    text = claim(_summary_two_lines(), "teacher", "s1", "w4a4")
    assert "teacher" in text and "s1" in text and "80.0%" in text and "92.0%" in text


# ── the endpoint tolerance (every cell) ───────────────────────────────────

def _gap_frame(ref_gap: float, other_gap: float):
    """Two cells at k=D, each with its own anchor, with the gaps set by hand."""
    rows = []
    for model, config, gap in (("teacher", "fp", ref_gap), ("s1", "w3a4", other_gap)):
        rows.append(dict(condition="a", model=model, config=config, probe=PCA, k=40,
                         auc=0.70 + gap, cum_var=1.0, best_C=1.0))
        rows.append(dict(condition="a", model=model, config=config, probe=RAW, k=40,
                         auc=0.70, cum_var=np.nan, best_C=1.0))
    return pd.DataFrame(rows)


def test_diagnostics_check_every_cell():
    """The grid stage checks every cell (the identity now holds everywhere), so a gap on a
    quantized cell must fire."""
    from rsqr_eval._probe_rank import diagnostics_note
    df = _gap_frame(ref_gap=0.002, other_gap=0.20)
    note = diagnostics_note(df, BY)
    assert "ABOVE the 0.01 tolerance" in note
    assert "0.2000" in note


# ── the retention floor ────────────────────────────────────────────────────

def _floor_frame():
    """One condition, a teacher anchor at 0.80, two floor nets at 0.60/0.70, a cell at 0.70."""
    rows = [
        dict(condition="a", model="teacher", config="fp", probe=RAW, k=40, auc=0.80,
             cum_var=np.nan, best_C=1.0),
        dict(condition="a", model="rand_s0", config="fp", probe=RAW, k=40, auc=0.60,
             cum_var=np.nan, best_C=1.0),
        dict(condition="a", model="rand_s1", config="fp", probe=RAW, k=40, auc=0.70,
             cum_var=np.nan, best_C=1.0),
        dict(condition="a", model="s1", config="w4a4", probe=PCA, k=10, auc=0.70,
             cum_var=0.3, best_C=1.0),
    ]
    return pd.DataFrame(rows)


def test_without_floor_nets_there_is_no_retention():
    """No chance-level fallback (METHOD D6): without floor nets retention is NaN, while
    the mean AUROC is still reported."""
    s = summarize(_floor_frame(), "teacher")
    assert s.ret_mean.isna().all()
    assert float(s.auc_mean.iloc[0]) == pytest.approx(0.70)


def test_floor_models_are_averaged_over_seeds():
    """One draw is a coin flip, not a floor, so the seeds are averaged: (0.60+0.70)/2."""
    s = summarize(_floor_frame(), "teacher", floor_models=["rand_s0", "rand_s1"])
    assert float(s.ret_mean.iloc[0]) == pytest.approx((0.70 - 0.65) / (0.80 - 0.65))
    assert floor_anchor(_floor_frame(), ["rand_s0", "rand_s1"])["a"] == pytest.approx(0.65)


def test_a_cell_below_the_floor_goes_negative_rather_than_clipping():
    """A quantized cell can fall below what the architecture gives untrained. That is a
    real reading, not an error, and it must not be silently clamped into [0, 1]."""
    df = _floor_frame()
    df.loc[df.probe == PCA, "auc"] = 0.55          # below the 0.65 floor
    s = summarize(df, "teacher", floor_models=["rand_s0", "rand_s1"])
    assert float(s.ret_mean.iloc[0]) < 0


def test_floor_models_must_have_been_probed():
    with pytest.raises(SystemExit):
        summarize(_floor_frame(), "teacher", floor_models=["rand_missing"])


def test_select_cells_forces_the_floor_models_fp_cells_in():
    """They are one end of the denominator, so a --models that omits them must not drop
    them."""
    d, _ = two_model_payload()
    d["cells"] = np.array(list(d["cells"]) + ["rand_s0|fp|fp|feat_rand_s0__fp"])
    d["feat_rand_s0__fp"] = d["feat_teacher__fp"]
    cells = select_cells(d, ["s1"], ["w4a4"], "ptq_best", "teacher",
                         floor_models=["rand_s0"])
    keys = {c["key"] for c in cells}
    assert "feat_rand_s0__fp" in keys and "feat_teacher__fp" in keys


def _inverted_frame():
    """Two conditions: 'a' has a real learned margin, 'b' is beaten by the control."""
    rows = []
    for cond, t, r, cell in (("a", 0.80, 0.65, 0.70), ("b", 0.58, 0.62, 0.60)):
        rows += [
            dict(condition=cond, model="teacher", config="fp", probe=RAW, k=40, auc=t,
                 cum_var=np.nan, best_C=1.0),
            dict(condition=cond, model="rand_s0", config="fp", probe=RAW, k=40, auc=r,
                 cum_var=np.nan, best_C=1.0),
            dict(condition=cond, model="s1", config="w4a4", probe=PCA, k=10, auc=cell,
                 cum_var=0.3, best_C=1.0),
        ]
    return pd.DataFrame(rows)


def test_a_condition_the_floor_beats_enters_the_ratio_of_means_without_inverting_it():
    """The per-condition ratio for 'b' is sign-inverted (margin -0.04); the ratio of means
    simply averages its AUROCs in, so no condition needs dropping:
    ((0.70+0.60)/2 - (0.65+0.62)/2) / ((0.80+0.58)/2 - (0.65+0.62)/2)."""
    s = summarize(_inverted_frame(), "teacher", floor_models=["rand_s0"])
    want = (0.65 - 0.635) / (0.69 - 0.635)
    assert float(s.ret_mean.iloc[0]) == pytest.approx(want)
    assert float(s.auc_mean.iloc[0]) == pytest.approx((0.70 + 0.60) / 2)


# ── the entry point ────────────────────────────────────────────────────────

def test_default_plot_models_draws_whatever_students_the_file_holds(tmp_path):
    """The default used to name the pilot's two students, so on a seed replicate the stage
    exited non-zero AFTER writing its CSVs -- which fails any afterok chain. Floor nets
    come from the provenance in --figures-only mode."""
    from rsqr_eval.probe_rank_grid import main

    def side(sample):
        X, y = planted(sample=sample)
        rng = np.random.default_rng(1 if sample is None else sample)
        return payload({
            "teacher|fp|fp|feat_teacher__fp": X,
            "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best":
                X + 0.60 * rng.standard_normal(X.shape),
            "s1|fp|fp|feat_s1__fp": X + 0.05 * rng.standard_normal(X.shape),
            "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best":
                X + 0.40 * rng.standard_normal(X.shape),
            "rand_s0|fp|fp|feat_rand_s0__fp": rng.standard_normal(X.shape),
        }, y)
    d, dv = side(None), side(100)
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher",
                         ["rand_s0"])
    df, _ = sweep_grid(d, dv, cells, ["planted"], [5, 40], teacher="teacher",
                       folds=5, repeats=1, seed=0, n_jobs=1)
    df.to_csv(tmp_path / "probe_rank_grid.csv", index=False)
    (tmp_path / "probe_rank_grid_provenance.json").write_text(
        json.dumps({"floor_models": ["rand_s0"]}))
    main(["--features", "unused.npz", "--fit-features", "unused_val.npz",
          "--out", str(tmp_path), "--figures-only"])
    assert (tmp_path / "fig_w4a4_s1_retention.png").exists()
    assert not list(tmp_path.glob("fig_*rand_s0*"))             # a floor is not a student
    mean = pd.read_csv(tmp_path / "probe_rank_grid_mean.csv")
    assert mean.ret_mean.notna().all() and "rand_s0" not in set(mean.model)


def test_the_stage_reads_floor_nets_from_the_stamp_and_probes_every_config(tmp_path):
    """No --floor-models and no --configs: the floor nets come from the features file's
    `floor_models` stamp and every config in the file is probed (the D3 grid)."""
    from rsqr_eval.probe_rank_grid import main
    for feature_set, sample in (("holdout", None), ("val", 100)):
        X, y = planted(n=200, d=20, sample=sample)
        rng = np.random.default_rng(2 if sample is None else sample)
        cells = {"teacher|fp|fp|feat_teacher__fp": X,
                 "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best":
                     X + 0.6 * rng.standard_normal(X.shape),
                 "teacher|w3a3|ptq_best|feat_teacher__w3a3__ptq_best":
                     X + 0.9 * rng.standard_normal(X.shape),
                 "s1|fp|fp|feat_s1__fp": X + 0.05 * rng.standard_normal(X.shape),
                 "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best":
                     X + 0.3 * rng.standard_normal(X.shape),
                 "s1|w3a3|ptq_best|feat_s1__w3a3__ptq_best":
                     X + 0.5 * rng.standard_normal(X.shape),
                 "rand_s0|fp|fp|feat_rand_s0__fp": rng.standard_normal(X.shape)}
        d = payload(cells, y)
        d.update(names=np.array([f"{feature_set}{i}" for i in range(len(y))]),
                 models=np.array(["teacher", "s1", "rand_s0"]),
                 configs=np.array(["fp", "w4a4", "w3a3"]), schemes=np.array(["ptq_best"]),
                 floor_models=np.array(["rand_s0"]), feature_set=np.array(feature_set),
                 split_id=np.array("test_split"))
        np.savez(tmp_path / f"features_{feature_set}.npz", **d)
    out = tmp_path / "rep"
    main(["--features", str(tmp_path / "features_holdout.npz"),
          "--fit-features", str(tmp_path / "features_val.npz"), "--out", str(out),
          "--conditions", "planted", "--ks", "5,full", "--repeats", "1", "--n-jobs", "1"])
    probes = pd.read_csv(out / "probe_rank_grid.csv")
    assert set(probes[probes.model == "s1"].config) == {"fp", "w4a4", "w3a3"}
    assert set(probes[probes.model == "rand_s0"].config) == {"fp"}
    prov = json.loads((out / "probe_rank_grid_provenance.json").read_text())
    assert prov["floor_models"] == ["rand_s0"] and "raw" in prov["basis"]
    assert "on test" in prov["basis"] and prov["estimator"].startswith("val_fit")
    assert prov["fit_features"] == [str(tmp_path / "features_val.npz")]
    assert (prov["folds"], prov["repeats"], prov["seed"]) == (5, 1, 0)
    mean = pd.read_csv(out / "probe_rank_grid_mean.csv")
    assert mean.ret_mean.notna().all() and "rand_s0" not in set(mean.model)
    assert (out / "fig_w3a3_s1_retention.png").exists()


def test_a_stamped_floor_net_is_never_a_student_even_if_not_named(tmp_path):
    """--floor-models naming only some of the stamped floor nets must not turn the others
    into students."""
    from rsqr_eval.probe_rank_grid import main
    for feature_set, sample in (("holdout", None), ("val", 100)):
        X, y = planted(n=200, d=20, sample=sample)
        rng = np.random.default_rng(3 if sample is None else sample)
        cells = {"teacher|fp|fp|feat_teacher__fp": X,
                 "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best":
                     X + 0.6 * rng.standard_normal(X.shape),
                 "s1|fp|fp|feat_s1__fp": X + 0.05 * rng.standard_normal(X.shape),
                 "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best":
                     X + 0.3 * rng.standard_normal(X.shape),
                 "rand_s0|fp|fp|feat_rand_s0__fp": rng.standard_normal(X.shape),
                 "rand_s1|fp|fp|feat_rand_s1__fp": rng.standard_normal(X.shape)}
        d = payload(cells, y)
        d.update(names=np.array([f"{feature_set}{i}" for i in range(len(y))]),
                 floor_models=np.array(["rand_s0", "rand_s1"]),
                 feature_set=np.array(feature_set), split_id=np.array("test_split"))
        np.savez(tmp_path / f"features_{feature_set}.npz", **d)
    out = tmp_path / "rep"
    main(["--features", str(tmp_path / "features_holdout.npz"),
          "--fit-features", str(tmp_path / "features_val.npz"), "--out", str(out),
          "--floor-models", "rand_s0", "--conditions", "planted", "--ks", "5",
          "--repeats", "1", "--n-jobs", "1"])
    mean = pd.read_csv(out / "probe_rank_grid_mean.csv")
    assert not set(mean.model) & {"rand_s0", "rand_s1"}
    assert not list(out.glob("fig_*rand_s1*"))



# ── what the stage feeds the probes, and what its captions say ────────────────

def _stage_file(path, floor=True, teacher_w4a4=True, feature_set="holdout", sample=None,
                split_id="test_split"):
    X, y = planted(n=200, d=20, sample=sample)
    rng = np.random.default_rng(2 if sample is None else sample)
    cells = {"teacher|fp|fp|feat_teacher__fp": X,
             "s1|fp|fp|feat_s1__fp": X + 0.05 * rng.standard_normal(X.shape),
             "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": X + 0.3 * rng.standard_normal(X.shape)}
    if teacher_w4a4:
        cells["teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best"] = \
            X + 0.6 * rng.standard_normal(X.shape)
    if floor:
        cells["rand_s0|fp|fp|feat_rand_s0__fp"] = rng.standard_normal(X.shape)
    d = payload(cells, y)
    d.update(names=np.array([f"{feature_set}{i}" for i in range(len(y))]),
             feature_set=np.array(feature_set), split_id=np.array(split_id),
             floor_models=np.array(["rand_s0"] if floor else [], dtype=str))
    np.savez(path, **d)
    return str(path)


def _run_stage(tmp_path, monkeypatch, **kw):
    from rsqr_eval import probe_rank_grid as prg
    seen = []
    monkeypatch.setattr(prg.figures, "_finish",
                        lambda fig, path, caption, h_pad=None: seen.append((fig, path, caption)))
    out = tmp_path / "o"
    prg.main(["--features", _stage_file(tmp_path / "f.npz", **kw),
              "--fit-features", _stage_file(tmp_path / "f_val.npz", feature_set="val",
                                            sample=100, **kw),
              "--out", str(out),
              "--conditions", "planted", "--ks", "5,full", "--repeats", "1", "--n-jobs", "1"])
    return out, seen


def test_every_cell_is_a_full_rank_rotation_of_its_own_centred_features(monkeypatch):
    """The input-level form of the k=D identity, which the near-ceiling AUROCs of the
    planted data cannot pin: every cell's projection, with its own per-dimension scales
    left alone, is a rotation of that cell's centred features in the teacher's basis."""
    from rsqr_eval import probe_rank_grid as prg
    d, dv, y, yv = two_model_payloads()
    rng = np.random.default_rng(9)
    scale = rng.uniform(0.2, 5.0, 40)
    d["feat_s1__w4a4__ptq_best"] = d["feat_s1__w4a4__ptq_best"] * scale
    dv["feat_s1__w4a4__ptq_best"] = dv["feat_s1__w4a4__ptq_best"] * scale
    seen = []
    monkeypatch.setattr(prg, "val_fit_curve",
                        lambda Pv, Xv, yv_, Pt, Xt, *a, **k: seen.append((Pv, Xv, Pt, Xt)) or [])
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    sweep_grid(d, dv, cells, ["planted"], [5, 40], teacher="teacher", folds=5, repeats=1,
               seed=0, n_jobs=1)
    Vt, _ = spectrum.reference_basis(d["feat_teacher__fp"])
    assert len(seen) == 3
    for Pv, Xv, Pt, Xt in seen:
        assert np.allclose(Pt @ Vt, Xt - Xt.mean(0), atol=1e-8)
        assert np.allclose(Pv @ Vt, Xv - Xv.mean(0), atol=1e-8)


def test_without_floors_the_check_is_grid_wide_and_nothing_claims_retention(
        tmp_path, monkeypatch, capsys):
    out, seen = _run_stage(tmp_path, monkeypatch, floor=False)
    assert "checked cells" not in capsys.readouterr().out    # unscoped: every cell
    captions = [c for _, _, c in seen]
    assert captions and not any("Signal retained" in c or "nan%" in c for c in captions)


def test_captions_and_the_auroc_panel_carry_the_measured_floor(tmp_path, monkeypatch):
    out, seen = _run_stage(tmp_path, monkeypatch)
    df = pd.read_csv(out / "probe_rank_grid.csv")
    fl = df[(df.model == "rand_s0") & (df.probe == RAW)].auc.mean()
    auroc = [(f, c) for f, p, c in seen if p.endswith("auroc.png")]
    assert auroc
    for f, c in auroc:
        assert f"({fl:.3f})" in c and "Retention floor" in c
        assert any(np.allclose(ln.get_ydata(), fl) for ln in f.axes[0].lines)


def test_a_config_the_teacher_lacks_is_skipped_not_crashed_on(tmp_path, monkeypatch, capsys):
    out, seen = _run_stage(tmp_path, monkeypatch, teacher_w4a4=False)
    assert "no teacher/w4a4 cell" in capsys.readouterr().out
    assert not [p for _, p, _ in seen if "w4a4" in p]
    assert "w4a4" in set(pd.read_csv(out / "probe_rank_grid.csv").config)


@pytest.mark.parametrize("kw, match", [
    (dict(split_id="other_split"), "different partitions"),
    (dict(feature_set="holdout"), "'val'"),
])
def test_the_stage_refuses_val_features_from_another_partition(tmp_path, kw, match):
    """(f) The same checks as analyze: the val file must be official val of the same split."""
    from rsqr_eval import probe_rank_grid as prg
    with pytest.raises(SystemExit, match=match):
        prg.main(["--features", _stage_file(tmp_path / "f.npz"),
                  "--fit-features", _stage_file(tmp_path / "f_val.npz",
                                                **dict(dict(feature_set="val", sample=100),
                                                       **kw)),
                  "--out", str(tmp_path / "o"), "--conditions", "planted", "--ks", "5",
                  "--repeats", "1", "--n-jobs", "1"])
    assert not (tmp_path / "o" / "probe_rank_grid.csv").exists()


def test_the_val_features_are_required_by_the_stage(tmp_path):
    from rsqr_eval import probe_rank_grid as prg
    with pytest.raises(SystemExit):
        prg.main(["--features", _stage_file(tmp_path / "f.npz"), "--out", str(tmp_path / "o"),
                  "--conditions", "planted"])


def test_figures_only_refuses_rows_without_the_val_fit_stamp(tmp_path):
    """A probe_rank_grid.csv from before 2026-11-11 (C by CV inside the holdout) is not
    re-summarised as if it were val-fit (review of the probe unit)."""
    from rsqr_eval.probe_rank_grid import main
    X, y = planted()
    d, dv = payload({"teacher|fp|fp|feat_teacher__fp": X}, y), payload(
        {"teacher|fp|fp|feat_teacher__fp": planted(sample=100)[0]}, planted(sample=100)[1])
    cells = select_cells(d, ["teacher"], ["fp"], "ptq_best", "teacher", [])
    df, _ = sweep_grid(d, dv, cells, ["planted"], [5], teacher="teacher", folds=5,
                       repeats=1, seed=0, n_jobs=1)
    assert set(df.estimator) == {"val_fit"}
    df.drop(columns="estimator").to_csv(tmp_path / "probe_rank_grid.csv", index=False)
    with pytest.raises(SystemExit, match="not made by the val-fit probe"):
        main(["--features", "unused.npz", "--fit-features", "unused_val.npz",
              "--out", str(tmp_path), "--figures-only"])

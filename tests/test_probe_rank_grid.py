"""The grid stage: every cell read through ONE fixed teacher-FP map.

Three properties decide whether the two-line figures mean anything, and each is planted:

  * the teacher-FP cell must be exactly the single-representation sweep (`probe_curve` on
    the teacher's own standardized basis), which is what lets its numbers be quoted as the
    teacher's curve rather than as one more cell;
  * the REFERENCE cell must meet its own anchor at k=D -- and cells carrying different
    per-dimension spreads must not be expected to, because rotation invariance survives the
    rotation but not two different scalings;
  * retention must use ONE common denominator, or each line is pinned to 1.0 at k=D by
    construction and the figure silently answers a different question.
"""

import numpy as np
import pandas as pd
import pytest

from rsqr_eval import figures, probing, spectrum
from rsqr_eval._probe_rank import (PCA, RAW, cumulative_variance, endpoint_gap, probe_curve,
                                   standardize)
from rsqr_eval.probe_rank_grid import (BY, claim, denominator, draw_pair,
                                       floor_series, select_cells, summarize,
                                       sweep_grid, usable_conditions)


def planted(n=400, d=40, rank=3, noise=0.4, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    latent = rng.standard_normal((n, d))
    latent[:, :rank] *= 6.0
    latent[:, rank:] *= noise
    y = (latent[:, :rank] @ rng.standard_normal(rank) > 0).astype(int)
    return latent @ Q.T, y


def payload(cells: dict, y, cond="planted"):
    """A minimal features payload: `{key: matrix}` plus the index the stage reads."""
    out = {"labels": y.astype(np.float32).reshape(-1, 1),
           "label_names": np.array([cond]),
           "cells": np.array(list(cells.keys()))}
    for entry in cells:
        out[entry.split("|")[3]] = cells[entry]
    return out


def two_model_payload(seed=0):
    X, y = planted(seed=seed)
    rng = np.random.default_rng(seed + 1)
    student = X + 0.05 * rng.standard_normal(X.shape)
    quant = X + 0.40 * rng.standard_normal(X.shape)
    return payload({
        "teacher|fp|fp|feat_teacher__fp": X,
        "s1|fp|fp|feat_s1__fp": student,
        "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": quant,
    }, y), y


# ── the two stages are one analysis ────────────────────────────────────────

def test_teacher_fp_cell_reproduces_the_single_cell_sweep():
    """`probe_rank_grid`'s teacher/fp rows must equal the single-representation sweep.

    That sweep is `probe_curve` on the teacher's own standardized basis, with the analyze
    stage's fold seed. The grid builds its fixed map from the same matrix, so this is an
    identity rather than an approximation.
    """
    d, y = two_model_payload()
    ks = [5, 40]
    cells = [dict(model="teacher", config="fp", scheme="fp", key="feat_teacher__fp")]
    grid, _ = sweep_grid(d, cells, ["planted"], ks, teacher="teacher",
                         folds=5, repeats=1, seed=0, n_jobs=1)

    X = d["feat_teacher__fp"]
    B = standardize(X)
    Vt, eigenvalues = spectrum.reference_basis(B)
    folds = probing.folds_for(y, 5, 1, 0 + 1000 * 0)
    single = pd.DataFrame(probe_curve(spectrum.project(B, Vt), X, y, folds, ks,
                                      cumulative_variance(eigenvalues),
                                      {"condition": "planted"}, 1))

    g = grid.sort_values(["probe", "k"]).auc.to_numpy()
    s = single.sort_values(["probe", "k"]).auc.to_numpy()
    assert g == pytest.approx(s, abs=1e-12)


def test_the_reference_cell_meets_its_own_anchor_at_full_rank():
    """The map is built from the teacher's own spreads, so for THAT cell the k=D projection
    and the unprojected probe are the same estimator up to global-vs-per-fold scaler
    statistics."""
    d, y = two_model_payload()
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _ = sweep_grid(d, cells, ["planted"], [5, 40], teacher="teacher",
                       folds=5, repeats=1, seed=0, n_jobs=1)
    assert len(cells) == 3
    ref = df[(df.model == "teacher") & (df.config == "fp")]
    assert endpoint_gap(ref, BY) < 0.01


def test_the_anchor_and_the_projection_are_different_estimators_off_the_reference():
    """Why the endpoint tolerance is scoped to the reference cell.

    The k=D projection divides by the TEACHER's per-dimension spreads; the cell's anchor
    divides by its OWN. Off the reference cell those are different estimators, so the
    rotation-invariance identity is not guaranteed there -- which is what the scoping
    encodes.

    Verified causally on the real grid rather than argued -- `s_acc25_lr1e-4/w2a4`,
    `renal_hypodensities`, one repeat:

        k=D through the TEACHER's scaling, unscaled   0.6363    |A-B| = 0.0483
        unprojected, the cell's OWN scaling (anchor)  0.6846    |C-B| = 0.0006
        k=D through the cell's OWN scaling, unscaled  0.6840

    Match the scaling on both sides and the identity holds to 0.0006; leave them mismatched
    and it opens to 0.048.

    Asserted here on the INPUTS, deliberately, not on a downstream gap. How large the gap
    becomes depends on how much the L2 prior matters for that cell, and `C` is swept over
    twelve decades, so it absorbs most of a pure rescaling on well-separated data: planted
    rescalings from 0.01x to 50x moved it only 0.001-0.004. A threshold on the metric would
    therefore be a flaky test dressed up as a mechanism.
    """
    d, _ = two_model_payload()
    T, S = d["feat_teacher__fp"], d["feat_s1__w4a4__ptq_best"]
    sd_teacher = np.where(T.std(0) > 0, T.std(0), 1.0)

    through_map = S / sd_teacher          # what the k=D projection is a rotation of
    through_own = standardize(S)          # what `probing.pipeline` effectively fits on
    assert not np.allclose(through_map, through_own, atol=1e-6)

    # And for the reference cell the two coincide exactly, which is why its identity holds.
    assert np.allclose(T / sd_teacher, standardize(T), atol=1e-12)


# ── the fixed map ──────────────────────────────────────────────────────────

def test_a_cell_is_projected_through_the_teachers_map_not_its_own():
    """The whole point: one basis for every cell. A student's projection must use the
    teacher's spreads and components, so it does NOT equal its own PCA."""
    d, y = two_model_payload()
    T, S = d["feat_teacher__fp"], d["feat_s1__w4a4__ptq_best"]

    sd = np.where(T.std(0) > 0, T.std(0), 1.0)
    Vt, _ = spectrum.reference_basis(T / sd)
    through_teacher = spectrum.project(S / sd, Vt)

    Vt_own, _ = spectrum.reference_basis(standardize(S))
    through_own = spectrum.project(standardize(S), Vt_own)

    assert not np.allclose(through_teacher, through_own, atol=1e-6)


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


# ── retention uses one common denominator ──────────────────────────────────

def _grid_frame():
    """Two models at one config, with deliberately different anchors."""
    rows = []
    for model, auc_k, auc_raw in (("teacher", 0.70, 0.80), ("s1", 0.75, 0.90)):
        rows.append(dict(condition="a", model=model, config="w4a4", probe=PCA, k=10,
                         auc=auc_k, cum_var=0.3, best_C=1.0))
        rows.append(dict(condition="a", model=model, config="w4a4", probe=RAW, k=40,
                         auc=auc_raw, cum_var=np.nan, best_C=1.0))
    rows.append(dict(condition="a", model="teacher", config="fp", probe=RAW, k=40,
                     auc=0.80, cum_var=np.nan, best_C=1.0))
    return pd.DataFrame(rows)


def test_retention_uses_the_teacher_fp_denominator_for_every_model():
    """Both lines are divided by the SAME number. Dividing each by its own anchor would
    make the student read 0.417 instead of 0.833 and pin every line to 1.0 at k=D."""
    s = summarize(_grid_frame(), "teacher")
    got = s.set_index(["model", "config", "k"]).ret_mean
    assert got[("teacher", "w4a4", 10)] == pytest.approx((0.70 - 0.5) / (0.80 - 0.5))
    assert got[("s1", "w4a4", 10)] == pytest.approx((0.75 - 0.5) / (0.80 - 0.5))
    # Its own anchor (0.90) would have given this instead:
    assert got[("s1", "w4a4", 10)] != pytest.approx((0.75 - 0.5) / (0.90 - 0.5))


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

    before = summarize(df, "teacher").set_index(["model", "config", "k"]).ret_mean
    worse = df.copy()
    worse.loc[(worse.config == "fp") & (worse.probe == PCA), "auc"] = 0.52
    after = summarize(worse, "teacher").set_index(["model", "config", "k"]).ret_mean
    key = ("s1", "w4a4", 10)
    assert before[key] == pytest.approx((0.75 - 0.5) / (0.80 - 0.5))
    assert after[key] == pytest.approx(before[key])


def test_denominator_refuses_when_the_reference_is_absent():
    df = _grid_frame()
    with pytest.raises(SystemExit):
        denominator(df[df.config != "fp"], "teacher")


def test_summarize_averages_ratios_not_a_ratio_of_means():
    rows = []
    for cond, auc_k, ref in (("a", 0.90, 0.90), ("b", 0.55, 0.60)):
        rows.append(dict(condition=cond, model="s1", config="w4a4", probe=PCA, k=10,
                         auc=auc_k, cum_var=0.3, best_C=1.0))
        rows.append(dict(condition=cond, model="teacher", config="fp", probe=RAW, k=40,
                         auc=ref, cum_var=np.nan, best_C=1.0))
    s = summarize(pd.DataFrame(rows), "teacher").set_index(["model", "config", "k"])
    assert s.ret_mean[("s1", "w4a4", 10)] == pytest.approx((1.0 + 0.5) / 2)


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
                             auc_mean=0.5 + r * 0.3, ret_mean=r,
                             ret_min=r - 0.05, ret_max=r + 0.05))
    return pd.DataFrame(rows)


def _labelled(fig):
    return [ln for ax in fig.axes for ln in ax.lines
            if ln.get_label() and not ln.get_label().startswith("_")]


def test_draw_pair_writes_both_figures_with_marked_series(drawn, tmp_path):
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note")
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


def test_variance_is_on_the_auroc_panel_only(drawn, tmp_path):
    """The retention panel carries the two probe lines and nothing else.

    Variance explained is the same curve in both panels, and on the retention panel it
    needs a second axis to live on -- a scale the panel makes no claim about. Repeating it
    spends the reader's attention twice for one fact, so it stays where the comparison
    against absolute AUROC is actually being made.
    """
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note")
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
    """The twin is gone, but the axis must still be the fixed 0-1 retention range rather
    than one fitted to the data -- that was never the twin's doing."""
    draw_pair(_summary_two_lines(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note")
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


# ── the endpoint tolerance is scoped, because it does not hold everywhere ──

def _gap_frame(ref_gap: float, other_gap: float):
    """Two cells at k=D, each with its own anchor, with the gaps set by hand."""
    rows = []
    for model, config, gap in (("teacher", "fp", ref_gap), ("s1", "w2a4", other_gap)):
        rows.append(dict(condition="a", model=model, config=config, probe=PCA, k=40,
                         auc=0.70 + gap, cum_var=1.0, best_C=1.0))
        rows.append(dict(condition="a", model=model, config=config, probe=RAW, k=40,
                         auc=0.70, cum_var=np.nan, best_C=1.0))
    return pd.DataFrame(rows)


def test_endpoint_tolerance_ignores_cells_the_identity_does_not_cover():
    """A w2a4 cell projected through the teacher's scaling is not required to meet its own
    anchor, so a large gap there must NOT raise the correctness warning -- it fires on
    correct behaviour and trains the reader to ignore the line that caught the whitening
    bug. The grid-wide maximum is still reported."""
    from rsqr_eval._probe_rank import diagnostics_note
    df = _gap_frame(ref_gap=0.002, other_gap=0.20)
    note = diagnostics_note(df, BY, check=df[df.config == "fp"])
    assert "ABOVE the 0.01 tolerance" not in note
    assert "0.2000" in note                      # still reported, descriptively
    assert "checked cells 0.0020" in note


def test_endpoint_tolerance_still_fires_on_the_reference_cell():
    """Non-vacuous: the check that caught the whitening bug must survive the scoping."""
    from rsqr_eval._probe_rank import diagnostics_note
    df = _gap_frame(ref_gap=0.20, other_gap=0.002)
    note = diagnostics_note(df, BY, check=df[df.config == "fp"])
    assert "ABOVE the 0.01 tolerance" in note


def test_unscoped_diagnostics_are_unchanged_for_the_single_cell_stage():
    """With no `check`, the note covers every cell, exactly as before scoping existed."""
    from rsqr_eval._probe_rank import diagnostics_note
    df = _gap_frame(ref_gap=0.20, other_gap=0.002)
    note = diagnostics_note(df, BY)
    assert "ABOVE the 0.01 tolerance" in note
    assert "checked cells" not in note


# ── the retention floor ────────────────────────────────────────────────────

def _floor_frame():
    """One condition, a teacher anchor at 0.80, a random control at 0.65, a cell at 0.70."""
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


def test_floor_defaults_to_chance_and_reproduces_the_old_number():
    """No --floor-models must leave every previously published retention untouched."""
    s = summarize(_floor_frame(), "teacher")
    assert float(s.ret_mean.iloc[0]) == pytest.approx((0.70 - 0.5) / (0.80 - 0.5))


def test_floor_models_replace_chance_and_are_averaged_over_seeds():
    """One draw is a coin flip, not a floor, so the seeds are averaged: (0.60+0.70)/2."""
    s = summarize(_floor_frame(), "teacher", floor_models=["rand_s0", "rand_s1"])
    assert float(s.ret_mean.iloc[0]) == pytest.approx((0.70 - 0.65) / (0.80 - 0.65))


def test_the_random_floor_shrinks_the_denominator_and_lowers_retention():
    """The whole point: chance credits learning with everything above 0.5, so it overstates
    retention. Against a real floor the same cell reads lower."""
    df = _floor_frame()
    chance = float(summarize(df, "teacher").ret_mean.iloc[0])
    floored = float(summarize(df, "teacher",
                              floor_models=["rand_s0", "rand_s1"]).ret_mean.iloc[0])
    assert floored < chance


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
    them -- the floor would silently fall back to chance."""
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


def test_a_condition_the_control_beats_is_excluded_not_averaged_in():
    """Planted from the real failure: Pillar-0 `gallstones` reads teacher 0.5806 against a
    random floor of 0.6189, so `ref - floor` is negative and its ratio is SIGN-INVERTED.
    Averaged in silently it drags the mean the wrong way and the figure still looks fine."""
    s = summarize(_inverted_frame(), "teacher", floor_models=["rand_s0"])
    # Only condition 'a' survives, so the mean is its ratio alone.
    assert float(s.ret_mean.iloc[0]) == pytest.approx((0.70 - 0.65) / (0.80 - 0.65))


def test_usable_conditions_reports_what_it_dropped():
    ref = pd.Series({"a": 0.80, "b": 0.58}, name="auc")
    fl = pd.Series({"a": 0.65, "b": 0.62})
    kept, dropped, margin = usable_conditions(ref, fl)
    assert list(kept) == ["a"]
    assert list(dropped.index) == ["b"]
    assert float(margin["b"]) == pytest.approx(-0.04)


def test_excluded_conditions_still_count_in_absolute_auroc():
    """Only the RATIO needs a denominator; the raw AUROC mean does not, and dropping a
    condition from it would silently change what the accuracy figure reports."""
    s = summarize(_inverted_frame(), "teacher", floor_models=["rand_s0"])
    assert float(s.auc_mean.iloc[0]) == pytest.approx((0.70 + 0.60) / 2)


def test_chance_floor_drops_nothing_on_real_shaped_margins():
    """Under the old chance floor every Pillar-0 teacher FP probe clears 0.52, so the guard
    must be inert and the previously published numbers unchanged."""
    s = summarize(_inverted_frame(), "teacher")
    assert s.ret_mean.notna().all()


def test_default_plot_models_draws_whatever_students_the_file_holds(tmp_path):
    """The default used to name the pilot's two students, so on a seed replicate (teacher +
    `s_rand_lr3e-5`) the stage exited non-zero AFTER writing its CSVs -- which fails any
    afterok chain while the data looks complete."""
    from rsqr_eval.probe_rank_grid import main
    X, y = planted()
    rng = np.random.default_rng(1)
    d = payload({
        "teacher|fp|fp|feat_teacher__fp": X,
        "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best":
            X + 0.60 * rng.standard_normal(X.shape),
        "s1|fp|fp|feat_s1__fp": X + 0.05 * rng.standard_normal(X.shape),
        "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": X + 0.40 * rng.standard_normal(X.shape),
    }, y)
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _ = sweep_grid(d, cells, ["planted"], [5, 40], teacher="teacher",
                       folds=5, repeats=1, seed=0, n_jobs=1)
    df.to_csv(tmp_path / "probe_rank_grid.csv", index=False)
    main(["--features", "unused.npz", "--out", str(tmp_path), "--figures-only"])
    assert (tmp_path / "fig_w4a4_s1_retention.png").exists()
    assert (tmp_path / "probe_rank_grid_mean.csv").exists()

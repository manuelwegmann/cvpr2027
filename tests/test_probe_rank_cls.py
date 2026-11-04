"""The multiclass rank sweep: what differs from the binary stages, and must not be assumed.

Things that change and can each be got wrong silently:

  * the metric is top-1 accuracy, reported against k only: no retention (METHOD F2), and
    chance (1/K) is only the accuracy axis's lower bound;
  * the labels arrive one-hot and must be *checked*, not `argmax`-ed on faith -- a
    multi-label table would produce a plausible number for the wrong question;
  * there is no condition axis, so the error bar is the spread across fold partitions;
  * C is chosen once per (cell, k) from the repeat-averaged accuracy, never per repeat;
  * the basis is the raw teacher-FP PCA (D7) and every cell's anchor is the unscaled probe
    on its own unprojected features, so k=D meets the anchor for EVERY cell.
"""

import json


import numpy as np
import pandas as pd
import pytest

from rsqr_eval import figures, probing, spectrum
from rsqr_eval._probe_rank import ENDPOINT_TOL, PCA, RAW, endpoint_gap
from rsqr_eval.probe_rank_cls import (KEYS, claim, class_index, collapse, draw, summarize,
                                      sweep)
from rsqr_eval.probe_rank_grid import select_cells

SHORT_C = [1e-2, 1.0]


def planted(n=300, d=20, k_classes=3, rank=3, seed=0):
    """Features whose class depends only on the leading `rank` directions."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    latent = rng.standard_normal((n, d))
    latent[:, :rank] *= 6.0
    latent[:, rank:] *= 0.4
    W = rng.standard_normal((rank, k_classes))
    y = (latent[:, :rank] @ W).argmax(1)
    onehot = np.zeros((n, k_classes), dtype=np.int8)
    onehot[np.arange(n), y] = 1
    return latent @ Q.T, onehot, y


def payload(cells: dict, onehot):
    out = {"labels": onehot,
           "label_names": np.array([f"c{i}" for i in range(onehot.shape[1])]),
           "cells": np.array(list(cells.keys()))}
    for entry in cells:
        out[entry.split("|")[3]] = cells[entry]
    return out


def two_model_payload(seed=0):
    X, onehot, _ = planted(seed=seed)
    rng = np.random.default_rng(seed + 1)
    quant = X + 0.35 * rng.standard_normal(X.shape)
    return payload({"teacher|fp|fp|feat_teacher__fp": X,
                    "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": quant}, onehot)


# ── labels ─────────────────────────────────────────────────────────────────

def test_class_index_converts_one_hot():
    _, onehot, y = planted()
    assert np.array_equal(class_index(onehot), y)


def test_class_index_refuses_a_multi_label_table():
    """The CT label table has many 1s per row and -1 for masked. Silently argmax-ing it
    would answer a different question with a plausible-looking number."""
    multi = np.array([[1, 1, 0], [0, 1, 0]], dtype=np.int8)
    with pytest.raises(SystemExit):
        class_index(multi)


def test_class_index_refuses_a_one_dimensional_vector():
    with pytest.raises(SystemExit):
        class_index(np.array([0, 1, 2]))


# ── accuracy against k, no retention ─────────────────────────────────────

def test_summarize_reports_accuracy_only_and_drops_the_anchor_rows():
    """F2: the reported quantity is the accuracy itself; there is no retention column, and
    the anchor rows (probe == raw) stay in the full CSV only."""
    rows = [dict(model="teacher", config="fp", probe=RAW, k=20, cum_var=np.nan,
                 acc=0.90, acc_sd=0.0),
            dict(model="s1", config="w4a4", probe=PCA, k=10, cum_var=0.3, acc=0.62,
                 acc_sd=0.01)]
    s = summarize(pd.DataFrame(rows))
    assert list(s.columns) == ["model", "config", "k", "cum_var", "acc", "acc_sd"]
    assert len(s) == 1 and float(s.acc.iloc[0]) == pytest.approx(0.62)
    assert not any(c.startswith("ret") for c in s.columns)


# ── C selection and the curve ──────────────────────────────────────────────

def test_collapse_picks_the_best_C_and_keeps_the_curve():
    tag = dict(model="m", config="fp", scheme="fp", probe=PCA, k=10, n_dims=10, cum_var=0.3)
    rows = [dict(tag, C=1e-2, acc=0.60, acc_sd=0.01),
            dict(tag, C=1.0, acc=0.75, acc_sd=0.02)]
    out = collapse(rows, SHORT_C)
    assert len(out) == 1
    assert float(out.best_C.iloc[0]) == 1.0
    assert float(out.acc.iloc[0]) == pytest.approx(0.75)
    assert float(out.acc_sd.iloc[0]) == pytest.approx(0.02)      # the winner's sd, not a mix
    assert float(out["acc_C0.01"].iloc[0]) == pytest.approx(0.60)
    assert float(out["acc_C1"].iloc[0]) == pytest.approx(0.75)


def test_collapse_keeps_one_row_per_cell_and_rank():
    base = dict(scheme="fp", n_dims=10, cum_var=0.3, acc_sd=0.0)
    rows = []
    for model in ("teacher", "s1"):
        for k in (10, 20):
            for C, acc in ((1e-2, 0.5), (1.0, 0.6)):
                rows.append(dict(base, model=model, config="fp", probe=PCA, k=k,
                                 C=C, acc=acc))
    out = collapse(rows, SHORT_C)
    assert len(out) == 4
    assert set(out.columns) >= set(KEYS)


# ── end to end through the fixed map ───────────────────────────────────────

def test_every_cell_meets_its_own_anchor_at_full_rank():
    """On the raw basis, k=D is a rotation of each cell's own centred features, so the
    unscaled probe reproduces the cell's anchor for the quantized cell too, not only for
    the reference (under the old standardised map it did not)."""
    d = two_model_payload()
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _, n_classes = sweep(d, cells, [5, 20], teacher="teacher", folds=5, repeats=1,
                             seed=0, n_jobs=1, c_grid=SHORT_C)
    assert n_classes == 3
    assert set(df[df.probe == RAW].model) == {"teacher", "s1"}
    assert endpoint_gap(df, ("model", "config"), col="acc") < 1e-9


def test_a_cell_is_projected_onto_the_raw_teacher_basis():
    """The PCA rows are probes on `project(S, basis of T)`: the raw teacher-FP components,
    not a standardised map and not the cell's own basis."""
    d = two_model_payload()
    T, S = d["feat_teacher__fp"], d["feat_s1__w4a4__ptq_best"]
    y = class_index(d["labels"])
    Vt, _ = spectrum.reference_basis(T)
    folds = probing.folds_for(y, 5, 1, 0)
    want = {C: float((probing.oof_predictions(spectrum.project(S, Vt)[:, :5], y, C,
                                              folds[0], probing.unscaled) == y).mean())
            for C in SHORT_C}
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _, _ = sweep(d, cells, [5], teacher="teacher", folds=5, repeats=1, seed=0,
                     n_jobs=1, c_grid=SHORT_C)
    row = df[(df.model == "s1") & (df.probe == PCA)].iloc[0]
    assert float(row["acc"]) == pytest.approx(max(want.values()))
    for C, v in want.items():
        assert float(row[f"acc_C{C:g}"]) == pytest.approx(v)
    sd = np.where(T.std(0) > 0, T.std(0), 1.0)
    Vs, _ = spectrum.reference_basis(T / sd)
    assert not np.allclose(spectrum.project(S, Vt)[:, :5],
                           spectrum.project(S / sd, Vs)[:, :5], atol=1e-6)


def test_the_anchor_is_the_unscaled_probe_on_unprojected_features():
    """D7 / question 6: the anchor goes through `probing.unscaled`, not `pipeline`."""
    d = two_model_payload()
    S = np.asarray(d["feat_s1__w4a4__ptq_best"], dtype=np.float64)
    y = class_index(d["labels"])
    folds = probing.folds_for(y, 5, 1, 0)[0]
    acc = {est: {C: float((probing.oof_predictions(S, y, C, folds, est) == y).mean())
                 for C in SHORT_C} for est in (probing.unscaled, probing.pipeline)}
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _, _ = sweep(d, cells, [5], teacher="teacher", folds=5, repeats=1, seed=0,
                     n_jobs=1, c_grid=SHORT_C)
    row = df[(df.model == "s1") & (df.probe == RAW)].iloc[0]
    for C in SHORT_C:
        assert float(row[f"acc_C{C:g}"]) == pytest.approx(acc[probing.unscaled][C])
    assert any(acc[probing.unscaled][C] != acc[probing.pipeline][C] for C in SHORT_C)


def test_accuracy_climbs_with_rank_and_saturates_at_the_planted_one():
    X, onehot, y = planted(rank=3)
    d = payload({"teacher|fp|fp|feat_teacher__fp": X}, onehot)
    cells = select_cells(d, ["teacher"], ["fp"], "ptq_best", "teacher")
    df, _, _ = sweep(d, cells, [1, 3, 20], teacher="teacher", folds=5, repeats=1,
                     seed=0, n_jobs=1, c_grid=SHORT_C)
    acc = df[df.probe == PCA].set_index("k").acc
    assert acc[1] < acc[3]
    assert acc[3] >= 0.95 * acc[20]


# ── figures ────────────────────────────────────────────────────────────────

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


def _summary():
    rows = []
    for model, acc in (("teacher", (0.40, 0.60, 0.70)), ("s1", (0.55, 0.80, 0.88))):
        for k, a, cv in zip((5, 10, 20), acc, (0.2, 0.3, 1.0)):
            rows.append(dict(model=model, config="w4a4", k=k, cum_var=cv, acc=a,
                             acc_sd=0.02))
    return pd.DataFrame(rows)


def test_one_accuracy_figure_whose_axis_starts_at_chance_and_is_not_fitted(drawn, tmp_path):
    draw(_summary(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note", chance=0.10)
    assert [p.rsplit("/", 1)[-1] for _, p, _ in drawn] == ["fig_w4a4_s1_acc.png"]
    fig = drawn[0][0]
    assert fig.axes[0].get_ylim() == pytest.approx((0.10, 1.0))
    assert fig.axes[1].get_ylim() == pytest.approx((0.0, 1.0))
    assert len(fig.axes[0].get_yticks()) == len(fig.axes[1].get_yticks())


def test_the_figure_carries_three_labelled_series_each_with_a_marker(drawn, tmp_path):
    draw(_summary(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note", chance=0.10)
    fig = drawn[0][0]
    labelled = [ln for ax in fig.axes for ln in ax.lines
                if ln.get_label() and not ln.get_label().startswith("_")]
    assert len(labelled) == 3
    for ln in labelled:
        assert ln.get_marker() not in (None, "None", "")


def test_claim_names_both_models_and_their_accuracies():
    text = claim(_summary(), "teacher", "s1", "w4a4")
    assert "teacher 0.600" in text and "s1 0.800" in text and "%" not in text


# ── the stage end to end ───────────────────────────────────────────────────

def test_the_stage_probes_every_config_draws_every_student_and_skips_floor_nets(
        tmp_path, monkeypatch):
    """Defaults: --configs all (the D3 grid in the file), --plot-models all; a stamped
    floor net is not probed (STL-10 has no floor, METHOD F0); provenance names the raw
    basis and carries no chance/retention entry."""
    from rsqr_eval.probe_rank_cls import main
    X, onehot, _ = planted(n=240)
    rng = np.random.default_rng(5)
    cells = {"teacher|fp|fp|feat_teacher__fp": X,
             "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best":
                 X + 0.6 * rng.standard_normal(X.shape),
             "teacher|w3a3|ptq_best|feat_teacher__w3a3__ptq_best":
                 X + 0.9 * rng.standard_normal(X.shape),
             "s1|fp|fp|feat_s1__fp": X + 0.05 * rng.standard_normal(X.shape),
             "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": X + 0.3 * rng.standard_normal(X.shape),
             "s1|w3a3|ptq_best|feat_s1__w3a3__ptq_best": X + 0.5 * rng.standard_normal(X.shape),
             "rand_s0|fp|fp|feat_rand_s0__fp": rng.standard_normal(X.shape)}
    d = payload(cells, onehot)
    d.update(names=np.array([f"s{i}" for i in range(len(onehot))]),
             floor_models=np.array(["rand_s0"]), feature_set=np.array("holdout"),
             split_id=np.array("test_split"))
    np.savez(tmp_path / "features.npz", **d)
    out = tmp_path / "rep"
    from rsqr_eval import probe_rank_cls
    real, seen = probe_rank_cls.sweep, {}

    def recording_sweep(*a, **kw):          # record the defaults, run one repeat for speed
        seen.update(kw)
        return real(*a, **dict(kw, repeats=1))

    monkeypatch.setattr(probe_rank_cls, "sweep", recording_sweep)
    main(["--features", str(tmp_path / "features.npz"), "--out", str(out),
          "--ks", "3,full", "--n-jobs", "1"])
    # Same fold scheme as analyze_cls (5 folds x 5 repeats, seed 0), as both help texts say.
    assert (seen["folds"], seen["repeats"], seen["seed"]) == (5, 5, 0)
    probes = pd.read_csv(out / "probe_rank_cls.csv")
    assert set(probes.model) == {"teacher", "s1"}
    assert set(probes[probes.model == "s1"].config) == {"fp", "w4a4", "w3a3"}
    prov = json.loads((out / "probe_rank_cls_provenance.json").read_text())
    assert "raw" in prov["basis"] and prov["descriptive"] is True
    assert not {"chance", "exploratory"} & set(prov)
    assert prov["folds"] == 5
    assert prov["endpoint_gap_max"] == pytest.approx(
        endpoint_gap(probes, ("model", "config"), col="acc"))
    assert prov["endpoint_gap_max"] < ENDPOINT_TOL       # full C grid: solver tolerance
    mean = pd.read_csv(out / "probe_rank_cls_mean.csv")
    assert "ret" not in mean.columns
    figs = sorted(p.name for p in out.glob("fig_*.png"))
    assert figs == ["fig_fp_s1_acc.png", "fig_w3a3_s1_acc.png", "fig_w4a4_s1_acc.png"]


def _figures_only_dir(tmp_path, basis):
    """A finished sweep with two students, ready for --figures-only."""
    X, onehot, _ = planted()
    rng = np.random.default_rng(6)
    d = payload({"teacher|fp|fp|feat_teacher__fp": X,
                 "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best":
                     X + 0.3 * rng.standard_normal(X.shape),
                 "s2|w4a4|ptq_best|feat_s2__w4a4__ptq_best":
                     X + 0.5 * rng.standard_normal(X.shape),
                 "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best":
                     X + 0.6 * rng.standard_normal(X.shape)}, onehot)
    cells = select_cells(d, ["teacher", "s1", "s2"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _, n_classes = sweep(d, cells, [5, 20], teacher="teacher", folds=5, repeats=1,
                             seed=0, n_jobs=1, c_grid=SHORT_C)
    df.to_csv(tmp_path / "probe_rank_cls.csv", index=False)
    (tmp_path / "probe_rank_cls_provenance.json").write_text(
        json.dumps({"basis": basis, "n_classes": n_classes}))
    return tmp_path


SELECTION = "chosen for drawing after seeing the results"


def test_the_selection_caption_appears_only_when_the_drawing_is_narrowed(drawn, tmp_path):
    from rsqr_eval.probe_rank_cls import main
    out = _figures_only_dir(tmp_path, "teacher/fp (raw, unstandardised)")
    main(["--features", "unused.npz", "--out", str(out), "--figures-only"])
    assert len(drawn) == 2 and not any(SELECTION in c for _, _, c in drawn)
    drawn.clear()
    main(["--features", "unused.npz", "--out", str(out), "--figures-only",
          "--plot-models", "s1"])
    assert len(drawn) == 1 and SELECTION in drawn[0][2]
    drawn.clear()
    main(["--features", "unused.npz", "--out", str(out), "--figures-only",
          "--models", "teacher,s1"])                  # narrowing what is probed is selection too
    assert drawn and all(SELECTION in c for _, _, c in drawn)


def test_figures_only_refuses_probes_made_on_another_basis(tmp_path):
    """A pre-D7 CSV (standardised basis, pipeline anchor) must not be redrawn under the raw
    basis's captions."""
    from rsqr_eval.probe_rank_cls import main
    out = _figures_only_dir(tmp_path, "teacher/fp standardized")
    with pytest.raises(SystemExit, match="raw teacher-FP basis"):
        main(["--features", "unused.npz", "--out", str(out), "--figures-only"])

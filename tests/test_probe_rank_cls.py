"""The multiclass rank sweep: what differs from the binary stages, and must not be assumed.

Four things change and each one can be got wrong silently:

  * the metric is top-1 accuracy, so `chance` is 1/K and retention measured against 0 would
    credit a cell sitting on the floor with a tenth of the reference;
  * the labels arrive one-hot and must be *checked*, not `argmax`-ed on faith -- a
    multi-label table would produce a plausible number for the wrong question;
  * there is no condition axis, so the error bar is the spread across fold partitions;
  * C is chosen once per (cell, k) from the repeat-averaged accuracy, never per repeat.
"""

import numpy as np
import pandas as pd
import pytest

from rsqr_eval import figures, probing, spectrum
from rsqr_eval._probe_rank import PCA, RAW, endpoint_gap, standardize
from rsqr_eval.probe_rank_cls import (KEYS, claim, class_index, collapse, draw_pair,
                                      summarize, sweep)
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


# ── chance is 1/K, not 0.5 and not 0 ───────────────────────────────────────

def _frame(rows):
    return pd.DataFrame(rows)


def _cells_frame(teacher_ref=0.90, cells=()):
    rows = [dict(model="teacher", config="fp", probe=RAW, k=20, cum_var=np.nan,
                 acc=teacher_ref, acc_sd=0.0)]
    for model, config, k, acc in cells:
        rows.append(dict(model=model, config=config, probe=PCA, k=k, cum_var=0.3,
                         acc=acc, acc_sd=0.01))
    return _frame(rows)


def test_retention_is_measured_above_chance():
    """A cell on the floor scores 0, not 1/K of the reference."""
    df = _cells_frame(0.90, [("s1", "w4a4", 10, 0.10)])
    s = summarize(df, "teacher", chance=0.10)
    assert float(s.ret.iloc[0]) == pytest.approx(0.0)


def test_retention_is_one_when_a_cell_matches_the_reference():
    df = _cells_frame(0.90, [("s1", "w4a4", 10, 0.90)])
    s = summarize(df, "teacher", chance=0.10)
    assert float(s.ret.iloc[0]) == pytest.approx(1.0)


def test_retention_uses_the_common_teacher_fp_denominator():
    """Both models divide by the same number, so neither is pinned to 1.0 at k=D."""
    df = _cells_frame(0.90, [("teacher", "w4a4", 10, 0.50), ("s1", "w4a4", 10, 0.82)])
    s = summarize(df, "teacher", chance=0.10).set_index(["model", "k"])
    assert float(s.ret[("teacher", 10)]) == pytest.approx((0.50 - 0.10) / (0.90 - 0.10))
    assert float(s.ret[("s1", 10)]) == pytest.approx((0.82 - 0.10) / (0.90 - 0.10))


def test_summarize_refuses_without_the_reference_anchor():
    df = _cells_frame(0.90, [("s1", "w4a4", 10, 0.5)])
    with pytest.raises(SystemExit):
        summarize(df[df.model != "teacher"], "teacher", chance=0.10)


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

def test_reference_cell_meets_its_own_anchor_at_full_rank():
    """Rotation invariance holds for the cell the map was built from, and the multiclass
    path must not have broken it."""
    d = two_model_payload()
    cells = select_cells(d, ["teacher", "s1"], ["fp", "w4a4"], "ptq_best", "teacher")
    df, _, n_classes = sweep(d, cells, [5, 20], teacher="teacher", folds=5, repeats=1,
                             seed=0, n_jobs=1, c_grid=SHORT_C)
    assert n_classes == 3
    ref = df[(df.model == "teacher") & (df.config == "fp")]
    assert endpoint_gap(ref, ("model", "config"), col="acc") < 0.02


def test_a_cell_is_projected_through_the_teachers_map():
    d = two_model_payload()
    T, S = d["feat_teacher__fp"], d["feat_s1__w4a4__ptq_best"]
    sd = np.where(T.std(0) > 0, T.std(0), 1.0)
    Vt, _ = spectrum.reference_basis(T / sd)
    Vt_own, _ = spectrum.reference_basis(standardize(S))
    assert not np.allclose(spectrum.project(S / sd, Vt),
                           spectrum.project(standardize(S), Vt_own), atol=1e-6)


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
                             acc_sd=0.02, ret=(a - 0.1) / 0.8, ret_sd=0.02 / 0.8))
    return pd.DataFrame(rows)


def test_accuracy_axis_starts_at_chance_and_is_not_fitted(drawn, tmp_path):
    draw_pair(_summary(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note",
              chance=0.10)
    fig = [f for f, p, _ in drawn if p.endswith("_acc.png")][0]
    assert fig.axes[0].get_ylim() == pytest.approx((0.10, 1.0))
    assert fig.axes[1].get_ylim() == pytest.approx((0.0, 1.0))
    assert len(fig.axes[0].get_yticks()) == len(fig.axes[1].get_yticks())


def test_retention_figure_shares_one_scale(drawn, tmp_path):
    draw_pair(_summary(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note",
              chance=0.10)
    fig = [f for f, p, _ in drawn if p.endswith("_retention.png")][0]
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()


def test_both_figures_carry_three_labelled_series_each_with_a_marker(drawn, tmp_path):
    draw_pair(_summary(), "teacher", "s1", "w4a4", str(tmp_path), "head ", "note",
              chance=0.10)
    assert len(drawn) == 2
    for fig, _, _ in drawn:
        labelled = [ln for ax in fig.axes for ln in ax.lines
                    if ln.get_label() and not ln.get_label().startswith("_")]
        assert len(labelled) == 3
        for ln in labelled:
            assert ln.get_marker() not in (None, "None", "")


def test_claim_names_both_models_and_their_numbers():
    text = claim(_summary(), "teacher", "s1", "w4a4")
    assert "teacher" in text and "s1" in text and "%" in text

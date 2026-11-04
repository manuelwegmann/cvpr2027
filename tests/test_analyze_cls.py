"""STL-10 stage 3 (METHOD F2, D4): the multiclass probe and the descriptive endpoints.

What must hold, and could each go wrong without an error:

  * the probe is D4's: 5 folds x 5 repeats, 5 inner folds, nested C primary, swept C
    descriptive -- and splitting the nested work per repeat changes no number;
  * swept C is chosen once per cell from the repeat-averaged curve, never per repeat;
  * DiD = (T_fp - T_q) - (S_fp - S_q) and the gap = S_q - T_q, per student, on both
    estimators, written to endpoints.csv at w4a4 and w3a4;
  * a config outside the shared ordering, a second scheme, a duplicate cell or a missing
    teacher fp is refused rather than silently dropped or averaged; floor nets are left out.
"""

import json

import numpy as np
import pandas as pd
import pytest

from rsqr_eval import analyze_cls, probing
from rsqr_eval.analyze_cls import (add_drops, class_index, endpoints, main, probe, select)

SHORT_C = [1e-2, 1.0]


def planted(n=150, d=8, k_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n, d))
    latent[:, :2] *= 4.0
    y = (latent[:, :2] @ rng.standard_normal((2, k_classes))).argmax(1)
    onehot = np.zeros((n, k_classes), dtype=np.int8)
    onehot[np.arange(n), y] = 1
    return latent, onehot, y


def payload(cells: dict, onehot, **extra):
    out = {"labels": onehot,
           "label_names": np.array([f"c{i}" for i in range(onehot.shape[1])]),
           "cells": np.array(list(cells.keys()))}
    for entry, X in cells.items():
        out[entry.split("|")[3]] = X
    out.update(extra)
    return out


# ── labels and cell selection ──────────────────────────────────────────────

def test_class_index_refuses_a_multi_label_table():
    with pytest.raises(SystemExit):
        class_index(np.array([[1, 1, 0], [0, 1, 0]], dtype=np.int8))


def _cells(*entries):
    X, onehot, _ = planted()
    return payload({e: X for e in entries}, onehot)


def test_select_keeps_one_cell_per_model_and_config_in_file_order():
    d = _cells("teacher|fp|fp|feat_teacher__fp",
               "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best",
               "s1|fp|fp|feat_s1__fp")
    got = [(c["model"], c["config"]) for c in select(d, "teacher", "ptq_best")]
    assert got == [("teacher", "fp"), ("teacher", "w4a4"), ("s1", "fp")]


@pytest.mark.parametrize("bad", [
    "teacher|w5a5|ptq_best|feat_teacher__w5a5__ptq_best",       # not in CONFIG_ORDER
    "teacher|w4a4|ptq_naive|feat_teacher__w4a4__ptq_naive",     # a second scheme (D1)
    "teacher|fp|fp|feat_teacher__fp_dup",                       # duplicate (model, config)
])
def test_select_refuses_what_it_would_otherwise_drop_or_average(bad):
    d = _cells("teacher|fp|fp|feat_teacher__fp", bad)
    with pytest.raises(SystemExit):
        select(d, "teacher", "ptq_best")


def test_select_refuses_a_file_without_the_teacher_fp_cell():
    d = _cells("teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best")
    with pytest.raises(SystemExit):
        select(d, "teacher", "ptq_best")


def test_select_leaves_stamped_floor_nets_out_and_refuses_a_floor_teacher():
    """STL-10 has no random-init floor (METHOD F0): a stamped floor net is not a student."""
    X, onehot, _ = planted()
    entries = {"teacher|fp|fp|feat_teacher__fp": X, "rand_s0|fp|fp|feat_rand_s0__fp": X}
    d = payload(entries, onehot, floor_models=np.array(["rand_s0"]))
    assert [c["model"] for c in select(d, "teacher", "ptq_best")] == ["teacher"]
    d = payload(entries, onehot, floor_models=np.array(["teacher"]))
    with pytest.raises(SystemExit):
        select(d, "teacher", "ptq_best")


# ── the probe ──────────────────────────────────────────────────────────────

def _probe_payload():
    X, onehot, y = planted()
    rng = np.random.default_rng(1)
    d = payload({"teacher|fp|fp|feat_teacher__fp": X,
                 "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best":
                     X + 1.5 * rng.standard_normal(X.shape)}, onehot)
    return d, y


def test_nested_split_per_repeat_reproduces_the_one_call_estimator():
    """`probe` runs nested C per (cell, repeat); its mean and s.d. must be exactly
    `probing.nested_accuracy` over all repeats at once."""
    d, y = _probe_payload()
    cells = select(d, "teacher", "ptq_best")
    df = probe(d, cells, y, folds=5, repeats=3, inner_folds=3, seed=7, n_jobs=1,
               c_grid=SHORT_C)
    for cell in cells:
        X = np.asarray(d[cell["key"]], dtype=np.float64)
        want = probing.nested_accuracy(X, y, probing.folds_for(y, 5, 3, 7), 3, 7)
        row = df[df.config == cell["config"]].iloc[0]
        assert (row.acc_nested, row.acc_nested_sd) == pytest.approx(want, abs=1e-12)


def test_swept_C_is_chosen_from_the_repeat_averaged_curve():
    d, y = _probe_payload()
    cells = select(d, "teacher", "ptq_best")
    df = probe(d, cells, y, folds=5, repeats=3, inner_folds=3, seed=7, n_jobs=1,
               c_grid=SHORT_C)
    X = np.asarray(d["feat_teacher__w4a4__ptq_best"], dtype=np.float64)
    fold_sets = probing.folds_for(y, 5, 3, 7)
    per = {C: [float((probing.oof_predictions(X, y, C, f) == y).mean()) for f in fold_sets]
           for C in SHORT_C}
    best = max(SHORT_C, key=lambda C: np.mean(per[C]))
    row = df[df.config == "w4a4"].iloc[0]
    assert row.best_C == best
    assert row.acc == pytest.approx(np.mean(per[best]))
    assert row.acc_sd == pytest.approx(np.std(per[best], ddof=1))
    for C in SHORT_C:
        assert row[f"acc_C{C:g}"] == pytest.approx(np.mean(per[C]))


def test_swept_C_ignores_a_single_repeats_winner(monkeypatch):
    """Repeat 0 and the largest spread both favour C=1e-2; the repeat-averaged curve
    favours C=1. Only the averaged rule may win, and acc_sd is the spread AT that C."""
    curves = {1e-2: [0.90, 0.50, 0.50], 1.0: [0.70, 0.70, 0.71]}
    monkeypatch.setattr(analyze_cls, "_swept",
                        lambda X, y, fold_sets, C, i: ("swept", i, C, curves[C]))
    monkeypatch.setattr(analyze_cls, "_nested",
                        lambda X, y, folds, inner, seed, i, r: ("nested", i, r, 0.5))
    d, y = _probe_payload()
    cells = select(d, "teacher", "ptq_best")[:1]
    row = probe(d, cells, y, folds=5, repeats=3, inner_folds=3, seed=0, n_jobs=1,
                c_grid=SHORT_C).iloc[0]
    assert row.best_C == 1.0
    assert row.acc == pytest.approx(np.mean(curves[1.0]))
    assert row.acc_sd == pytest.approx(np.std(curves[1.0], ddof=1))
    assert row["acc_C0.01"] == pytest.approx(np.mean(curves[1e-2]))


# ── endpoints ──────────────────────────────────────────────────────────────

NESTED = {"teacher": {"fp": 0.90, "w4a4": 0.70, "w3a4": 0.50},
          "s1": {"fp": 0.88, "w4a4": 0.85, "w3a4": 0.60}}
# The swept accuracies differ from the nested ones by a NON-constant amount, so a swap of
# the two estimators changes every derived number.
SWEPT = {"teacher": {"fp": 0.92, "w4a4": 0.75, "w3a4": 0.51},
         "s1": {"fp": 0.89, "w4a4": 0.80, "w3a4": 0.66}}


def _frame():
    return pd.DataFrame([dict(model=m, config=c, acc_nested=NESTED[m][c], acc=SWEPT[m][c])
                         for m in NESTED for c in NESTED[m]])


def test_endpoints_are_the_did_and_the_quantized_gap_on_both_estimators():
    e = endpoints(_frame(), "teacher", ["w4a4", "w3a4", "w2a2"]).set_index(
        ["config", "estimator", "endpoint"]).value
    assert e[("w4a4", "nested", "did")] == pytest.approx((0.90 - 0.70) - (0.88 - 0.85))
    assert e[("w4a4", "nested", "gap")] == pytest.approx(0.85 - 0.70)
    assert e[("w3a4", "nested", "did")] == pytest.approx((0.90 - 0.50) - (0.88 - 0.60))
    assert e[("w3a4", "swept", "gap")] == pytest.approx(0.66 - 0.51)
    assert e[("w4a4", "swept", "did")] == pytest.approx((0.92 - 0.75) - (0.89 - 0.80))
    assert "w2a2" not in set(e.index.get_level_values(0))          # absent: no row
    assert len(e) == 2 * 2 * 2


def test_drops_are_against_each_models_own_fp():
    df = add_drops(_frame()).set_index(["model", "config"])
    assert df.loc[("s1", "w4a4"), "drop_from_own_fp_nested"] == pytest.approx(0.03)
    assert df.loc[("s1", "w4a4"), "drop_from_own_fp"] == pytest.approx(0.09)
    assert df.loc[("teacher", "w3a4"), "drop_from_own_fp_nested"] == pytest.approx(0.40)
    assert df.loc[("teacher", "w3a4"), "drop_from_own_fp"] == pytest.approx(0.41)


# ── the stage end to end ───────────────────────────────────────────────────

def test_the_stage_writes_d4_defaults_and_the_f2_endpoints(tmp_path, monkeypatch):
    """A student that degrades less under quantization gives a positive DiD and gap; the
    defaults are D4's; no qit-head column survives; endpoints at w4a4 and w3a4 only."""
    X, onehot, _ = planted(n=120)
    rng = np.random.default_rng(3)
    noise = lambda s: X + s * rng.standard_normal(X.shape)
    cells = {"teacher|fp|fp|feat_teacher__fp": X,
             "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best": noise(3.0),
             "teacher|w3a4|ptq_best|feat_teacher__w3a4__ptq_best": noise(4.0),
             "s1|fp|fp|feat_s1__fp": X,
             "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": noise(0.2),
             "s1|w3a4|ptq_best|feat_s1__w3a4__ptq_best": noise(0.3)}
    np.savez(tmp_path / "features.npz",
             **payload(cells, onehot, names=np.array([f"i{i}" for i in range(len(X))]),
                       feature_set=np.array("holdout"), split_id=np.array("test_split")))
    out = tmp_path / "report"
    seen = {}

    def recording_probe(*a, **kw):
        seen.update(kw)
        return probe(*a, **kw)

    monkeypatch.setattr(analyze_cls, "probe", recording_probe)
    main(["--features", str(tmp_path / "features.npz"), "--out", str(out),
          "--n-jobs", "1"])
    # What the probe RAN with, not only what argparse parsed (METHOD D4).
    assert (seen["folds"], seen["repeats"], seen["inner_folds"], seen["seed"]) == (5, 5, 5, 0)

    acc = pd.read_csv(out / "accuracy.csv")
    assert len(acc) == 6
    assert {"acc_nested", "acc_nested_sd", "acc", "best_C",
            "drop_from_own_fp_nested"} <= set(acc.columns)
    assert not {"acc_logreg", "acc_logreg_sd"} & set(acc.columns)
    cfg = json.loads((out / "summary.json").read_text())["config"]
    assert (cfg["folds"], cfg["repeats"], cfg["inner_folds"]) == (5, 5, 5)
    assert not {"hidden", "epochs", "no_logreg", "seeds"} & set(cfg)

    e = pd.read_csv(out / "endpoints.csv")
    assert set(e.config) == {"w4a4", "w3a4"}
    assert set(e.estimator) == {"nested", "swept"} and set(e.endpoint) == {"did", "gap"}
    nested = e[e.estimator == "nested"].set_index(["config", "endpoint"]).value
    assert (nested > 0).all()
    piv = acc.pivot(index="model", columns="config", values="acc_nested")
    assert nested[("w4a4", "gap")] == pytest.approx(piv.loc["s1", "w4a4"]
                                                    - piv.loc["teacher", "w4a4"])


def test_a_missing_endpoint_config_is_warned_about(tmp_path, monkeypatch, capsys):
    """F2 names w4a4 and w3a4; a grid without w3a4 must say so, not just omit the rows."""
    X, onehot, _ = planted(n=60)
    cells = {"teacher|fp|fp|feat_teacher__fp": X,
             "teacher|w4a4|ptq_best|feat_teacher__w4a4__ptq_best": X,
             "s1|fp|fp|feat_s1__fp": X, "s1|w4a4|ptq_best|feat_s1__w4a4__ptq_best": X}
    np.savez(tmp_path / "features.npz",
             **payload(cells, onehot, feature_set=np.array("holdout"),
                       split_id=np.array("test_split")))
    canned = pd.DataFrame([dict(model=m, config=c, scheme="x", acc_nested=0.5,
                                acc_nested_sd=0.0, acc=0.5, acc_sd=0.0, best_C=1.0)
                           for m in ("teacher", "s1") for c in ("fp", "w4a4")])
    monkeypatch.setattr(analyze_cls, "probe", lambda *a, **kw: canned)
    main(["--features", str(tmp_path / "features.npz"), "--out", str(tmp_path / "r")])
    assert "endpoint configs ['w3a4'] are not in this grid" in capsys.readouterr().out
    assert set(pd.read_csv(tmp_path / "r" / "endpoints.csv").config) == {"w4a4"}

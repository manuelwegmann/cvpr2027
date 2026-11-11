"""The method stages end to end on the tiny backbone: labels -> train -> extract.

Each stage's helpers are tested elsewhere; these drive the CLIs the chains run, and check
what they hand to the next stage:

  * labels: `-1` and blanks stay masked, a scan without a row is all `-1` (METHOD A6);
  * train: the METHOD defaults reach `rsqr.fit` (C5 early stopping, window/patience, the
    replicate seed, the exemptions), and the student is written beside the split it trained
    on (H) with a precision-keyed teacher cache (C7);
  * extract: the D3 grid over every model, floor nets at fp only and stamped (D6), the
    partition stamps (H), the policy search and calibration on disk (D1/D2), agreement
    without the raw cosine columns (D8).
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rsqr_eval import labels, splits                                   # noqa: E402
from test_finetune import _tiny_split, tb                              # noqa: E402,F401

TB = "_fixtures.tiny_backbone"


# ── labels (A6) ──────────────────────────────────────────────────────────────

def test_labels_keep_minus_one_and_blanks_masked(tmp_path):
    csv = tmp_path / "labels.csv"
    # "?" is not a pandas NA token, so it reaches the numeric coercion; "n/a" is one.
    pd.DataFrame({"VolumeName": ["a", "b", "c"], "x": [1, 0, -1], "y": [0, None, 1],
                  "z": ["1", "n/a", "?"]}).to_csv(csv, index=False)
    m, names = labels.load(["a", "b", "c", "unlisted"], str(csv))
    assert names == ["x", "y", "z"]
    np.testing.assert_array_equal(m, [[1, 0, 1], [0, -1, -1], [-1, 1, -1],
                                      [-1, -1, -1]])
    c = labels.counts(m, names).set_index("condition")
    assert (c.loc["y", "n_pos"], c.loc["y", "n_neg"], c.loc["y", "n_labelled"]) == (1, 1, 2)
    assert c.loc["x", "n_labelled"] == 2                     # -1 is never a negative


def test_labels_refuse_a_value_that_is_not_a_label(tmp_path):
    csv = tmp_path / "labels.csv"
    csv.write_text("VolumeName,x\na,1\nb,2\n")
    with pytest.raises(SystemExit, match="only -1 / 0 / 1"):
        labels.load(["a", "b"], str(csv))


# ── train ────────────────────────────────────────────────────────────────────

def _train_argv(split, out, *extra):
    return ["train", "--model", TB, "--split", str(split), "--seed", "0",
            "--out", str(out), "--w-bits", "4", "5", "--a-bits", "4", "5",
            "--epochs", "2", "--batch-size", "8", "--lr", "1e-3", *extra]


def test_train_hands_the_method_defaults_to_fit(tmp_path, monkeypatch, tb):
    """C5 (on, window 3, patience 5), C8 (the replicate seed), B6 (the adapter's
    exemptions) and exactly the split's train scans. Seed and exemptions are set away from
    rsqr.fit's own defaults, so a dropped argument cannot pass by coincidence."""
    import rsqr
    from rsqr_eval import train
    seen = {}
    monkeypatch.setattr(rsqr, "fit", lambda model, ds, **kw: seen.update(kw, ds=ds))
    monkeypatch.setattr(tb, "HIGH_PRECISION_LAYERS", ("a",))
    monkeypatch.setattr(tb, "HIGH_PRECISION_BITS", 6)
    split, _ = _tiny_split(tmp_path, tb)
    s = splits.load_ptq_split(str(split))
    s["seed"] = 7
    splits.write_ptq_split(s, str(split))
    argv = _train_argv(split, tmp_path / "s")
    argv[argv.index("--seed") + 1] = "7"
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    assert seen["early_stopping"] is True
    assert (seen["val_window"], seen["patience"], seen["seed"]) == (3, 5, 7)
    assert (seen["w_bits"], seen["a_bits"]) == ((4, 5), (4, 5))
    assert (seen["exempt"], seen["exempt_bits"]) == (("a",), 6)
    ds = seen["ds"]
    assert [tb.sample_name(ds.dataset, i) for i in ds.indices] == list(s["train_names"])


def test_train_passes_the_worker_count_to_fit(tmp_path, monkeypatch, tb):
    """`--workers` reaches rsqr.fit (default 4); fit refuses a negative count before any
    work. Throughput only, so nothing else may change with it."""
    import rsqr
    from rsqr_eval import train
    split, _ = _tiny_split(tmp_path, tb)
    for extra, want in (([], 4), (["--workers", "3"], 3)):
        seen = {}
        monkeypatch.setattr(rsqr, "fit", lambda model, ds, **kw: seen.update(kw))
        monkeypatch.setattr(sys, "argv", _train_argv(split, tmp_path / f"s{want}", *extra))
        train.main()
        assert seen["num_workers"] == want
    monkeypatch.undo()
    with pytest.raises(ValueError, match="num_workers"):
        rsqr.fit(torch.nn.Linear(2, 2), [], num_workers=-1)


def test_train_passes_the_loader_memory_knobs_to_fit(tmp_path, monkeypatch, tb):
    """`--prefetch-factor` and `--no-pin-memory` reach rsqr.fit (defaults 2 and pinned:
    PyTorch's own); fit refuses a prefetch below 1. Host RAM only (job 408)."""
    import rsqr
    from rsqr_eval import train
    split, _ = _tiny_split(tmp_path, tb)
    for extra, want in (([], (2, True)),
                        (["--prefetch-factor", "1", "--no-pin-memory"], (1, False))):
        seen = {}
        monkeypatch.setattr(rsqr, "fit", lambda model, ds, **kw: seen.update(kw))
        monkeypatch.setattr(sys, "argv", _train_argv(split, tmp_path / f"p{want[0]}", *extra))
        train.main()
        assert (seen["prefetch_factor"], seen["pin_memory"]) == want
        assert seen["loader_timeout"] == 600.0               # rsqr.fit.LOADER_TIMEOUT
    seen = {}
    monkeypatch.setattr(sys, "argv", _train_argv(split, tmp_path / "t", "--loader-timeout", "90"))
    train.main()
    assert seen["loader_timeout"] == 90.0
    monkeypatch.undo()
    with pytest.raises(ValueError, match="prefetch_factor"):
        rsqr.fit(torch.nn.Linear(2, 2), [], prefetch_factor=0)


def _trained_student(tmp_path, tb, monkeypatch):
    from rsqr_eval import train
    split, _ = _tiny_split(tmp_path, tb)
    out = tmp_path / "student"
    monkeypatch.setattr(sys, "argv", _train_argv(split, out, "--teacher-cache",
                                                 str(out / "teacher_cache.pt")))
    train.main()
    return split, out


def test_train_writes_a_stamped_student_and_a_keyed_cache(tmp_path, tb, monkeypatch):
    split, out = _trained_student(tmp_path, tb, monkeypatch)
    for f in ("checkpoint_best.pt", "results.json", splits.TRAINING_SPLIT,
              "teacher_cache.pt", "teacher_cache.pt.key"):
        assert (out / f).exists(), f
    sid = splits.load_ptq_split(str(split))["split_id"]
    assert json.loads((out / splits.TRAINING_SPLIT).read_text())["split_id"] == sid
    splits.assert_checkpoint_split(str(out / "checkpoint_best.pt"),
                                   splits.load_ptq_split(str(split)), tag="t")
    res = json.loads((out / "results.json").read_text())
    assert (out / "teacher_cache.pt.key").read_text().strip() == res["teacher_cache_key"]
    assert res["teacher_cache_precision"] == "fp32"         # C7: keyed by precision (CPU)
    assert (res["seed"], res["early_stopping"]) == (0, True)


# ── extract ──────────────────────────────────────────────────────────────────

def test_extract_writes_the_grid_the_analysis_stages_read(tmp_path, tb, monkeypatch):
    """Teacher, the trained student and one floor net through the real extract CLI: the
    right rows for the right scans from the right models, calibration on calib and the
    policy search on dev only (D2: no holdout scan may shape the quantizer)."""
    from rsqr_eval import _analysis, extract
    split, student = _trained_student(tmp_path, tb, monkeypatch)
    sp = splits.load_ptq_split(str(split))
    seen = {"calib": [], "dev": [], "timeout": []}
    real_cal, real_sel = extract.calibrate_many, extract.select_policy

    def cal(nets, loader, **kw):
        seen["calib"].append(list(loader.dataset.indices))
        seen["timeout"].append(loader.timeout)
        return real_cal(nets, loader, **kw)

    def sel(model, loader, *a, **kw):
        seen["dev"].append(list(loader.dataset.indices))
        seen["timeout"].append(loader.timeout)
        return real_sel(model, loader, *a, **kw)

    monkeypatch.setattr(extract, "calibrate_many", cal)
    monkeypatch.setattr(extract, "select_policy", sel)
    out = tmp_path / "grid"
    argv = ["extract", "--model", TB, "--split", str(split), "--out", str(out),
            "--ckpt", "teacher", "--ckpt", f"s1={student / 'checkpoint_best.pt'}",
            "--ckpt", "rand_s0=random#0", "--configs", "fp,w4a4,w3a4", "--allow-cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    extract.main()

    idx = lambda names: [int(n[1:]) for n in names]                     # noqa: E731
    assert seen["calib"] and all(i == idx(sp["calib_names"]) for i in seen["calib"])
    assert seen["dev"] and all(i == idx(sp["dev_names"]) for i in seen["dev"])
    assert set(seen["timeout"]) == {600.0}       # extract's loaders carry the hang guard
    from rsqr_eval import fold_bn
    assert fold_bn._loader(list(range(4)), [0, 1], 1, workers=2).timeout == 600.0
    assert fold_bn._loader(list(range(4)), [0, 1], 1, workers=0).timeout == 0

    z = _analysis.open_features(str(out / "features.npz"))     # stamps present (H)
    sid = splits.load_ptq_split(str(split))["split_id"]
    assert (str(z["feature_set"]), str(z["split_id"])) == ("holdout", sid)
    cells = {tuple(str(c).split("|")[:3]) for c in z["cells"]}
    for m in ("teacher", "s1"):
        assert {(m, "fp", "fp"), (m, "w4a4", "ptq_best"), (m, "w3a4", "ptq_best")} <= cells
    assert {c for c in cells if c[0] == "rand_s0"} == {("rand_s0", "fp", "fp")}      # D6
    assert [str(f) for f in z["floor_models"]] == ["rand_s0"]
    ho = splits.load_ptq_split(str(split))["holdout_names"]
    assert [str(n) for n in z["names"]] == list(ho)
    for key in (k for k in z.files if k.startswith("feat_")):
        assert z[key].shape == (len(ho), tb.FEAT_DIM) and np.isfinite(z[key]).all()
    ds = tb.build_dataset()
    X = torch.stack([ds[i][0] for i in idx([str(n) for n in z["names"]])])
    with torch.no_grad():
        t = tb.build_model(None).eval()(X).numpy()
        s_ = tb.build_model(str(student / "checkpoint_best.pt")).eval()(X).numpy()
    np.testing.assert_allclose(z["feat_teacher__fp"], t, atol=1e-5)   # rows match names
    np.testing.assert_allclose(z["feat_s1__fp"], s_, atol=1e-5)        # the student's own
    assert not np.allclose(s_, t, atol=1e-3)
    assert not np.allclose(z["feat_rand_s0__fp"], t, atol=1e-2)       # really untrained

    sel = json.loads((out / "ptq_selected.json").read_text())["selected"]
    assert {"teacher::w4a4", "s1::w4a4", "teacher::w3a4", "s1::w3a4"} <= set(sel)
    assert not any(k.startswith("rand_s0") for k in sel)                            # D6
    assert (out / "calibration" / "teacher.npz").exists()
    assert not (out / "calibration" / "rand_s0.npz").exists()
    agree = pd.read_csv(out / "agreement.csv")
    assert not {"cos_teacher_fp", "cos_own_fp"} & set(agree.columns)                 # D8
    assert (out / "ptq_split.json").exists()
    # A rerun into the same directory reuses its own split and refuses another one.
    other = tmp_path / "other.json"
    s = splits.load_ptq_split(str(split))
    s["calib_names"], s["dev_names"] = s["dev_names"], s["calib_names"]
    splits.write_ptq_split(s, str(other))
    argv[argv.index("--split") + 1] = str(other)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="Refusing to guess"):
        extract.main()


def test_extract_refuses_a_cpu_run_without_allow_cpu(tmp_path, monkeypatch, tb):
    """A GPU driver that fails to initialise looks exactly like a CPU node."""
    from rsqr_eval import extract
    split, _ = _tiny_split(tmp_path, tb)
    monkeypatch.setattr(extract.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["extract", "--model", TB, "--split", str(split),
                                      "--out", str(tmp_path / "E"), "--ckpt", "teacher"])
    with pytest.raises(SystemExit, match="no GPU visible"):
        extract.main()

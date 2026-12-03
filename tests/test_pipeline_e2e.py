"""Labels and extract end to end on the tiny backbone.

  * labels: `-1` and blanks stay masked, a scan without a row is all `-1`;
  * extract: the grid over every model, floor nets at fp only and stamped, the partition
    stamps, the policy search and calibration on disk, agreement without the raw cosine
    columns. The student is trained with rsqr.fit directly and stamped with the split it
    trained on (splits.write_training_split), which extract requires.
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
from _fixtures.tiny_split import tiny_split as _tiny_split          # noqa: E402

TB = "_fixtures.tiny_backbone"


# ── labels ──────────────────────────────────────────────────────────────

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


# ── a trained student ────────────────────────────────────────────────────────

def _trained_student(tmp_path, tb, monkeypatch):
    """A student of the tiny backbone trained on the split's train scans with rsqr.fit and
    stamped with that split, as extract requires of a student checkpoint."""
    import rsqr
    from torch.utils.data import Subset
    split, _ = _tiny_split(tmp_path, tb)
    s = splits.load_ptq_split(str(split))
    out = tmp_path / "student"
    ds = tb.build_dataset()
    idx = [int(n[1:]) for n in s["train_names"]]
    splits.write_training_split(str(out), s, str(split), 0, len(idx))
    rsqr.fit(tb.build_model(None), Subset(ds, idx), w_bits=(4, 5), a_bits=(4, 5), epochs=2,
             lr=1e-3, batch_size=8, n_train=-1, output_dir=str(out), early_stopping=True,
             teacher_cache_path=str(out / "teacher_cache.pt"), seed=0,
             exempt=tuple(tb.HIGH_PRECISION_LAYERS), exempt_bits=tb.HIGH_PRECISION_BITS,
             num_workers=0)
    return split, out


# ── extract ──────────────────────────────────────────────────────────────────

def test_extract_writes_the_grid_the_analysis_stages_read(tmp_path, tb, monkeypatch):
    """Teacher, the trained student and one floor net through the real extract CLI: the
    right rows for the right scans from the right models, calibration on calib and the
    policy search on dev only (no holdout scan may shape the quantizer)."""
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

    z = _analysis.open_features(str(out / "features.npz"))     # stamps present
    sid = splits.load_ptq_split(str(split))["split_id"]
    assert (str(z["feature_set"]), str(z["split_id"])) == ("holdout", sid)
    cells = {tuple(str(c).split("|")[:3]) for c in z["cells"]}
    for m in ("teacher", "s1"):
        assert {(m, "fp", "fp"), (m, "w4a4", "ptq_best"), (m, "w3a4", "ptq_best")} <= cells
    assert {c for c in cells if c[0] == "rand_s0"} == {("rand_s0", "fp", "fp")}  # floor: fp only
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
    assert not any(k.startswith("rand_s0") for k in sel)                  # floor: no policy
    assert (out / "calibration" / "teacher.npz").exists()
    assert not (out / "calibration" / "rand_s0.npz").exists()
    agree = pd.read_csv(out / "agreement.csv")
    assert not {"cos_teacher_fp", "cos_own_fp"} & set(agree.columns)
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

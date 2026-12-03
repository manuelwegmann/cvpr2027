"""CPU tests of export_features. From addons/privbn_lowbit:

    PYTHONPATH=.:../.. ../../.venv/bin/python -m pytest test_export_features.py -q -p no:cacheprovider
"""

import json

import numpy as np
import pytest

import export_features as E
from rsqr_eval._analysis import open_features
from rsqr_eval import marginals


def _run(tmp, *, ranges="observers", names=None, weights="w0"):
    lists = {"train": ["a", "b"], "val": ["v1", "v2", "v3"], "test": ["t1", "t2"]}
    scans = tmp / "scans.json"
    scans.write_text(json.dumps(lists))
    order = names or lists["val"] + lists["test"]
    rng = np.random.default_rng(0)
    path = tmp / f"m_{ranges}.npz"
    np.savez(path, names=np.array(order),
             **{f"X_{c}": rng.standard_normal((5, 4)).astype(np.float32)
                for c in ("fp", "w4a4")})
    path.with_suffix(".json").write_text(json.dumps({
        "cells": ["fp", "w4a4"], "n_val": 3, "n_test": 2, "weights_sha256": weights,
        "activation_ranges": ranges if ranges == "observers" else "calibrated: x",
        "calibration": None if ranges == "observers" else {"w4a4": "c.npz"}}))
    return scans, path


def test_test_rows_are_stamped_holdout_and_marginals_reads_them(tmp_path):
    scans, p = _run(tmp_path)
    _, q = _run(tmp_path, ranges="calibrated")
    out = tmp_path / "f.npz"
    E.main(["--model", f"sa={p}", "--model", f"teacher={q}", "--scans", str(scans),
            "--rows", "test", "--out", str(out)])
    z = open_features(str(out))                       # holdout stamp accepted
    assert list(z["names"]) == ["t1", "t2"]
    src = np.load(p)
    np.testing.assert_array_equal(z["feat_sa__w4a4__obs_ranges"], src["X_w4a4"][3:])
    cells = {str(c) for c in z["cells"]}
    assert "teacher|w4a4|calib_select|feat_teacher__w4a4__calib_select" in cells
    assert "sa|fp|fp|feat_sa__fp" in cells
    marginals.main(["--features", str(out), "--out", str(tmp_path / "r"), "--models", "sa",
                    "--no-fp", "--configs", "all", "--n-dims", "2", "--no-consistency"])
    assert (tmp_path / "r" / "marginals_density_w4a4.png").exists()


def test_val_rows_are_not_holdout(tmp_path):
    scans, p = _run(tmp_path)
    out = tmp_path / "f.npz"
    E.main(["--model", f"sa={p}", "--scans", str(scans), "--rows", "val", "--out", str(out)])
    z = np.load(out)
    assert str(z["feature_set"]) == "val" and list(z["names"]) == ["v1", "v2", "v3"]


def test_row_order_mismatch_is_refused(tmp_path):
    scans, p = _run(tmp_path, names=["v2", "v1", "v3", "t1", "t2"])
    with pytest.raises(SystemExit, match="names differ"):
        E.main(["--model", f"sa={p}", "--scans", str(scans), "--out", str(tmp_path / "f.npz")])


def test_different_base_weights_are_refused(tmp_path):
    scans, p = _run(tmp_path)
    _, q = _run(tmp_path, ranges="calibrated", weights="w1")
    with pytest.raises(SystemExit, match="base weights"):
        E.main(["--model", f"a={p}", "--model", f"b={q}", "--scans", str(scans),
                "--out", str(tmp_path / "f.npz")])


def test_labels_are_the_admitted_conditions_in_order(tmp_path):
    scans, p = _run(tmp_path)
    cj = tmp_path / "conditions.json"
    cj.write_text(json.dumps({"admitted": ["b", "a"]}))
    table = {"v1": [1, 0, -1], "v2": [0, 1, 1], "v3": [1, 1, 0], "t1": [0, -1, 1],
             "t2": [1, 0, 0]}

    def loader(names):
        return np.array([table[n] for n in names], dtype=np.float32), ["a", "x", "b"]

    payload, meta = E.export({"sa": p}, scans, "test", cj, loader)
    assert list(payload["label_names"]) == ["b", "a"]
    np.testing.assert_array_equal(payload["labels"], [[1, 0], [0, 1]])
    assert meta["label_names"] == ["b", "a"]
    cj.write_text(json.dumps({"admitted": ["zz"]}))
    with pytest.raises(SystemExit, match="absent"):
        E.export({"sa": p}, scans, "test", cj, loader)

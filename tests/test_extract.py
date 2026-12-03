"""Checks on extract.py's split handling and feature sets."""

import inspect
import json
import sys

import pytest

from _fixtures.tiny_split import tiny_split
from rsqr_eval import extract, splits


def _base_split(tmp_path, tb):
    ds = tb.build_dataset()
    names = [tb.sample_name(ds, i) for i in range(len(ds))]
    path = tmp_path / "base.json"
    path.write_text(json.dumps(splits.make_base_split(names, len(names) // 3, seed=1)))
    return str(path)


def test_feature_set_fit_is_exactly_the_complement_of_the_holdout(tmp_path):
    """`fit` is train + calib + dev, disjoint from the holdout, and together with it the
    whole split."""
    names = [f"S{i:04d}" for i in range(300)]
    base = tmp_path / "base.json"
    base.write_text(json.dumps(splits.make_base_split(names, 100, seed=3)))
    sp = splits.resolve_split(str(base), 30, 40, seed=3)
    fit = extract.feature_names(sp, "fit")
    ho = extract.feature_names(sp, "holdout")
    assert len(fit) == len(set(fit)), "fit must not repeat a scan"
    assert not (set(fit) & set(ho))
    assert sorted(fit + ho) == sorted(names)
    assert set(fit) == set(extract.feature_names(sp, "train")) | set(
        extract.feature_names(sp, "calib")) | set(extract.feature_names(sp, "dev"))


def test_extract_declares_the_feature_set_choices():
    """The flag offers exactly the partitions downstream code knows how to read."""
    src = inspect.getsource(extract.main)
    assert '"holdout", "val", "train", "dev", "calib", "fit"' in src
    assert 'payload["feature_set"]' in src or '"feature_set": np.array(args.feature_set)' in src


def test_extract_on_a_base_split_needs_the_split_seed(tmp_path, monkeypatch, tb):
    """The split is resolved before any CUDA work, so the GPU guard is stubbed."""
    monkeypatch.setattr(extract.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "argv", ["extract", "--model", "_fixtures.tiny_backbone",
                                      "--split", _base_split(tmp_path, tb),
                                      "--out", str(tmp_path / "E"), "--ckpt", "teacher"])
    with pytest.raises(SystemExit, match="there is no default"):
        extract.main()


def test_extract_refuses_to_reuse_a_policy_without_its_split(tmp_path, monkeypatch, tb):
    """A copied calibration/ or ptq_selected.json is trusted only beside the
    ptq_split.json it was selected under."""
    split, _ = tiny_split(tmp_path, tb)
    out = tmp_path / "E"
    (out / "calibration").mkdir(parents=True)
    monkeypatch.setattr(extract.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "argv", ["extract", "--model", "_fixtures.tiny_backbone",
                                      "--split", str(split), "--out", str(out),
                                      "--ckpt", "teacher"])
    with pytest.raises(SystemExit, match="no ptq_split.json"):
        extract.main()

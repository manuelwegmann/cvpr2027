"""CPU tests for privbn_cifar. Synthetic images stand in for CIFAR-10; the published
ResNet-18 weights are used where present (data/torch_home), else those tests skip.

    cd addons/privbn_cifar && PYTHONPATH=.:../privbn_lowbit:../.. \
        ../../.venv/bin/python -m pytest -q -p no:cacheprovider
"""
import json
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pytest
import torch

import privbn_cifar as pc

HAVE_WEIGHTS = pc.weights_path().exists()
needs_weights = pytest.mark.skipif(not HAVE_WEIGHTS, reason="no ResNet-18 weights in data/")


@pytest.fixture
def fake_cifar(monkeypatch):
    """7,000 training images (700 per class) and 300 test images, random pixels."""
    rng = np.random.default_rng(0)
    ytr = np.repeat(np.arange(10), 700)
    rng.shuffle(ytr)
    arr = {"train": (rng.integers(0, 256, (len(ytr), 32, 32, 3), dtype=np.uint8), ytr),
           "test": (rng.integers(0, 256, (300, 32, 32, 3), dtype=np.uint8),
                    np.arange(300) % 10)}
    monkeypatch.setattr(pc, "_ARRAYS", arr)
    return arr


def test_split_rules(fake_cifar, tmp_path):
    pc.make_split(tmp_path / "a")
    pc.make_split(tmp_path / "b")
    s = json.load(open(tmp_path / "a" / "split.json"))
    assert s == json.load(open(tmp_path / "b" / "split.json"))          # seeded
    y = fake_cifar["train"][1]
    assert len(s["val"]) == 5000 and np.bincount(y[s["val"]]).tolist() == [500] * 10
    assert len(s["train"]) == 2000 and not set(s["train"]) & set(s["val"])
    assert sorted(s["train"] + s["val"]) == list(range(7000))
    sub = [s["calib"], s["select"], s["es"]]
    assert [len(x) for x in sub] == [64, 256, 280]
    assert len(set().union(*map(set, sub))) == 600 and set().union(*map(set, sub)) <= set(s["val"])
    assert s["n_test"] == 300
    with pytest.raises(SystemExit):
        pc.make_split(tmp_path / "a")                                  # fixed once


def test_preprocess():
    img = torch.full((32, 32, 3), 255, dtype=torch.uint8)
    t = pc.preprocess(img)
    assert t.shape == (3, 224, 224) and t.dtype == torch.float32
    want = (1 - torch.tensor(pc.MEAN)) / torch.tensor(pc.STD)
    assert torch.allclose(t.mean((1, 2)), want) and float(t.std((1, 2)).max()) < 1e-5


@needs_weights
def test_build():
    net = pc.build()
    assert not net.training
    names = [n for n, m in net.named_modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    assert [n for n in names if any(fnmatch(n, p) for p in pc.EXEMPT)] == ["conv1"]
    assert not any(isinstance(m, torch.nn.Linear) for m in net.modules())   # fc dropped
    with torch.no_grad():
        assert net(torch.zeros(2, 3, 64, 64)).shape == (2, 512)


def _args(out, **kw):
    import argparse
    return argparse.Namespace(out=str(out), smoke=True, workers=0, allow_cpu=True, jobs=1, **kw)


@needs_weights
def test_smoke_pipeline(fake_cifar, tmp_path, monkeypatch):
    """split -> train student and noupdate -> select -> extract x3 -> probe -> report,
    on CPU at 32 px. Torch is held to 8 threads: at its default (one per core) a shared
    login node oversubscribes and the run takes tens of minutes instead of a few."""
    monkeypatch.setattr(pc, "SIZE", 32)
    threads = torch.get_num_threads()
    torch.set_num_threads(min(8, threads))
    try:
        _pipeline(tmp_path)
    finally:
        torch.set_num_threads(threads)


def _pipeline(tmp_path):
    pc.make_split(tmp_path)
    for m in pc.TRAINED:
        pc.train(_args(tmp_path, model=m, epochs=2))
    root = tmp_path / "smoke"
    st = {m: json.load(open(root / m / "train" / "status.json")) for m in pc.TRAINED}
    for m, s in st.items():
        assert s["status"] == "completed" and s["steps"] == 2 * pc.SMOKE_STEPS
        assert sum(s["cell_draws"].values()) == s["steps"] and len(s["cell_draws"]) == 35
    assert st["noupdate"]["weights_unchanged"] == {"returned": True, "saved": True}
    assert st["noupdate"]["optimizer_steps_skipped"] == 2 * pc.SMOKE_STEPS
    res = json.load(open(root / "student" / "train" / "results.json"))
    assert res["lr_schedule"] == "per_step" and res["max_steps"] == 80 and res["val_every"] == 40
    assert res["n_private_bn"] == pc.N_BN and res["w_clip"] == "mse"

    pc.select(_args(tmp_path))
    for m in pc.MODELS:
        pc.extract(_args(tmp_path, model=m))
    z = {m: np.load(root / "eval" / "features" / f"{m}.npz") for m in pc.MODELS}
    for m in pc.MODELS:
        assert z[m]["X_fp"].shape == (pc.SMOKE_VAL + pc.SMOKE_TEST, 512)
    # the mirror holds the teacher's weights; fp runs on the published statistics
    assert np.array_equal(z["noupdate"]["X_fp"], z["teacher"]["X_fp"])
    assert not np.array_equal(z["student"]["X_fp"], z["teacher"]["X_fp"])
    # a quantized cell uses the cell's private statistics, so the mirror differs there
    assert not np.array_equal(z["noupdate"]["X_w4a4"], z["teacher"]["X_w4a4"])

    pc.probe(_args(tmp_path))
    import pandas as pd
    r = pd.read_csv(root / "eval" / "probe_results.csv")
    assert len(r) == 3 * len(pc.COLS) and r.top1.between(0, 1).all()
    text = (root / "eval" / "summary.md").read_text()
    for s in ("Test top-1", "student − noupdate", "Training: noupdate", "Teacher activation clip"):
        assert s in text


def test_probe_sets_recovers_separable_classes():
    rng = np.random.default_rng(1)
    centres = rng.normal(0, 5, (10, 16))
    yv, yt = np.repeat(np.arange(10), 30), np.repeat(np.arange(10), 20)
    Xv = centres[yv] + rng.normal(0, 1, (len(yv), 16))
    Xt = centres[yt] + rng.normal(0, 1, (len(yt), 16))
    noise = rng.normal(0, 1, Xv.shape), rng.normal(0, 1, Xt.shape)
    rows = pc.probe_sets({("a", "fp"): (Xv, Xt), ("b", "fp"): noise}, yv, yt, 3, 1, 1)
    acc = {r["model"]: r["top1"] for r in rows}
    assert acc["a"] > 0.95 and acc["b"] < 0.3
    assert all(r["best_C"] in __import__("rsqr_eval.probing").probing.C_GRID for r in rows)

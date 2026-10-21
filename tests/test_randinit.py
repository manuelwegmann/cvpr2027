"""Guards for the untrained-control path: `extract.randomize` and `merge_features`.

Both exist to answer one question — does a quantized teacher retain any of its original
geometry, measured against a same-architecture network that has learned nothing — and both
fail in the same silent way. A `randomize` that misses parameters leaves learned structure
in a cell labelled "untrained", and a merge that pairs mismatched scan orders produces a
full table of confidently wrong numbers. Neither shows up as a crash.
"""

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import embed, merge_features
from rsqr_eval.extract import parse_random, randomize


class _Net(nn.Module):
    """Covers the three cases: modules with reset_parameters, BatchNorm buffers, and a
    bare nn.Parameter of the kind a ViT carries as a positional embedding."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3)
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4, 2)
        self.pos = nn.Parameter(torch.randn(1, 4, 5) * 3.0)
        self.gate = nn.Parameter(torch.zeros(4))


def _trained():
    """A net whose parameters and BN buffers are all far from any initializer."""
    net = _Net()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(5.0)
        net.bn.running_mean.fill_(7.0)
        net.bn.running_var.fill_(9.0)
    return net


def test_every_parameter_moves_including_bare_ones():
    net = _trained()
    before = {k: v.clone() for k, v in net.state_dict().items()}
    randomize(net, seed=0)
    for k, v in net.state_dict().items():
        if k.endswith("num_batches_tracked"):
            continue
        if k == "gate":
            # std 0 after the +5 shift: its initializer would have produced a constant too,
            # so holding it at zero is correct, not a miss.
            assert torch.equal(v, torch.zeros_like(v))
            continue
        assert not torch.allclose(v, before[k]), f"{k} survived randomize()"


def test_bare_parameters_keep_their_scale():
    """The bare-parameter path must not invent a scale: a positional embedding re-drawn at
    unit variance would put the network in an activation regime its trained counterpart
    never occupies, and the control would then measure the scale change, not the training."""
    net = _Net()
    with torch.no_grad():
        net.pos.mul_(0).add_(torch.randn(1, 4, 5) * 10.0)
    std_before = float(net.pos.detach().std())
    randomize(net, seed=0)
    assert float(net.pos.detach().std()) == pytest.approx(std_before, rel=0.6)


def test_batchnorm_running_stats_are_reset():
    net = _trained()
    randomize(net, seed=0)
    assert torch.equal(net.bn.running_mean, torch.zeros(4))
    assert torch.equal(net.bn.running_var, torch.ones(4))


def test_reproducible_given_the_same_starting_weights():
    """The guarantee is over (starting model, seed), not the seed alone.

    Bare parameters are re-drawn at the scale of the tensor they replace, so their result
    depends on what was there — which is the point of scale matching, and is exactly
    reproducible in use because the control always starts from `build_model(ref)`, itself
    deterministic. Two *differently* initialized nets at the same seed agree on everything
    reset_parameters() owns and differ only in that scale, which this pins down.
    """
    def net(seed):
        torch.manual_seed(seed)
        return _Net()

    a, b, c = net(11), net(11), net(11)
    randomize(a, seed=3), randomize(b, seed=3), randomize(c, seed=4)
    assert torch.equal(a.conv.weight, b.conv.weight) and torch.equal(a.pos, b.pos)
    assert not torch.equal(a.conv.weight, c.conv.weight)

    d = net(12)
    randomize(d, seed=3)
    assert torch.equal(d.conv.weight, a.conv.weight)   # reset_parameters(): seed only
    assert not torch.equal(d.pos, a.pos)               # bare: scale of what it replaced


# ── the --ckpt spelling ────────────────────────────────────────────────────

@pytest.mark.parametrize("spec,expected", [
    ("random", (None, 0)),
    ("random#7", (None, 7)),
    ("random@runs/T_star.pt", ("runs/T_star.pt", 0)),
    ("random@runs/T_star.pt#7", ("runs/T_star.pt", 7)),
])
def test_random_spec_parses(spec, expected):
    assert parse_random(spec) == expected


@pytest.mark.parametrize("spec", ["", "runs/s_rand/checkpoint_best.pt", "randomish",
                                  "notrandom@x.pt"])
def test_ordinary_checkpoint_paths_are_not_mistaken_for_the_control(spec):
    """A checkpoint silently swapped for random weights would produce a full, plausible
    set of numbers for a model that was never trained."""
    assert parse_random(spec) is None


# ── merge_features ─────────────────────────────────────────────────────────

def _features(path, cells, names, seed=0):
    rng = np.random.default_rng(seed)
    payload = {"names": np.array(names),
               "labels": np.zeros((len(names), 1), dtype=np.float32),
               "label_names": np.array(["cond"])}
    tags = []
    for model, cfg in cells:
        scheme = "fp" if cfg == "fp" else "ptq_best"
        key = f"feat_{model}__{cfg}" + ("" if cfg == "fp" else f"__{scheme}")
        payload[key] = rng.normal(size=(len(names), 3)).astype(np.float32)
        tags.append(f"{model}|{cfg}|{scheme}|{key}")
    payload["cells"] = np.array(tags)
    payload["models"] = np.array(sorted({m for m, _ in cells}))
    payload["configs"] = np.array(sorted({c for _, c in cells}))
    payload["schemes"] = np.array(["ptq_best"])
    np.savez_compressed(path, **payload)
    return path


def test_merge_unions_cells_and_preserves_values(tmp_path):
    names = [f"scan{i}" for i in range(6)]
    a = _features(tmp_path / "a.npz", [("teacher", "fp"), ("teacher", "w2a4")], names, 0)
    b = _features(tmp_path / "b.npz", [("rand_init", "fp")], names, 1)
    out = merge_features.merge([str(a), str(b)])
    assert set(out) >= {"feat_teacher__fp", "feat_teacher__w2a4__ptq_best",
                        "feat_rand_init__fp"}
    assert np.array_equal(out["feat_rand_init__fp"], np.load(b)["feat_rand_init__fp"])
    assert set(out["models"]) == {"teacher", "rand_init"}
    assert len(out["cells"]) == 3


def test_merge_refuses_a_different_scan_order(tmp_path):
    """The failure this catches is total and silent: every row would be paired with a
    different scan's label, and the merged file would look entirely well-formed."""
    names = [f"scan{i}" for i in range(6)]
    a = _features(tmp_path / "a.npz", [("teacher", "fp")], names, 0)
    b = _features(tmp_path / "b.npz", [("rand_init", "fp")], list(reversed(names)), 1)
    with pytest.raises(SystemExit, match="did not see the same scans"):
        merge_features.merge([str(a), str(b)])


def test_merge_refuses_a_duplicate_cell_unless_told_to_overwrite(tmp_path):
    names = [f"scan{i}" for i in range(6)]
    a = _features(tmp_path / "a.npz", [("teacher", "fp")], names, 0)
    b = _features(tmp_path / "b.npz", [("teacher", "fp")], names, 1)
    with pytest.raises(SystemExit, match="--overwrite"):
        merge_features.merge([str(a), str(b)])
    out = merge_features.merge([str(a), str(b)], allow_overwrite=True)
    assert np.array_equal(out["feat_teacher__fp"], np.load(b)["feat_teacher__fp"])


# ── embed --controls ───────────────────────────────────────────────────────

def _labelled_features(path, n=200, d=12, seed=0):
    """One condition with real, learnable structure in the teacher-FP cell."""
    rng = np.random.default_rng(seed)
    y = np.array([1, 0] * (n // 2))
    X = rng.normal(size=(n, d)) + y[:, None] * 1.5
    payload = {"names": np.array([f"scan{i}" for i in range(n)]),
               "labels": y.astype(np.float32)[:, None],
               "label_names": np.array(["cond"]),
               "feat_teacher__fp": X.astype(np.float32),
               "cells": np.array(["teacher|fp|fp|feat_teacher__fp"]),
               "models": np.array(["teacher"]), "configs": np.array(["fp"]),
               "schemes": np.array([])}
    np.savez_compressed(path, **payload)
    return path


def test_controls_land_where_their_construction_says_they_must(tmp_path):
    """The floors are only useful if they behave as constructed, so assert that rather
    than trusting the labels: a rotation is lossless (refit intact, frozen at chance) and
    a shuffle carries nothing (both at chance)."""
    import pandas as pd
    feats = _labelled_features(tmp_path / "f.npz")
    out = tmp_path / "embed"
    embed.main(["--features", str(feats), "--out", str(out),
                "--conditions", "cond", "--controls", "all", "--min-per-class", "10"])
    df = pd.read_csv(out / "frozen_basis_auc.csv").set_index("model")

    assert df.loc["teacher", "auc_frozen"] > 0.8
    # A rotation destroys the shared basis and nothing else.
    assert df.loc["ctrl_rotation", "auc_frozen"] < 0.65
    for name in ("ctrl_gaussian", "ctrl_shuffle"):
        assert 0.35 < df.loc[name, "auc_frozen"] < 0.65

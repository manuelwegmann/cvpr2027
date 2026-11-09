"""Guards for the untrained-control path: `extract.randomize` and `merge_features`.

Both exist to answer one question — does a quantized teacher retain any of its original
geometry, measured against a same-architecture network that has learned nothing — and both
fail in the same silent way. A `randomize` that misses parameters leaves learned structure
in a cell labelled "untrained", and a merge that pairs mismatched scan orders produces a
full table of confidently wrong numbers. Neither shows up as a crash.
"""

import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import merge_features
from rsqr_eval.extract import parse_random, plan_cells, randomize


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

def _features(path, cells, names, seed=0, floors=None):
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
    if floors is not None:
        payload["floor_models"] = np.array(floors, dtype=str)
    payload["feature_set"], payload["split_id"] = np.array("holdout"), np.array("test_split")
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


def _provenance(directory, gpu):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "extract_provenance.json").write_text(json.dumps({"gpu": gpu}))


def test_merge_refuses_grids_extracted_on_different_gpus(tmp_path):
    """METHOD A9: the cells of one grid are compared with each other, and low-bit features
    differ across GPU architectures, so a merged grid must come from one GPU type."""
    names = [f"scan{i}" for i in range(6)]
    _provenance(tmp_path / "grid", "NVIDIA A40")
    _provenance(tmp_path / "extra", "NVIDIA H100 PCIe")
    a = _features(tmp_path / "grid" / "features.npz", [("teacher", "fp")], names, 0)
    b = _features(tmp_path / "extra" / "features.npz", [("rand_init", "fp")], names, 1)
    with pytest.raises(SystemExit, match="different GPU types"):
        merge_features.merge([str(a), str(b)])
    _provenance(tmp_path / "extra", "NVIDIA A40")              # same type: merges
    assert len(merge_features.merge([str(a), str(b)])["cells"]) == 2
    _provenance(tmp_path / "extra", None)                      # a CPU run is a different type
    with pytest.raises(SystemExit, match="different GPU types"):
        merge_features.merge([str(a), str(b)])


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


def test_merge_keeps_floor_nets_flagged(tmp_path):
    """D6: a floor net stays a floor net through a merge (the union, in order), and a file
    without the stamp contributes none."""
    names = [f"scan{i}" for i in range(6)]
    a = _features(tmp_path / "a.npz", [("teacher", "fp"), ("rand_s0", "fp")], names, 0,
                  floors=["rand_s0"])
    b = _features(tmp_path / "b.npz", [("rand_s1", "fp")], names, 1, floors=["rand_s1"])
    c = _features(tmp_path / "c.npz", [("s_a", "fp")], names, 2)
    out = merge_features.merge([str(a), str(b), str(c)])
    assert list(out["floor_models"]) == ["rand_s0", "rand_s1"]


# ── the extract cell plan (D6) ──────────────────────────────────────────────

GRID = [("fp", None, None), ("w8a8", 8, 8), ("w4a4", 4, 4)]


def test_floor_nets_get_the_fp_cell_only():
    model_configs, cells = plan_cells(["teacher", "s_a", "rand_s0"], ["rand_s0"], GRID,
                                      ["ptq_best"])
    assert [c[0] for c in model_configs["rand_s0"]] == ["fp"]
    assert [c[0] for c in model_configs["s_a"]] == ["fp", "w8a8", "w4a4"]
    assert [c for c in cells if c[0] == "rand_s0"] == [("rand_s0", "fp", "fp", "feat_rand_s0__fp")]
    assert ("teacher", "w4a4", "ptq_best", "feat_teacher__w4a4__ptq_best") in cells
    assert len(cells) == 3 + 3 + 1


def test_a_grid_without_fp_is_refused_when_there_are_floor_nets():
    with pytest.raises(ValueError, match="include 'fp'"):
        plan_cells(["teacher", "rand_s0"], ["rand_s0"], GRID[1:], ["ptq_best"])
    _, cells = plan_cells(["teacher"], [], GRID[1:], ["ptq_best"])      # no floor: fine
    assert len(cells) == 2


def test_a_floor_net_named_teacher_is_refused_before_any_gpu_work():
    with pytest.raises(ValueError, match="cannot be a random-init floor net"):
        plan_cells(["teacher"], ["teacher"], GRID, ["ptq_best"])

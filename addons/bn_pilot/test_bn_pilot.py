"""CPU tests of the private-BN pilot. From addons/bn_pilot:

    PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
      ../../.venv/bin/python -m pytest test_bn_pilot.py -q -p no:cacheprovider
"""

import copy
import json

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import bn_pilot as P

CELLS = [(4, 4), (4, 5), (5, 4), (5, 5)]


def _net(seed=0):
    """Conv -> BN -> ReLU twice, with non-trivial "published" statistics and affine."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.BatchNorm3d(4), nn.ReLU(),
                      nn.Conv3d(4, 8, 3, padding=1), nn.BatchNorm3d(8), nn.ReLU(),
                      nn.AdaptiveAvgPool3d(1), nn.Flatten())
    m.train()
    with torch.no_grad():
        for _ in range(20):
            m(torch.randn(4, 1, 6, 6, 6) * 2 + 0.5)
        for bn in (m[1], m[4]):
            bn.weight.uniform_(0.5, 2.0)
            bn.bias.uniform_(-0.5, 0.5)
    return m.eval()


@pytest.fixture(autouse=True)
def _reset_cell():
    P.track_cells()
    yield
    P.Cell.now = None


def _bufs(m):
    return {k: v.clone() for k, v in m.state_dict().items()
            if "mean" in k or "var" in k}


def test_private_bn_semantics():
    pub = _net()
    p = copy.deepcopy(pub)
    assert P.add_private_bn(p, CELLS) == 2
    x = torch.randn(4, 1, 6, 6, 6) * 3 + 2
    before = _bufs(p)
    with torch.no_grad():
        # FP: the published statistics, in eval and in train mode alike, never updated.
        assert torch.allclose(p(x), pub(x), atol=1e-6)
        p.train()
        assert torch.allclose(p(x), pub(x), atol=1e-6)
        # A cell in eval mode starts from the published statistics.
        p.eval()
        P.Cell.now = (4, 5)
        assert torch.allclose(p(x), pub(x), atol=1e-6)
        # A cell in train mode: batch statistics, and only that cell's buffers move.
        p.train()
        h = p[1](p[0](x))
        assert (h.mean((0, 2, 3, 4)) - p[1].bias).abs().max() < 1e-4
    after = _bufs(p)
    moved = {k for k in before if not torch.equal(before[k], after[k])}
    assert moved == {"1.mean_w4a5", "1.var_w4a5"}
    # momentum 0.1 towards the batch statistics
    bm = p[0](x).mean((0, 2, 3, 4)).detach()
    assert torch.allclose(after["1.mean_w4a5"], 0.9 * before["1.mean_w4a5"] + 0.1 * bm,
                          atol=1e-5)


def test_private_bn_makes_the_conv_scale_invariant_in_training():
    p = _net()
    P.add_private_bn(p, CELLS)
    p.train()
    P.Cell.now = (4, 4)
    x = torch.randn(4, 1, 6, 6, 6)
    (p(x) ** 2).sum().backward()
    w, g = p[3].weight, p[3].weight.grad
    radial = (w * g).flatten(1).sum(1) / (w.flatten(1).norm(dim=1) * g.flatten(1).norm(dim=1))
    assert radial.abs().max() < 1e-3          # exact but for BN eps and fp32


def test_gamma_beta_are_frozen_and_shared():
    p = _net()
    P.add_private_bn(p, CELLS)
    assert not p[1].weight.requires_grad and not p[1].bias.requires_grad
    assert not any("weight_w" in k or "bias_w" in k for k in p.state_dict())


class _Vols(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 1, 6, 6, 6, generator=g) * 2 + 0.5

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i


def _fit(model, tmp_path):
    return P._fit_module().fit(
        model, _Vols(32, 0), w_bits=(4, 5), a_bits=(4, 5), lr=1e-2, batch_size=4,
        max_steps=8, val_every=4, val_dataset=_Vols(16, 1), early_stopping=False,
        output_dir=str(tmp_path), device=torch.device("cpu"), num_workers=0, exempt=("0",))


def test_private_through_fit(tmp_path):
    m = _net()
    P.add_private_bn(m, CELLS)
    before = _bufs(m)
    s = _fit(m, tmp_path)
    after = _bufs(s)
    for k in ("1.running_mean", "1.running_var", "4.running_var"):
        assert torch.equal(after[k], before[k]), "published statistics must not move"
    moved = {k.split(".")[1].split("_")[1] for k in before if not torch.equal(before[k], after[k])}
    assert moved and moved <= {"w4a4", "w4a5", "w5a4", "w5a5"}
    assert not torch.equal(s[3].weight, m[3].weight)            # it trained
    assert all(torch.equal(_bufs(m)[k], before[k]) for k in before)   # input model untouched
    assert P.Cell.now is None


def test_window_longer_than_the_run_saves_the_final_student(tmp_path):
    """train() passes val_window = rounds + 1, so fit selects nothing and keeps the last."""
    m = _net()
    P.add_private_bn(m, CELLS)
    s = P._fit_module().fit(
        m, _Vols(32, 0), w_bits=(4, 5), a_bits=(4, 5), lr=1e-2, batch_size=4,
        max_steps=8, val_every=2, val_window=5, val_dataset=_Vols(16, 1),
        early_stopping=False, output_dir=str(tmp_path), device=torch.device("cpu"),
        num_workers=0, exempt=("0",))
    ck = torch.load(tmp_path / "checkpoint_best.pt", weights_only=True)
    assert ck["epoch"] == -1
    assert all(torch.equal(ck["student"][k], v) for k, v in s.state_dict().items())
    res = json.load(open(tmp_path / "results.json"))
    assert len(res["loss_curve"]) == 5 and res["loss_curve"][-1]["step"] == 8


def test_shared_through_fit_keeps_the_published_statistics(tmp_path):
    m = _net()
    before = _bufs(m)
    s = _fit(m, tmp_path)
    after = _bufs(s)
    for k in before:
        if "num_batches" not in k:
            assert torch.equal(after[k], before[k]), k


def test_make_scans(tmp_path, monkeypatch):
    train = [f"t{i:05d}" for i in range(500)]
    val = [f"v{i:05d}" for i in range(700)]
    monkeypatch.setattr(P, "_official", lambda: (train, val))
    P.make_scans(tmp_path)
    s = json.load(open(tmp_path / "scans.json"))
    assert s["train"] == train and len(s["es"]) == P.N_ES == 200
    assert sorted(s["es"] + s["eval"]) == val and not set(s["es"]) & set(s["eval"])
    with pytest.raises(SystemExit):
        P.make_scans(tmp_path)


def test_stage_of():
    assert P.stage_of("i3.bn1") == "stem"
    assert P.stage_of("i3.layer3.12.bn2") == "layer3"


# ── the real Merlin ────────────────────────────────────────────────────────

def test_merlin_private_replaces_all_155_and_starts_as_published():
    pytest.importorskip("monai")
    pub, priv = P.build("published"), P.build("private")
    assert sum(isinstance(m, P.PrivateBN) for m in priv.modules()) == 155
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in priv.modules())
    x = torch.rand(1, 1, 32, 32, 16)
    with torch.no_grad():
        a = pub(x)
        assert torch.allclose(priv(x), a, rtol=1e-4, atol=1e-6)        # FP
        P.Cell.now = (4, 4)                                             # a cell, eval mode
        assert torch.allclose(priv(x), a, rtol=1e-4, atol=1e-6)


def test_merlin_blocks_run_once_per_training_step(monkeypatch):
    """merlin-vlm checkpoints every residual block in training, so the backward pass
    re-runs each block (outside fit's quantized context). The pilot turns that off."""
    pytest.importorskip("monai")
    import torch.utils.checkpoint as tuc
    from bbc import models
    from bbc.models import _merlin_i3res as M

    def calls_per_step():
        net = models.get("merlin").build().train()
        n = [0]
        net.i3.layer1[0].conv2.register_forward_hook(lambda *_: n.__setitem__(0, n[0] + 1))
        net(torch.rand(2, 1, 32, 32, 16)).sum().backward()
        return n[0]

    monkeypatch.setattr(M, "checkpoint", tuc)        # as released
    assert calls_per_step() == 2
    P.no_block_checkpoint()
    assert calls_per_step() == 1

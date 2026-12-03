"""CPU tests of private_bn.py."""

import copy

import pytest
import torch
import torch.nn as nn

import private_bn as pbn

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
    yield
    pbn.Cell.now = None


def _bufs(m):
    return {k: v.clone() for k, v in m.state_dict().items()
            if "mean" in k or "var" in k}


def test_private_bn_semantics():
    pub = _net()
    p = copy.deepcopy(pub)
    assert pbn.add_private_bn(p, CELLS) == 2
    x = torch.randn(4, 1, 6, 6, 6) * 3 + 2
    before = _bufs(p)
    with torch.no_grad():
        # FP: the published statistics, in eval and in train mode alike, never updated.
        assert torch.allclose(p(x), pub(x), atol=1e-6)
        p.train()
        assert torch.allclose(p(x), pub(x), atol=1e-6)
        # A cell in eval mode starts from the published statistics.
        p.eval()
        pbn.Cell.now = (4, 5)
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
    pbn.add_private_bn(p, CELLS)
    p.train()
    pbn.Cell.now = (4, 4)
    x = torch.randn(4, 1, 6, 6, 6)
    (p(x) ** 2).sum().backward()
    w, g = p[3].weight, p[3].weight.grad
    radial = (w * g).flatten(1).sum(1) / (w.flatten(1).norm(dim=1) * g.flatten(1).norm(dim=1))
    assert radial.abs().max() < 1e-3          # exact but for BN eps and fp32


def test_gamma_beta_are_frozen_and_shared():
    p = _net()
    pbn.add_private_bn(p, CELLS)
    assert not p[1].weight.requires_grad and not p[1].bias.requires_grad
    assert not any("weight_w" in k or "bias_w" in k for k in p.state_dict())


def test_a_cell_without_statistics_is_refused():
    p = _net()
    pbn.add_private_bn(p, CELLS)
    pbn.Cell.now = (2, 2)
    with pytest.raises(RuntimeError, match="no private BN statistics"):
        p(torch.randn(2, 1, 6, 6, 6))


def test_stage_of():
    assert pbn.stage_of("i3.bn1") == "stem"
    assert pbn.stage_of("i3.layer3.12.bn2") == "layer3"


def test_merlin_blocks_run_once_per_training_step(monkeypatch):
    """merlin-vlm checkpoints every residual block in training, so the backward pass
    re-runs each block (outside fit's quantized context). no_block_checkpoint turns that
    off."""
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
    pbn.no_block_checkpoint()
    assert calls_per_step() == 1

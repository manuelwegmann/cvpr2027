"""The coverage guard (METHOD B1b): no matmul runs in FP inside a quantized forward.

Quantization swaps the forward of each Linear/Conv module and the one function
`F.scaled_dot_product_attention`. Code that does the same math another way -- a direct
`F.linear` call, a hand-written attention, a functional conv -- would run in full precision
without a word. Each planted route below must make the quantized forward raise, while the
patched routes, the FP and seeding passes, and everything outside the forward (loss,
backward) stay untouched.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rsqr import ptq
from rsqr.ptq import QuantSpec, attach_observers, calibrate, quantized_forward


class _Patched(nn.Module):
    """Every matmul through a patched route: Linear modules, Conv2d, SDPA."""

    def __init__(self, d=8):
        super().__init__()
        self.conv = nn.Conv2d(1, d, 3, padding=1)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):                                    # x: [B, 1, 4, 4]
        t = self.conv(x).flatten(2).transpose(1, 2)          # [B, 16, d]
        q, k, v = self.qkv(t).chunk(3, dim=-1)
        return self.proj(F.scaled_dot_product_attention(q, k, v)).mean(1)


class _DirectLinear(_Patched):
    def forward(self, x):
        t = self.conv(x).flatten(2).transpose(1, 2)
        return F.linear(t, self.proj.weight, self.proj.bias).mean(1)   # not patched


class _HandAttention(_Patched):
    def forward(self, x):
        t = self.conv(x).flatten(2).transpose(1, 2)
        q, k, v = self.qkv(t).chunk(3, dim=-1)
        attn = (q @ k.transpose(-2, -1) * q.shape[-1] ** -0.5).softmax(-1)
        return self.proj(attn @ v).mean(1)                   # q@k, attn@v not patched


class _FunctionalConv(_Patched):
    def forward(self, x):
        t = F.conv2d(x, self.conv.weight, self.conv.bias, padding=1)   # not patched
        return self.proj(t.flatten(2).transpose(1, 2)).mean(1)


class _InPlaceGemm(_Patched):
    def forward(self, x):
        t = self.proj(self.conv(x).flatten(2).transpose(1, 2)).mean(1)       # [B, d]
        return t.clone().addmm_(t, self.proj.weight)                  # in place, unpatched


def _data():
    g = torch.Generator().manual_seed(0)
    return [torch.randn(2, 1, 4, 4, generator=g) for _ in range(3)]


def _calibrated(cls):
    torch.manual_seed(0)
    m = cls().eval()
    return m, calibrate(m, _data(), n_batches=-1)


def test_patched_routes_pass_the_guard():
    m, calib = _calibrated(_Patched)
    with torch.no_grad(), quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
        out = m(_data()[0])
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("cls", [_DirectLinear, _HandAttention, _FunctionalConv,
                                 _InPlaceGemm])
def test_a_matmul_outside_every_quantized_site_raises(cls):
    m, calib = _calibrated(cls)
    with pytest.raises(RuntimeError, match="outside every quantized site"):
        with torch.no_grad(), quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
            m(_data()[0])


@pytest.mark.parametrize("spec", [QuantSpec(), QuantSpec(w_bits=4)])
def test_passes_with_fp_activations_are_not_guarded(spec):
    """fp and weight-only cells run their activations in FP by design, attention
    included (it is not patched there), so the guard is off. The method's grid has no
    weight-only cell; this is the documented edge of the check."""
    m, calib = _calibrated(_HandAttention)
    with torch.no_grad(), quantized_forward([m], spec, calib):
        m(_data()[0])


def test_the_observer_seeding_pass_is_not_guarded():
    torch.manual_seed(0)
    m = _HandAttention()
    with torch.no_grad(), quantized_forward([m], QuantSpec(), observers=attach_observers(m),
                                            update_observers=True):
        m(_data()[0])


def test_loss_and_backward_outside_the_forward_are_not_guarded():
    """Only the module's forward is watched: the training loss and the backward pass
    are matmuls too, and they are not model GEMMs."""
    torch.manual_seed(0)
    m = _Patched()
    obs = attach_observers(m)
    with torch.no_grad(), quantized_forward([m], QuantSpec(), observers=obs,
                                            update_observers=True):
        m(_data()[0])
    with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), observers=obs,
                           update_observers=True):
        out = m(_data()[1])
        loss = (out @ torch.randn(out.shape[-1], 3)).pow(2).sum()
        loss.backward()
    assert m.qkv.weight.grad is not None and m.qkv.weight.grad.abs().sum() > 0


def test_guard_is_removed_on_exit_and_on_error():
    m, calib = _calibrated(_HandAttention)
    orig = m.forward
    with pytest.raises(RuntimeError):
        with torch.no_grad(), quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
            m(_data()[0])
    assert m.forward == orig and not ptq._GUARDS
    m(_data()[0])                                            # plain FP works again


def test_vision_adapter_refuses_unfused_timm_attention():
    timm = pytest.importorskip("timm")
    from rsqr_eval.models import _vision
    m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    assert _vision.assert_fused_attention(m) is m
    m.blocks[3].attn.fused_attn = False
    with pytest.raises(RuntimeError, match="without fused attention"):
        _vision.assert_fused_attention(m)


def test_pillar0_adapter_refuses_when_every_sdp_backend_is_off(monkeypatch):
    from rsqr_eval.models import pillar0
    pillar0.assert_sdpa_path()
    for flag in ("flash_sdp_enabled", "cudnn_sdp_enabled", "mem_efficient_sdp_enabled",
                 "math_sdp_enabled"):
        monkeypatch.setattr(torch.backends.cuda, flag, lambda: False)
    with pytest.raises(RuntimeError, match="hand-written path"):
        pillar0.assert_sdpa_path()


def test_nested_contexts_share_one_guard():
    """A second guard would see the ops the first re-dispatches with its own depth at 0
    and raise on a legitimate model."""
    m, calib = _calibrated(_Patched)
    spec = QuantSpec(w_bits=4, a_bits=4)
    with torch.no_grad():
        with quantized_forward([m], spec, calib), quantized_forward([m], spec, calib):
            m(_data()[0])
    assert not ptq._GUARDS


def test_the_guard_also_fires_in_a_training_forward():
    torch.manual_seed(0)
    m = _HandAttention()
    obs = attach_observers(m)
    with torch.no_grad(), quantized_forward([m], QuantSpec(), observers=obs,
                                            update_observers=True):
        m(_data()[0])
    with pytest.raises(RuntimeError, match="outside every quantized site"):
        with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), observers=obs,
                               update_observers=True):
            m(_data()[1]).sum().backward()


def test_every_listed_module_is_guarded():
    ok, _ = _calibrated(_Patched)
    hand, calib = _calibrated(_HandAttention)
    with pytest.raises(RuntimeError, match="outside every quantized site"):
        with torch.no_grad(), quantized_forward([ok, hand], QuantSpec(w_bits=4, a_bits=4),
                                                calib):
            hand(_data()[0])


def test_the_adapters_run_their_asserts_at_build_time(monkeypatch):
    timm = pytest.importorskip("timm")
    from rsqr_eval.models import _vision, pillar0

    def sentinel():
        raise LookupError("assert ran")
    monkeypatch.setattr(pillar0, "assert_sdpa_path", sentinel)
    with pytest.raises(LookupError, match="assert ran"):
        pillar0.build_model()

    def unfused():
        m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
        m.blocks[0].attn.fused_attn = False
        return m
    monkeypatch.setattr(_vision, "_timm_vit_with_torchvision_weights", unfused)
    with pytest.raises(RuntimeError, match="without fused attention"):
        _vision.build_backbone("vit_b16")

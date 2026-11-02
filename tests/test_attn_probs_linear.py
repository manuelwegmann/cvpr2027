"""Attention probabilities P on the linear grid (METHOD B5, B11).

P is quantized like every other activation entering a matmul: the affine grid of
`_fake_quant_affine`, with a range calibrated from its own histogram at evaluation and
tracked by an EMA observer in training. The archive's log2 grid is gone, and so is the
switch between the two. A site is quantized wholly or not at all: a part without a range
raises, in training as in evaluation.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rsqr import ptq
from rsqr.ptq import QuantSpec, attach_observers, calibrate, calibrate_many, quantized_forward


class _AttnNet(nn.Module):
    def __init__(self, d=16, heads=2):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x):                                    # x: [B, N, d]
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(b, n, d)).mean(1)


def _setup():
    torch.manual_seed(0)
    m = _AttnNet().eval()
    data = [torch.randn(1, 24, 16) for _ in range(4)]
    return m, data


def _spy_affine(monkeypatch):
    seen = []
    orig = ptq._fake_quant_affine

    def fq(x, lo, hi, n_bits):
        out = orig(x, lo, hi, n_bits)
        seen.append((x.detach().clone(), float(lo), float(hi), n_bits, out.detach().clone()))
        return out
    monkeypatch.setattr(ptq, "_fake_quant_affine", fq)
    return seen


def _is_p(x):
    """Rows of a softmax output: non-negative and summing to one."""
    return bool((x >= 0).all()) and torch.allclose(x.sum(-1), torch.ones_like(x.sum(-1)))


def test_calibration_records_all_four_parts_of_every_site():
    m, data = _setup()
    for calib in (calibrate(m, data, n_batches=-1),
                  calibrate_many({"m": m}, data, n_batches=-1)["m"]):
        parts = sorted(k.rsplit("::", 1)[1] for k in calib.hists if "::" in k)
        assert parts == ["k", "p", "q", "v"]
        h = next(h for k, h in calib.hists.items() if k.endswith("::p"))
        assert 0.0 <= h.lo and h.hi <= 1.0 + 1e-6                    # it really is P


def test_p_goes_through_the_affine_quantizer_with_its_calibrated_range(monkeypatch):
    m, data = _setup()
    calib = calibrate_many({"m": m}, data, n_batches=-1)["m"]
    h = next(h for k, h in calib.hists.items() if k.endswith("::p"))
    seen = _spy_affine(monkeypatch)
    spec = QuantSpec(w_bits=4, a_bits=4, a_policy="percentile", a_percentile=99.9)
    with torch.no_grad(), quantized_forward([m], spec, calib):
        m(data[0])
    p_calls = [s for s in seen if _is_p(s[0])]
    assert len(p_calls) == 1
    x, lo, hi, bits, out = p_calls[0]
    assert (lo, hi) == pytest.approx(h.range_for(spec)) and bits == 4
    assert out.unique().numel() <= 2 ** 4                                  # a 4-bit grid


@pytest.mark.parametrize("lo,hi", [(0.0, 0.6), (0.05, 0.6), (-0.1, 0.6)])
def test_attention_matches_a_hand_computation(lo, hi):
    """The grid is the B4 one: the range widened to contain 0, an integer zero-point. A
    P range never dips below 0, but the arithmetic is the general one."""
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 8, 4) for _ in range(3))
    got = ptq._attn_math(q, k, v, lambda p: (lo, hi), 4)
    p = torch.softmax((q @ k.transpose(-2, -1)) * 4 ** -0.5, dim=-1)
    lo_w, hi_w = min(lo, 0.0), max(hi, 0.0)
    s = (hi_w - lo_w) / 15
    z = round(-lo_w / s)
    want = (((p / s).round() + z).clamp(0, 15) - z) * s @ v
    torch.testing.assert_close(got, want)


def test_training_observes_p_and_quantizes_it_with_the_observed_range(monkeypatch):
    """The FP seeding pass creates and seeds the P observer; a training forward then
    observes every part (and every layer input) it is about to quantize, quantizes P with
    the observer's range -- ahead of a calibration, which training does not use -- and
    gradients flow. (The archive's training path silently used log2 P here.)"""
    m, data = _setup()
    calib = calibrate(m, data, n_batches=-1)
    obs = attach_observers(m)
    with torch.no_grad(), quantized_forward([m], QuantSpec(), observers=obs,
                                            update_observers=True):
        m(data[0])
    pkey = next(k for k in obs if k.endswith("::p"))
    seeded = {k: (o.lo, o.hi) for k, o in obs.items()}
    assert 0.0 <= seeded[pkey][0] < seeded[pkey][1] <= 1.0 + 1e-6

    seen = _spy_affine(monkeypatch)
    m.train()
    with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib, observers=obs,
                           update_observers=True):
        m(data[1]).sum().backward()
    p_calls = [s for s in seen if _is_p(s[0])]
    assert len(p_calls) == 1
    assert (p_calls[0][1], p_calls[0][2]) == pytest.approx((obs[pkey].lo, obs[pkey].hi))
    assert (p_calls[0][1], p_calls[0][2]) != pytest.approx(
        calib.hists[pkey].range_for(QuantSpec(w_bits=4, a_bits=4)))
    assert sorted(seeded) == ["proj", "qkv"] + sorted(k for k in seeded if "::" in k)
    for key, rng in seeded.items():                                    # all were observed
        assert (obs[key].lo, obs[key].hi) != rng, key
    assert m.qkv.weight.grad is not None and m.qkv.weight.grad.abs().sum() > 0


def test_a_site_without_a_p_range_raises():
    m, data = _setup()
    calib = calibrate(m, data, n_batches=-1)
    for key in [k for k in calib.hists if k.endswith("::p")]:
        del calib.hists[key]
    with pytest.raises(RuntimeError, match="part 'p'"):
        with torch.no_grad(), quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
            m(data[0])


def test_training_on_unseeded_observers_raises_instead_of_running_fp():
    """B5's correction: a layer whose observer was never seeded used to train in FP
    without a word. Now it refuses, like an uncalibrated layer at evaluation."""
    m, data = _setup()
    with pytest.raises(RuntimeError, match="no activation range"):
        with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4),
                               observers=attach_observers(m), update_observers=True):
            m(data[0])


def _seeded():
    m, data = _setup()
    obs = attach_observers(m)
    with torch.no_grad(), quantized_forward([m], QuantSpec(), observers=obs,
                                            update_observers=True):
        m(data[0])
    return m, data, obs


def test_only_the_seeding_pass_creates_attention_observers():
    """A quantized training pass meeting an attention site with no observer raises, like
    an unseeded layer. It used to create one and seed it from that quantized batch."""
    m, data, obs = _seeded()
    for key in [k for k in obs if "::" in k]:
        del obs[key]
    with pytest.raises(RuntimeError, match="part 'q'"):
        with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), observers=obs,
                               update_observers=True):
            m(data[1])
    assert not any("::" in k for k in obs)


def test_validation_leaves_the_p_observer_unchanged():
    m, data, obs = _seeded()
    before = {k: o.state() for k, o in obs.items()}
    with torch.no_grad(), quantized_forward([m], QuantSpec(w_bits=4, a_bits=4),
                                            observers=obs, update_observers=False):
        m(data[1])
    assert {k: o.state() for k, o in obs.items()} == before
    assert any(k.endswith("::p") for k in before)


class _ScaledAttnNet(_AttnNet):
    """Calls SDPA with an explicit scale, so P must be computed with it."""

    def qkv_of(self, x):
        b, n, d = x.shape
        return self.qkv(x).view(b, n, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv_of(x)
        o = F.scaled_dot_product_attention(q, k, v, scale=0.3)
        return self.proj(o.transpose(1, 2).reshape(b, n, d)).mean(1)


def test_calibration_and_seeding_compute_p_with_the_callers_scale():
    torch.manual_seed(0)
    m = _ScaledAttnNet().eval()
    x = torch.randn(1, 24, 16)
    with torch.no_grad():
        q, k, _ = m.qkv_of(x)
        p = torch.softmax(q @ k.transpose(-2, -1) * 0.3, dim=-1)
    want = (float(p.min()), float(p.max()))
    h = next(h for key, h in calibrate(m, [x], n_batches=-1).hists.items()
             if key.endswith("::p"))
    assert (h.lo, h.hi) == pytest.approx(want, rel=1e-5)
    obs = attach_observers(m, percentile=100.0)
    with torch.no_grad(), quantized_forward([m], QuantSpec(), observers=obs,
                                            update_observers=True):
        m(x)
    o = next(o for key, o in obs.items() if key.endswith("::p"))
    assert (o.lo, o.hi) == pytest.approx(want, rel=1e-5)


def test_extract_refuses_a_calibration_without_p_ranges():
    from rsqr.ptq import Calibration
    from rsqr_eval.extract import require_p_ranges
    m, data = _setup()
    calib = calibrate(m, data, n_batches=-1)
    require_p_ranges(calib, "fresh.npz")                               # has P: fine
    require_p_ranges(Calibration(hists={"layer": calib.hists["qkv"]}), "cnn.npz")
    for key in [k for k in calib.hists if k.endswith("::p")]:
        del calib.hists[key]
    with pytest.raises(SystemExit, match="predates linear P"):
        require_p_ranges(calib, "archive.npz")

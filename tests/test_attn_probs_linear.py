"""Opt-in linear quantizer for the post-softmax attention probabilities.

Two things matter: the DEFAULT (log2) path is untouched, so queued and finished runs are
unaffected; and under `linear` the probabilities go through the same affine quantizer as
every other activation, with a range calibrated from their own histogram -- and the log2
quantizer is never reached.
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rsqr import ptq
from rsqr.ptq import QuantSpec, calibrate, calibrate_many, quantized_forward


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


@pytest.fixture(autouse=True)
def _restore_mode():
    yield
    ptq.set_attention_prob_quantizer("log2")


def _setup():
    torch.manual_seed(0)
    m = _AttnNet().eval()
    data = [torch.randn(1, 24, 16) for _ in range(4)]
    return m, data


def _count_calls(monkeypatch, name):
    calls = []
    orig = getattr(ptq, name)

    def spy(*a, **kw):
        calls.append(a)
        return orig(*a, **kw)
    monkeypatch.setattr(ptq, name, spy)
    return calls


def test_default_is_log2_and_unchanged(monkeypatch):
    assert ptq.attention_prob_quantizer() == "log2"
    m, data = _setup()
    calib = calibrate(m, data, n_batches=-1)
    assert not any(k.endswith("::p") for k in calib.hists)      # calibration unchanged
    log2 = _count_calls(monkeypatch, "_quantize_probs_log2")
    lin = _count_calls(monkeypatch, "_attn_math_linear")
    spec = QuantSpec(w_bits=4, a_bits=4, a_policy="percentile")
    with torch.no_grad(), quantized_forward([m], spec, calib):
        m(data[0])
    assert len(log2) == 1 and not lin


def test_linear_routes_p_through_the_affine_quantizer(monkeypatch):
    ptq.set_attention_prob_quantizer("linear")
    m, data = _setup()
    calib = calibrate_many({"m": m}, data, n_batches=-1)["m"]
    pkeys = [k for k in calib.hists if k.endswith("::p")]
    assert len(pkeys) == 1
    h = calib.hists[pkeys[0]]
    assert 0.0 <= h.lo and h.hi <= 1.0 + 1e-6                    # it really is P

    log2 = _count_calls(monkeypatch, "_quantize_probs_log2")
    seen = []
    orig = ptq._fake_quant_affine

    def fq(x, lo, hi, n_bits):
        out = orig(x, lo, hi, n_bits)
        seen.append((x.detach().clone(), float(lo), float(hi), n_bits, out.detach().clone()))
        return out
    monkeypatch.setattr(ptq, "_fake_quant_affine", fq)

    spec = QuantSpec(w_bits=4, a_bits=4, a_policy="percentile", a_percentile=99.9)
    with torch.no_grad(), quantized_forward([m], spec, calib):
        m(data[0])
    assert not log2, "the log2 quantizer was reached in linear mode"

    plo, phi = h.range_for(spec)
    p_calls = [s for s in seen if s[1] == pytest.approx(plo) and s[2] == pytest.approx(phi)]
    assert len(p_calls) == 1
    x, _, _, bits, out = p_calls[0]
    assert bits == 4
    torch.testing.assert_close(x.sum(-1), torch.ones_like(x.sum(-1)))   # rows of P
    assert out.unique().numel() <= 2 ** 4                                  # a 4-bit grid


def test_linear_attention_matches_a_hand_computation():
    torch.manual_seed(1)
    q, k, v = (torch.randn(1, 2, 8, 4) for _ in range(3))
    lo, hi = 0.0, 0.6
    got = ptq._attn_math_linear(q, k, v, lo, hi, 4)
    p = torch.softmax((q @ k.transpose(-2, -1)) * 4 ** -0.5, dim=-1)
    step = (hi - lo) / 15
    want = (torch.round((p.clamp(lo, hi) - lo) / step) * step + lo) @ v
    torch.testing.assert_close(got, want)


def test_linear_refuses_training_and_chunked_paths():
    ptq.set_attention_prob_quantizer("linear")
    m, data = _setup()
    calib = calibrate(m, data, n_batches=-1)
    obs = ptq.attach_observers(m)
    spec = QuantSpec(w_bits=4, a_bits=4, a_policy="percentile")
    with pytest.raises(NotImplementedError):
        with quantized_forward([m], spec, calib, observers=obs):
            m(data[0])
    m.RSQR_CHUNKED_ATTENTION = True
    with pytest.raises(NotImplementedError):
        with torch.no_grad(), quantized_forward([m], spec, calib):
            m(data[0])


def test_linear_without_p_calibration_raises():
    m, data = _setup()
    calib = calibrate(m, data, n_batches=-1)                    # log2-mode calibration
    ptq.set_attention_prob_quantizer("linear")
    spec = QuantSpec(w_bits=4, a_bits=4, a_policy="percentile")
    with pytest.raises(RuntimeError, match="no calibrated P range"):
        with torch.no_grad(), quantized_forward([m], spec, calib):
            m(data[0])


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        ptq.set_attention_prob_quantizer("log")

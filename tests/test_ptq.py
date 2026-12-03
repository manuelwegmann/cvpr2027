"""Tests for the PTQ core.

These check the properties the evaluation actually leans on: that more bits means less
error, that clipping policies do what their names say, and that calibration is
deterministic.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rsqr.ptq import (DEFAULT_A_POLICIES, DEFAULT_W_POLICIES, ActHistogram, Calibration,
                      EMAPercentileObserver, QuantSpec, _affine_grid, _fake_quant_affine,
                      attach_observers, calibrate, parse_bits, quantize_weight,
                      quantized_forward, select_policy, weight_absmax)


def _model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 16))


def _loader(n=8, bs=4, dim=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(bs, dim, generator=g),) for _ in range(n)]


# ── weight quantization ────────────────────────────────────────────────────

@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_weight_error_decreases_with_bits(bits):
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    err = lambda b: (w - quantize_weight(w, QuantSpec(w_bits=b))).pow(2).mean().item()
    if bits > 2:
        assert err(bits) < err(bits - 1), "more bits must not increase error"


def test_weight_8bit_is_near_lossless():
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    rel = (w - quantize_weight(w, QuantSpec(w_bits=8))).norm() / w.norm()
    assert rel < 0.01, f"8-bit per-channel weights should be ~lossless, got {rel:.4f}"


def test_mse_policy_beats_minmax_on_outliers():
    """With a heavy outlier, clipping should win — that is the whole point of the policy."""
    torch.manual_seed(0)
    w = torch.randn(8, 256)
    w[:, 0] = 50.0  # one extreme column stretches the min/max range
    spec_mm = QuantSpec(w_bits=4, w_policy="minmax")
    spec_mse = QuantSpec(w_bits=4, w_policy="mse")
    assert (w - quantize_weight(w, spec_mse)).pow(2).sum() < \
           (w - quantize_weight(w, spec_mm)).pow(2).sum()


def test_fp_weight_is_passthrough():
    w = torch.randn(4, 8)
    assert torch.equal(quantize_weight(w, QuantSpec(w_bits=None)), w)


# ── the integer grids ─────────────────────────────────────

@pytest.mark.parametrize("w_policy", ["minmax", "mse"])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_weight_grid_is_the_restricted_symmetric_one(bits, w_policy):
    """B2: [-qmax, qmax] whatever the clipping policy, so b bits are 2**b - 1 levels and
    2-bit is ternary. The archive's extra -qmax - 1 level was reached only by mse-clipped
    weights, which the planted negative outliers make sure of."""
    torch.manual_seed(0)
    w = torch.randn(8, 256)
    w[:, :4] = -25.0
    spec = QuantSpec(w_bits=bits, w_policy=w_policy)
    qmax = 2 ** (bits - 1) - 1
    k = quantize_weight(w, spec) / (weight_absmax(w, spec) / qmax)
    torch.testing.assert_close(k, k.round(), rtol=0, atol=1e-4)
    assert k.round().abs().max() == qmax
    for row in k.round():
        assert row.unique().numel() <= 2 ** bits - 1
    # A forced tight clip saturates BOTH sides, so an asymmetric clamp either way shows.
    k = quantize_weight(w, spec, absmax=torch.full((8, 1), 0.5)) / (0.5 / qmax)
    assert (k.round().min(), k.round().max()) == (-qmax, qmax)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize("lo,hi", [(-0.37, 1.91), (0.3, 2.1), (-2.0, -0.5), (0.0, 0.6)])
def test_activation_grid_contains_zero_with_an_integer_zero_point(lo, hi, bits):
    """B4: the range is widened to contain 0 and the zero-point is an integer, so 0 is a
    grid value (exact zero-padding, as an integer kernel computes it) and every output is
    s * (q - z) for integer q, z in [0, 2**bits - 1]. Covers a range on each side of 0,
    which a float zero-point grid would map 0 away from."""
    levels = 2 ** bits - 1
    x = torch.cat([torch.linspace(lo - 1, hi + 1, 10001), torch.zeros(1)])
    out = _fake_quant_affine(x, torch.tensor(lo), torch.tensor(hi), bits)
    assert out[-1] == 0.0
    s = (max(hi, 0.0) - min(lo, 0.0)) / levels
    k = out / s
    torch.testing.assert_close(k, k.round(), rtol=0, atol=1e-3)
    assert out.unique().numel() <= levels + 1
    scale, z, _ = _affine_grid(torch.tensor(lo), torch.tensor(hi), bits)
    assert float(z) == round(float(z)) and 0 <= float(z) <= levels
    assert abs(float(out.min()) - min(lo, 0.0)) <= s / 2 + 1e-6
    assert abs(float(out.max()) - max(hi, 0.0)) <= s / 2 + 1e-6


def test_activation_ste_matches_inference_and_masks_on_the_snapped_grid():
    """The training (STE) and inference paths are the same quantizer, and the gradient
    passes exactly where x lies inside the grid's span [-z*s, (levels - z)*s]. With a
    calibrated [0.3, 2.1] that span starts at 0, so x = 0.1 gets gradient: it lands on a
    grid value, it was not clipped."""
    lo, hi, bits = torch.tensor(0.3), torch.tensor(2.1), 4
    x = torch.tensor([-0.5, -0.01, 0.0, 0.1, 1.0, 2.05, 2.2, 3.0], requires_grad=True)
    out = _fake_quant_affine(x, lo, hi, bits)
    out.sum().backward()
    with torch.no_grad():
        ref = _fake_quant_affine(x.detach(), lo, hi, bits)
    assert torch.equal(out.detach(), ref)
    scale, z, levels = _affine_grid(lo, hi, bits)
    inside = (x.detach() >= -z * scale) & (x.detach() <= (levels - z) * scale)
    assert torch.equal(x.grad, inside.float())
    assert x.grad.tolist() == [0, 0, 1, 1, 1, 1, 0, 0]


# ── histograms and policies ────────────────────────────────────────────────

def test_percentile_is_monotone_in_p():
    torch.manual_seed(0)
    h = ActHistogram()
    h.update(torch.randn(200_000))
    widths = []
    for p in (90.0, 99.0, 99.9, 99.99):
        lo, hi = h.percentile(p)
        widths.append(hi - lo)
    assert widths == sorted(widths), f"clip width must widen with p, got {widths}"


def test_percentile_is_tighter_than_minmax():
    torch.manual_seed(0)
    h = ActHistogram()
    x = torch.randn(100_000)
    x[0] = 500.0  # outlier
    h.update(x)
    lo_p, hi_p = h.percentile(99.9)
    assert (hi_p - lo_p) < (h.hi - h.lo)


def test_histogram_rebin_preserves_mass_and_is_order_invariant():
    """Rebinning on range growth must not depend on the order batches arrived in."""
    torch.manual_seed(0)
    a, b = torch.randn(50_000), torch.randn(50_000) * 5
    h1, h2 = ActHistogram(), ActHistogram()
    h1.update(a); h1.update(b)
    h2.update(b); h2.update(a)
    assert h1.counts.sum() == pytest.approx(100_000)
    assert h1.n == h2.n == 100_000
    p1, p2 = h1.percentile(99.0), h2.percentile(99.0)
    span = h1.hi - h1.lo
    assert abs(p1[0] - p2[0]) < span / 100
    assert abs(p1[1] - p2[1]) < span / 100


@pytest.mark.parametrize("bits", [2, 4])
def test_mse_range_minimises_the_error_of_the_quantizer_it_selects_for(bits):
    """On a one-sided histogram (GELU-like, lo slightly below 0) most candidates have
    lo > 0, which the quantizer widens to 0 (B4). The search must score every candidate
    by what that quantizer actually does; scoring values clamped to [lo, hi] charged the
    0..lo stretch as clipped and picked a range with ~2x the true error."""
    torch.manual_seed(0)
    h = ActHistogram()
    h.update(F.gelu(torch.randn(200_000) * 3))
    centres = ((h.edges[:-1] + h.edges[1:]) / 2).float()
    counts = h.counts.float()

    def err(lo, hi):
        q = _fake_quant_affine(centres, torch.tensor(lo), torch.tensor(hi), bits)
        return float((counts * (centres - q) ** 2).sum())

    mid, half = (h.lo + h.hi) / 2, (h.hi - h.lo) / 2
    fracs = [0.2 + 0.8 * (i + 1) / 64 for i in range(64)]
    best = min(err(mid - half * f, mid + half * f) for f in fracs)
    assert err(*h.mse(bits)) == pytest.approx(best)


def test_mse_range_depends_on_bits_but_percentile_does_not():
    """The bit-independence of percentile ranges is what lets one histogram serve the
    whole grid; MSE ranges are the documented exception."""
    torch.manual_seed(0)
    h = ActHistogram()
    h.update(torch.randn(200_000))
    assert h.percentile(99.9) == h.percentile(99.9)
    assert h.mse(2) != h.mse(8)


# ── calibration ────────────────────────────────────────────────────────────

def test_calibrate_covers_every_quantizable_layer():
    m = _model()
    calib = calibrate(m, _loader(), n_batches=4)
    expected = {n for n, l in m.named_modules() if isinstance(l, nn.Linear)}
    assert set(calib.hists) == expected
    assert calib.n_batches == 4


def test_calibrate_is_deterministic():
    m = _model()
    c1 = calibrate(m, _loader(), n_batches=4)
    c2 = calibrate(m, _loader(), n_batches=4)
    for k in c1.hists:
        assert torch.equal(c1.hists[k].counts, c2.hists[k].counts)
        assert c1.hists[k].lo == c2.hists[k].lo


def test_calibration_roundtrips_through_disk(tmp_path):
    m = _model()
    c = calibrate(m, _loader(), n_batches=4)
    p = tmp_path / "calib.npz"
    c.save(str(p))
    back = Calibration.load(str(p))
    assert set(back.hists) == set(c.hists)
    assert back.n_batches == c.n_batches
    for k in c.hists:
        assert torch.allclose(back.hists[k].counts, c.hists[k].counts)
        assert back.hists[k].lo == pytest.approx(c.hists[k].lo)
        assert back.hists[k].percentile(99.9) == pytest.approx(c.hists[k].percentile(99.9))


def test_calibrate_leaves_model_mode_unchanged():
    m = _model()
    m.train()
    calibrate(m, _loader(), n_batches=2)
    assert m.training, "calibration must restore training mode"


# ── quantized_forward ──────────────────────────────────────────────────────

def test_forward_is_restored_on_exit_and_on_error():
    m = _model()
    calib = calibrate(m, _loader(), n_batches=4)
    orig = {n: l.forward for n, l in m.named_modules() if isinstance(l, nn.Linear)}
    with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
        pass
    for n, l in m.named_modules():
        if isinstance(l, nn.Linear):
            assert l.forward == orig[n]

    with pytest.raises(ValueError):
        with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
            raise ValueError("boom")
    for n, l in m.named_modules():
        if isinstance(l, nn.Linear):
            assert l.forward == orig[n], "forwards must be restored even on exception"


def test_8bit_output_is_close_to_fp():
    m = _model()
    calib = calibrate(m, _loader(), n_batches=8)
    x = torch.randn(4, 32)
    with torch.no_grad():
        fp = m(x)
        with quantized_forward([m], QuantSpec(w_bits=8, a_bits=8), calib):
            q = m(x)
    assert (fp - q).norm() / fp.norm() < 0.05


def test_lower_bits_degrade_more():
    m = _model()
    calib = calibrate(m, _loader(), n_batches=8)
    x = torch.randn(4, 32)
    with torch.no_grad():
        fp = m(x)
        errs = []
        for b in (8, 4, 2):
            with quantized_forward([m], QuantSpec(w_bits=b, a_bits=b), calib):
                errs.append(((fp - m(x)).norm() / fp.norm()).item())
    assert errs == sorted(errs), f"error should grow as bits drop, got {errs}"


def _outlier_loader(n, bs=64, dim=32, seed=3, mag=1000.0):
    """Clean Gaussian activations plus a single extreme outlier across the whole set.

    One element in n*bs*dim (~0.003% here) is enough to blow the min/max range out to
    +-mag while every percentile policy in the grid discards it. That is the regime
    clipping exists for, and making the outlier this rare removes any ambiguity about
    whether a given percentile should catch it.
    """
    g = torch.Generator().manual_seed(seed)
    out = [(torch.randn(bs, dim, generator=g),) for _ in range(n)]
    out[0][0][0, 0] = mag
    return out


def test_policy_search_clips_away_rare_outliers():
    """One extreme outlier must not be allowed to consume the whole 4-bit range.

    This is the regime the PTQ upgrade exists for. If clipping did not win here,
    `ptq_best` would be an elaborate way to reproduce plain min-max.
    """
    torch.manual_seed(0)
    m = _model()
    loader = _outlier_loader(16)
    calib = calibrate(m, loader, n_batches=16)

    # Min-max left the default grid on 2026-11-11; it is offered here explicitly,
    # beside the default activation clips, because the point is that the search prefers a
    # clip to plain min-max when there is an outlier.
    best, grid = select_policy(m, loader, calib, w_bits=8, a_bits=4,
                               a_policies=(("minmax", 0.0),) + DEFAULT_A_POLICIES)
    # The best cosine per activation policy. Keyed on a_policy alone, a plain dict kept
    # whichever row came last, and compared near-ties (a loose clip that leaves this
    # outlier alone against minmax) instead of the policies' best.
    by_policy = {}
    for r in grid:
        by_policy[r["a_policy"]] = max(by_policy.get(r["a_policy"], -1.0), r["cosine"])
    assert best.a_policy != "minmax", f"should have clipped; grid={by_policy}"
    assert max(v for k, v in by_policy.items() if k != "minmax") > by_policy["minmax"]


def test_policy_search_is_adaptive_not_a_fixed_rule():
    """The search must respond to the data, otherwise it is a hard-coded default in disguise.

    Clean activations have nothing worth clipping, so the selected range should sit near
    the observed full range. Activations with nuisance outliers should be clipped hard.
    Comparing the two as a *fraction* of each model's own observed range makes the check
    scale-free.
    """
    torch.manual_seed(0)

    def selected_width_fraction(loader):
        m = _model()
        calib = calibrate(m, loader, n_batches=16)
        best, _ = select_policy(m, loader, calib, w_bits=8, a_bits=4)
        fracs = []
        for h in calib.hists.values():
            lo, hi = h.range_for(best)
            fracs.append((hi - lo) / (h.hi - h.lo))
        return float(np.mean(fracs))

    clean = selected_width_fraction(_loader(16, bs=64))
    spiky = selected_width_fraction(_outlier_loader(16))
    assert spiky < 0.5 * clean, (
        f"outlier data should select a far tighter range than clean data "
        f"(spiky={spiky:.4f} vs clean={clean:.4f})")


def test_policy_search_is_scored_against_the_models_own_fp_output():
    """The selection criterion must be label-free and self-referential, so it can run on
    dev scans without any test data or labels."""
    torch.manual_seed(0)
    loader = _loader(8, bs=64)          # clean data: isolates the scoring mechanism
    m = _model()
    calib = calibrate(m, loader, n_batches=8)
    _, grid = select_policy(m, loader, calib, w_bits=8, a_bits=8)
    assert all(-1.0 <= r["cosine"] <= 1.0001 for r in grid)
    # 8 bits on clean activations should land essentially on the model's own FP features.
    assert max(r["cosine"] for r in grid) > 0.99


def test_policy_search_covers_the_declared_grid():
    torch.manual_seed(0)
    m = _model()
    loader = _outlier_loader(4)
    calib = calibrate(m, loader, n_batches=4)
    _, grid = select_policy(m, loader, calib, w_bits=4, a_bits=4)
    assert len(grid) == len(DEFAULT_A_POLICIES) * len(DEFAULT_W_POLICIES)
    assert grid == sorted(grid, key=lambda r: -r["cosine"]), "grid must be ranked"


def test_uncalibrated_layer_raises_when_it_actually_runs():
    """A silent FP fallback would mean the reported scheme is not the scheme that ran.

    The check fires on execution, not on registration: models routinely contain layers
    that never run on a given forward path (CT-CLIP's image tower skips its decoder
    entirely), and demanding a range for those would make the quantizer unusable on any
    model with a branch.
    """
    m = _model()
    with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), Calibration()):
        with pytest.raises(RuntimeError, match="no activation range"):
            m(torch.randn(2, 32))


def test_uncalibrated_layer_off_the_forward_path_is_harmless():
    """Registering an unused layer must not break an otherwise fully calibrated model."""
    torch.manual_seed(0)

    class WithDeadBranch(nn.Module):
        def __init__(self):
            super().__init__()
            self.live = nn.Linear(32, 16)
            self.dead = nn.Linear(99, 7)   # never called

        def forward(self, x):
            return self.live(x)

    m = WithDeadBranch()
    calib = calibrate(m, _loader(), n_batches=4)
    assert "dead" not in calib.hists, "an unused layer should never be calibrated"
    with torch.no_grad():
        with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
            assert torch.isfinite(m(torch.randn(2, 32))).all()


def test_weight_caching_does_not_change_the_result():
    """The eval-time optimization must be invisible in the output, only in the runtime."""
    m = _model()
    calib = calibrate(m, _loader(), n_batches=8)
    x = torch.randn(4, 32)
    spec = QuantSpec(w_bits=4, a_bits=4, w_policy="mse")
    with torch.no_grad():
        with quantized_forward([m], spec, calib, freeze_weights=True):
            cached = m(x)
        with quantized_forward([m], spec, calib, freeze_weights=False):
            live = m(x)
    assert torch.allclose(cached, live, atol=1e-6)


def test_weight_range_cache_is_populated_and_actually_read():
    """The cache holds ranges, not weights, and must survive across context entries —
    evaluation re-enters the context once per batch per cell, so a per-context cache would
    never be reused and the expensive MSE range search would run every time."""
    m = _model()
    calib = calibrate(m, _loader(), n_batches=8)
    x = torch.randn(4, 32)
    spec = QuantSpec(w_bits=4, a_bits=4, w_policy="mse")
    cache = {}

    with torch.no_grad():
        with quantized_forward([m], spec, calib, weight_range_cache=cache):
            first = m(x)
        assert len(cache) == 2, "both Linears should have cached a range"

        # Re-entering must reuse the cache rather than recompute.
        with quantized_forward([m], spec, calib, weight_range_cache=cache):
            second = m(x)
        assert torch.allclose(first, second)

        # Poisoning an entry proves the cached value is what gets used.
        for k in cache:
            cache[k] = cache[k] * 100.0
        with quantized_forward([m], spec, calib, weight_range_cache=cache):
            poisoned = m(x)
        assert not torch.allclose(first, poisoned), "cache is not being read"


def test_weight_range_cache_is_ignored_while_training():
    """Under gradients the weights are moving, so a stale range must never be reused."""
    m = _model()
    calib = calibrate(m, _loader(), n_batches=4)
    cache = {}
    with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib,
                           weight_range_cache=cache):
        m(torch.randn(4, 32)).sum().backward()
    assert cache == {}, "training must not populate the eval range cache"


def test_mse_search_subsampling_agrees_with_the_full_search():
    """Large tensors subsample the MSE clip search. The optimum is a distribution
    statistic, so the shortcut must not move it materially."""
    torch.manual_seed(0)
    from rsqr.ptq import _mse_clip_absmax
    import rsqr.ptq as ptq

    w = torch.randn(8, 40000)
    w[:, 0] = 30.0
    full = ptq._MSE_SEARCH_SAMPLES
    try:
        ptq._MSE_SEARCH_SAMPLES = 10 ** 9          # force the exhaustive path
        exact = _mse_clip_absmax(w, 4)
        ptq._MSE_SEARCH_SAMPLES = 8192
        approx = _mse_clip_absmax(w, 4)
    finally:
        ptq._MSE_SEARCH_SAMPLES = full
    assert torch.allclose(exact, approx, rtol=0.05), \
        f"subsampled clip differs from exact: {exact.flatten()} vs {approx.flatten()}"


def test_grad_enabled_defaults_to_recomputing_weights():
    """The default has to be safe for training: gradients on means weights are moving."""
    m = _model()
    calib = calibrate(m, _loader(), n_batches=4)
    x = torch.randn(4, 32)
    lin = m[0]
    with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
        before = m(x)
        with torch.no_grad():
            lin.weight.mul_(3.0)
        after = m(x)
    assert not torch.allclose(before, after)


def test_gradients_flow_through_quantized_forward():
    """The straight-through estimator is what makes QAT possible; verify it is live."""
    m = _model()
    calib = calibrate(m, _loader(), n_batches=4)
    with quantized_forward([m], QuantSpec(w_bits=4, a_bits=4), calib):
        m(torch.randn(4, 32)).sum().backward()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum() > 0


# ── observers ──────────────────────────────────────────────────────────────

def test_observer_tracks_a_shifting_distribution():
    """The reason observers exist: ranges must follow the weights as they move."""
    obs = EMAPercentileObserver(momentum=0.9)
    for _ in range(200):
        obs.observe(torch.randn(4096))
    narrow = obs.hi
    for _ in range(200):
        obs.observe(torch.randn(4096) * 10)
    assert obs.hi > narrow * 2


def test_observer_percentile_is_two_sided_like_the_histograms():
    """C3: one meaning of pX everywhere. 99.9 clips 0.05% off EACH end, for the training
    observer exactly as for `ActHistogram.percentile`; the archive's observer clipped 0.1%
    per tail under the same label."""
    x = torch.arange(200_001, dtype=torch.float32)[torch.randperm(200_001)]
    obs = EMAPercentileObserver()
    assert obs.percentile == 99.9
    obs.observe(x)
    want = torch.quantile(x, torch.tensor([0.0005, 0.9995]))
    assert (obs.lo, obs.hi) == (float(want[0]), float(want[1]))
    h = ActHistogram()
    h.update(x)
    lo, hi = h.percentile(99.9)
    bin_w = (h.hi - h.lo) / h.n_bins
    assert abs(obs.lo - lo) <= bin_w and abs(obs.hi - hi) <= bin_w
    # At 99.9 one- and two-sided differ by about one bin; at 99.0 by ten.
    lo, hi = h.percentile(99.0)
    assert abs(lo - 1000) <= bin_w and abs(hi - 199_000) <= bin_w
    assert {o.percentile for o in attach_observers(_model()).values()} == {99.9}


@pytest.mark.parametrize("p", [0.0, -1.0, 100.5])
def test_bad_observer_percentile_is_rejected(p):
    with pytest.raises(ValueError):
        EMAPercentileObserver(percentile=p)


class _Attn(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)

    def forward(self, x):                                    # x: [B, N, d]
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return F.scaled_dot_product_attention(q, k, v).mean(1)


def test_attention_observers_inherit_the_attached_percentile():
    """Attention sites get their observers lazily, in the FP seeding pass (q, k, v and P);
    they must take the percentile and momentum the caller attached, not the defaults."""
    torch.manual_seed(0)
    m = _Attn()
    obs = attach_observers(m, momentum=0.5, percentile=97.0)
    with torch.no_grad(), quantized_forward([m], QuantSpec(), observers=obs,
                                            update_observers=True):
        m(torch.randn(2, 6, 8))
    attn = {key.rsplit("::", 1)[1]: o for key, o in obs.items() if "::" in key}
    assert sorted(attn) == ["k", "p", "q", "v"]
    assert {(o.percentile, o.momentum) for o in attn.values()} == {(97.0, 0.5)}


def test_observer_subsamples_above_quantile_cap():
    """torch.quantile has a hard element limit; large activations must not crash."""
    obs = EMAPercentileObserver()
    obs.observe(torch.randn(5_000_000))
    assert obs.ready and np.isfinite(obs.hi)


def test_observers_take_precedence_over_calibration():
    m = _model()
    calib = calibrate(m, _loader(), n_batches=4)
    obs = attach_observers(m)
    for name in obs:
        obs[name].lo, obs[name].hi = -1e4, 1e4  # absurd range: output should barely change
    x = torch.randn(4, 32)
    with torch.no_grad():
        fp = m(x)
        with quantized_forward([m], QuantSpec(w_bits=8, a_bits=8), calib, observers=obs):
            wide = m(x)
        with quantized_forward([m], QuantSpec(w_bits=8, a_bits=8), calib):
            tight = m(x)
    assert (fp - wide).norm() > (fp - tight).norm()


def test_observers_only_update_when_asked():
    m = _model()
    calib = calibrate(m, _loader(), n_batches=4)
    obs = attach_observers(m)
    with torch.no_grad():
        with quantized_forward([m], QuantSpec(w_bits=8, a_bits=8, a_policy="percentile"),
                               calib, observers=obs, update_observers=False):
            m(torch.randn(4, 32))
    assert not any(o.ready for o in obs.values())

    # The FP seeding pass is what updates them (a quantized pass needs them ready).
    with torch.no_grad():
        with quantized_forward([m], QuantSpec(), observers=obs, update_observers=True):
            m(torch.randn(4, 32))
    assert all(o.ready for o in obs.values())


# ── spec plumbing ──────────────────────────────────────────────────────────

def test_parse_bits_and_tags():
    assert parse_bits("fp") == (None, None)
    assert parse_bits("w4a4") == (4, 4)
    assert parse_bits("W8A4") == (8, 4)
    assert QuantSpec().tag == "fp"
    assert QuantSpec(w_bits=4, a_bits=8).tag == "w4a8"
    assert QuantSpec(w_bits=4).tag == "w4afp"
    assert QuantSpec(a_bits=4).tag == "wfpa4"
    for tag in ("fp", "w4a4", "w4afp", "wfpa4", "w2a8"):
        assert QuantSpec(*parse_bits(tag)).tag == tag, f"tag/parse round-trip failed on {tag}"
    for bad in ("nonsense", "w4", "wxay", ""):
        with pytest.raises(ValueError):
            parse_bits(bad)


@pytest.mark.parametrize("kwargs", [
    {"w_policy": "kl"}, {"a_policy": "entropy"}, {"a_percentile": 0.0}, {"w_bits": 0},
    {"a_policy": "dynamic"},
])
def test_bad_specs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        QuantSpec(**kwargs)


@pytest.mark.parametrize("w_policy", DEFAULT_W_POLICIES)
def test_weight_scales_are_per_output_channel(w_policy):
    """Rescaling one output row rescales its quantized row and leaves the others alone.

    That is per-output-channel scaling, the only granularity, and what makes BatchNorm
    folding exact. Power-of-two factors keep the rescaling exact in floating point, so the
    two sides must agree to the bit.
    """
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    a = 2.0 ** torch.arange(-8, 8, dtype=torch.float32)[:, None]
    spec = QuantSpec(w_bits=4, a_bits=None, w_policy=w_policy)
    assert torch.equal(quantize_weight(a * w, spec), a * quantize_weight(w, spec))


def test_the_policy_search_offers_exactly_the_default_candidates():
    """10 candidates per quantized cell -- weight clips minmax and mse x activation clips
    mse, p99.99, p99, p95, p90. Any other list is a different PTQ baseline."""
    from rsqr.ptq import candidate_specs
    assert DEFAULT_W_POLICIES == ("minmax", "mse")
    assert DEFAULT_A_POLICIES == (("mse", 0.0), ("percentile", 99.99), ("percentile", 99.0),
                                  ("percentile", 95.0), ("percentile", 90.0))
    got = {(s.w_policy, s.a_policy, s.a_percentile if s.a_policy == "percentile" else None)
           for s in candidate_specs(4, 4)}
    want = {(w, a, p if a == "percentile" else None)
            for w in ("minmax", "mse")
            for a, p in (("mse", 0), ("percentile", 99.99), ("percentile", 99.0),
                         ("percentile", 95.0), ("percentile", 90.0))}
    assert got == want and len(candidate_specs(4, 4)) == 10


def test_observer_subsamples_before_upcasting():
    """The observer subsamples before the float32 upcast (a full copy used to OOM on
    full-size activations); the result is the same as upcasting first."""
    from rsqr.ptq import _QUANTILE_CAP
    x = torch.randn(_QUANTILE_CAP + 123457, dtype=torch.float32).to(torch.bfloat16)
    obs = EMAPercentileObserver(percentile=99.9)
    obs.observe(x)
    ref = x.detach().float().flatten()
    ref = ref[:: (ref.numel() // _QUANTILE_CAP) + 1]
    q = torch.quantile(ref, torch.tensor([0.0005, 0.9995]))
    assert (obs.lo, obs.hi) == (float(q[0]), float(q[1]))


def test_weight_range_cache_is_exact_inside_one_optimizer_step():
    """Caching the (MSE) weight range across the micro-batches of one step gives the
    identical forward and gradient to deriving it fresh each time."""
    torch.manual_seed(0)
    model = nn.Linear(8, 6)
    spec = QuantSpec(w_bits=2, a_bits=None, w_policy="mse")
    x = torch.randn(5, 8)

    def run(cache):
        model.zero_grad()
        with quantized_forward([model], spec, freeze_weights=cache is not None,
                               weight_range_cache=cache):
            out = model(x)
        out.square().sum().backward()
        return out.detach().clone(), model.weight.grad.clone()

    cache = {}
    out_c1, g_c1 = run(cache)
    assert len(cache) == 1, "the range must have been cached"
    out_c2, g_c2 = run(cache)                 # second micro-batch: served from cache
    out_f, g_f = run(None)
    assert torch.equal(out_c1, out_f) and torch.equal(out_c2, out_f)
    assert torch.equal(g_c1, g_f) and torch.equal(g_c2, g_f)

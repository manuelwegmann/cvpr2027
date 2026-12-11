"""CPU tests of check_baked. From addons/privbn_lowbit:

    PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
      ../../.venv/bin/python -m pytest test_check_baked.py -q -p no:cacheprovider
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import check_baked as C
import private_bn as pbn
import privbn_lowbit as P
from rsqr import ptq

EXEMPT, EXEMPT_BITS = ("0",), 8          # the first conv, as Merlin's stem


@pytest.fixture(autouse=True)
def _reset():
    P.configure("merlin")
    P.configure_setup("main")
    yield
    pbn.Cell.now = None


def _net(seed=0):
    """Conv -> BN -> ReLU twice, pool, Linear; private BN with distinct eval-cell stats."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.BatchNorm3d(4), nn.ReLU(),
                      nn.Conv3d(4, 8, 3, padding=1), nn.BatchNorm3d(8), nn.ReLU(),
                      nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(8, 5))
    m.train()
    with torch.no_grad():
        for _ in range(10):
            m(torch.randn(4, 1, 6, 6, 6) * 2 + 0.5)
    pbn.add_private_bn(m, P.GRID_CELLS)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, pbn.PrivateBN):
                for c in P.EVAL_CELLS:
                    mean, var = mod.stats(c)
                    mean.add_(0.2 * c[0] / 8)
                    var.mul_(1 + 0.1 * c[1] / 8)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def _setup():
    net = _net()
    g = torch.Generator().manual_seed(1)
    xs = [torch.randn(4, 1, 6, 6, 6, generator=g) * 2 + 0.5 for _ in range(3)]
    with torch.no_grad():
        cal = ptq.calibrate(net, [(x,) for x in xs], n_batches=-1)
    return net, cal, xs[0]


def _cells(net, x, cal, obs, spec_of):
    baked = C.Baked(net)
    return {c: C.check_cell(net, baked, x, c, spec_of(c), cal, obs, EXEMPT, EXEMPT_BITS)[0]
            for c in [None, *P.EVAL_CELLS]}, baked


def _assert_identical(reps):
    for c, r in reps.items():
        assert r["e2e"]["max_abs"] == 0.0, (c, r["e2e"])
        if c is None:
            continue
        assert r["local"]["max_abs"] == 0.0 and r["local"]["nonzero"] == [], c
        assert r["layers"]["reference_calls"] == r["layers"]["baked_prehook_calls"] == 3
        assert r["layers"]["not_run"] == []
        ml = r["weights"]["most_levels"]
        assert 1 < ml["levels"] <= ml["allowed"], c
        assert r["weights"]["max_abs_vs_ptq_quantize_weight"] == 0.0
        assert r["weight_clip_same_as_reference"] is True


def test_grids_match_rsqr_ptq():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(6, 3, 3, 3, generator=g)
    x = torch.randn(1000, generator=g) * 3 + 1
    for b in (2, 4, 8):
        spec = ptq.QuantSpec(w_bits=b, a_bits=None, w_policy="mse")
        am = ptq.weight_absmax(w, spec)
        assert torch.equal(C.fq_weight(w, am, b), ptq.quantize_weight(w, spec, am))
        assert C.max_levels_per_channel(C.fq_weight(w, am, b)) <= 2 ** b - 1
        lo, hi = torch.tensor(-1.5), torch.tensor(4.0)
        with torch.no_grad():
            assert torch.equal(C.fq_act(x, lo, hi, b), ptq._fake_quant_affine(x, lo, hi, b))
        assert len(torch.unique(C.fq_act(x, -1.5, 4.0, b))) <= 2 ** b


def test_baked_equals_reference_calibrated():
    net, cal, x = _setup()
    reps, _ = _cells(net, x, cal, None, lambda c: c and P.qspec(c, 99.9))
    _assert_identical(reps)
    # the cells really are quantized, and the stem is held at 8 bit
    assert reps[(2, 4)]["quant_spec"]["w_bits"] == 2
    plan = C.layer_plan(net, P.qspec((2, 4), 99.9), cal, None, EXEMPT, EXEMPT_BITS)
    assert plan["0"][0].w_bits == 8 and plan["0"][0].a_bits == 8
    assert plan["3"][0].w_bits == 2 and plan["8"][0].a_bits == 4
    with torch.no_grad():
        fp = net(x)
        pbn.Cell.now = (2, 4)
        with ptq.quantized_forward([net], P.qspec((2, 4), 99.9), cal, exempt=EXEMPT,
                                   exempt_bits=EXEMPT_BITS):
            q = net(x)
        pbn.Cell.now = None
    assert (fp - q).abs().max() > 1e-3


def test_baked_equals_reference_observers():
    net, cal, x = _setup()
    obs = ptq.attach_observers(net)
    for name, o in obs.items():
        o.lo, o.hi = cal.hists[name].percentile(99.9)
    spec_of = lambda c: c and ptq.QuantSpec(w_bits=c[0], a_bits=c[1], w_policy="mse",
                                            a_policy="percentile", a_percentile=99.9)
    reps, _ = _cells(net, x, None, obs, spec_of)
    _assert_identical(reps)


def test_negative_control_is_found_at_its_layer():
    net, cal, x = _setup()
    baked = C.Baked(net)
    rep, _ = C.check_cell(net, baked, x, (4, 4), P.qspec((4, 4), 99.9), cal, None,
                          EXEMPT, EXEMPT_BITS, skip="3")
    assert rep["local"]["nonzero"] == ["3"]
    assert rep["e2e"]["max_abs"] > 0
    # the next cell rebakes every layer
    rep, _ = C.check_cell(net, baked, x, (4, 4), P.qspec((4, 4), 99.9), cal, None,
                          EXEMPT, EXEMPT_BITS)
    assert rep["e2e"]["max_abs"] == 0.0


def test_a_weight_used_outside_the_layer_forward_shows_up():
    """The case the baked model exists for: code that uses a layer's weight without calling
    the layer. Weight-only quantization (no coverage guard there) misses it; the baked
    weight does not."""
    class Bypass(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(6, 4)

        def forward(self, x):
            return F.linear(x, self.fc.weight, self.fc.bias)

    torch.manual_seed(0)
    net = Bypass().eval()
    x = torch.randn(3, 6)
    spec = ptq.QuantSpec(w_bits=2, a_bits=None, w_policy="mse")
    with torch.no_grad():
        with ptq.quantized_forward([net], spec, None):
            ref = net(x)
        plan = C.layer_plan(net, spec, None, None, (), 8)
        baked = C.Baked(net)
        baked.set_cell(plan, C.weight_ranges(net, plan))
        out = baked.net(x)
    assert torch.equal(ref, net(x))                 # the patch never fired
    assert (ref - out).abs().max() > 1e-3           # the baked weight did


def test_attention_in_the_baked_pass_raises():
    with C.no_attention():
        with pytest.raises(RuntimeError, match="scaled_dot_product_attention"):
            F.scaled_dot_product_attention(*(torch.randn(1, 1, 2, 4),) * 3)
    F.scaled_dot_product_attention(*(torch.randn(1, 1, 2, 4),) * 3)

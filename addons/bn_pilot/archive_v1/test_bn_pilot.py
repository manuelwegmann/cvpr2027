"""CPU tests of the pilot's pieces on a small Conv3d + BatchNorm network, through the real
`rsqr.fit`. Run from addons/bn_pilot:

    PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
      ../../.venv/bin/python -m pytest test_bn_pilot.py -q -p no:cacheprovider
"""

import copy
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.utils.data import Dataset

import bn_pilot as P
from rsqr.fit import fit
from rsqr.ptq import QuantSpec, fold_batchnorm, quantized_forward


def _net(seed=0):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.BatchNorm3d(4), nn.ReLU(),
                      nn.Conv3d(4, 8, 3, padding=1), nn.BatchNorm3d(8), nn.ReLU(),
                      nn.AdaptiveAvgPool3d(1), nn.Flatten())
    m.train()
    with torch.no_grad():                 # non-trivial "published" statistics
        for _ in range(20):
            m(torch.randn(4, 1, 6, 6, 6) * 2 + 0.5)
    with torch.no_grad():
        for bn in (m[1], m[4]):
            bn.weight.uniform_(0.5, 2.0)
            bn.bias.uniform_(-0.5, 0.5)
    return m.eval()


class _Vols(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 1, 6, 6, 6, generator=g) * 2 + 0.5

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i


def _fit(model, tmp_path, steps=6):
    return fit(model, _Vols(12, 0), w_bits=(4, 5), a_bits=(4, 5), lr=1e-2, batch_size=1,
               max_steps=steps, val_every=3, val_dataset=_Vols(4, 1), early_stopping=False,
               output_dir=str(tmp_path), device=torch.device("cpu"), num_workers=0,
               exempt=("0",))


def test_fixnorm_keeps_published_row_norms_and_still_trains(tmp_path):
    m = _net()
    ref = [P.row_norms(m[0].weight), P.row_norms(m[3].weight)]
    assert P.add_fixnorm(m) == 2
    s = _fit(m, tmp_path)
    for conv, r in zip((s[0], s[3]), ref):
        assert torch.allclose(P.row_norms(conv.weight), r, rtol=1e-5)
    # The directions did move (lr 1e-2), and the input model is untouched.
    assert not torch.allclose(s[3].weight, m[3].weight)
    assert torch.allclose(P.row_norms(m[3].weight), ref[1])


def test_fixnorm_leaves_frozen_weights_alone():
    m = _net()
    P.add_fixnorm(m)
    m[3].weight.requires_grad_(False)
    with torch.no_grad():
        m[3].weight.mul_(3.0)
        w = m[3].weight.clone()
        m(torch.randn(1, 1, 6, 6, 6))
    assert torch.equal(m[3].weight, w)


def test_fixnorm_is_the_published_function_at_start():
    m, x = _net(), torch.randn(2, 1, 6, 6, 6)
    m2 = copy.deepcopy(m)
    P.add_fixnorm(m2)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-6)


def test_normlog_finds_the_student_rows(tmp_path):
    m = _net()
    convs = [c for c, _b, _g, _be in P.bn_sites(m)]
    log = P.NormLog(m, convs, tmp_path / "n.jsonl", every=1)
    h = register_optimizer_step_post_hook(log)
    try:
        _fit(m, tmp_path)
    finally:
        h.remove()
    recs = [json.loads(s) for s in open(tmp_path / "n.jsonl")]
    assert [r["step"] for r in recs] == list(range(1, 7))
    assert recs[-1]["max"] != 1.0                    # it sees the student moving
    assert set(recs[0]["stage_median"]) == {"stem"}


def test_normlog_on_a_folded_model(tmp_path):
    m = _net()
    convs = [c for c, _b, _g, _be in P.bn_sites(m)]
    fold_batchnorm(m)
    P.NormLog(m, convs, tmp_path / "n.jsonl")     # positions resolve with the new biases


def _bnstats(net, sites, folded, x, spec=None):
    st = P.BNStats(net, sites, folded)
    st.key = "k"
    with torch.no_grad():
        if spec is None:
            net(x)
        else:
            from rsqr.ptq import calibrate
            cal = calibrate(net, [x], n_batches=1)
            with quantized_forward([net], spec, cal):
                net(x)
    st.remove()
    return st.summary()["k"]


def test_bnstats_matched_statistics_read_zero():
    m = _net()
    x = torch.randn(64, 1, 6, 6, 6) * 2 + 0.5
    with torch.no_grad():                            # set the stats to x's own (first BN)
        h = m[0](x)
        m[1].running_mean.copy_(h.mean((0, 2, 3, 4)))
        m[1].running_var.copy_(h.var((0, 2, 3, 4), unbiased=False))
    s = _bnstats(m, P.bn_sites(m), False, x)
    mean_z, logvar_z = s["1"]
    assert mean_z < 1e-4 and logvar_z < 1e-3        # eps in the BN is the only gap
    assert s["4"][0] > 1e-3                          # the second BN was not refit


def test_bnstats_folded_equals_unfolded():
    m = _net()
    sites = P.bn_sites(m)
    f = copy.deepcopy(m)
    fold_batchnorm(f)
    x = torch.randn(8, 1, 6, 6, 6)
    a, b = _bnstats(m, sites, False, x), _bnstats(f, sites, True, x)
    for k in a:
        assert np.allclose(a[k], b[k], atol=1e-4)
    q = QuantSpec(w_bits=4, a_bits=4, w_policy="minmax", a_policy="percentile")
    a, b = _bnstats(m, sites, False, x, q), _bnstats(f, sites, True, x, q)
    assert set(a) == set(b)


def test_stage_of():
    assert P.stage_of("i3.conv1") == "stem"
    assert P.stage_of("i3.layer3.12.conv2") == "layer3"
    assert P.stage_of("i3.layer4.0.downsample.0") == "layer4"


@pytest.mark.parametrize("arm", ["frozen", "fixnorm", "folded", "privbn"])
def test_arms_build_on_merlin_and_match_the_published_function(arm):
    """The real network, a small input: every arm starts as the published function."""
    pytest.importorskip("monai")
    x = torch.rand(1, 1, 32, 32, 16)
    pub = P.build_arm("published")
    net = P.build_arm(arm)
    with torch.no_grad():
        a, b = pub(x), net(x)
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-5 * a.abs().max())


def test_merlin_blocks_run_once_per_training_step(monkeypatch):
    """merlin-vlm checkpoints every residual block in training, so the backward pass re-runs
    each block (outside fit's quantized context, i.e. in FP). The pilot turns that off: a
    block conv must run exactly once per forward + backward."""
    pytest.importorskip("monai")
    import torch.utils.checkpoint as tuc
    from bbc import models
    from bbc.models import _merlin_i3res as M
    from rsqr.fit import _freeze_bn

    def calls_per_step():
        net = models.get("merlin").build().train()
        _freeze_bn(net)
        n = [0]
        net.i3.layer1[0].conv2.register_forward_hook(lambda *_: n.__setitem__(0, n[0] + 1))
        net(torch.rand(1, 1, 32, 32, 16)).sum().backward()
        return n[0]

    monkeypatch.setattr(M, "checkpoint", tuc)        # as released
    assert calls_per_step() == 2                     # the recompute this guards against
    P.no_block_checkpoint()
    assert calls_per_step() == 1


def test_quiet_filters_the_monai_messages():
    import logging
    import warnings
    P.quiet()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("default")
        P.quiet()                                    # re-applied after simplefilter
        warnings.warn("monai.transforms.spatial.dictionary Orientationd.__init__:labels: x",
                      FutureWarning)
        warnings.warn("NvImgCodecPydicomReader: nvImageCodec decoder plugin did not register",
                      UserWarning)
        warnings.warn("something else", UserWarning)
    assert [str(x.message) for x in w] == ["something else"]
    assert logging.getLogger("monai.data.nvimgcodec_pydicom_plugin").level == logging.ERROR


# ── private BN ─────────────────────────────────────────────────────────────

@pytest.fixture
def cells_tracked():
    P.track_cells()
    yield
    P.Cell.batch_stats, P.Cell.cell = False, None


def test_private_bn_is_the_published_bn_outside_quantized_training(cells_tracked):
    m = _net()
    p = copy.deepcopy(m)
    assert P.add_private_bn(p) == 2
    assert [type(x).__name__ for x in p] == ["Conv3d", "PrivateBN", "ReLU", "Conv3d",
                                             "PrivateBN", "ReLU", "AdaptiveAvgPool3d",
                                             "Flatten"]
    x = torch.randn(3, 1, 6, 6, 6)
    with torch.no_grad():
        assert torch.allclose(m(x), p(x), atol=1e-6)
        P.Cell.batch_stats = True                    # on, but no quantized pass: published
        assert torch.allclose(m(x), p(x), atol=1e-6)
    assert p.state_dict().keys() == m.state_dict().keys()


def test_private_bn_uses_batch_statistics_in_a_quantized_training_pass(cells_tracked):
    p = _net()
    P.add_private_bn(p)
    before = {k: v.clone() for k, v in p.state_dict().items()}
    P.Cell.batch_stats, P.Cell.cell = True, (4, 4)
    x = torch.randn(4, 1, 6, 6, 6) * 3 + 2
    h = p[1](p[0](x))
    assert h.mean((0, 2, 3, 4)).sub(p[1].bias).abs().max() < 1e-4   # normalised by the batch
    for k, v in p.state_dict().items():
        assert torch.equal(v, before[k]), f"{k} moved"               # buffers untouched


def test_private_bn_makes_the_conv_scale_invariant(cells_tracked):
    """The point of batch statistics: the gradient of anything downstream w.r.t. a
    BN-feeding conv weight has no component along that weight (each output row)."""
    p = _net()
    P.add_private_bn(p)
    P.Cell.batch_stats, P.Cell.cell = True, (4, 4)
    x = torch.randn(4, 1, 6, 6, 6)
    (p(x) ** 2).sum().backward()
    w, g = p[3].weight, p[3].weight.grad
    radial = (w * g).flatten(1).sum(1) / (w.flatten(1).norm(dim=1) * g.flatten(1).norm(dim=1))
    assert radial.abs().max() < 1e-3                 # exact but for BN eps and fp32
    P.Cell.batch_stats = False                       # frozen statistics: no such property
    p.zero_grad()
    (p(x) ** 2).sum().backward()
    g = p[3].weight.grad
    radial = (w * g).flatten(1).sum(1) / (w.flatten(1).norm(dim=1) * g.flatten(1).norm(dim=1))
    assert radial.abs().max() > 1e-2


def test_privbn_through_fit_uses_batch_statistics_and_keeps_the_published_buffers(
        tmp_path, cells_tracked):
    m = _net()
    P.add_private_bn(m)
    seen = []
    orig = P.PrivateBN.forward

    def spy(self, x):
        seen.append(P.Cell.batch_stats and P.Cell.cell is not None)
        return orig(self, x)

    P.PrivateBN.forward = spy
    try:
        P.Cell.batch_stats = True
        s = fit(m, _Vols(16, 0), w_bits=(4, 5), a_bits=(4, 5), lr=1e-2, batch_size=4,
                max_steps=4, val_every=2, val_dataset=_Vols(16, 1), early_stopping=False,
                output_dir=str(tmp_path), device=torch.device("cpu"), num_workers=0,
                exempt=("0",))
    finally:
        P.PrivateBN.forward = orig
        P.Cell.batch_stats = False
    assert any(seen) and not all(seen)       # batch stats in quantized passes, buffers in FP
    for k in ("1.running_mean", "1.running_var", "4.running_var"):
        assert torch.equal(s.state_dict()[k], m.state_dict()[k])
    assert not torch.equal(s[3].weight, m[3].weight)
    assert P.Cell.cell is None


# ── re-estimation ──────────────────────────────────────────────────────────

def test_reestimate_finds_the_sequential_population_statistics():
    from contextlib import nullcontext
    m = _net()
    before = P.bn_state(m)
    xs = [torch.randn(1, 1, 6, 6, 6) * 2 + 0.5 for _ in range(6)]
    state, conv = P.reestimate(m, xs, lambda: nullcontext(), passes=3)
    for k, v in P.bn_state(m).items():                 # the model's own stats untouched
        assert torch.equal(v[0], before[k][0]) and torch.equal(v[1], before[k][1])
    # Expected, sequentially: BN1 from conv0's output over all scans, then BN4 from conv3's
    # output with BN1 already re-estimated. Population moments, not per-scan averages.
    x = torch.cat(xs)
    with torch.no_grad():
        h0 = m[0](x)
        mu1, v1 = h0.mean((0, 2, 3, 4)), h0.var((0, 2, 3, 4), unbiased=False)
        m[1].running_mean.copy_(mu1)
        m[1].running_var.copy_(v1)
        h3 = m[3](m[2](m[1](h0)))
        mu4, v4 = h3.mean((0, 2, 3, 4)), h3.var((0, 2, 3, 4), unbiased=False)
    assert torch.allclose(state["1"][0], mu1, atol=1e-5)
    assert torch.allclose(state["1"][1], v1, rtol=1e-4)
    assert torch.allclose(state["4"][0], mu4, atol=1e-5)
    assert torch.allclose(state["4"][1], v4, rtol=1e-4)
    assert conv[-1]["max"] < 1e-5                       # converged by the last pass


def test_reestimate_under_quantization_differs_and_load_bn_round_trips():
    from rsqr.ptq import calibrate
    m = _net()
    xs = [torch.randn(1, 1, 6, 6, 6) * 2 + 0.5 for _ in range(4)]
    cal = calibrate(m, xs, n_batches=-1)
    spec = QuantSpec(w_bits=2, a_bits=4, w_policy="minmax", a_policy="percentile")
    q, _ = P.reestimate(m, xs, lambda: quantized_forward([m], spec, cal), passes=2)
    from contextlib import nullcontext
    f, _ = P.reestimate(m, xs, lambda: nullcontext(), passes=2)
    assert not torch.allclose(q["4"][1], f["4"][1], rtol=1e-2)
    own = P.bn_state(m)
    P.load_bn(m, q)
    assert torch.equal(m[4].running_var, q["4"][1])
    P.load_bn(m, own)
    assert torch.equal(m[4].running_var, own["4"][1])


# ── scans: the batched arm's larger early-stopping set ─────────────────────

def test_es_for_extends_the_same_draw(tmp_path, monkeypatch):
    train = [f"t{i:05d}" for i in range(3000)]
    val = [f"v{i:05d}" for i in range(800)]
    calib = val[:64]
    monkeypatch.setattr(P, "_official_lists",
                        lambda c: (train, sorted(v for v in val if v not in set(c))))
    (tmp_path / "q.json").write_text(json.dumps({"calib": calib}))
    P.make_scans(tmp_path, tmp_path / "q.json")
    lists = json.load(open(tmp_path / "scans.json"))
    assert P.es_for(tmp_path, 25) == lists["es"][:25]
    big = P.es_for(tmp_path, 200)
    assert len(big) == len(set(big)) == 200 and set(lists["es"]) <= set(big)
    assert not set(big) & (set(lists["eval"]) | set(calib) | set(lists["train"]))
    assert P.es_for(tmp_path, 200) == big                       # cached
    lists["eval"][0] = "tampered"
    (tmp_path / "scans.json").write_text(json.dumps(lists))
    (tmp_path / "es_200.json").unlink()
    with pytest.raises(SystemExit):
        P.es_for(tmp_path, 200)


# ── memprobe ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("arm", ["frozen", "privbn"])
def test_memprobe_runs_on_cpu(tmp_path, arm, cells_tracked):
    pytest.importorskip("monai")
    import argparse
    a = argparse.Namespace(out=str(tmp_path), smoke=False, subdir=None, arm=arm,
                           batches="1,2", reps=2, shape="32,32,16", allow_cpu=True)
    P.memprobe(a)
    rows = json.load(open(tmp_path / f"memprobe_{arm}.json"))["rows"]
    assert [r["batch"] for r in rows] == [1, 2] and all(r["step_s"] > 0 for r in rows)
    assert P.Cell.batch_stats is False


@pytest.mark.parametrize("quant", [False, True])
def test_staged_reestimate_equals_the_fully_converged_reference(quant):
    """Merlin truncated to layer1 + layer2 (36 BNs, longest BN chain 34): the staged
    estimate must equal the all-at-once estimator run for 36 passes, in FP and at w4a4,
    and one more all-BN pass from it must move nothing."""
    pytest.importorskip("monai")
    from contextlib import nullcontext
    from rsqr.ptq import calibrate
    net = P.build_arm("published")
    net.i3.layer3, net.i3.layer4 = nn.Sequential(), nn.Sequential()
    torch.manual_seed(0)
    xs = [torch.rand(1, 1, 32, 32, 16) for _ in range(2)]
    if quant:
        cal = calibrate(net, xs, n_batches=-1)
        spec = QuantSpec(w_bits=4, a_bits=4, w_policy="minmax", a_policy="percentile")
        ctx = lambda: quantized_forward([net], spec, cal, exempt=P.EXEMPT, exempt_bits=8)
    else:
        ctx = lambda: nullcontext()
    n_bn = len(P._bns(net))
    assert n_bn == 36
    before = P.bn_state(net)
    staged, check = P.reestimate_staged(net, xs, ctx)
    ref, conv = P.reestimate(net, xs, ctx, passes=n_bn)
    assert conv[-1]["max"] < 1e-4                      # the reference has converged
    assert check[0]["max"] < 1e-3                      # the staged estimate is a fixed point
    for k in ref:
        assert torch.allclose(staged[k][0], ref[k][0], rtol=1e-3, atol=1e-5), k
        assert torch.allclose(staged[k][1], ref[k][1], rtol=1e-3, atol=1e-6), k
    for k, v in P.bn_state(net).items():               # the model's own stats untouched
        assert torch.equal(v[1], before[k][1])
    # and the old 3-pass estimate (the 2026-11-16 recal0 bug) is not converged here
    _, short = P.reestimate(net, xs, ctx, passes=3)
    assert short[-1]["max"] > 1e-2

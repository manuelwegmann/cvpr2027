"""End-to-end CPU test: a small Merlin-shaped network (I3ResNet on a Bottleneck ResNet with
blocks [2, 1, 1, 2]) with private BN, exported to IntMerlin and run in the Triton
interpreter, against rsqr.ptq's fake-quant forward."""
import os

os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import int_merlin as IM  # noqa: E402
import kernels as K  # noqa: E402

KW = dict(w_policy="mse", percentile=99.9, exempt=("i3.conv1",), exempt_bits=8)


def tiny_net(cell, seed=0):
    import torchvision
    from bbc.models._merlin_i3res import I3ResNet
    from bbc.models.merlin import MerlinImageEncoder
    from rsqr.private_bn import add_private_bn
    torch.manual_seed(seed)
    r2d = torchvision.models.resnet.ResNet(torchvision.models.resnet.Bottleneck, [2, 1, 1, 2])
    i3 = I3ResNet(r2d, class_nb=8, conv_class=True, ImageEmbedding=True)
    net = MerlinImageEncoder(i3).float().eval()
    g = torch.Generator().manual_seed(seed + 1)
    for m in net.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            c = m.num_features
            m.weight.data = 0.5 + torch.rand(c, generator=g)
            m.bias.data = 0.1 * torch.randn(c, generator=g)
            m.running_mean.data = 0.1 * torch.randn(c, generator=g)
            m.running_var.data = 0.5 + torch.rand(c, generator=g)
    add_private_bn(net, [cell])
    for m in net.modules():
        if type(m).__name__ == "PrivateBN":
            mean, var = m.stats(cell)
            mean.add_(0.05 * torch.randn(mean.shape, generator=g))
            var.mul_(0.8 + 0.4 * torch.rand(var.shape, generator=g))
    return net.eval()


def fp_ranges(net, x):
    """(lo, hi) per conv input from one fp forward: 0 and the 99.9th percentile."""
    ranges, hs = {}, []
    for n, m in net.named_modules():
        if isinstance(m, torch.nn.Conv3d):
            def h(_m, args, n=n):
                v = args[0].flatten().float()
                ranges[n] = (float(v.min().clamp(max=0)), float(torch.quantile(v[::7], 0.999)))
            hs.append(m.register_forward_pre_hook(h))
    with torch.no_grad():
        net(x)
    for h in hs:
        h.remove()
    return ranges


@pytest.fixture(scope="module", params=[(4, 4), (2, 2)], ids=["w4a4", "w2a2"])
def setup(request):
    cell = request.param
    net = tiny_net(cell)
    g = torch.Generator().manual_seed(5)
    x = torch.rand(2, 1, 32, 32, 16, generator=g)
    ranges = fp_ranges(net, x)
    im = IM.export(net, cell, ranges, **{k: KW[k] for k in KW})
    obs = IM.observers_from(ranges, KW["percentile"])
    return cell, net, x, im, obs


def test_codes_and_features(setup):
    cell, net, x, im, obs = setup
    agree, ref, got = IM.code_agreement(net, im, x, obs, **KW)
    assert len(agree) == len(im.layers())
    worst = min(agree, key=lambda n: agree[n]["equal"])
    assert agree[worst]["equal"] > 0.999, (worst, agree[worst])
    assert max(v["max_abs_diff"] for v in agree.values()) <= 1
    cos = F.cosine_similarity(ref, got, dim=1)
    assert float(cos.min()) > 0.9999, cos


def _to_bf16(v):
    """fp32 -> bf16 -> fp32 as the kernels' store does it: round to nearest even on a GPU;
    the Triton interpreter (these tests) truncates toward zero instead."""
    if not K.INTERPRET:
        return v.bfloat16().float()
    return (v.contiguous().view(torch.int32) & ~0xFFFF).view(torch.float32)


def _bf16_residuals(net):
    """Patch every block so its residual (identity or downsample output) is rounded to
    bf16 before the add, as the integer model stores it; returns an undo function."""
    import types
    from bbc.models._merlin_i3res import Bottleneck3d

    def fwd(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        r = self.downsample(x) if self.downsample is not None else x
        return self.relu(out + _to_bf16(r))
    blocks = [m for m in net.modules() if isinstance(m, Bottleneck3d)]
    for b in blocks:
        b.forward = types.MethodType(fwd, b)
    return lambda: [b.__dict__.pop("forward") for b in blocks]


def test_bf16_stream(setup):
    """bf16 residual stream: equal to the reference with its residuals rounded to bf16
    the way the store rounds (the only difference by design). Against the plain reference
    the cosine is not asserted: this random network turns the rounding into large feature
    changes (min cosine 0.98 at w4a4, 0.80 at w2a2); the real run measures it on Merlin."""
    cell, net, x, im, obs = setup
    got = im.forward(x, stream=torch.bfloat16)
    undo = _bf16_residuals(net)
    try:
        ref = IM.reference_forward(net, x, cell, obs, **KW)
    finally:
        undo()
    assert got.dtype == torch.float32 and got.shape == ref.shape
    assert float(F.cosine_similarity(ref, got, dim=1).min()) > 0.9999


def test_export_contents(setup):
    cell, net, x, im, obs = setup
    a = cell[1]
    assert im.stem.w.dtype == torch.int8 and im.stem.w.shape == (448, 64)
    assert int(im.stem.w.abs().max()) <= 127
    for q in im.layers()[1:]:
        assert q.w.dtype == torch.uint8 and q.bits == a
        k = K.unpack_codes(q.w, a) - 2 ** (a - 1)
        assert int(k.abs().max()) <= 2 ** (a - 1) - 1
    # weights at a bits take a/32 of the fp32 bytes (plus 2 fp32 vectors per conv)
    fp = sum(m.weight.numel() * 4 for n, m in net.named_modules()
             if isinstance(m, torch.nn.Conv3d) and n != "i3.i3" and "classifier" not in n
             and "contrastive" not in n)
    assert im.nbytes() < fp * a / 32 * 1.2 + 448 * 64


def test_baseline_cpu(setup):
    cell, net, x, im, obs = setup
    base = IM.baseline(net)
    assert all(p.dtype == torch.bfloat16 for p in base.parameters())
    assert not any(type(m).__name__ == "PrivateBN" for m in base.modules())
    with torch.no_grad():
        ref = net(x)
        got = base(x.to(torch.bfloat16)).float()
    assert float(F.cosine_similarity(ref, got, dim=1).min()) > 0.99

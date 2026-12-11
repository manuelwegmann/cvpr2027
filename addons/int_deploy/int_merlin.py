"""Merlin's image encoder as an integer network (METHOD §8), and its bf16 baseline.

    export(net, cell, ranges, ...)   a student with private BN -> IntMerlin at `cell`
    IntMerlin.forward(x, stream)     features [B, 2048] from the [B, 1, H, W, D] scans
    baseline(net)                    the same network at full precision, bf16,
                                     channels-last, published BN statistics

The export takes every number from the quantizer the evaluation ran (rsqr.ptq): the weight
clip (`weight_absmax`), the weight integers (checked equal to `quantize_weight`), the
activation grid of each layer's observed range (`_affine_grid`), the stem's exemption
(`layer_spec`). BatchNorm with the cell's private statistics is folded into one scale and
one shift per channel.
"""
import copy
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

import kernels as K
from rsqr import ptq
from rsqr.private_bn import PrivateBN


@dataclass
class QLayer:
    name: str
    w: torch.Tensor            # packed [Cout, taps, Cin // P] (stem: int8 [rows, Cout])
    alpha: torch.Tensor        # fp32 [Cout]: s_in * s_w * gamma / sqrt(var + eps)
    beta: torch.Tensor         # fp32 [Cout]: beta - mean * gamma / sqrt(var + eps)
    s_in: float                # step of this layer's input grid
    cin: int
    cout: int
    k: tuple
    s: tuple
    p: tuple
    bits: int                  # weight bits = activation bits (stem: 8)

    def tensors(self):
        return [self.w, self.alpha, self.beta]


@dataclass
class QBlock:
    conv1: QLayer
    conv2: QLayer
    conv3: QLayer
    ds: Optional[QLayer]
    need_y: bool = False       # the fp block output is used (next residual / final pool)
    next_c1: Optional[float] = None
    next_ds: Optional[float] = None


@dataclass
class IntMerlin:
    cell: tuple
    stem: QLayer
    s_x: torch.Tensor          # 0-dim fp32: step of the image's 8-bit grid (on device)
    pool: dict                 # max pool k, s, p
    blocks: list
    bits: int
    timings: Optional[dict] = field(default=None, repr=False)

    def layers(self):
        out = [self.stem]
        for b in self.blocks:
            out += [b.conv1, b.conv2, b.conv3] + ([b.ds] if b.ds else [])
        return out

    def to(self, dev):
        for q in self.layers():
            q.w, q.alpha, q.beta = (t.to(dev) for t in q.tensors())
        self.s_x = self.s_x.to(dev)
        return self

    def nbytes(self):
        return sum(t.numel() * t.element_size() for q in self.layers() for t in q.tensors())

    def _run(self, name, fn):
        if self.timings is None:
            return fn()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        self.timings.setdefault(name, []).append((e0, e1))
        return out

    @torch.no_grad()
    def forward(self, x, stream=torch.bfloat16, debug=None):
        """x: fp32 [B, 1, H, W, D] as the data loader gives it. `stream`: dtype of the
        residual stream. `debug`: a dict that receives every conv input's codes."""
        st, a = self.stem, self.bits
        bsz = x.shape[0]
        # the image's 8-bit codes, with the reference's ops (round(x / s), zero-point 0)
        xq = self._run("quantize_input", lambda: torch.round(x / self.s_x).clamp_(0, 255)
                       .to(torch.uint8).permute(0, 1, 4, 2, 3)[:, 0].contiguous())
        dims = tuple(xq.shape)
        if debug is not None:
            debug[st.name] = (xq, 8)
        b0 = self.blocks[0]
        sb, dims = self._run(st.name, lambda: K.stem(
            xq, dims, st.w, st.alpha, st.beta, cin=st.cin, cout=st.cout, k=st.k, s=st.s,
            p=st.p, obits=a, s1=b0.conv1.s_in, s2=b0.ds.s_in))
        del xq
        c1, cds, dims = self._run("maxpool", lambda: K.maxpool_split(sb, dims, bits=a,
                                                                     **self.pool))
        del sb
        y = None
        for i, blk in enumerate(self.blocks):
            last = i == len(self.blocks) - 1
            if debug is not None:
                debug[blk.conv1.name] = (c1, a)
                if blk.ds:
                    debug[blk.ds.name] = (cds, a)
            if blk.ds:
                r = self._conv(blk.ds, cds, dims, relu=False, y_dtype=stream)[0]
            else:
                r = y
            _, h1, _, d1 = self._conv(blk.conv1, c1, dims, relu=True, s1=blk.conv2.s_in)
            del c1
            if debug is not None:
                debug[blk.conv2.name] = (h1, a)
            _, h2, _, d2 = self._conv(blk.conv2, h1, d1, relu=True, s1=blk.conv3.s_in)
            del h1
            if debug is not None:
                debug[blk.conv3.name] = (h2, a)
            y, c1, cds, dims = self._conv(
                blk.conv3, h2, d2, relu=True, res=r,
                y_dtype=(torch.float32 if last else stream) if blk.need_y else None,
                s1=blk.next_c1, s2=blk.next_ds)
            del h2, r
        return self._run("avgpool", lambda: y.reshape(bsz, -1, y.shape[-1]).mean(1))

    __call__ = forward

    def _conv(self, q, xq, dims, **kw):
        return self._run(q.name, lambda: K.qconv(xq, dims, q.w, q.alpha, q.beta, cout=q.cout,
                                                  k=q.k, s=q.s, p=q.p, bits=q.bits, **kw))


# ── export ──

def act_step(lo, hi, bits, dev):
    """The step of the activation grid rsqr.ptq builds from an observed (lo, hi) (as
    quantized_forward: the floats become fp32 tensors on the device). Zero-point must be 0."""
    lo_t = torch.as_tensor(lo, dtype=torch.float32, device=dev)
    hi_t = torch.as_tensor(hi, dtype=torch.float32, device=dev)
    scale, z, _ = ptq._affine_grid(lo_t, hi_t, bits)
    if float(z) != 0.0:
        raise ValueError(f"zero-point {float(z)} != 0 (range [{lo}, {hi}])")
    return scale


def int_weight(w, spec):
    """(integers k [Cout, ...], per-channel step [Cout]) of `w` under `spec`, with the
    evaluation's clip; k * step must equal rsqr.ptq.quantize_weight exactly."""
    absmax = ptq.weight_absmax(w, spec)
    qmax = 2 ** (spec.w_bits - 1) - 1
    shape = (-1,) + (1,) * (w.dim() - 1)
    step = absmax.reshape(shape).clamp(min=1e-12) / qmax
    k = torch.round((w / step).clamp(-qmax, qmax))
    if not torch.equal(k * step, ptq.quantize_weight(w, spec, absmax)):
        raise RuntimeError("integer weights differ from rsqr.ptq.quantize_weight")
    return k.to(torch.int32), step.flatten()


def _fold(bn, cell, s_in, s_w):
    if isinstance(bn, PrivateBN):
        mean, var = bn.stats(cell)
    else:
        raise TypeError(f"expected PrivateBN, got {type(bn).__name__}")
    g = bn.weight.double() / torch.sqrt(var.double() + bn.eps)
    alpha = (float(s_in) * s_w.double() * g).float().contiguous()
    beta = (bn.bias.double() - mean.double() * g).float().contiguous()
    return alpha, beta


def _layer(name, conv, bn, cell, ranges, base_spec, exempt, exempt_bits, dev):
    spec = ptq.layer_spec(name, base_spec, exempt, exempt_bits)
    if spec.w_bits != spec.a_bits:
        raise ValueError(f"{name}: w{spec.w_bits}a{spec.a_bits}; the kernels need w == a")
    lo, hi = ranges[name]
    s_in = act_step(lo, hi, spec.a_bits, dev)
    k, s_w = int_weight(conv.weight.detach(), spec)
    alpha, beta = _fold(bn, cell, s_in, s_w)
    cout, cin = conv.out_channels, conv.in_channels
    if conv.groups != 1 or conv.bias is not None or tuple(conv.dilation) != (1, 1, 1):
        raise ValueError(f"{name}: groups/bias/dilation not supported")
    return spec, s_in, k, alpha, beta, cout, cin


def export(net, cell, ranges, *, w_policy, percentile, exempt, exempt_bits):
    """IntMerlin of a MerlinImageEncoder `net` (private BN) at `cell` = (w, a), with the
    activation ranges `ranges` {layer name: (lo, hi)}. Tensors on the net's device."""
    w, a = cell
    if w != a or a not in (2, 4):
        raise ValueError(f"cell {cell}: the kernels run w == a in (2, 4)")
    base = ptq.QuantSpec(w_bits=w, a_bits=a, w_policy=w_policy, a_policy="percentile",
                         a_percentile=percentile)
    m = net.i3
    dev = m.conv1.weight.device

    # stem: 8-bit, int8 weight matrix [rows, Cout], row = tap * Cin + c
    spec, s_x, k, alpha, beta, cout, cin = _layer("i3.conv1", m.conv1, m.bn1, cell, ranges,
                                                  base, exempt, exempt_bits, dev)
    if spec.a_bits != 8 or spec.w_bits != 8:
        raise ValueError(f"stem at w{spec.w_bits}a{spec.a_bits}, expected 8 bit")
    kk = k[0].numel()
    wmat = torch.zeros(-(-kk // 64) * 64, cout, dtype=torch.int8, device=dev)
    wmat[:kk] = k.permute(2, 3, 4, 1, 0).reshape(kk, cout).to(torch.int8)
    stem = QLayer("i3.conv1", wmat, alpha, beta, float(s_x), cin, cout,
                  tuple(m.conv1.kernel_size), tuple(m.conv1.stride), tuple(m.conv1.padding),
                  8)
    mp = m.maxpool
    if not isinstance(mp, nn.MaxPool3d) or mp.ceil_mode or tuple(mp.dilation) != (1, 1, 1):
        raise ValueError("unexpected max pool")
    pool = dict(k=tuple(mp.kernel_size), s=tuple(mp.stride), p=tuple(mp.padding))

    def ql(name, conv, bn):
        _, s_in, k, alpha, beta, cout, cin = _layer(name, conv, bn, cell, ranges, base,
                                                    exempt, exempt_bits, dev)
        taps = k[0, 0].numel()
        wpk = K.pack_codes((k + 2 ** (a - 1)).permute(0, 2, 3, 4, 1).reshape(cout, taps, cin),
                           a).contiguous()
        return QLayer(name, wpk, alpha, beta, float(s_in), cin, cout,
                      tuple(conv.kernel_size), tuple(conv.stride), tuple(conv.padding), a)

    blocks = []
    for li in range(1, 5):
        for bi, blk in enumerate(getattr(m, f"layer{li}")):
            pre = f"i3.layer{li}.{bi}"
            ds = None
            if blk.downsample is not None:
                ds = ql(f"{pre}.downsample.0", blk.downsample[0], blk.downsample[1])
            blocks.append(QBlock(ql(f"{pre}.conv1", blk.conv1, blk.bn1),
                                 ql(f"{pre}.conv2", blk.conv2, blk.bn2),
                                 ql(f"{pre}.conv3", blk.conv3, blk.bn3), ds))
    if blocks[0].ds is None:
        raise ValueError("layer1.0 has no downsample: the stem writes two codes")
    for i, b in enumerate(blocks):
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        b.need_y = nxt is None or nxt.ds is None
        if nxt is not None:
            b.next_c1 = nxt.conv1.s_in
            b.next_ds = nxt.ds.s_in if nxt.ds else None
    if not isinstance(m.avgpool, nn.AdaptiveAvgPool3d) or tuple(m.avgpool.output_size) != (1, 1, 1):
        raise ValueError("unexpected final pool")
    return IntMerlin(tuple(cell), stem, s_x.reshape(()), pool, blocks, a)


# ── the full-precision baseline ──

def baseline(net):
    """A copy of `net` at full precision: every PrivateBN becomes a BatchNorm3d with the
    published statistics, then bf16 and channels-last 3-D. Call with the fp32 scans."""
    net = copy.deepcopy(net).cpu()
    for mod in list(net.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, PrivateBN):
                bn = nn.BatchNorm3d(child.running_mean.numel(), eps=child.eps)
                with torch.no_grad():
                    bn.weight.copy_(child.weight)
                    bn.bias.copy_(child.bias)
                    bn.running_mean.copy_(child.running_mean)
                    bn.running_var.copy_(child.running_var)
                setattr(mod, name, bn.eval())
    for p in net.parameters():
        p.requires_grad_(False)
    return net.to(dtype=torch.bfloat16).to(memory_format=torch.channels_last_3d).eval()


def nbytes(module):
    return sum(t.numel() * t.element_size()
               for t in [*module.parameters(), *module.buffers()])


# ── the fake-quant reference and the per-layer code check ──

def observers_from(ranges, percentile):
    obs = {}
    for name, (lo, hi) in ranges.items():
        o = ptq.EMAPercentileObserver(percentile=percentile)
        o.lo, o.hi = lo, hi
        obs[name] = o
    return obs


@torch.no_grad()
def reference_forward(net, x, cell, observers, *, w_policy, percentile, exempt, exempt_bits,
                      hooks=()):
    """The evaluation's quantized forward (privbn_lowbit extract, --ranges observers):
    fp32 fake quantization, the cell's private BN. `hooks`: (module, pre-hook) pairs
    registered for the pass."""
    from rsqr.private_bn import Cell
    spec = ptq.QuantSpec(w_bits=cell[0], a_bits=cell[1], w_policy=w_policy,
                         a_policy="percentile", a_percentile=percentile)
    handles = [mod.register_forward_pre_hook(h) for mod, h in hooks]
    Cell.now = tuple(cell)
    try:
        with ptq.quantized_forward([net], spec, None, observers=observers,
                                   weight_range_cache={}, exempt=exempt,
                                   exempt_bits=exempt_bits):
            return net(x).float()
    finally:
        Cell.now = None
        for h in handles:
            h.remove()


@torch.no_grad()
def code_agreement(net, im, x, observers, **kw):
    """Per convolution: the share of input codes of the integer model equal to the codes
    the fake-quant reference rounds its input to, and the largest code difference.
    Returns ({layer: {...}}, reference features, integer features with fp32 stream)."""
    debug = {}
    feat_int = im.forward(x, stream=torch.float32, debug=debug)
    base = ptq.QuantSpec(w_bits=im.cell[0], a_bits=im.cell[1], w_policy=kw["w_policy"],
                         a_policy="percentile", a_percentile=kw["percentile"])
    out = {}

    def hook(name):
        def h(_mod, args):
            xin = args[0]
            spec = ptq.layer_spec(name, base, kw["exempt"], kw["exempt_bits"])
            o = observers[name]
            step = act_step(o.lo, o.hi, spec.a_bits, xin.device)
            ref = torch.round(xin / step).clamp(0, 2 ** spec.a_bits - 1).to(torch.int32)
            t, bits = debug[name]
            if bits == 8:
                if not all(torch.equal(ref[:, 0], ref[:, c]) for c in range(1, ref.shape[1])):
                    raise RuntimeError("stem input channels differ")
                got, ref = t.to(torch.int32), ref[:, 0]
            else:
                got = K.unpack_codes(t, bits).permute(0, 4, 1, 2, 3)
            d = (got - ref).abs()
            out[name] = {"equal": float((d == 0).float().mean()), "max_abs_diff": int(d.max()),
                         "n": int(d.numel())}
        return h

    mods = dict(net.named_modules())
    feat_ref = reference_forward(net, x, im.cell, observers,
                                 hooks=[(mods[n], hook(n)) for n in debug], **kw)
    missing = sorted(set(debug) - set(out))
    if missing:
        raise RuntimeError(f"reference never ran {missing[:3]}")
    return out, feat_ref, feat_int

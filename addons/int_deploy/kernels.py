"""Triton kernels for running a quantized 3-D CNN with integer arithmetic (METHOD §8).

Layout: every activation is channels-last, [B, D, H, W, C], contiguous. Integer codes of a
`bits`-bit activation are packed P = 8 // bits per byte along C in natural order: byte j
holds channels P*j .. P*j + P - 1, channel P*j + p in bits [p*bits, (p+1)*bits). Weights of
a `bits`-bit convolution are stored as [Cout, taps, Cin // P] bytes, packed the same way
along Cin, each integer k in [-qmax, qmax] stored as k + 2^(bits-1) (unsigned).

    qconv         implicit-GEMM 3-D convolution on packed codes (bits 2 or 4, weights and
                  activations at the same bits), int8 tensor-core products, int32 sums,
                  fused epilogue: scale and folded BN, residual, ReLU, fp output and/or the
                  packed codes of up to two next convolutions
    stem          the 8-bit first convolution on the 1-channel image repeated 3 times (codes
                  0..255 split into two 4-bit halves, two products), epilogue writing the
                  codes of two next convolutions in one byte
    maxpool_split max pool on those bytes, written as two packed code tensors

All zero-points are 0 (every quantized input follows a ReLU or is the [0, 1] image), so a
code is the integer the GEMM multiplies and a padded position is code 0.

With TRITON_INTERPRET=1 the kernels run on the CPU (tests) with fixed tile sizes; on a GPU
they are autotuned.
"""
import os

import torch
import triton
import triton.language as tl

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


# ── torch references of the packing (used by export, tests and the checks) ──

def pack_codes(c: torch.Tensor, bits: int) -> torch.Tensor:
    """Unsigned codes [..., C] (values < 2^bits) -> bytes [..., C // P], natural order."""
    p = 8 // bits
    c = c.to(torch.int32)
    if c.shape[-1] % p:
        raise ValueError(f"channels {c.shape[-1]} not divisible by {p}")
    c = c.reshape(*c.shape[:-1], c.shape[-1] // p, p)
    out = torch.zeros(c.shape[:-1], dtype=torch.int32, device=c.device)
    for i in range(p):
        out |= c[..., i] << (bits * i)
    return out.to(torch.uint8)


def unpack_codes(b: torch.Tensor, bits: int) -> torch.Tensor:
    """Inverse of pack_codes: bytes [..., C // P] -> codes [..., C] (int32)."""
    p = 8 // bits
    b = b.to(torch.int32)
    parts = [(b >> (bits * i)) & ((1 << bits) - 1) for i in range(p)]
    return torch.stack(parts, dim=-1).reshape(*b.shape[:-1], b.shape[-1] * p)


# ── device helpers ──

@triton.jit
def _rne(t):
    """Round half to even of t >= 0 (as torch.round); exact for t < 2^23."""
    f = tl.floor(t)
    d = t - f
    odd = (f - 2.0 * tl.floor(f * 0.5)) == 1.0
    up = (d > 0.5) | ((d == 0.5) & odd)
    return f + up.to(tl.float32)


@triton.jit
def _codes(v, s, LEVELS: tl.constexpr):
    """Codes of v on the zero-point-0 grid of step s: clamp(round(v / s), 0, LEVELS)
    (clamping before rounding equals rounding before clamping at integer bounds)."""
    t = tl.math.div_rn(v, s)
    t = tl.minimum(tl.maximum(t, 0.0), LEVELS * 1.0)
    return _rne(t).to(tl.int32)


@triton.jit
def _pack(c, R: tl.constexpr, N: tl.constexpr, BITS: tl.constexpr):
    """int32 codes [R, N] -> uint8 [R, N * BITS // 8], natural order."""
    if BITS == 4:
        c0, c1 = tl.split(tl.reshape(c, (R, N // 2, 2)))
        out = c0 | (c1 << 4)
    else:
        x = tl.reshape(c, (R, N // 4, 2, 2))        # [.., i, j]: channel 2i + j
        e, o = tl.split(x)                           # j = 0: (p0, p2); j = 1: (p1, p3)
        p0, p2 = tl.split(e)
        p1, p3 = tl.split(o)
        out = p0 | (p1 << 2) | (p2 << 4) | (p3 << 6)
    return out.to(tl.uint8)


@triton.jit
def _unpack(b, R: tl.constexpr, KB: tl.constexpr, BITS: tl.constexpr):
    """uint8 [R, KB] -> int8 codes [R, KB * 8 // BITS], natural order (unsigned values)."""
    if BITS == 4:
        c0 = (b & 15).to(tl.int8)
        c1 = (b >> 4).to(tl.int8)
        out = tl.reshape(tl.join(c0, c1), (R, KB * 2))
    else:
        c0 = (b & 3).to(tl.int8)
        c1 = ((b >> 2) & 3).to(tl.int8)
        c2 = ((b >> 4) & 3).to(tl.int8)
        c3 = (b >> 6).to(tl.int8)
        # join(join(c0, c2), join(c1, c3))[.., i, j] = channel 2i + j
        out = tl.reshape(tl.join(tl.join(c0, c2), tl.join(c1, c3)), (R, KB * 4))
    return out


# ── the convolution ──

@triton.jit
def _qconv_kernel(
        x_ptr, w_ptr, alpha_ptr, beta_ptr, res_ptr, y_ptr, q1_ptr, q2_ptr, s1, s2,
        M, D, H, W, Do, Ho, Wo, CINB, COUT,
        KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
        SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
        PD: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
        BITS: tl.constexpr, RELU: tl.constexpr, HAS_RES: tl.constexpr,
        HAS_Y: tl.constexpr, HAS_Q1: tl.constexpr, HAS_Q2: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BKB: tl.constexpr):
    P: tl.constexpr = 8 // BITS
    OFF: tl.constexpr = 1 << (BITS - 1)
    LEVELS: tl.constexpr = (1 << BITS) - 1
    T: tl.constexpr = KD * KH * KW
    pid = tl.program_id(0)
    n_tiles = COUT // BN
    pid_n = pid % n_tiles                 # consecutive programs share the input tile
    pid_m = pid // n_tiles

    rm = pid_m * BM + tl.arange(0, BM)
    m_ok = rm < M
    ow = rm % Wo
    tmp = rm // Wo
    oh = tmp % Ho
    tmp = tmp // Ho
    od = tmp % Do
    bb = (tmp // Do).to(tl.int64)
    id0 = od * SD - PD
    ih0 = oh * SH - PH
    iw0 = ow * SW - PW
    rn = pid_n * BN + tl.arange(0, BN)
    rkb = tl.arange(0, BKB)
    w_row = rn.to(tl.int64) * (T * CINB)

    ncb = CINB // BKB
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, T * ncb):
        t = k // ncb
        cb = (k - t * ncb) * BKB
        kd = t // (KH * KW)
        kh = (t // KW) % KH
        kw = t % KW
        idd = id0 + kd
        ihh = ih0 + kh
        iww = iw0 + kw
        ok = m_ok & (idd >= 0) & (idd < D) & (ihh >= 0) & (ihh < H) & (iww >= 0) & (iww < W)
        base = (((bb * D + idd) * H + ihh) * W + iww) * CINB + cb
        a_b = tl.load(x_ptr + base[:, None] + rkb[None, :], mask=ok[:, None], other=0)
        w_b = tl.load(w_ptr + w_row[:, None] + (t * CINB + cb) + rkb[None, :])
        a = _unpack(a_b, BM, BKB, BITS)
        wv = _unpack(w_b, BN, BKB, BITS) - OFF
        acc = tl.dot(a, tl.trans(wv), acc, out_dtype=tl.int32)

    alpha = tl.load(alpha_ptr + rn)
    beta = tl.load(beta_ptr + rn)
    v = acc.to(tl.float32) * alpha[None, :] + beta[None, :]
    rm64 = rm.to(tl.int64)
    offs = rm64[:, None] * COUT + rn[None, :]
    if HAS_RES:
        v = v + tl.load(res_ptr + offs, mask=m_ok[:, None], other=0.0).to(tl.float32)
    if RELU:
        v = tl.maximum(v, 0.0)
    if HAS_Y:
        tl.store(y_ptr + offs, v.to(y_ptr.dtype.element_ty), mask=m_ok[:, None])
    rq = pid_n * (BN // P) + tl.arange(0, BN // P)
    qoffs = rm64[:, None] * (COUT // P) + rq[None, :]
    if HAS_Q1:
        tl.store(q1_ptr + qoffs, _pack(_codes(v, s1, LEVELS), BM, BN, BITS),
                 mask=m_ok[:, None])
    if HAS_Q2:
        tl.store(q2_ptr + qoffs, _pack(_codes(v, s2, LEVELS), BM, BN, BITS),
                 mask=m_ok[:, None])


def _qconv_prune(configs, named_args, **_):
    cout, cinb = named_args["COUT"], named_args["CINB"]
    bits = named_args.get("BITS", 4)
    keep = [c for c in configs if c.kwargs["BN"] <= cout and cout % c.kwargs["BN"] == 0
            and cinb % c.kwargs["BKB"] == 0 and c.kwargs["BKB"] * (8 // bits) <= 128]
    return keep or [min(configs, key=lambda c: (c.kwargs["BN"], c.kwargs["BKB"]))]


_QCONV_CONFIGS = [
    triton.Config({"BM": bm, "BN": bn, "BKB": bkb}, num_warps=nw, num_stages=ns)
    for bm in (64, 128) for bn in (64, 128) for bkb in (16, 32, 64)
    for nw, ns in ((4, 3), (8, 3), (8, 4))
]
_qconv_tuned = None if INTERPRET else triton.autotune(
    configs=_QCONV_CONFIGS, key=["M", "COUT", "CINB", "KD", "SD", "BITS"],
    prune_configs_by={"early_config_prune": _qconv_prune})(_qconv_kernel)


def out_shape(shape, k, s, p):
    return tuple((n + 2 * pp - kk) // ss + 1 for n, kk, ss, pp in zip(shape, k, s, p))


def qconv(xq, dims, w, alpha, beta, *, cout, k, s, p, bits, relu, res=None, y_dtype=None,
          s1=None, s2=None):
    """One convolution. xq: packed codes [B, D, H, W, Cin // P]; dims (B, D, H, W).
    Returns (y or None, q1 or None, q2 or None, (B, Do, Ho, Wo))."""
    b, d, h, wd = dims
    do, ho, wo = out_shape((d, h, wd), k, s, p)
    m = b * do * ho * wo
    pk = 8 // bits
    cinb = xq.shape[-1]
    dev = xq.device
    if w.shape != (cout, k[0] * k[1] * k[2], cinb):
        raise ValueError(f"weight {tuple(w.shape)} does not match ({cout}, taps, {cinb})")
    y = torch.empty((b, do, ho, wo, cout), dtype=y_dtype, device=dev) if y_dtype else None
    q1 = (torch.empty((b, do, ho, wo, cout // pk), dtype=torch.uint8, device=dev)
          if s1 is not None else None)
    q2 = (torch.empty((b, do, ho, wo, cout // pk), dtype=torch.uint8, device=dev)
          if s2 is not None else None)
    dummy = alpha
    args = (xq, w, alpha, beta, dummy if res is None else res, dummy if y is None else y,
            dummy if q1 is None else q1, dummy if q2 is None else q2,
            1.0 if s1 is None else float(s1), 1.0 if s2 is None else float(s2),
            m, d, h, wd, do, ho, wo, cinb, cout)
    meta = dict(KD=k[0], KH=k[1], KW=k[2], SD=s[0], SH=s[1], SW=s[2], PD=p[0], PH=p[1],
                PW=p[2], BITS=bits, RELU=relu, HAS_RES=res is not None, HAS_Y=y is not None,
                HAS_Q1=q1 is not None, HAS_Q2=q2 is not None)
    if INTERPRET:
        bn = min(64, cout)
        bkb = 64 // pk if cinb % (64 // pk) == 0 else cinb
        _qconv_kernel[(triton.cdiv(m, 32) * (cout // bn),)](*args, **meta, BM=32, BN=bn,
                                                             BKB=bkb)
    else:
        grid = lambda mt: (triton.cdiv(m, mt["BM"]) * (cout // mt["BN"]),)  # noqa: E731
        _qconv_tuned[grid](*args, **meta)
    return y, q1, q2, (b, do, ho, wo)


# ── the stem ──

@triton.jit
def _stem_kernel(
        x_ptr, w_ptr, alpha_ptr, beta_ptr, out_ptr, s1, s2,
        M, D, H, W, Do, Ho, Wo, K,
        KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
        SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
        PD: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
        CIN: tl.constexpr, COUT: tl.constexpr, OBITS: tl.constexpr,
        BM: tl.constexpr, BK: tl.constexpr):
    """x: uint8 codes [B, D, H, W] (the one image channel; the model repeats it CIN times).
    w: int8 [KP, COUT], row k = tap * CIN + c, zero rows past K. out: uint8 [M, COUT],
    code1 | code2 << OBITS."""
    LEVELS: tl.constexpr = (1 << OBITS) - 1
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    m_ok = rm < M
    ow = rm % Wo
    tmp = rm // Wo
    oh = tmp % Ho
    tmp = tmp // Ho
    od = tmp % Do
    bb = (tmp // Do).to(tl.int64)
    id0 = od * SD - PD
    ih0 = oh * SH - PH
    iw0 = ow * SW - PW
    rn = tl.arange(0, COUT)
    acc_hi = tl.zeros((BM, COUT), dtype=tl.int32)
    acc_lo = tl.zeros((BM, COUT), dtype=tl.int32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        t = rk // CIN
        kd = t // (KH * KW)
        kh = (t // KW) % KH
        kw = t % KW
        idd = id0[:, None] + kd[None, :]
        ihh = ih0[:, None] + kh[None, :]
        iww = iw0[:, None] + kw[None, :]
        ok = (m_ok[:, None] & (rk < K)[None, :] & (idd >= 0) & (idd < D) & (ihh >= 0)
              & (ihh < H) & (iww >= 0) & (iww < W))
        addr = ((bb[:, None] * D + idd) * H + ihh) * W + iww
        q = tl.load(x_ptr + addr, mask=ok, other=0)
        hi = (q >> 4).to(tl.int8)
        lo = (q & 15).to(tl.int8)
        wv = tl.load(w_ptr + rk[:, None] * COUT + rn[None, :])
        acc_hi = tl.dot(hi, wv, acc_hi, out_dtype=tl.int32)
        acc_lo = tl.dot(lo, wv, acc_lo, out_dtype=tl.int32)
    acc = acc_hi * 16 + acc_lo
    alpha = tl.load(alpha_ptr + rn)
    beta = tl.load(beta_ptr + rn)
    v = tl.maximum(acc.to(tl.float32) * alpha[None, :] + beta[None, :], 0.0)
    byte = _codes(v, s1, LEVELS) | (_codes(v, s2, LEVELS) << OBITS)
    offs = rm.to(tl.int64)[:, None] * COUT + rn[None, :]
    tl.store(out_ptr + offs, byte.to(tl.uint8), mask=m_ok[:, None])


_STEM_CONFIGS = [triton.Config({"BM": bm, "BK": bk}, num_warps=nw, num_stages=ns)
                 for bm in (64, 128, 256) for bk in (32, 64)
                 for nw, ns in ((4, 3), (8, 3))]
_stem_tuned = None if INTERPRET else triton.autotune(
    configs=_STEM_CONFIGS, key=["M", "K"])(_stem_kernel)


def stem(xq, dims, w, alpha, beta, *, cin, cout, k, s, p, obits, s1, s2):
    """xq: uint8 codes [B, D, H, W]. Returns (bytes [B, Do, Ho, Wo, cout], dims)."""
    if obits > 4:
        raise ValueError("two codes per byte need obits <= 4")
    b, d, h, wd = dims
    do, ho, wo = out_shape((d, h, wd), k, s, p)
    m = b * do * ho * wo
    kk = k[0] * k[1] * k[2] * cin
    out = torch.empty((b, do, ho, wo, cout), dtype=torch.uint8, device=xq.device)
    args = (xq, w, alpha, beta, out, float(s1), float(s2), m, d, h, wd, do, ho, wo, kk)
    meta = dict(KD=k[0], KH=k[1], KW=k[2], SD=s[0], SH=s[1], SW=s[2], PD=p[0], PH=p[1],
                PW=p[2], CIN=cin, COUT=cout, OBITS=obits)
    if w.shape[0] % 64 or w.shape[0] < kk:
        raise ValueError(f"stem weight rows {w.shape[0]}: pad {kk} to a multiple of 64")
    if INTERPRET:
        _stem_kernel[(triton.cdiv(m, 32),)](*args, **meta, BM=32, BK=32)
    else:
        _stem_tuned[lambda mt: (triton.cdiv(m, mt["BM"]),)](*args, **meta)
    return out, (b, do, ho, wo)


# ── the max pool on codes ──

@triton.jit
def _maxpool_split_kernel(
        x_ptr, q1_ptr, q2_ptr, M, D, H, W, Do, Ho, Wo,
        KD: tl.constexpr, KH: tl.constexpr, KW: tl.constexpr,
        SD: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
        PD: tl.constexpr, PH: tl.constexpr, PW: tl.constexpr,
        C: tl.constexpr, BITS: tl.constexpr, BM: tl.constexpr):
    """Max over each window of the bytes code1 | code2 << BITS (both codes are rounded
    from the same value with a grid each, so the byte rises with the value and its max is
    the byte of the max value); writes code1 and code2, packed, to q1 and q2. Padding is
    byte 0, below every byte of a ReLU output."""
    P: tl.constexpr = 8 // BITS
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    m_ok = rm < M
    ow = rm % Wo
    tmp = rm // Wo
    oh = tmp % Ho
    tmp = tmp // Ho
    od = tmp % Do
    bb = (tmp // Do).to(tl.int64)
    rc = tl.arange(0, C)
    mx = tl.zeros((BM, C), dtype=tl.int32)
    for t in tl.static_range(KD * KH * KW):
        idd = od * SD - PD + t // (KH * KW)
        ihh = oh * SH - PH + (t // KW) % KH
        iww = ow * SW - PW + t % KW
        ok = m_ok & (idd >= 0) & (idd < D) & (ihh >= 0) & (ihh < H) & (iww >= 0) & (iww < W)
        base = (((bb * D + idd) * H + ihh) * W + iww) * C
        v = tl.load(x_ptr + base[:, None] + rc[None, :], mask=ok[:, None], other=0)
        mx = tl.maximum(mx, v.to(tl.int32))
    c1 = mx & ((1 << BITS) - 1)
    c2 = mx >> BITS
    rq = tl.arange(0, C // P)
    qoffs = rm.to(tl.int64)[:, None] * (C // P) + rq[None, :]
    tl.store(q1_ptr + qoffs, _pack(c1, BM, C, BITS), mask=m_ok[:, None])
    tl.store(q2_ptr + qoffs, _pack(c2, BM, C, BITS), mask=m_ok[:, None])


def maxpool_split(xb, dims, *, k, s, p, bits):
    """xb: bytes [B, D, H, W, C] from `stem`. Returns (q1, q2, dims): packed codes."""
    b, d, h, wd = dims
    c = xb.shape[-1]
    do, ho, wo = out_shape((d, h, wd), k, s, p)
    m = b * do * ho * wo
    pk = 8 // bits
    q1 = torch.empty((b, do, ho, wo, c // pk), dtype=torch.uint8, device=xb.device)
    q2 = torch.empty_like(q1)
    bm = 32 if INTERPRET else 64
    _maxpool_split_kernel[(triton.cdiv(m, bm),)](
        xb, q1, q2, m, d, h, wd, do, ho, wo, KD=k[0], KH=k[1], KW=k[2], SD=s[0], SH=s[1],
        SW=s[2], PD=p[0], PH=p[1], PW=p[2], C=c, BITS=bits, BM=bm,
        **({} if INTERPRET else {"num_warps": 4}))
    return q1, q2, (b, do, ho, wo)

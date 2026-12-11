"""CPU tests of the Triton kernels (TRITON_INTERPRET=1) against float64 torch references."""
import os

os.environ["TRITON_INTERPRET"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import kernels as K  # noqa: E402

assert K.INTERPRET, "kernels was imported before TRITON_INTERPRET was set"


def _ncdhw(t):
    return t.permute(0, 4, 1, 2, 3)


def _ndhwc(t):
    return t.permute(0, 2, 3, 4, 1).contiguous()


def _quant(v, s, levels):
    return torch.round(v / s).clamp(0, levels).to(torch.int32)


@pytest.mark.parametrize("bits", [2, 4])
def test_pack_roundtrip(bits):
    g = torch.Generator().manual_seed(0)
    c = torch.randint(0, 2 ** bits, (3, 5, 64), generator=g)
    assert torch.equal(K.unpack_codes(K.pack_codes(c, bits), bits), c.to(torch.int32))


CASES = [  # bits, cin, cout, k, s, p, relu, res, y, q2
    (4, 64, 64, (1, 1, 1), (1, 1, 1), (0, 0, 0), True, False, False, False),
    (4, 64, 128, (3, 3, 3), (1, 1, 1), (1, 1, 1), True, False, True, False),
    (2, 64, 64, (3, 3, 3), (2, 2, 2), (1, 1, 1), True, False, False, False),
    (2, 128, 64, (1, 1, 1), (2, 2, 2), (0, 0, 0), False, False, True, False),
    (4, 128, 64, (1, 1, 1), (1, 1, 1), (0, 0, 0), True, True, True, True),
    (2, 64, 128, (1, 1, 1), (1, 1, 1), (0, 0, 0), True, True, True, True),
]


@pytest.mark.parametrize("case", CASES)
def test_qconv(case):
    bits, cin, cout, k, s, p, relu, has_res, has_y, has_q2 = case
    g = torch.Generator().manual_seed(1)
    b, d, h, w = 2, 5, 6, 7
    levels, qmax = 2 ** bits - 1, 2 ** (bits - 1) - 1
    codes = torch.randint(0, levels + 1, (b, d, h, w, cin), generator=g)
    wint = torch.randint(-qmax, qmax + 1, (cout, cin, *k), generator=g)
    alpha = torch.rand(cout, generator=g) * 0.01 + 1e-3
    beta = torch.randn(cout, generator=g) * 0.1
    wpk = K.pack_codes((wint + 2 ** (bits - 1)).permute(0, 2, 3, 4, 1)
                       .reshape(cout, -1, cin), bits).contiguous()
    acc = F.conv3d(_ncdhw(codes).double(), wint.double(), stride=s, padding=p)
    v = _ndhwc(acc).float() * alpha + beta
    do, ho, wo = v.shape[1:4]
    res = torch.randn(b, do, ho, wo, cout, generator=g) if has_res else None
    if has_res:
        v = v + res
    if relu:
        v = v.clamp(min=0)
    s1, s2 = 0.02, 0.05
    y, q1, q2, dims = K.qconv(K.pack_codes(codes, bits), (b, d, h, w), wpk, alpha, beta,
                              cout=cout, k=k, s=s, p=p, bits=bits, relu=relu, res=res,
                              y_dtype=torch.float32 if has_y else None, s1=s1,
                              s2=s2 if has_q2 else None)
    assert dims == (b, do, ho, wo)
    if has_y:
        torch.testing.assert_close(y, v, rtol=1e-6, atol=1e-6)
    else:
        assert y is None
    assert torch.equal(K.unpack_codes(q1, bits), _quant(v, s1, levels))
    if has_q2:
        assert torch.equal(K.unpack_codes(q2, bits), _quant(v, s2, levels))


def test_stem_and_maxpool():
    g = torch.Generator().manual_seed(2)
    b, d, h, w, cout, cin = 2, 4, 10, 9, 64, 3
    k, s, p = (3, 7, 7), (1, 2, 2), (1, 3, 3)
    obits = 4
    codes = torch.randint(0, 256, (b, d, h, w), generator=g, dtype=torch.uint8)
    wint = torch.randint(-127, 128, (cout, cin, *k), generator=g)
    alpha = torch.rand(cout, generator=g) * 1e-4 + 1e-5
    beta = torch.randn(cout, generator=g) * 0.1
    kk = cin * k[0] * k[1] * k[2]
    rows = -(-kk // 64) * 64
    wmat = torch.zeros(rows, cout, dtype=torch.int8)
    wmat[:kk] = wint.permute(2, 3, 4, 1, 0).reshape(kk, cout).to(torch.int8)
    s1, s2 = 0.03, 0.07
    out, dims = K.stem(codes, (b, d, h, w), wmat, alpha, beta, cin=cin, cout=cout, k=k,
                       s=s, p=p, obits=obits, s1=s1, s2=s2)
    x3 = codes.double().unsqueeze(1).expand(b, cin, d, h, w)
    acc = F.conv3d(x3, wint.double(), stride=s, padding=p)
    v = (_ndhwc(acc).float() * alpha + beta).clamp(min=0)
    want = _quant(v, s1, 15) | (_quant(v, s2, 15) << obits)
    assert torch.equal(out.to(torch.int32), want)

    q1, q2, pdims = K.maxpool_split(out, dims, k=(3, 3, 3), s=(2, 2, 2), p=(1, 1, 1),
                                    bits=obits)
    vp = _ndhwc(F.max_pool3d(_ncdhw(v), 3, 2, 1))
    assert pdims == (b, *vp.shape[1:4])
    assert torch.equal(K.unpack_codes(q1, obits), _quant(vp, s1, 15))
    assert torch.equal(K.unpack_codes(q2, obits), _quant(vp, s2, 15))


def test_maxpool_2bit():
    g = torch.Generator().manual_seed(3)
    v = torch.rand(1, 4, 6, 6, 64, generator=g)
    s1, s2 = 0.3, 0.45
    byte = (_quant(v, s1, 3) | (_quant(v, s2, 3) << 2)).to(torch.uint8)
    q1, q2, _ = K.maxpool_split(byte, (1, 4, 6, 6), k=(3, 3, 3), s=(2, 2, 2), p=(1, 1, 1),
                                bits=2)
    vp = _ndhwc(F.max_pool3d(_ncdhw(v), 3, 2, 1))
    assert torch.equal(K.unpack_codes(q1, 2), _quant(vp, s1, 3))
    assert torch.equal(K.unpack_codes(q2, 2), _quant(vp, s2, 3))


def test_round_half_even():
    # ties at the grid: v / s exactly k + 0.5
    s = 0.25
    v = torch.tensor([0.125, 0.375, 0.625, 0.875, 1.125, 3.875, 3.876, 100.0]
                     + [0.0] * 56).reshape(1, 1, 1, 1, 64)
    codes = torch.zeros(1, 1, 1, 1, 64, dtype=torch.int64)
    # identity 1x1 conv: code 1 at channel c, weight e_c, alpha = v, beta = 0
    codes[..., :] = 1
    wint = torch.eye(64, dtype=torch.int64).reshape(64, 64, 1, 1, 1)
    wpk = K.pack_codes((wint + 8).permute(0, 2, 3, 4, 1).reshape(64, 1, 64), 4)
    _, q1, _, _ = K.qconv(K.pack_codes(codes, 4), (1, 1, 1, 1), wpk, v.flatten().clone(),
                          torch.zeros(64), cout=64, k=(1, 1, 1), s=(1, 1, 1), p=(0, 0, 0),
                          bits=4, relu=True, s1=s)
    assert torch.equal(K.unpack_codes(q1, 4), _quant(v, s, 15))

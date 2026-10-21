"""
Vendored fake-quantization core for RSQR.

Self-contained on purpose: RSQR does not import from any surrounding project, so
this file is a trimmed copy of the QIT quantization utilities — only the pieces the
training loop needs (dynamic per-tensor fake-quant + a bit-width sampler). No PTQ
calibration, no per-channel path; those were research toggles RSQR deliberately drops.
"""

import random
from contextlib import contextmanager
from itertools import product
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Fake quantizer (per-tensor, straight-through estimator)
# ---------------------------------------------------------------------------

class _FakeQuantize(torch.autograd.Function):
    """Per-tensor min-max uniform quantizer with a straight-through estimator."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, n_bits: int) -> torch.Tensor:
        x_min = x.detach().min()
        x_max = x.detach().max()
        scale = (x_max - x_min).clamp(min=1e-8) / (2 ** n_bits - 1)
        return torch.round((x - x_min) / scale) * scale + x_min

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def fake_quantize(x: torch.Tensor, n_bits: int) -> torch.Tensor:
    return _FakeQuantize.apply(x, n_bits)


# ---------------------------------------------------------------------------
# Bit-width sampler
# ---------------------------------------------------------------------------

class BitWidthSampler:
    """Without-replacement sampler over the full (w_bits, a_bits) Cartesian grid.

    Exhausts every pair before reshuffling, so each config is seen once per round.
    `configs` returns all pairs in fixed order — used to drive deterministic validation.
    """

    def __init__(self, w_bits_range: Tuple[int, int],
                 a_bits_range: Optional[Tuple[int, int]]):
        # a_bits_range=None is the weight-only grid: every cell pairs a weight bit-width
        # with full-precision activations, which `quantized_forward` already spells None.
        a_values = ([None] if a_bits_range is None
                    else list(range(a_bits_range[0], a_bits_range[1] + 1)))
        self._all: List[Tuple[int, Optional[int]]] = list(product(
            range(w_bits_range[0], w_bits_range[1] + 1),
            a_values,
        ))
        self._pool: List[Tuple[int, Optional[int]]] = []

    def sample(self) -> Tuple[int, Optional[int]]:
        if not self._pool:
            self._pool = self._all.copy()
            random.shuffle(self._pool)
        return self._pool.pop()

    @property
    def configs(self) -> List[Tuple[int, Optional[int]]]:
        return list(self._all)


# ---------------------------------------------------------------------------
# Context manager: fake-quantized forward pass
# ---------------------------------------------------------------------------

@contextmanager
def quantized_forward(modules: List[nn.Module], w_bits: int, a_bits: Optional[int]):
    """Temporarily patch the forward() of every nn.Linear / nn.Conv2d / nn.Conv3d
    inside `modules` so weights are fake-quantized to w_bits and input activations to
    a_bits. Restores the original forwards on exit.

    a_bits=None skips activation quantization (weights-only forward).
    BatchNorm and LayerNorm are left in full precision (standard QAT practice).
    """
    patched: List[Tuple[nn.Module, object]] = []

    for module in modules:
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                orig = layer.forward

                def make_linear(lyr, wb, ab):
                    def q_forward(x):
                        xq = x if ab is None else fake_quantize(x, ab)
                        return F.linear(xq, fake_quantize(lyr.weight, wb), lyr.bias)
                    return q_forward

                layer.forward = make_linear(layer, w_bits, a_bits)
                patched.append((layer, orig))

            elif isinstance(layer, nn.Conv2d):
                orig = layer.forward

                def make_conv2d(lyr, wb, ab):
                    def q_forward(x):
                        xq = x if ab is None else fake_quantize(x, ab)
                        return F.conv2d(xq, fake_quantize(lyr.weight, wb), lyr.bias,
                                        lyr.stride, lyr.padding, lyr.dilation, lyr.groups)
                    return q_forward

                layer.forward = make_conv2d(layer, w_bits, a_bits)
                patched.append((layer, orig))

            elif isinstance(layer, nn.Conv3d):
                orig = layer.forward

                def make_conv3d(lyr, wb, ab):
                    def q_forward(x):
                        xq = x if ab is None else fake_quantize(x, ab)
                        return F.conv3d(xq, fake_quantize(lyr.weight, wb), lyr.bias,
                                        lyr.stride, lyr.padding, lyr.dilation, lyr.groups)
                    return q_forward

                layer.forward = make_conv3d(layer, w_bits, a_bits)
                patched.append((layer, orig))

    try:
        yield
    finally:
        for layer, orig in patched:
            layer.forward = orig

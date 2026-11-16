"""Post-training quantization: calibration, clipping policies, and static fake-quant.

A real integer kernel needs its activation scale baked into the graph, so the range has to
be fixed before deployment rather than recomputed from `x.min()/x.max()` on every forward.
A range taken from each batch is not deployable — at batch size 1 it is derived from the
very sample being evaluated, which is an oracle no deployment has — and min/max hands the
whole range to whichever single element is most extreme: at 4 bits there are 16 levels in
total, so one outlier can cost most of the resolution.

This module implements what PTQ actually does: push a calibration set through the model,
record each layer's input-activation distribution as a histogram, then choose a clipping
threshold offline and freeze it.

The design turns on one observation:

    An activation *range* does not depend on the bit-width. The distribution of x is what
    it is; only the scale derived from it depends on how many levels you have.

So a single histogram per layer serves every bit-width in the grid, and thresholds for any
(policy, bits) are derived offline without re-running the model. Percentile thresholds are
bit-independent outright; MSE-optimal ones depend on the bit count but are still computed
from the stored histogram rather than from data. One calibration pass covers everything.

Weights need no calibration at all — they are known tensors, so their ranges are computed
directly whenever they are needed.

Typical use:

    calib = calibrate(model, loader, n_batches=64, device=device)
    spec  = QuantSpec(w_bits=4, a_bits=4, a_policy="percentile", a_percentile=99.9)
    with quantized_forward([model], spec, calib):
        z = model(x)
"""

import json
from contextlib import contextmanager, nullcontext
from fnmatch import fnmatch
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

# Layer types whose weights and input activations are quantized. LayerNorm stays in full
# precision. Attention is NOT left in FP: `quantized_forward` also patches
# F.scaled_dot_product_attention, quantizing q/k/v and the post-softmax probabilities on the
# same affine grid as every other activation. METHOD B1 states the scope; `_GemmGuard`
# checks it on every quantized forward (B1b).
QUANTIZABLE = (nn.Linear, nn.Conv2d, nn.Conv3d)

_HIST_BINS = 2048
# torch.quantile refuses inputs beyond ~16M elements; every percentile path subsamples to
# this many elements first. A percentile estimate is stable well below this, and the
# subsample is deterministic given the seed.
_QUANTILE_CAP = 1 << 22

# Layers off the executed forward path have no calibrated range and that is fine; the note
# is printed once per process rather than per context entry, which would flood a training log.
_WARN_ON_MISSING_RANGES = True


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QuantSpec:
    """One fully-determined quantization configuration.

    `w_bits=None` or `a_bits=None` leaves that side in full precision, which is how the
    `fp`, weight-only and activation-only cells of the evaluation grid are expressed.
    """
    w_bits: Optional[int] = None
    a_bits: Optional[int] = None
    w_policy: str = "minmax"             # minmax | mse
    a_policy: str = "percentile"         # minmax | percentile | mse
    a_percentile: float = 99.9

    def __post_init__(self):
        if self.w_policy not in ("minmax", "mse"):
            raise ValueError(f"bad w_policy {self.w_policy!r}")
        if self.a_policy not in ("minmax", "percentile", "mse"):
            raise ValueError(f"bad a_policy {self.a_policy!r}")
        if not 0.0 < self.a_percentile <= 100.0:
            raise ValueError(f"bad a_percentile {self.a_percentile!r}")
        for b in (self.w_bits, self.a_bits):
            if b is not None and not 1 <= b <= 16:
                raise ValueError(f"bit-width out of range: {b}")

    @property
    def tag(self) -> str:
        """Grid label: 'fp', 'w4a4', or 'w4afp' / 'wfpa4' for one-sided quantization.

        The FP side is spelled out rather than omitted, so a weight-only config cannot be
        misread as a malformed two-sided one.
        """
        if self.w_bits is None and self.a_bits is None:
            return "fp"
        w = "wfp" if self.w_bits is None else f"w{self.w_bits}"
        a = "afp" if self.a_bits is None else f"a{self.a_bits}"
        return f"{w}{a}"

    def to_dict(self) -> dict:
        return asdict(self)


def parse_bits(tag: str) -> Tuple[Optional[int], Optional[int]]:
    """Inverse of `QuantSpec.tag`: 'w4a4' -> (4, 4), 'fp' -> (None, None),
    'w4afp' -> (4, None). Raises on anything else."""
    t = tag.strip().lower()
    if t == "fp":
        return None, None
    if not t.startswith("w") or "a" not in t[1:]:
        raise ValueError(f"bad config {tag!r}: expected 'fp' or 'w<bits>a<bits>'")
    w, a = t[1:].split("a", 1)
    try:
        return (None if w == "fp" else int(w)), (None if a == "fp" else int(a))
    except ValueError:
        raise ValueError(f"bad config {tag!r}: expected 'fp' or 'w<bits>a<bits>'") from None


# ---------------------------------------------------------------------------
# Straight-through fake quantizers
# ---------------------------------------------------------------------------

class _STERound(torch.autograd.Function):
    """round() with a straight-through gradient.

    Quantization is piecewise constant, so its true derivative is zero almost everywhere
    and would block all learning. The standard estimator passes the gradient through
    unchanged; clipping is applied outside this function so that gradients of clipped
    values are handled by the clamp, not silently discarded here.
    """

    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


class _FakeQuantAffineSTE(torch.autograd.Function):
    """Fused affine fake-quant + clamp + straight-through gradient.

    Written as one Function purely for **memory**. Composed from autograd ops, the chain
    `divide -> round -> add z -> clamp -> subtract z -> multiply` leaves several
    activation-sized tensors alive until backward, once per quantized layer. On a backbone
    with 261 quantized layers and 384^3 inputs that is what exhausts a 48GB card — a
    Pillar-0 training run OOMed here after an hour.

    The gradient of the whole chain is just "pass through where the input lies inside the
    grid's span [-z*s, (levels - z)*s], zero outside" (the span of the integer grid of
    `_affine_grid`, not the raw [lo, hi]), so the only thing backward needs is a boolean
    mask — 1 byte per element instead of several floats. This is the same estimator as the
    composed version, stored cheaply.
    """

    @staticmethod
    def forward(ctx, x, lo, hi, n_bits):
        scale, z, levels = _affine_grid(lo, hi, n_bits)
        ctx.save_for_backward((x >= -z * scale) & (x <= (levels - z) * scale))
        q = torch.round(x / scale).add_(z).clamp_(0, levels)
        return q.sub_(z).mul_(scale)

    @staticmethod
    def backward(ctx, g):
        (inside,) = ctx.saved_tensors
        return g * inside, None, None, None


def _affine_grid(lo: torch.Tensor, hi: torch.Tensor, n_bits: int):
    """(scale, zero-point, levels) of the integer grid an activation range [lo, hi] maps to.

    The range is first widened to contain 0, then the zero-point z is rounded to an
    integer, so the grid is s * (q - z) for integer q in [0, 2**n_bits - 1] and 0 is
    always exactly one of its values (METHOD B4). That is the grid an integer kernel runs:
    a float zero-point would make zero-padding an exact 0 here and z there. Widening
    costs a few levels only on a tensor that never comes near 0; it is the PyTorch /
    TFLite convention, and the alternative (z outside [0, 2**n_bits - 1]) puts 0 back off
    the grid. The snapped grid spans [-z*s, (levels - z)*s], within half a step of the
    widened [lo, hi].
    """
    levels = 2 ** n_bits - 1
    lo, hi = lo.clamp(max=0), hi.clamp(min=0)
    scale = (hi - lo).clamp(min=1e-12) / levels
    z = torch.round(-lo / scale).clamp(0, levels)
    return scale, z, levels


def _fake_quant_affine(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
                       n_bits: int) -> torch.Tensor:
    """Asymmetric affine fake-quant of `x` onto the `2**n_bits`-level grid of [lo, hi].

    Used for activations, which are frequently one-sided (post-GELU/ReLU): an asymmetric
    grid spends all its levels on the occupied range instead of half of them on values
    that never occur. The grid has an integer zero-point and contains 0 (`_affine_grid`).
    """
    if torch.is_grad_enabled() and x.requires_grad:
        return _FakeQuantAffineSTE.apply(x, lo, hi, n_bits)
    # Inference: no graph to keep, so the plain path is fine and avoids the mask.
    scale, z, levels = _affine_grid(lo, hi, n_bits)
    q = torch.round(x / scale).add_(z).clamp_(0, levels)
    return q.sub_(z).mul_(scale)


def _fake_quant_symmetric(x: torch.Tensor, absmax: torch.Tensor,
                          n_bits: int) -> torch.Tensor:
    """Symmetric fake-quant on [-absmax, absmax]; `absmax` broadcasts for per-channel.

    Weights are near zero-centred, so a symmetric grid costs nothing and keeps the integer
    zero-point exact — which is what makes per-channel weight quantization free at
    inference time. The grid is the restricted [-qmax, qmax], 2**n_bits - 1 levels (2-bit
    is ternary), whatever the clipping policy: with the extra -qmax - 1 level, mse-clipped
    weights reached it and minmax ones never did (METHOD B2).
    """
    qmax = 2 ** (n_bits - 1) - 1
    scale = absmax.clamp(min=1e-12) / qmax
    q = _STERound.apply((x / scale).clamp(-qmax, qmax))
    return q * scale


# ---------------------------------------------------------------------------
# Weight ranges (no data needed)
# ---------------------------------------------------------------------------

# Elements per row used by the MSE clip search. The optimum is a statistic of the weight
# distribution, so a few thousand samples per channel locate it as well as all of them —
# and CT-CLIP's to_visual_latent has 294912 columns, where searching over everything costs
# 80 passes across 151M parameters for no additional accuracy.
_MSE_SEARCH_SAMPLES = 8192


def _mse_clip_absmax(w: torch.Tensor, n_bits: int,
                     n_steps: int = 80, lo_frac: float = 0.2) -> torch.Tensor:
    """Search the clipping threshold that minimizes ||w - Q(w)||².

    Sweeps a shrink factor over [lo_frac, 1] and keeps the best per channel. Clipping
    trades a few saturated outliers for finer resolution everywhere else; at low bit-widths
    that trade is usually worth taking, and how much is worth taking is data-dependent,
    hence a search rather than a fixed rule.
    """
    flat = w.reshape(w.shape[0], -1)
    absmax = flat.abs().amax(dim=1, keepdim=True)
    if flat.shape[1] > _MSE_SEARCH_SAMPLES:
        # Deterministic stride subsample; absmax above is still taken over everything, so
        # the search range is exact and only the error integral is approximated.
        stride = flat.shape[1] // _MSE_SEARCH_SAMPLES + 1
        flat = flat[:, ::stride]
    best_err = torch.full_like(absmax, float("inf"))
    best = absmax.clone()
    for i in range(n_steps):
        frac = lo_frac + (1.0 - lo_frac) * (i + 1) / n_steps
        cand = absmax * frac
        with torch.no_grad():
            err = ((flat - _fake_quant_symmetric(flat, cand, n_bits)) ** 2).sum(dim=1, keepdim=True)
        better = err < best_err
        best = torch.where(better, cand, best)
        best_err = torch.where(better, err, best_err)
    return best


def weight_absmax(w: torch.Tensor, spec: QuantSpec) -> torch.Tensor:
    """The clipping threshold for `w` under `spec` — the expensive half of quantizing it."""
    if spec.w_policy == "mse":
        return _mse_clip_absmax(w, spec.w_bits)
    flat = w.reshape(w.shape[0], -1)
    return flat.abs().amax(dim=1, keepdim=True)


def quantize_weight(w: torch.Tensor, spec: QuantSpec,
                    absmax: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fake-quantize a weight tensor according to `spec`. FP passthrough if w_bits is None.

    `absmax` lets a caller supply a previously computed range. Applying the range is cheap;
    deriving it under w_policy="mse" is not, and evaluation re-enters this path once per
    batch per cell, so reusing it is worth several hours over a full grid.
    """
    if spec.w_bits is None:
        return w
    if absmax is None:
        absmax = weight_absmax(w, spec)
    # Broadcast the per-output-channel scale back over the weight's trailing dims.
    shape = (-1,) + (1,) * (w.dim() - 1)
    return _fake_quant_symmetric(w, absmax.reshape(shape), spec.w_bits)


# ---------------------------------------------------------------------------
# Activation histograms
# ---------------------------------------------------------------------------

class ActHistogram:
    """Streaming histogram of one layer's input activations.

    Holds a fixed bin count over a range that grows as new data arrives; when the range
    grows the existing counts are re-binned rather than discarded, so the result does not
    depend on the order calibration batches happen to arrive in.
    """

    def __init__(self, n_bins: int = _HIST_BINS):
        self.n_bins = n_bins
        self.counts: Optional[torch.Tensor] = None
        self.lo = float("inf")
        self.hi = float("-inf")
        self.n = 0

    def update(self, x: torch.Tensor) -> None:
        x = x.detach().float().flatten()
        if x.numel() == 0:
            return
        xmin = float(x.min())
        xmax = float(x.max())
        self.n += x.numel()

        if self.counts is None:
            self.lo, self.hi = xmin, xmax
            if self.hi <= self.lo:
                self.hi = self.lo + 1e-6
            self.counts = torch.zeros(self.n_bins, dtype=torch.float64)
        elif xmin < self.lo or xmax > self.hi:
            self._rebin(min(xmin, self.lo), max(xmax, self.hi))

        idx = ((x - self.lo) / (self.hi - self.lo) * self.n_bins).long().clamp(0, self.n_bins - 1)
        self.counts += torch.bincount(idx.cpu(), minlength=self.n_bins).double()

    def _rebin(self, new_lo: float, new_hi: float) -> None:
        """Redistribute existing counts onto a wider range, preserving total mass.

        Old bins are mapped to their centres in the new range. This loses sub-bin detail,
        which is why the range is widened rather than rebuilt: with 2048 bins the induced
        error on a percentile is far below the sampling error of the percentile itself.
        """
        if new_hi <= new_lo:
            new_hi = new_lo + 1e-6
        centres = self.lo + (torch.arange(self.n_bins, dtype=torch.float64) + 0.5) \
            * (self.hi - self.lo) / self.n_bins
        idx = ((centres - new_lo) / (new_hi - new_lo) * self.n_bins).long().clamp(0, self.n_bins - 1)
        moved = torch.zeros(self.n_bins, dtype=torch.float64)
        moved.scatter_add_(0, idx, self.counts)
        self.counts, self.lo, self.hi = moved, new_lo, new_hi

    # -- threshold policies -------------------------------------------------

    @property
    def edges(self) -> torch.Tensor:
        return torch.linspace(self.lo, self.hi, self.n_bins + 1, dtype=torch.float64)

    def percentile(self, p: float) -> Tuple[float, float]:
        """Two-sided clip at the p-th percentile: returns (lower, upper).

        p=99.9 clips the top 0.05% and bottom 0.05%, spending a little accuracy on
        outliers to buy resolution across the bulk.
        """
        cum = torch.cumsum(self.counts, 0)
        total = float(cum[-1])
        if total <= 0:
            return self.lo, self.hi
        tail = (1.0 - p / 100.0) / 2.0
        e = self.edges
        lo_i = int(torch.searchsorted(cum, torch.tensor(total * tail)).clamp(0, self.n_bins - 1))
        hi_i = int(torch.searchsorted(cum, torch.tensor(total * (1.0 - tail))).clamp(0, self.n_bins - 1))
        return float(e[lo_i]), float(e[hi_i + 1])

    def mse(self, n_bits: int, n_steps: int = 64) -> Tuple[float, float]:
        """Clip minimizing histogram-weighted squared quantization error at `n_bits`.

        Unlike the percentile policies this depends on the bit-width, because the value of
        clipping depends on how many levels the survivors get to share.
        """
        e = self.edges
        centres = ((e[:-1] + e[1:]) / 2).float()
        counts = self.counts.float()
        best, best_err = (self.lo, self.hi), float("inf")
        for i in range(n_steps):
            frac = 0.2 + 0.8 * (i + 1) / n_steps
            mid = (self.lo + self.hi) / 2
            half = (self.hi - self.lo) / 2 * frac
            lo, hi = mid - half, mid + half
            # No pre-clamp to [lo, hi]: the quantizer widens a candidate to contain 0
            # (B4), so a one-sided candidate still represents values between 0 and lo.
            # Clamping here charged error the real quantizer never makes.
            q = _fake_quant_affine(centres, torch.tensor(lo), torch.tensor(hi), n_bits)
            err = float((counts * (centres - q) ** 2).sum())
            if err < best_err:
                best, best_err = (lo, hi), err
        return best

    def range_for(self, spec: QuantSpec) -> Tuple[float, float]:
        if spec.a_policy == "minmax":
            return self.lo, self.hi
        if spec.a_policy == "percentile":
            return self.percentile(spec.a_percentile)
        if spec.a_policy == "mse":
            return self.mse(spec.a_bits or 8)
        raise ValueError(f"unknown a_policy={spec.a_policy!r}")

    # -- serialization ------------------------------------------------------

    def state(self) -> dict:
        return {"counts": self.counts.numpy() if self.counts is not None else np.zeros(self.n_bins),
                "lo": self.lo, "hi": self.hi, "n": self.n, "n_bins": self.n_bins}

    @classmethod
    def from_state(cls, s: dict) -> "ActHistogram":
        h = cls(n_bins=int(s["n_bins"]))
        h.counts = torch.as_tensor(np.asarray(s["counts"]), dtype=torch.float64)
        h.lo, h.hi, h.n = float(s["lo"]), float(s["hi"]), int(s["n"])
        return h


@dataclass
class Calibration:
    """Per-layer activation histograms, keyed by `named_modules()` path."""
    hists: Dict[str, ActHistogram] = field(default_factory=dict)
    n_batches: int = 0

    def save(self, path: str) -> None:
        payload, meta = {}, {}
        for name, h in self.hists.items():
            s = h.state()
            payload[f"counts::{name}"] = s["counts"]
            meta[name] = {"lo": s["lo"], "hi": s["hi"], "n": s["n"], "n_bins": s["n_bins"]}
        payload["__meta__"] = np.frombuffer(
            json.dumps({"meta": meta, "n_batches": self.n_batches}).encode(), dtype=np.uint8)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        d = np.load(path, allow_pickle=False)
        blob = json.loads(bytes(d["__meta__"]).decode())
        hists = {}
        for name, m in blob["meta"].items():
            hists[name] = ActHistogram.from_state({**m, "counts": d[f"counts::{name}"]})
        return cls(hists=hists, n_batches=int(blob["n_batches"]))


@torch.no_grad()
def calibrate(model: nn.Module, loader, n_batches: int = 64,
              device: Optional[torch.device] = None) -> Calibration:
    """Collect input-activation histograms for every quantizable layer in one pass.

    `loader` yields either a tensor or a tuple whose first element is the model input —
    the same contract the rest of RSQR uses.
    """
    was_training = model.training
    model.eval()
    calib = Calibration()
    handles = []

    def make_hook(name):
        def hook(_module, inputs):
            if not inputs:
                return
            calib.hists.setdefault(name, ActHistogram()).update(inputs[0])
        return hook

    for name, layer in model.named_modules():
        if isinstance(layer, QUANTIZABLE):
            handles.append(layer.register_forward_pre_hook(make_hook(name)))

    try:
        with _calibrate_attention(model, calib):
            for i, batch in enumerate(loader):
                if n_batches > 0 and i >= n_batches:
                    break
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                if device is not None:
                    x = x.to(device)
                model(x)
                calib.n_batches += 1
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()
    return calib


@torch.no_grad()
def calibrate_many(models: Dict[str, nn.Module], loader, n_batches: int = 64,
                   device: Optional[torch.device] = None) -> Dict[str, Calibration]:
    """Calibrate several models in a single pass over the data.

    Same result as calling `calibrate` per model, but the CT workload is dataloader-bound
    — a volume costs ~2 s to load and ~0.05 s to forward — so one shared pass over the
    calibration scans is worth roughly the model count in wall time.
    """
    modes = {name: m.training for name, m in models.items()}
    calibs = {name: Calibration() for name in models}
    handles = []

    def make_hook(calib, layer_name):
        def hook(_module, inputs):
            if inputs:
                calib.hists.setdefault(layer_name, ActHistogram()).update(inputs[0])
        return hook

    for name, model in models.items():
        model.eval()
        for layer_name, layer in model.named_modules():
            if isinstance(layer, QUANTIZABLE):
                handles.append(layer.register_forward_pre_hook(
                    make_hook(calibs[name], layer_name)))

    try:
        for i, batch in enumerate(loader):
            if n_batches > 0 and i >= n_batches:
                break
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            if device is not None:
                x = x.to(device)
            for name, model in models.items():
                # One SDPA patch per model, entered around that model's forward only:
                # the site ordinal must not run on while a different model is forwarding.
                with _calibrate_attention(model, calibs[name]):
                    model(x)
                calibs[name].n_batches += 1
    finally:
        for h in handles:
            h.remove()
        for name, model in models.items():
            if modes[name]:
                model.train()
    return calibs


# ---------------------------------------------------------------------------
# EMA-percentile observer (training time)
# ---------------------------------------------------------------------------

class EMAPercentileObserver:
    """Running estimate of a layer's activation range, for use during QAT.

    Static ranges calibrated once before training go stale, because the weights move and
    the activation distributions move with them. The standard remedy is an observer that
    updates as training proceeds (PyTorch ships `MovingAverageMinMaxObserver` for exactly
    this); this is that, using a percentile instead of min/max so the training forward sees
    the same clipping behaviour deployment will, and so the EMA estimates a dataset-level
    percentile rather than a per-batch one.

    Bit-width independence means one observer per layer serves every sampled bit-width.

    `percentile` means what it means in `ActHistogram.percentile` and `QuantSpec`: TWO-sided,
    so 99.9 clips 0.05% off each end (METHOD C3). The archive's observer took one-sided
    tails (0.1, 99.9), i.e. the 99.8 clip under the same label.
    """

    def __init__(self, momentum: float = 0.99, percentile: float = 99.9):
        if not 0.0 < percentile <= 100.0:
            raise ValueError(f"bad percentile {percentile!r}")
        self.momentum = momentum
        self.percentile = percentile
        self.lo: Optional[float] = None
        self.hi: Optional[float] = None

    def observe(self, x: torch.Tensor) -> None:
        x = x.detach().flatten()
        if x.numel() == 0:
            return
        if x.numel() > _QUANTILE_CAP:
            # Deterministic stride subsample: torch.quantile has a hard element limit, and
            # a percentile is stable far below it.
            x = x[:: (x.numel() // _QUANTILE_CAP) + 1]
        # Upcast AFTER subsampling. The other order materialised a full float32 copy of
        # the activation first -- 1.5 GiB for one Pillar-0 MLP input under bf16 autocast,
        # the allocation that OOMed jobs 4849/4850. Same elements, same values either way.
        x = x.float()
        tail = (1.0 - self.percentile / 100.0) / 2.0
        qs = torch.quantile(x, torch.tensor([tail, 1.0 - tail],
                                            device=x.device, dtype=x.dtype))
        lo_b, hi_b = float(qs[0]), float(qs[1])
        if self.lo is None:
            self.lo, self.hi = lo_b, hi_b
        else:
            m = self.momentum
            self.lo = m * self.lo + (1 - m) * lo_b
            self.hi = m * self.hi + (1 - m) * hi_b

    @property
    def ready(self) -> bool:
        return self.lo is not None

    def state(self) -> dict:
        return {"lo": self.lo, "hi": self.hi}


# ---------------------------------------------------------------------------
# Applying a spec
# ---------------------------------------------------------------------------

def _layer_forward(layer: nn.Module, wq: torch.Tensor):
    """The functional call matching `layer`, with a pre-quantized weight."""
    if isinstance(layer, nn.Linear):
        return lambda x: F.linear(x, wq, layer.bias)
    conv = {nn.Conv2d: F.conv2d, nn.Conv3d: F.conv3d}[type(layer)]
    return lambda x: conv(x, wq, layer.bias, layer.stride, layer.padding,
                          layer.dilation, layer.groups)


# ---------------------------------------------------------------------------
# Attention matmuls
# ---------------------------------------------------------------------------
#
# Patching Linear/Conv reaches the Q/K/V and output *projections* but not the two matmuls
# between them: models route those through `F.scaled_dot_product_attention`, a fused kernel
# that sees full-precision tensors. On a backbone that is mostly transformer -- Pillar-0 has
# 252 Linear layers -- leaving them FP means "W4A4" is not what a reader of the ViT
# quantization literature (FQ-ViT, PTQ4ViT, RepQ-ViT) would understand by it.
#
# So SDPA is patched too: q, k, v and the post-softmax probabilities P are quantized like
# any other activation entering a matmul -- the affine grid of `_fake_quant_affine`, with a
# range calibrated (evaluation) or observed (training) per site and part (METHOD B1, B5).
# After this, every matmul in the model is quantized; `_GemmGuard` below checks that this is
# so on every quantized forward (B1b). What stays FP is normalizations, elementwise
# nonlinearities, the softmax input, pooling and residual adds, which is what every
# comparable paper does.
#
# Sites are named by call ordinal *and* shape signature. The ordinal alone would silently
# remap if the call order changed; the shape signature alone can collide when one module
# issues two calls of the same shape. Together, a changed graph produces a key that has no
# calibrated range, which raises rather than quietly quantizing with the wrong one.

_SDPA_REAL = F.scaled_dot_product_attention

class _SdpaCounter:
    """Per-forward call ordinal, reset by the wrapper on each top-level module."""

    def __init__(self):
        self.n = 0

    def reset(self):
        self.n = 0

    def site(self, q: torch.Tensor, k: torch.Tensor) -> str:
        H, Nq, d = q.shape[-3], q.shape[-2], q.shape[-1]
        key = f"sdpa#{self.n}[h{H}q{Nq}k{k.shape[-2]}d{d}]"
        self.n += 1
        return key


def _attn_probs(q, k, dropout_p=0.0, scale=None):
    """P = softmax(q kᵀ · scale), the second matmul's left operand, made explicit.

    The fused kernel never exposes P, so quantizing it (and observing or calibrating its
    range) needs the math path.
    """
    scale = (q.shape[-1] ** -0.5) if scale is None else scale
    attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
    if dropout_p:
        attn = F.dropout(attn, p=dropout_p, training=True)
    return attn


def _attn_math(q, k, v, p_range, n_bits, dropout_p=0.0, scale=None):
    """SDPA on the math path, with P on the affine grid between the two matmuls.

    `p_range(attn)` returns P's (lo, hi). It is a callable so a training forward can
    observe the very P it is about to quantize before reading the range.
    """
    attn = _attn_probs(q, k, dropout_p=dropout_p, scale=scale)
    lo, hi = p_range(attn)
    lo_t = torch.as_tensor(lo, dtype=attn.dtype, device=attn.device)
    hi_t = torch.as_tensor(hi, dtype=attn.dtype, device=attn.device)
    return _fake_quant_affine(attn, lo_t, hi_t, n_bits) @ v


@contextmanager
def _quantized_attention(modules: Sequence[nn.Module], spec: QuantSpec,
                         calibration: Optional[Calibration],
                         observers: Optional[Dict] = None,
                         update_observers: bool = False):
    """Patch `F.scaled_dot_product_attention` so both attention matmuls are quantized.

    Two modes. With `spec.a_bits` set, every part (q, k, v, P) of every site is quantized,
    taking its range from `observers` (training: observed first when `update_observers`)
    or else `calibration`, and a part with neither raises: a site is quantized wholly or
    not at all, in training as in evaluation. With `spec.a_bits=None` and
    `update_observers`, it is the FP observer-seeding pass: every part is observed and the
    real kernel runs. Any other `a_bits=None` pass leaves attention alone.
    """
    seeding = spec.a_bits is None and observers is not None and update_observers
    if spec.a_bits is None and not seeding:
        yield                                # weight-only / fp cells leave attention alone
        return

    counter = _SdpaCounter()

    def observer(key):
        # Attention sites only exist once a forward has run, so `attach_observers` -- which
        # enumerates named_modules() -- cannot have created them; the FP seeding pass does,
        # here. Without that, training silently ran attention in FP while evaluation
        # quantized it: precisely the train/eval mismatch this scope exists to remove. New
        # observers inherit the parameters of the ones already attached. Only the seeding
        # pass creates them: a quantized pass meeting an unseeded site raises like an
        # unseeded layer, rather than seeding it from one quantized batch.
        obs = observers.get(key)
        if obs is None and seeding:
            proto = next((o for o in observers.values()), None)
            obs = observers[key] = (
                EMAPercentileObserver(proto.momentum, proto.percentile)
                if proto is not None else EMAPercentileObserver())
        return obs

    def range_of(site, part, t):
        key = f"{site}::{part}"
        if observers is not None:
            obs = observer(key)
            if obs is not None:
                if update_observers:
                    obs.observe(t)
                if obs.ready:
                    return obs.lo, obs.hi
        if calibration is not None and key in calibration.hists:
            return calibration.hists[key].range_for(spec)
        raise RuntimeError(
            f"attention site {site!r} part {part!r} ran with no activation range. The "
            f"graph has changed since calibration, calibration did not exercise it, or "
            f"its observer was never seeded. A quantized site never runs in FP.")

    def qsdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
              **kw):
        # Measured: every call on this backbone passes mask=None and is_causal=False. A
        # mask would need its True/False convention resolved -- SDPA's bool mask means
        # "attend", while some callers' own math fallback means the opposite -- and
        # guessing wrong is silent, so this refuses instead.
        if attn_mask is not None or is_causal:
            raise RuntimeError(
                "quantized attention does not support attn_mask/is_causal: the masking "
                "convention differs between callers and guessing it is silent. Extend "
                "_attn_math deliberately if a backbone needs it.")
        site = counter.site(q, k)
        if seeding:
            # FP by design: observe all four parts, then run the real kernel. P is
            # recomputed only to be observed, as calibration does.
            for t, part in ((q, "q"), (k, "k"), (v, "v")):
                observer(f"{site}::{part}").observe(t)
            with torch.no_grad():
                observer(f"{site}::p").observe(_attn_probs(q, k, scale=scale))
            return _SDPA_REAL(q, k, v, dropout_p=dropout_p, scale=scale)

        with _gemm_site():
            qs = []
            for t, part in ((q, "q"), (k, "k"), (v, "v")):
                lo, hi = range_of(site, part, t)
                qs.append(_fake_quant_affine(
                    t, torch.as_tensor(lo, dtype=t.dtype, device=t.device),
                    torch.as_tensor(hi, dtype=t.dtype, device=t.device), spec.a_bits))
            return _attn_math(qs[0], qs[1], qs[2], lambda p: range_of(site, "p", p),
                              spec.a_bits, dropout_p=dropout_p, scale=scale)

    # Reset the ordinal at the start of each top-level forward, so site keys are stable
    # across batches instead of counting monotonically forever.
    originals = [(m, m.forward) for m in modules]
    for m, orig in originals:
        def reset_forward(*a, _orig=orig, **kw):
            counter.reset()
            return _orig(*a, **kw)
        m.forward = reset_forward

    F.scaled_dot_product_attention = qsdpa
    try:
        yield
    finally:
        F.scaled_dot_product_attention = _SDPA_REAL
        for m, orig in originals:
            m.forward = orig


@contextmanager
def _calibrate_attention(model: nn.Module, calib: Calibration):
    """Record q/k/v/P histograms at every SDPA site, under the real fused kernel.

    P is recomputed outside the kernel purely to be recorded, exactly as `_attn_math` will
    compute it (no dropout: calibration runs in eval), so the model's own output still
    comes from the fused path.
    """
    counter = _SdpaCounter()

    def spy(q, k, v, *a, **kw):
        site = counter.site(q, k)
        for t, part in ((q, "q"), (k, "k"), (v, "v")):
            calib.hists.setdefault(f"{site}::{part}", ActHistogram()).update(t)
        p = _attn_probs(q, k, scale=kw.get("scale"))
        calib.hists.setdefault(f"{site}::p", ActHistogram()).update(p)
        del p
        return _SDPA_REAL(q, k, v, *a, **kw)

    orig = model.forward

    def reset_forward(*a, **kw):
        counter.reset()
        return orig(*a, **kw)

    model.forward = reset_forward
    F.scaled_dot_product_attention = spy
    try:
        yield
    finally:
        F.scaled_dot_product_attention = _SDPA_REAL
        model.forward = orig


# ---------------------------------------------------------------------------
# Coverage guard (METHOD B1b)
# ---------------------------------------------------------------------------
#
# Quantization works by swapping the `forward` of each Linear/Conv module and the one
# function `F.scaled_dot_product_attention`. Code that does the same math by another route
# runs in FP *silently*: a direct `F.linear(x, self.weight)` call, a hand-written
# `q @ kᵀ -> softmax -> @ v` (Pillar-0's fallback when a mask is passed or every SDP backend
# flag is off; timm's when `fused_attn` is false), or another attention kernel. Nothing in
# the patching can see such a route, so this watches below it: a dispatch mode records every
# matmul-type aten op that executes inside a quantized model's forward and raises if one ran
# outside a quantized site. Sites (a patched layer's forward, a patched attention call) mark
# themselves with `_gemm_site`. Active whenever the activations are quantized; an a_bits=None
# pass (fp, weight-only, observer seeding) runs its activations in FP by design and is not
# guarded.

_GEMM_OPS = frozenset({
    "mm", "addmm", "bmm", "baddbmm", "addbmm", "matmul", "linear", "mv", "addmv", "dot",
    "vdot", "addr", "einsum", "_int_mm", "_scaled_mm", "convolution", "conv1d", "conv2d", "conv3d",
    "conv_transpose1d", "conv_transpose2d", "conv_transpose3d", "scaled_dot_product_attention",
})


def _is_gemm(func) -> bool:
    # addmm_ is addmm, in place. A higher-order operator has no overloadpacket.
    name = getattr(func, "overloadpacket", func).__name__.rstrip("_")
    return name in _GEMM_OPS or name.startswith("_scaled_dot_product") or "convolution" in name


class _GemmGuard(TorchDispatchMode):
    """Raises on any matmul-type op that runs while no quantized site is executing."""

    def __init__(self):
        super().__init__()
        self.depth = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.depth == 0 and _is_gemm(func):
            shapes = [tuple(a.shape) for a in args if isinstance(a, torch.Tensor)]
            raise RuntimeError(
                f"{func} {shapes} ran outside every quantized site, i.e. in full precision "
                f"inside a quantized forward. Something computes a Linear/Conv/attention by "
                f"a route quantized_forward does not patch: a direct F.linear/F.conv call, "
                f"a hand-written attention, or another attention kernel (METHOD B1b).")
        return func(*args, **(kwargs or {}))


_GUARDS: List[_GemmGuard] = []          # the active guards, innermost last


@contextmanager
def _gemm_site():
    """Mark the code inside as a quantized site for the active coverage guard."""
    g = _GUARDS[-1] if _GUARDS else None
    if g is not None:
        g.depth += 1
    try:
        yield
    finally:
        if g is not None:
            g.depth -= 1


@contextmanager
def _guarded(modules: Sequence[nn.Module]):
    """Run each top-level module's forward under a `_GemmGuard`.

    Only the forward: the loss and backward run outside, where matmuls (gradients, the
    cosine) are not model GEMMs. A forward that starts while a guard is already active (a
    nested context, or a listed submodule of a listed module) runs under that guard: a
    second mode would see the ops the first one re-dispatches, with its own depth at 0.
    """
    originals = [(m, m.forward) for m in modules]
    for m, orig in originals:
        def guarded_forward(*a, _orig=orig, **kw):
            if _GUARDS:
                return _orig(*a, **kw)
            g = _GemmGuard()
            _GUARDS.append(g)
            try:
                with g:
                    return _orig(*a, **kw)
            finally:
                _GUARDS.pop()
        m.forward = guarded_forward
    try:
        yield
    finally:
        for m, orig in originals:
            m.forward = orig


@contextmanager
def quantized_forward(modules: Sequence[nn.Module], base_spec: QuantSpec,
                      calibration: Optional[Calibration] = None,
                      observers: Optional[Dict[str, EMAPercentileObserver]] = None,
                      update_observers: bool = False,
                      freeze_weights: Optional[bool] = None,
                      weight_range_cache: Optional[Dict] = None,
                      exempt: Sequence[str] = (),
                      exempt_bits: int = 8):
    """Patch every quantizable layer to run fake-quantized, then restore on exit.

    Activation ranges come from, in order of precedence: `observers` (training), then
    `calibration` (static PTQ). A layer or attention site that runs with no range from
    either raises, in training as in evaluation: running it in FP, or falling back to a
    different policy, would mean the reported scheme is not the scheme that ran. Layers
    that never execute are harmless.

    With `base_spec.a_bits` set, every matmul-type op inside the modules' forward must come
    from a quantized site, or the forward raises (`_GemmGuard`, METHOD B1b).

    Weights are re-quantized on every forward from their current values, so this is correct
    during training when the weights are still moving.
    """
    patched: List[Tuple[nn.Module, object]] = []
    missing_ranges = 0
    # Default: cache quantized weights whenever gradients are off, i.e. every evaluation
    # path. Training keeps recomputing per step because the weights are still moving.
    if freeze_weights is None:
        freeze_weights = not torch.is_grad_enabled()
    spec = base_spec                      # rebound per layer inside the loop below

    for module in modules:
        for name, layer in module.named_modules():
            if not isinstance(layer, QUANTIZABLE):
                continue
            orig = layer.forward

            # Layers held at >= exempt_bits regardless of the grid cell. Never raises
            # precision beyond what the cell asks for, and never quantizes an FP side.
            spec = base_spec
            if any(fnmatch(name, pat) for pat in exempt):
                spec = replace(
                    base_spec,
                    w_bits=None if base_spec.w_bits is None
                    else max(base_spec.w_bits, exempt_bits),
                    a_bits=None if base_spec.a_bits is None
                    else max(base_spec.a_bits, exempt_bits))

            lo = hi = None
            if spec.a_bits is not None:
                if observers is not None and name in observers and observers[name].ready:
                    lo, hi = observers[name].lo, observers[name].hi
                elif calibration is not None and name in calibration.hists:
                    lo, hi = calibration.hists[name].range_for(spec)
                else:
                    missing_ranges += 1

            # Deriving the weight clipping range is the expensive half of quantizing, and
            # evaluation re-enters this context once per batch per cell — so a per-context
            # cache would never be reused. Caching the RANGE (a few hundred floats per
            # layer) across contexts is what actually pays: the quantized weight itself is
            # ~700MB per model and cannot be held for every cell.
            absmax = None
            if spec.w_bits is not None:
                ck = (id(layer), spec)
                if weight_range_cache is not None and freeze_weights and ck in weight_range_cache:
                    absmax = weight_range_cache[ck]
                else:
                    with torch.no_grad():
                        absmax = weight_absmax(layer.weight, spec)
                    if weight_range_cache is not None and freeze_weights:
                        weight_range_cache[ck] = absmax

            # `sp` is bound as a default argument, not read from the enclosing scope:
            # the loop rebinds `spec` per layer for the exemption list, and a closure over
            # it would give every layer whichever spec the LAST iteration happened to set.
            def make(lyr=layer, nm=name, lo=lo, hi=hi, am=absmax, sp=spec):
                def q_forward(x):
                    if observers is not None and update_observers and nm in observers:
                        observers[nm].observe(x)
                    xq = x
                    if sp.a_bits is not None:
                        if lo is not None:
                            lo_t = torch.as_tensor(lo, dtype=x.dtype, device=x.device)
                            hi_t = torch.as_tensor(hi, dtype=x.dtype, device=x.device)
                            # No outer clamp: the fused quantizer clips internally and
                            # needs the RAW input to know which elements were clipped —
                            # pre-clamping would make its straight-through mask all-true
                            # and leak gradient to saturated activations.
                            xq = _fake_quant_affine(x, lo_t, hi_t, sp.a_bits)
                        else:
                            # Reached only if this layer actually runs. Registration alone
                            # is not enough to demand a range: models routinely contain
                            # layers that never execute on a given forward path (CT-CLIP's
                            # image tower skips its decoder entirely). Failing here rather
                            # than at patch time keeps unused layers harmless while still
                            # refusing to silently run a *live* layer in FP, which would
                            # make the reported scheme differ from the scheme that ran.
                            # Training is no exception: an observer that was never seeded
                            # used to let its layer train in FP without a word.
                            raise RuntimeError(
                                f"layer {nm!r} ran with no activation range for "
                                f"a_policy={sp.a_policy!r}: not calibrated, and no seeded "
                                f"observer. Calibrate (or seed the observers) on data that "
                                f"exercises this layer.")
                    with _gemm_site():
                        return _layer_forward(lyr, quantize_weight(lyr.weight, sp, am))(xq)
                return q_forward

            layer.forward = make()
            patched.append((layer, orig))

    global _WARN_ON_MISSING_RANGES
    if missing_ranges and _WARN_ON_MISSING_RANGES:
        _WARN_ON_MISSING_RANGES = False
        print(f"[ptq] note: {missing_ranges}/{len(patched)} layers have no calibrated "
              f"range. That is expected for layers off the executed forward path; if one "
              f"of them does run, it will raise rather than quietly fall back to FP.")

    guard = _guarded(modules) if base_spec.a_bits is not None else nullcontext()
    try:
        # Attention matmuls: patched for the duration of the context, so every matmul in
        # the model is quantized rather than only those owned by a Linear/Conv module.
        with _quantized_attention(modules, base_spec, calibration, observers,
                                  update_observers), guard:
            yield
    finally:
        for layer, orig in patched:
            layer.forward = orig


# ---------------------------------------------------------------------------
# Policy selection
# ---------------------------------------------------------------------------

# The candidate grid searched for each (model, bit-config). Kept here rather than in a
# script so the search space is versioned with the code that interprets it.
#
# The percentile list runs from 99.999 down to 90.0 because the optimum *moves with the
# bit-width* and the old grid bracketed only one end of that motion. At w8a8 the winner was
# percentile(99.999), the loosest clip on offer; at w8a4 and w4a4 the ranking was monotone
# in tightness and the winner was percentile(99.9) -- the tightest value the grid contained.
# A win at the edge of a grid measures the grid, not the data, so the teacher's PTQ was
# weaker than an honest search at exactly the bit-widths the experiment is about. Same
# failure as the clipped `C` grid that job 8843 caught. The low end matters most at a3/a2,
# where the useful clip is tighter still.
# The a2 extension (85 down to 50) was forced by the STL-10 low-bit grid: at w4a2/w2a4/w2a2
# the winner was percentile(90.0) -- then the tightest rung -- for 8 of 32 cells across both
# backbones, i.e. the same edge-of-grid failure this list was widened to fix, one bit-width
# further down. The stored search curves show why 90 was not enough: ViT s_w28a48::w2a2 was
# still gaining +0.026 cosine over the last step (95:0.278 -> 90:0.304), so the optimum was
# well below the floor. percentile(50) is the hard floor and clips to the interquartile
# range -- past that the "clip" is discarding the bulk, not the tail.
#
# Note the LOOSEST-end warnings were benign and no upward extension was wanted: min-max IS
# the p->100 limit, and it lost wherever 99.999 won.
#
# CUT 2026-11-11 (METHOD D2, the user's decision, for wall time): from 15 activation clips
# to 5 -- mse, p99.99, p99, p95, p90 -- so 2 x 5 = 10 candidates per (model, cell) instead
# of 30. Removed: minmax, p99.999, p99.9, p99.5, p98, p85, p80, p70, p60, p50. Stated in
# METHOD D2: no rung between p99.99 and p99 (mse is the only candidate there), min-max is
# reachable only through mse (alpha = 1), and p90 is the tightest rung. The edge warnings
# in `select_policy` stay, and still say when a winner sits on either end of the ladder.
DEFAULT_A_POLICIES: Tuple[Tuple[str, float], ...] = (
    ("mse", 0.0),
    ("percentile", 99.99), ("percentile", 99.0), ("percentile", 95.0),
    ("percentile", 90.0),
)
DEFAULT_W_POLICIES: Tuple[str, ...] = ("minmax", "mse")


@torch.no_grad()
def reference_features(model, loader, device=None) -> torch.Tensor:
    outs = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        outs.append(model(x.to(device) if device is not None else x).float().cpu())
    return torch.cat(outs)


def candidate_specs(w_bits: Optional[int], a_bits: Optional[int],
                    a_policies=DEFAULT_A_POLICIES,
                    w_policies=DEFAULT_W_POLICIES) -> List[QuantSpec]:
    """The policy grid searched for one bit-config.

    Collapses to a single candidate when a side is full precision — there is no clipping
    rule to choose for a tensor that is not being quantized.
    """
    specs = []
    for w_policy in (w_policies if w_bits is not None else ("minmax",)):
        for a_policy, pct in (a_policies if a_bits is not None else (("minmax", 0.0),)):
            specs.append(QuantSpec(w_bits=w_bits, a_bits=a_bits, w_policy=w_policy,
                                   a_policy=a_policy, a_percentile=pct if pct else 99.9))
    return specs


@torch.no_grad()
def select_policy(model: nn.Module, loader, calib: Calibration,
                  w_bits: Optional[int], a_bits: Optional[int],
                  a_policies=DEFAULT_A_POLICIES, w_policies=DEFAULT_W_POLICIES,
                  exempt: Sequence[str] = (), exempt_bits: int = 8,
                  device=None) -> Tuple[QuantSpec, List[dict]]:
    """Pick the PTQ policy that best preserves this model's own FP features.

    Scored by mean cosine to the model's *own* full-precision output on the dev split, so
    the criterion is label-free and never touches test data. Selecting per model is what
    makes the teacher baseline honest: it gets the best configuration the search can find
    rather than whatever default happened to be coded.

    Whether clipping helps at all is genuinely data-dependent — an outlier that carries
    signal should be preserved, one that does not should be clipped — which is why this is
    a search and not a fixed rule.

    Every candidate is evaluated **in a single pass over the loader**, because on the real
    workload the data pipeline dominates: a CT volume costs ~2 s to load and ~0.05 s to
    forward, so re-reading the dev set once per candidate would cost roughly ten times the
    wall time for identical results.

    Returns the winning spec and the full scored grid, so the margin is inspectable rather
    than an unexplained choice.
    """
    specs = candidate_specs(w_bits, a_bits, a_policies, w_policies)
    sums = [0.0] * len(specs)
    n = 0
    # One cache for the whole search: the weight ranges are identical on every batch.
    cache: Dict = {}

    for batch in loader:
        x = batch[0] if isinstance(batch, (list, tuple)) else batch
        if device is not None:
            x = x.to(device)
        ref = model(x).float()
        for i, spec in enumerate(specs):
            with quantized_forward([model], spec, calib, weight_range_cache=cache,
                                   exempt=exempt, exempt_bits=exempt_bits):
                q = model(x).float()
            sums[i] += float(F.cosine_similarity(q, ref, dim=-1).sum())
        n += x.shape[0]

    results = [{"spec": s, "w_policy": s.w_policy, "a_policy": s.a_policy,
                "a_percentile": s.a_percentile, "cosine": tot / max(n, 1)}
               for s, tot in zip(specs, sums)]
    results.sort(key=lambda r: -r["cosine"])

    # A win at the edge of the ladder measures the grid, not the data. The first version of
    # this search reported percentile(99.9) -- then its tightest value -- as the winner at
    # both w8a4 and w4a4, with the ranking monotone in tightness, which meant the teacher
    # was being handed a weaker PTQ than an honest search would find. Say so rather than
    # letting it pass as a result.
    best = results[0]
    ladder = sorted(p for pol, p in a_policies if pol == "percentile")
    if ladder and best["a_policy"] == "percentile" and a_bits is not None:
        if best["a_percentile"] == ladder[0]:
            print(f"[ptq] WARNING w{w_bits}a{a_bits}: winning activation clip is "
                  f"percentile({ladder[0]}), the TIGHTEST on the ladder — the optimum is "
                  f"probably below it. Extend DEFAULT_A_POLICIES downward.")
        elif best["a_percentile"] == ladder[-1]:
            print(f"[ptq] WARNING w{w_bits}a{a_bits}: winning activation clip is "
                  f"percentile({ladder[-1]}), the LOOSEST on the ladder — the optimum is "
                  f"probably above it (min-max is not on the grid since 2026-11-11; mse "
                  f"can reach it, METHOD D2).")
    return results[0]["spec"], results


# ---------------------------------------------------------------------------
# BatchNorm statistics (full precision; used by fold_bn to build T*)
# ---------------------------------------------------------------------------

def bn_modules(model: nn.Module) -> Dict[str, nn.Module]:
    return {n: m for n, m in model.named_modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)}


class _StopForward(BaseException):
    """Ends a collection forward at the BatchNorm being measured. A BaseException, so a
    model's own `except Exception` cannot swallow it and run the rest of the network."""


def _first_input(batch, device):
    x = batch[0] if isinstance(batch, (list, tuple)) else batch
    return x.to(device) if device is not None else x


def bn_call_order(model: nn.Module, x) -> List[str]:
    """The BatchNorms in the order one forward on `x` calls them.

    Sequential recalibration needs execution order, which `named_modules()` (registration
    order) does not promise. This one forward runs to the end, so that a BatchNorm called
    more than once (a shared module, which has no single input distribution to estimate)
    is caught wherever its second call is; one never called cannot be estimated either.
    Both raise.
    """
    bns = bn_modules(model)
    order: List[str] = []
    handles = []

    def make(name):
        def hook(_mod, _inputs):
            if name in order:
                raise RuntimeError(f"BatchNorm {name} is called more than once per forward; "
                                   "sequential recalibration does not support shared BatchNorms")
            order.append(name)
        return hook

    for name, mod in bns.items():
        handles.append(mod.register_forward_pre_hook(make(name)))
    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in handles:
            h.remove()
    missing = sorted(set(bns) - set(order))
    if missing:
        raise RuntimeError(f"BatchNorm(s) never called in a forward: {missing}")
    return order


@torch.no_grad()
def collect_bn_stats(model: nn.Module, loader, device=None,
                     n_batches: int = -1) -> Dict[str, Tuple]:
    """Re-estimate BatchNorm running statistics on `loader`, in full precision, one layer
    at a time in execution order.

    `fold_bn` uses this to recalibrate a model's BatchNorms on the calibration scans before
    folding them into the preceding convolutions (the Pillar-0 teacher T*).

    **Sequential.** A BatchNorm's input depends on the statistics of every BatchNorm before
    it. Collecting all layers in one pass measures layer k on inputs produced with the OLD
    statistics upstream; once all new statistics are installed, layer k sees a different
    input than the one it was calibrated on. So: layer 1 is estimated, installed, then
    layer 2 is estimated with layer 1's new statistics in place, and so on. Each layer costs
    one pass over `loader`; the pass stops at the layer being measured, so nothing
    downstream of it runs. The model's buffers are restored at the end: the caller installs
    the returned statistics (fold_bn does).

    **Estimator.** Per-channel population moments over the whole calibration set, NOT the
    layers run in train mode. PyTorch's running_var is an average of per-batch variances,
    so at batch size 1 the between-sample variance of the channel means never enters it.
    Per-batch mean and variance are merged exactly (Chan et al.) in float64, so the result
    is the variance of all pooled values and is batch-size independent.
    """
    bns = bn_modules(model)
    if not bns:
        return {}

    # Eval for every pass: a BatchNorm in train mode would normalise with batch statistics
    # and overwrite its own running buffers. Modes and buffers are restored at the end.
    was_training = {n: m.training for n, m in bns.items()}
    saved = {n: (m.running_mean.detach().clone(), m.running_var.detach().clone())
             for n, m in bns.items()}
    for m in bns.values():
        m.eval()

    out: Dict[str, Tuple] = {}
    try:
        first = next(iter(loader), None)
        if first is None:
            raise ValueError("collect_bn_stats: empty loader")
        order = bn_call_order(model, _first_input(first, device))

        for name in order:
            mod = bns[name]
            acc = {"n": 0, "mean": None, "m2": None}

            def hook(_mod, inputs, acc=acc):
                x = inputs[0].detach().float()
                dims = [0] + list(range(2, x.dim()))        # keep the channel axis
                nb = x.numel() // x.shape[1]
                mb = x.mean(dims).double()
                vb = x.var(dims, unbiased=False).double()
                if acc["mean"] is None:
                    acc["n"], acc["mean"], acc["m2"] = nb, mb, vb * nb
                else:
                    n, tot = acc["n"], acc["n"] + nb
                    d = mb - acc["mean"]
                    acc["mean"] = acc["mean"] + d * (nb / tot)
                    acc["m2"] = acc["m2"] + vb * nb + d * d * (n * nb / tot)
                    acc["n"] = tot
                raise _StopForward

            h = mod.register_forward_pre_hook(hook)
            try:
                for i, batch in enumerate(loader):
                    if n_batches > 0 and i >= n_batches:
                        break
                    try:
                        model(_first_input(batch, device))
                    except _StopForward:
                        pass
            finally:
                h.remove()
            if acc["mean"] is None:
                raise RuntimeError(f"BatchNorm {name} saw no input")
            mean = acc["mean"].float()
            var = (acc["m2"] / acc["n"]).clamp(min=0.0).float()
            out[name] = (mean.cpu(), var.cpu())
            # Install for the passes that measure the layers after this one.
            mod.running_mean.copy_(mean.to(mod.running_mean))
            mod.running_var.copy_(var.to(mod.running_var))
    finally:
        for n, m in bns.items():
            m.running_mean.copy_(saved[n][0])
            m.running_var.copy_(saved[n][1])
            m.train(was_training[n])
    return out


def attach_observers(model: nn.Module, momentum: float = 0.99, percentile: float = 99.9
                     ) -> Dict[str, EMAPercentileObserver]:
    """One observer per quantizable layer, keyed the same way calibration is.
    `percentile` is two-sided, as everywhere in this module."""
    return {name: EMAPercentileObserver(momentum, percentile)
            for name, layer in model.named_modules() if isinstance(layer, QUANTIZABLE)}


# ---------------------------------------------------------------------------
# BatchNorm folding
# ---------------------------------------------------------------------------
#
# At eval a BatchNorm is a fixed per-channel affine map, `y = a*x + b` with
# `a = gamma/sqrt(var+eps)` and `b = beta - a*mean`, so a conv immediately followed by one
# collapses into a single conv and the BatchNorm can be deleted.
#
# Folding is done for correctness of the *experiment*, not for speed. Statistics are a
# mutable buffer: recalibrating them on target data is worth real accuracy under domain
# shift, but it also means a model can be in several states, and applying different states
# to teacher and student silently compares two different models -- which is exactly what
# happened once on Pillar-0, where the student was scored against a teacher whose output had
# cosine 0.281 to the one it was distilled from. After folding there are only weights.
#
# It is numerically free for this quantizer: folding scales output channel c of W by a_c,
# and symmetric per-OUTPUT-CHANNEL weight quantization absorbs that exactly into the
# channel's scale, leaving the rounding pattern untouched (measured: 8e-08 relative). A
# single scale shared across channels could not absorb it (1.4e-01), so the exactness rests
# on the weight scale being per output channel.

_CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)

# Sibling attribute names that mean "this conv feeds this norm". Pillar-0's ConvBlock3D uses
# conv1/norm1; torchvision's ResNet uses conv1/bn1. Sequential adjacency (a conv at index i
# with a BatchNorm at i+1) is handled separately and covers ResNet's `downsample`.
_SIBLING_PAIRS = (("conv1", "norm1"), ("conv2", "norm2"),
                  ("conv1", "bn1"), ("conv2", "bn2"), ("conv3", "bn3"),
                  ("conv", "norm"), ("conv", "bn"))

def conv_bn_pairs(model: nn.Module):
    """Every (conv, bn) pair where the bn consumes the conv's output directly.

    Two shapes occur, both verified against `atlas_encoders.py`:
      - `ConvBlock3D`: `conv1 -> norm1` and `conv2 -> norm2` (forward lines 46-49)
      - `conv_down`, an `nn.Sequential` with BatchNorm at index i+1 after a Conv3d at i

    Pairing is structural rather than by hard-coded name so an architecture change is
    caught by the equivalence gate instead of silently folding the wrong pair.
    """
    bn_t = nn.modules.batchnorm._BatchNorm
    pairs, claimed = [], set()

    # `named_modules()` yields "" for the root, so the child of a top-level conv/BN pair is
    # named "bn1" and not ".bn1". Getting this wrong produced names that matched nothing in
    # `named_modules()`, which `fold_batchnorm` used to answer by quietly folding the
    # pretrained buffers instead of the caller's statistics.
    def qual(parent, child):
        return f"{parent}.{child}" if parent else child

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Sequential):
            kids = list(mod.named_children())
            for (n1, m1), (n2, m2) in zip(kids, kids[1:]):
                if isinstance(m1, _CONV) and isinstance(m2, bn_t):
                    pairs.append((qual(name, n1), m1, qual(name, n2), m2, mod, n2))
                    claimed.add(id(m2))
        for cn, bnn in _SIBLING_PAIRS:
            c, b = getattr(mod, cn, None), getattr(mod, bnn, None)
            if isinstance(c, _CONV) and isinstance(b, bn_t) and id(b) not in claimed:
                pairs.append((qual(name, cn), c, qual(name, bnn), b, mod, bnn))
                claimed.add(id(b))

    all_bn = [n for n, m in model.named_modules() if isinstance(m, bn_t)]
    if len(claimed) != len(all_bn):
        unpaired = [n for n, m in model.named_modules()
                    if isinstance(m, bn_t) and id(m) not in claimed]
        raise RuntimeError(
            f"{len(unpaired)} BatchNorm layer(s) have no directly preceding conv and "
            f"cannot be folded: {unpaired}. Folding a non-adjacent pair would silently "
            f"change the model, so this refuses rather than guesses.")
    return pairs


@torch.no_grad()
def fold_batchnorm(model: nn.Module, stats=None) -> int:
    """Fold every BatchNorm into its preceding Conv3d and replace it with Identity.

    `stats` optionally supplies `{bn_name: (mean, var)}` to fold *recalibrated* statistics
    instead of the pretrained buffers. `stats=None` folds the checkpoint's own published
    buffers, which is exact algebra and leaves the model's function untouched -- see
    `rsqr_eval.fold_bn --bn-stats published` for when that is the right choice.
    Returns the number of layers folded.

    A `stats` dict that does not cover every BatchNorm raises. It used to fall back to the
    pretrained buffers per layer, which turns a name mismatch into a model that is folded
    from a *mixture* of two sets of statistics and looks entirely healthy.
    """
    n = 0
    if stats is not None:
        missing = [b for _, _, b, _, _, _ in conv_bn_pairs(model) if b not in stats]
        if missing:
            raise RuntimeError(
                f"stats given but {len(missing)} BatchNorm layer(s) are absent from it: "
                f"{missing[:5]}. Refusing to fold a mixture of supplied and pretrained "
                f"statistics.")
    for cname, conv, bname, bn, parent, attr in conv_bn_pairs(model):
        if conv.out_channels != bn.num_features:
            raise RuntimeError(f"{cname} has {conv.out_channels} out-channels but "
                               f"{bname} normalises {bn.num_features}")
        mean, var = (stats[bname] if stats is not None
                     else (bn.running_mean, bn.running_var))
        mean = mean.to(conv.weight.dtype).to(conv.weight.device)
        var = var.to(conv.weight.dtype).to(conv.weight.device)
        gamma = bn.weight if bn.weight is not None else torch.ones_like(mean)
        beta = bn.bias if bn.bias is not None else torch.zeros_like(mean)

        a = gamma.to(mean.dtype) / torch.sqrt(var + bn.eps)
        bias = conv.bias if conv.bias is not None else torch.zeros_like(mean)
        new_bias = (bias - mean) * a + beta.to(mean.dtype)

        conv.weight.mul_(a.reshape(-1, *([1] * (conv.weight.dim() - 1))))
        if conv.bias is None:
            conv.bias = nn.Parameter(new_bias)
        else:
            conv.bias.copy_(new_bias)

        setattr(parent, attr, nn.Identity())
        n += 1
    return n



"""Post-training quantization: calibration, clipping policies, and static fake-quant.

`_quant.py` recomputes `x.min()/x.max()` on every forward. That is fine as a training-time
noise model but it is not a deployable quantizer, and using it to *evaluate* a baseline
understates what PTQ can do: a real integer kernel needs a scale baked into the graph, and
min/max hands the whole range to whichever single element is most extreme — at 4 bits there
are 16 levels in total, so one outlier can cost most of the resolution. Worse, at batch
size 1 the range is derived from the very sample being evaluated, which is an oracle no
deployment has.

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
from contextlib import contextmanager
from fnmatch import fnmatch
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Layer types whose weights and input activations are quantized. LayerNorm stays in full
# precision. Attention is NOT left in FP: `quantized_forward` also patches
# F.scaled_dot_product_attention, quantizing q/k/v and the post-softmax probabilities (log2
# grid by default, see `set_attention_prob_quantizer`). PROTOCOL.md §6.1 states the scope.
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
    w_granularity: str = "per_channel"   # per_channel | per_tensor
    w_policy: str = "minmax"             # minmax | mse
    a_policy: str = "percentile"         # minmax | percentile | mse | dynamic
    a_percentile: float = 99.9

    def __post_init__(self):
        if self.w_granularity not in ("per_channel", "per_tensor"):
            raise ValueError(f"bad w_granularity {self.w_granularity!r}")
        if self.w_policy not in ("minmax", "mse"):
            raise ValueError(f"bad w_policy {self.w_policy!r}")
        if self.a_policy not in ("minmax", "percentile", "mse", "dynamic"):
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
    """Fused clamp + affine fake-quant + straight-through gradient.

    Written as one Function purely for **memory**. Composed from autograd ops, the chain
    `clamp -> subtract -> divide -> clamp -> round -> multiply -> add` leaves several
    activation-sized tensors alive until backward, once per quantized layer. On a backbone
    with 261 quantized layers and 384^3 inputs that is what exhausts a 48GB card — a
    Pillar-0 training run OOMed here after an hour.

    The gradient of the whole chain is just "pass through where the input was inside the
    clipping range, zero outside", so the only thing backward needs is a boolean mask —
    1 byte per element instead of several floats. Semantics are unchanged from the composed
    version; this is the same estimator, stored cheaply.
    """

    @staticmethod
    def forward(ctx, x, lo, hi, n_bits):
        levels = 2 ** n_bits - 1
        scale = (hi - lo).clamp(min=1e-12) / levels
        ctx.save_for_backward((x >= lo) & (x <= hi))
        q = torch.round(((x.clamp(lo, hi) - lo) / scale)).clamp_(0, levels)
        return q.mul_(scale).add_(lo)

    @staticmethod
    def backward(ctx, g):
        (inside,) = ctx.saved_tensors
        return g * inside, None, None, None


def _fake_quant_affine(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
                       n_bits: int) -> torch.Tensor:
    """Asymmetric affine fake-quant of `x` onto `2**n_bits` levels spanning [lo, hi].

    Used for activations, which are frequently one-sided (post-GELU/ReLU): an asymmetric
    grid spends all its levels on the occupied range instead of half of them on values
    that never occur.
    """
    if torch.is_grad_enabled() and x.requires_grad:
        return _FakeQuantAffineSTE.apply(x, lo, hi, n_bits)
    # Inference: no graph to keep, so the plain path is fine and avoids the mask.
    levels = 2 ** n_bits - 1
    scale = (hi - lo).clamp(min=1e-12) / levels
    q = torch.round(((x.clamp(lo, hi) - lo) / scale)).clamp_(0, levels)
    return q.mul_(scale).add_(lo)


def _fake_quant_symmetric(x: torch.Tensor, absmax: torch.Tensor,
                          n_bits: int) -> torch.Tensor:
    """Symmetric fake-quant on [-absmax, absmax]; `absmax` broadcasts for per-channel.

    Weights are near zero-centred, so a symmetric grid costs nothing and keeps the integer
    zero-point exact — which is what makes per-channel weight quantization free at
    inference time.
    """
    qmax = 2 ** (n_bits - 1) - 1
    scale = absmax.clamp(min=1e-12) / qmax
    q = _STERound.apply((x / scale).clamp(-qmax - 1, qmax))
    return q * scale


# ---------------------------------------------------------------------------
# Weight ranges (no data needed)
# ---------------------------------------------------------------------------

# Elements per row used by the MSE clip search. The optimum is a statistic of the weight
# distribution, so a few thousand samples per channel locate it as well as all of them —
# and CT-CLIP's to_visual_latent has 294912 columns, where searching over everything costs
# 80 passes across 151M parameters for no additional accuracy.
_MSE_SEARCH_SAMPLES = 8192


def _mse_clip_absmax(w: torch.Tensor, n_bits: int, per_channel: bool,
                     n_steps: int = 80, lo_frac: float = 0.2) -> torch.Tensor:
    """Search the clipping threshold that minimizes ||w - Q(w)||².

    Sweeps a shrink factor over [lo_frac, 1] and keeps the best per channel. Clipping
    trades a few saturated outliers for finer resolution everywhere else; at low bit-widths
    that trade is usually worth taking, and how much is worth taking is data-dependent,
    hence a search rather than a fixed rule.
    """
    flat = w.reshape(w.shape[0], -1) if per_channel else w.reshape(1, -1)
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
    per_channel = spec.w_granularity == "per_channel"
    if spec.w_policy == "mse":
        return _mse_clip_absmax(w, spec.w_bits, per_channel)
    flat = w.reshape(w.shape[0], -1) if per_channel else w.reshape(1, -1)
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
    per_channel = spec.w_granularity == "per_channel"
    if absmax is None:
        absmax = weight_absmax(w, spec)
    # Broadcast the per-output-channel scale back over the weight's trailing dims.
    shape = (-1,) + (1,) * (w.dim() - 1) if per_channel else (1,) * w.dim()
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
            q = _fake_quant_affine(centres.clamp(lo, hi),
                                   torch.tensor(lo), torch.tensor(hi), n_bits)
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
        raise ValueError(f"no static range for a_policy={spec.a_policy!r}")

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
    """

    def __init__(self, momentum: float = 0.99, p_low: float = 0.1, p_high: float = 99.9):
        self.momentum = momentum
        self.p_low, self.p_high = p_low, p_high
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
        qs = torch.quantile(x, torch.tensor([self.p_low / 100.0, self.p_high / 100.0],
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
# So SDPA is patched too: q, k and v are quantized from calibrated ranges like any other
# activation, and the post-softmax probabilities are quantized on a log2 grid. After this,
# every matmul in the model is quantized. What stays FP is normalizations, elementwise
# nonlinearities, pooling and residual adds, which is what every comparable paper does.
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


# Octaves of probability represented by the log grid. Attention that is uniform over Nkv
# keys sits at p = 1/Nkv, which for this backbone's widest window (Nkv=192) is 2^-7.6, so 16
# octaves reaches well past the useful mass at 2^-16 ~ 1.5e-5. Fixed rather than calibrated:
# the span of a softmax output is a property of the function, not of the data.
_PROB_LOG_OCTAVES = 16.0


class _QuantProbsLog2STE(torch.autograd.Function):
    """Fused log2 fake-quant for attention probabilities, with a straight-through gradient.

    Written as one Function purely for **memory**, for the same reason and with the same
    shape of failure as `_FakeQuantAffineSTE` above. Composed from autograd ops, the chain
    `clamp -> log2 -> neg -> clamp -> div -> round -> mul -> exp2 -> sub -> add` allocates
    eleven tensors the size of the attention matrix, and autograd keeps them until backward.
    Pillar-0's widest attention site is [4096, 6, 64, 192] -- 0.562 GiB in bf16 -- and two
    sites have that shape, so this cost ~11 GiB on top of a training step that already
    peaked at 32.9 GiB. Every training run OOMed in the first epoch on a 40 GB card, while
    evaluation was fine because it runs under `no_grad` and retains nothing.

    The arithmetic is unchanged. After one allocation for the clamp, every step is in-place
    on that buffer, which is bit-identical to the composed version for elementwise ops and
    is verified as such in the tests. `p` itself is never touched in place: `p.clamp()`
    returns a new tensor and the chain runs on that.

    Backward saves nothing, because the estimator it replaces had no mask: `p + (out -
    p).detach()` passes the gradient through unchanged everywhere, including where the
    input was clipped. That is a deliberate carry-over, not an oversight -- switching to a
    clipped mask (what `_FakeQuantAffineSTE` does) would change what the training run
    computes, and the point of this rewrite is that it does not.
    """

    @staticmethod
    def forward(ctx, p, n_bits):
        step = _PROB_LOG_OCTAVES / (2 ** n_bits - 1)
        out = p.clamp(min=1e-30)                       # the one allocation
        out.log2_().neg_().clamp_(0.0, _PROB_LOG_OCTAVES)
        out.div_(step).round_().mul_(-step).exp2_()
        return out

    @staticmethod
    def backward(ctx, g):
        return g, None


def _quantize_probs_log2(p: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Fake-quantize post-softmax attention probabilities on a log grid.

    Probabilities live in [0, 1] and are heavily skewed -- most near zero, a few near one --
    so a *uniform* grid spends nearly all its levels on empty range. Quantizing -log2(p)
    instead puts the levels where the mass is, following FQ-ViT. No calibration is needed:
    the range of a softmax output is [0, 1] by construction, which is why these sites get
    no histogram.

    The levels are spread uniformly across `_PROB_LOG_OCTAVES` rather than landing on
    integer octaves. FQ-ViT's `round(-log2(p))` is defined for 4 bits, where it happens to
    span a sensible range -- but its resolution is one octave *whatever* the bit-width, so
    adding bits only extends the range downward and never refines it. On a grid that spans
    a2 to a8 that is wrong in a way that matters: it made a8 as lossy as a4 (0.246 vs 0.252
    max relative error on a pure-attention model), and W8A8 is the near-lossless reference
    the rest of the grid is read against.
    """
    return _QuantProbsLog2STE.apply(p, n_bits)


def _attn_math(q, k, v, spec, dropout_p=0.0, scale=None):
    """SDPA on the math path, with the probabilities quantized between the two matmuls.

    Only reachable when the probabilities are being quantized; that requires seeing the
    softmax output, which the fused kernel never exposes.
    """
    scale = (q.shape[-1] ** -0.5) if scale is None else scale
    attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
    if dropout_p:
        attn = F.dropout(attn, p=dropout_p, training=True)
    return _quantize_probs_log2(attn, spec.a_bits) @ v


# Chunked attention is OPT-IN per model, never automatic. A backbone asks for it by setting
# the class attribute `RSQR_CHUNKED_ATTENTION = True` (nnFoundationViT does: its
# [1, 16, 13824, 13824] attention, x40 layers, retains ~0.7 TB through `_attn_math`). Every
# other backbone -- Pillar-0 above all, whose results are already established -- runs
# `_attn_math` exactly as before; nothing about its path depends on tensor sizes.
# Target elements per query chunk (B*H*rows*Nk). 2^26 is 256 MiB at fp32 -- the dtype the
# softmax runs in under autocast -- so a chunk's few temporaries cost ~1 GiB at peak.
_ATTN_CHUNK_ELEMS = 2 ** 26


def _attn_rows(q: torch.Tensor, k: torch.Tensor, n_bits, scale):
    """One query chunk of `_attn_math` (no dropout). Shared by forward and recompute, so the
    two cannot drift apart."""
    attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
    return _quantize_probs_log2(attn, n_bits)


class _ChunkedQuantAttn(torch.autograd.Function):
    """`_attn_math` computed over query-row chunks, keeping only q, k, v for backward.

    Exact, not an approximation: every query row's softmax runs over ALL keys inside its
    chunk, so the log2 quantizer sees the same normalized probabilities. Backward recomputes
    each chunk's probabilities and differentiates them through autograd -- the identical
    graph `_attn_math` would have stored, including the straight-through gradient of
    `_QuantProbsLog2STE` -- one chunk at a time.

    Why this is safe where `torch.utils.checkpoint` is not: `rsqr.fit` calls `backward()`
    after leaving `quantized_forward`, so re-running a *module* forward would hit unpatched
    layers. This Function never re-enters a module or the patched SDPA. Everything the
    recompute needs -- the already-fake-quantized q/k/v, `n_bits`, `scale` -- is captured at
    forward time.

    `custom_fwd`/`custom_bwd` make the recompute run under the forward's autocast state, so
    the chunk matmuls run in bf16 and the softmax in fp32 exactly as they did going forward.
    dk/dv are summed over chunks in fp32 and cast once, rather than rounding to bf16 after
    every chunk.
    """

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, n_bits, scale, rows):
        ctx.save_for_backward(q, k, v)
        ctx.n_bits, ctx.scale, ctx.rows = n_bits, scale, rows
        return torch.cat([_attn_rows(q[..., s:s + rows, :], k, n_bits, scale) @ v
                          for s in range(0, q.shape[-2], rows)], dim=-2)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, g):
        q, k, v = ctx.saved_tensors
        kd, vd = k.detach().requires_grad_(), v.detach().requires_grad_()
        dq = torch.empty_like(q)
        acc = lambda t: torch.zeros(t.shape, device=t.device,     # fp32, or wider if given
                                    dtype=torch.promote_types(t.dtype, torch.float32))
        dk, dv = acc(k), acc(v)
        for s in range(0, q.shape[-2], ctx.rows):
            qc = q[..., s:s + ctx.rows, :].detach().requires_grad_()
            with torch.enable_grad():
                out = _attn_rows(qc, kd, ctx.n_bits, ctx.scale) @ vd
                gq, gk, gv = torch.autograd.grad(out, (qc, kd, vd), g[..., s:s + ctx.rows, :])
            dq[..., s:s + ctx.rows, :] = gq
            dk += gk
            dv += gv
        need = ctx.needs_input_grad
        return (dq if need[0] else None, dk.to(k.dtype) if need[1] else None,
                dv.to(v.dtype) if need[2] else None, None, None, None)


def _wants_chunked_attention(modules: Sequence[nn.Module]) -> bool:
    """True only if some submodule declares `RSQR_CHUNKED_ATTENTION = True`."""
    return any(getattr(sub, "RSQR_CHUNKED_ATTENTION", False)
               for m in modules for sub in m.modules())


def _attn_chunked(q, k, v, spec, dropout_p=0.0, scale=None):
    """Same function as `_attn_math`, computed by `_ChunkedQuantAttn`."""
    if dropout_p:
        # Recomputing dropout needs the forward's RNG state replayed per chunk. The backbone
        # that opts in uses no attention dropout, so refuse rather than half-support it.
        raise RuntimeError("chunked quantized attention does not support dropout_p > 0")
    scale = (q.shape[-1] ** -0.5) if scale is None else scale
    rows = max(1, _ATTN_CHUNK_ELEMS // (q.shape[:-2].numel() * k.shape[-2]))
    return _ChunkedQuantAttn.apply(q, k, v, spec.a_bits, scale, rows)


# Which quantizer the post-softmax attention probabilities get. "log2" (`_quantize_probs_log2`)
# is what every run up to 2026-10-14 used and stays the default, so nothing already queued or
# finished changes. "linear" gives P the standard affine quantizer every other activation
# gets, with its range calibrated like any other activation (a `site::p` histogram) and
# clipped by the cell's own `a_policy`. Process-wide on purpose: it is set once, by
# `extract --attn-probs`, before calibration, and must not differ between calibration and
# evaluation. Read at context entry, so a forward never mixes the two.
_PROB_QUANTIZERS = ("log2", "linear")
_PROB_QUANTIZER = "log2"


def set_attention_prob_quantizer(mode: str) -> None:
    global _PROB_QUANTIZER
    if mode not in _PROB_QUANTIZERS:
        raise ValueError(f"attention prob quantizer must be one of {_PROB_QUANTIZERS}, "
                         f"got {mode!r}")
    _PROB_QUANTIZER = mode


def attention_prob_quantizer() -> str:
    return _PROB_QUANTIZER


def _attn_math_linear(q, k, v, lo, hi, n_bits, dropout_p=0.0, scale=None):
    """`_attn_math` with P on the standard affine grid [lo, hi] instead of the log2 one."""
    scale = (q.shape[-1] ** -0.5) if scale is None else scale
    attn = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
    if dropout_p:
        attn = F.dropout(attn, p=dropout_p, training=True)
    lo_t = torch.as_tensor(lo, dtype=attn.dtype, device=attn.device)
    hi_t = torch.as_tensor(hi, dtype=attn.dtype, device=attn.device)
    return _fake_quant_affine(attn, lo_t, hi_t, n_bits) @ v


@contextmanager
def _quantized_attention(modules: Sequence[nn.Module], spec: QuantSpec,
                         calibration: Optional[Calibration],
                         observers: Optional[Dict] = None,
                         update_observers: bool = False):
    """Patch `F.scaled_dot_product_attention` so both attention matmuls are quantized."""
    seeding = observers is not None and update_observers
    if spec.a_bits is None and not seeding:
        yield                                # weight-only / fp cells leave attention alone
        return

    counter = _SdpaCounter()
    attn_impl = _attn_chunked if _wants_chunked_attention(modules) else _attn_math
    linear_probs = _PROB_QUANTIZER == "linear" and spec.a_bits is not None and not seeding
    if linear_probs and attn_impl is not _attn_math:
        raise NotImplementedError("linear attention-prob quantization is built for the "
                                  "math path only, not the chunked one")
    if linear_probs and observers is not None:
        raise NotImplementedError("linear attention-prob quantization takes its range from "
                                  "calibration; there are no P observers (training path)")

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
        qs, n_ready = [], 0
        for t, part in ((q, "q"), (k, "k"), (v, "v")):
            key = f"{site}::{part}"
            lo = hi = None
            if observers is not None:
                # Attention sites only exist once a forward has run, so `attach_observers`
                # -- which enumerates named_modules() -- cannot have created them. Without
                # this, training silently ran attention in FP while evaluation quantized
                # it: precisely the train/eval mismatch this scope exists to remove. New
                # observers inherit the parameters of the ones already attached.
                obs = observers.get(key)
                if obs is None and update_observers:
                    proto = next((o for o in observers.values()), None)
                    obs = observers[key] = (
                        EMAPercentileObserver(proto.momentum, proto.p_low, proto.p_high)
                        if proto is not None else EMAPercentileObserver())
                if obs is not None:
                    if update_observers:
                        obs.observe(t)
                    if obs.ready:
                        lo, hi = obs.lo, obs.hi
            if lo is None and calibration is not None and key in calibration.hists:
                lo, hi = calibration.hists[key].range_for(spec)
            if spec.a_bits is None or lo is None:
                qs.append(t)
                continue
            qs.append(_fake_quant_affine(
                t, torch.as_tensor(lo, dtype=t.dtype, device=t.device),
                torch.as_tensor(hi, dtype=t.dtype, device=t.device), spec.a_bits))
            n_ready += 1

        if n_ready < 3:
            # A site is quantized wholly or not at all. Half-quantizing it -- q and k on a
            # grid, v in full precision -- is a configuration nothing would ever deploy,
            # and it would silently misreport what the cell measured. Two ways to get here
            # are legitimate: the observer seeding pass, which is FP by design, and an
            # a_bits=None cell. Anything else means calibration missed a live site.
            if not seeding and spec.a_bits is not None:
                raise RuntimeError(
                    f"attention site {site!r} ran with no calibrated range. The graph has "
                    f"changed since calibration, or calibration did not exercise it.")
            return _SDPA_REAL(q, k, v, dropout_p=dropout_p, scale=scale)
        if linear_probs:
            key = f"{site}::p"
            if calibration is None or key not in calibration.hists:
                raise RuntimeError(f"attention site {site!r} has no calibrated P range; "
                                   f"calibrate with the linear prob quantizer selected")
            plo, phi = calibration.hists[key].range_for(spec)
            return _attn_math_linear(qs[0], qs[1], qs[2], plo, phi, spec.a_bits,
                                     dropout_p=dropout_p, scale=scale)
        return attn_impl(qs[0], qs[1], qs[2], spec, dropout_p=dropout_p, scale=scale)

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
    """Record q/k/v histograms at every SDPA site, under the real fused kernel.

    Probabilities are deliberately not recorded: their range is [0, 1] by construction and
    the log2 quantizer needs no data. So calibration never has to leave the fused path.
    """
    counter = _SdpaCounter()
    record_p = _PROB_QUANTIZER == "linear"

    def spy(q, k, v, *a, **kw):
        site = counter.site(q, k)
        for t, part in ((q, "q"), (k, "k"), (v, "v")):
            calib.hists.setdefault(f"{site}::{part}", ActHistogram()).update(t)
        if record_p:
            # The linear quantizer needs P's range, which the fused kernel never exposes:
            # recompute it exactly as `_attn_math_linear` will (no dropout: eval).
            scale = kw.get("scale")
            scale = (q.shape[-1] ** -0.5) if scale is None else scale
            p = torch.softmax((q @ k.transpose(-2, -1)) * scale, dim=-1)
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
    `calibration` (static PTQ), then the tensor itself when `spec.a_policy == "dynamic"`.
    A layer whose range is unavailable from the requested source is left with FP
    activations rather than silently falling back to a different policy — a silent
    fallback would mean the reported scheme is not the scheme that ran.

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
            if spec.a_bits is not None and spec.a_policy != "dynamic":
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
                        if sp.a_policy == "dynamic":
                            xq = _fake_quant_affine(x, x.detach().min(), x.detach().max(),
                                                    sp.a_bits)
                        elif lo is not None:
                            lo_t = torch.as_tensor(lo, dtype=x.dtype, device=x.device)
                            hi_t = torch.as_tensor(hi, dtype=x.dtype, device=x.device)
                            # No outer clamp: the fused quantizer clips internally and
                            # needs the RAW input to know which elements were clipped —
                            # pre-clamping would make its straight-through mask all-true
                            # and leak gradient to saturated activations.
                            xq = _fake_quant_affine(x, lo_t, hi_t, sp.a_bits)
                        elif not (observers is not None and update_observers):
                            # Reached only if this layer actually runs. Registration alone
                            # is not enough to demand a range: models routinely contain
                            # layers that never execute on a given forward path (CT-CLIP's
                            # image tower skips its decoder entirely). Failing here rather
                            # than at patch time keeps unused layers harmless while still
                            # refusing to silently run a *live* layer in FP, which would
                            # make the reported scheme differ from the scheme that ran.
                            raise RuntimeError(
                                f"layer {nm!r} ran with no calibrated activation range for "
                                f"a_policy={sp.a_policy!r}. Calibrate on data that "
                                f"exercises this layer, or use a_policy='dynamic'.")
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

    try:
        # Attention matmuls: patched for the duration of the context, so every matmul in
        # the model is quantized rather than only those owned by a Linear/Conv module.
        with _quantized_attention(modules, base_spec, calibration, observers,
                                  update_observers):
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
# failure as the clipped `C` grid that job 8843 caught, and as the dynamic-minmax baseline
# before it. The low end matters most at a3/a2, where the useful clip is tighter still.
# The a2 extension (85 down to 50) was forced by the STL-10 low-bit grid: at w4a2/w2a4/w2a2
# the winner was percentile(90.0) -- then the tightest rung -- for 8 of 32 cells across both
# backbones, i.e. the same edge-of-grid failure this list was widened to fix, one bit-width
# further down. The stored search curves show why 90 was not enough: ViT s_w28a48::w2a2 was
# still gaining +0.026 cosine over the last step (95:0.278 -> 90:0.304), so the optimum was
# well below the floor. percentile(50) is the hard floor and clips to the interquartile
# range -- past that the "clip" is discarding the bulk, not the tail.
#
# Note the LOOSEST-end warnings are benign and no upward extension is wanted: min-max IS the
# p->100 limit, it is already on the grid, and it loses wherever 99.999 wins.
DEFAULT_A_POLICIES: Tuple[Tuple[str, float], ...] = (
    ("minmax", 0.0), ("mse", 0.0),
    ("percentile", 99.999), ("percentile", 99.99), ("percentile", 99.9),
    ("percentile", 99.5), ("percentile", 99.0), ("percentile", 98.0),
    ("percentile", 95.0), ("percentile", 90.0), ("percentile", 85.0),
    ("percentile", 80.0), ("percentile", 70.0), ("percentile", 60.0),
    ("percentile", 50.0),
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
                    a_policies=DEFAULT_A_POLICIES, w_policies=DEFAULT_W_POLICIES,
                    w_granularity: str = "per_channel") -> List[QuantSpec]:
    """The policy grid searched for one bit-config.

    Collapses to a single candidate when a side is full precision — there is no clipping
    rule to choose for a tensor that is not being quantized.
    """
    specs = []
    for w_policy in (w_policies if w_bits is not None else ("minmax",)):
        for a_policy, pct in (a_policies if a_bits is not None else (("minmax", 0.0),)):
            specs.append(QuantSpec(w_bits=w_bits, a_bits=a_bits,
                                   w_granularity=w_granularity, w_policy=w_policy,
                                   a_policy=a_policy, a_percentile=pct if pct else 99.9))
    return specs


@torch.no_grad()
def select_policy(model: nn.Module, loader, calib: Calibration,
                  w_bits: Optional[int], a_bits: Optional[int],
                  a_policies=DEFAULT_A_POLICIES, w_policies=DEFAULT_W_POLICIES,
                  w_granularity: str = "per_channel",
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
    specs = candidate_specs(w_bits, a_bits, a_policies, w_policies, w_granularity)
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
                  f"probably above it (or min-max, which is already offered).")
    return results[0]["spec"], results


# ---------------------------------------------------------------------------
# BatchNorm recalibration (evaluation time)
# ---------------------------------------------------------------------------

def bn_modules(model: nn.Module) -> Dict[str, nn.Module]:
    return {n: m for n, m in model.named_modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)}


@torch.no_grad()
def collect_bn_stats(model: nn.Module, loader, spec: Optional["QuantSpec"] = None,
                     calibration: Optional["Calibration"] = None,
                     device=None, n_batches: int = -1) -> Dict[str, Tuple]:
    """Re-estimate BatchNorm running statistics on `loader`, under `spec` if given.

    Quantizing the conv that feeds a BatchNorm shifts that conv's output mean and variance,
    and frozen running statistics cannot absorb the shift. Real PTQ practice recalibrates
    (or folds) BN for exactly this reason, so omitting it would leave the baseline weaker
    than an honest one — the failure this project already made once with the PTQ scheme.

    Statistics are accumulated as per-channel sum / sum-of-squares / count over the whole
    calibration set, NOT by running the layers in train mode. That matters at batch size 1:
    PyTorch's running_var is an average of per-batch variances, so with N=1 the
    between-sample variance of the channel means never enters the estimate and the result is
    systematically too small. Accumulating raw moments gives the true population variance
    and is **batch-size independent** — N=1 and N=32 produce the same answer.
    """
    bns = bn_modules(model)
    if not bns:
        return {}

    # Force eval for the collection pass and restore afterwards. In train mode a BatchNorm
    # updates its own running statistics from every forward, so collecting under train()
    # would silently overwrite the pretrained values we are trying to measure against --
    # and no later restore could recover them, because the damage happens here rather than
    # at application time. The caller already sets eval; this makes it not matter.
    was_training = {n: m.training for n, m in bns.items()}
    for m in bns.values():
        m.eval()

    acc: Dict[str, list] = {}
    handles = []

    def make(name):
        def hook(_mod, inputs):
            if not inputs:
                return
            x = inputs[0].detach().float()
            dims = [0] + list(range(2, x.dim()))          # keep the channel axis
            s, ss = x.sum(dims), (x * x).sum(dims)
            c = x.numel() // x.shape[1]
            if name not in acc:
                acc[name] = [s, ss, c]
            else:
                acc[name][0] += s
                acc[name][1] += ss
                acc[name][2] += c
        return hook

    for name, mod in bns.items():
        handles.append(mod.register_forward_pre_hook(make(name)))

    quantized = spec is not None and (spec.w_bits is not None or spec.a_bits is not None)
    try:
        for i, batch in enumerate(loader):
            if n_batches > 0 and i >= n_batches:
                break
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            if device is not None:
                x = x.to(device)
            if quantized:
                with quantized_forward([model], spec, calibration):
                    model(x)
            else:
                model(x)
    finally:
        for h in handles:
            h.remove()
        for n, m in bns.items():
            m.train(was_training[n])

    out = {}
    for name, (s, ss, c) in acc.items():
        mean = s / c
        var = (ss / c - mean * mean).clamp(min=0.0)
        out[name] = (mean.cpu(), var.cpu())
    return out


@contextmanager
def bn_stats(model: nn.Module, stats: Optional[Dict[str, Tuple]]):
    """Temporarily install recalibrated BatchNorm statistics, restoring on exit.

    A context manager rather than an in-place edit so one model can be evaluated under many
    per-config statistics without the previous config leaking into the next.
    """
    if not stats:
        yield
        return
    saved = {}
    mods = dict(model.named_modules())
    for name, (mean, var) in stats.items():
        m = mods.get(name)
        if m is None or m.running_mean is None:
            continue
        saved[name] = (m.running_mean.clone(), m.running_var.clone())
        m.running_mean.copy_(mean.to(m.running_mean.device))
        m.running_var.copy_(var.to(m.running_var.device))
    try:
        yield
    finally:
        for name, (mean, var) in saved.items():
            mods[name].running_mean.copy_(mean)
            mods[name].running_var.copy_(var)


def attach_observers(model: nn.Module, momentum: float = 0.99,
                     p_low: float = 0.1, p_high: float = 99.9
                     ) -> Dict[str, EMAPercentileObserver]:
    """One observer per quantizable layer, keyed the same way calibration is."""
    return {name: EMAPercentileObserver(momentum, p_low, p_high)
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
# channel's scale, leaving the rounding pattern untouched (measured: 8e-08 relative). Under
# per-tensor weights it would NOT be free (1.4e-01), so this is safe only while
# w_granularity stays per_channel.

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



"""Several GPUs of one node computing one batch together (METHOD §3, "Several GPUs").

Everything here is inactive unless `torch.distributed` is initialised with more than one
process: `enabled()` is False and no caller changes behaviour. A single-process run (every
Merlin run) never reaches any collective below.

The contract: G processes ("ranks"), each holding B/G scans of a batch of B, compute what one
process computes with the whole batch. Each piece below states what it reproduces:

    sync_batch_norm      BatchNorm in training mode over the whole batch (statistics and
                         gradients through them), one running-statistics update
    stride_subsample     the element subsample an observer takes of the whole batch
    reduce_grads         the batch-mean gradient
    share                values computed once (on one rank) and used by all
    gather_rows          the rows every rank produced, in rank order
    check_identical      the guard: every rank holds the same state

Ranks are assumed to run the same code on identically shaped inputs in the same order, so
every rank reaches every collective in the same sequence; the collectives that would
silently misbehave otherwise check it (equal sizes) and raise.
"""

import hashlib
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F


def enabled() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def world() -> int:
    return dist.get_world_size() if enabled() else 1


def rank() -> int:
    return dist.get_rank() if enabled() else 0


def is_main() -> bool:
    return rank() == 0


def _comm_device() -> torch.device:
    """Where collective tensors must live: CUDA for NCCL, CPU for gloo."""
    if dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _group():
    return dist.distributed_c10d._get_default_group()


# ── BatchNorm over the whole batch ────────────────────────────────────────

class _SumAllReduce(torch.autograd.Function):
    """all_reduce(SUM) with its gradient: d/dx_r of a value every rank uses is the sum of
    the gradients every rank received, i.e. all_reduce(SUM) again."""

    @staticmethod
    def forward(ctx, x):
        x = x.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, g):
        g = g.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(g)
        return g


def _reference_sync_batch_norm(x, weight, bias, running_mean, running_var, eps, momentum):
    """The batch-wide BatchNorm written in plain autograd ops (fp32 sums of x and x^2,
    combined across ranks). Used on CPU, where torch's SyncBatchNorm kernel does not run; it
    is also the reference the GPU kernel is checked against (`dist_check`)."""
    c = x.shape[1]
    dims = [0] + list(range(2, x.dim()))
    shape = (1, c) + (1,) * (x.dim() - 2)
    xf = x.float()
    cnt = torch.full((1,), float(xf.numel() // c), dtype=xf.dtype, device=xf.device)
    tot = _SumAllReduce.apply(torch.cat([xf.sum(dims), cnt]))      # two passes: mean first,
    n = tot[-1]                                                     # then squared deviations
    mean = tot[:c] / n
    dev = xf - mean.view(shape)
    var = _SumAllReduce.apply((dev * dev).sum(dims)) / n
    with torch.no_grad():
        running_mean.mul_(1 - momentum).add_(mean.detach() * momentum)
        running_var.mul_(1 - momentum).add_(var.detach() * (n / (n - 1)) * momentum)
    y = dev * torch.rsqrt(var.view(shape) + eps)
    if weight is not None:
        y = y * weight.view(shape) + bias.view(shape)
    return y.to(x.dtype)


def sync_batch_norm(x, weight, bias, running_mean, running_var, eps, momentum):
    """F.batch_norm(training=True) over the whole batch spread across the ranks: normalise
    with the batch's mean and (biased) variance, gradients through both, and update
    running_mean / running_var once with the unbiased variance, as F.batch_norm does.
    CUDA: torch's own SyncBatchNorm kernel; CPU: the reference above."""
    if x.is_cuda:
        from torch.nn.modules._functions import SyncBatchNorm
        return SyncBatchNorm.apply(x, weight, bias, running_mean, running_var, eps,
                                   momentum, _group(), world())
    return _reference_sync_batch_norm(x, weight, bias, running_mean, running_var, eps,
                                      momentum)


# ── observers: the whole batch's element subsample ────────────────────────

def _check_equal_sizes(n: int, what: str) -> None:
    sizes = torch.tensor([n], dtype=torch.int64, device=_comm_device())
    got = [torch.empty_like(sizes) for _ in range(world())]
    dist.all_gather(got, sizes)
    vals = [int(t.item()) for t in got]
    if len(set(vals)) != 1:
        raise RuntimeError(f"[rsqr.dist] {what}: ranks hold different sizes {vals}; the "
                           f"batch-wide computation needs the same per-rank batch shape")


def stride_subsample(x: torch.Tensor, cap: int) -> torch.Tensor:
    """`x` is this rank's flattened slice of a tensor whose whole-batch flattening is the
    ranks' slices concatenated in rank order (batch-major flattening, equal slices). Returns,
    on every rank, exactly what one process holding the whole tensor computes as

        xg = whole.flatten(); xg[::(xg.numel() // cap) + 1] if xg.numel() > cap else xg

    (rsqr.ptq's observer subsample), gathered in rank order."""
    n = x.numel()
    _check_equal_sizes(n, "observer input")
    g, r = world(), rank()
    total = n * g
    stride = total // cap + 1 if total > cap else 1

    def first(rr):            # first global index on the stride grid in rank rr's slice
        return -(-rr * n // stride) * stride

    lens = [max(0, -(-(min((rr + 1) * n, total) - first(rr)) // stride)) for rr in range(g)]
    local = x[first(r) - r * n::stride]
    if local.numel() != lens[r]:
        raise RuntimeError(f"[rsqr.dist] subsample length {local.numel()} != {lens[r]}")
    m = max(lens)
    dev = _comm_device()
    buf = torch.zeros(m, dtype=x.dtype, device=dev)
    buf[:lens[r]] = local.to(dev)
    out = [torch.empty_like(buf) for _ in range(g)]
    dist.all_gather(out, buf)
    return torch.cat([o[:k] for o, k in zip(out, lens)]).to(x.device)


# ── gradients, shared values, gathered rows ──────────────────────────────

def reduce_grads(params: Sequence[torch.Tensor]) -> None:
    """Every parameter's .grad becomes the mean over ranks (one flat all_reduce per dtype,
    in parameter order). With each rank's loss the mean over its own B/G scans, this is the
    gradient of the whole batch's mean loss. A parameter must have a gradient on every rank
    or on none (the same graph everywhere); that is checked."""
    with_grad = [p for p in params if p.grad is not None]
    _check_equal_sizes(len(with_grad), "parameters with a gradient")
    by_dtype: Dict[torch.dtype, List[torch.Tensor]] = {}
    for p in with_grad:
        by_dtype.setdefault(p.grad.dtype, []).append(p)
    for dt, ps in by_dtype.items():
        flat = torch.cat([p.grad.reshape(-1) for p in ps]).to(_comm_device())
        dist.all_reduce(flat)
        flat.div_(world())
        off = 0
        for p in ps:
            k = p.grad.numel()
            p.grad.copy_(flat[off:off + k].view_as(p.grad))
            off += k


def mean_scalar(v: float) -> float:
    """Mean of a Python float over the ranks."""
    t = torch.tensor([float(v)], dtype=torch.float64, device=_comm_device())
    dist.all_reduce(t)
    return float(t.item()) / world()


def broadcast_object(obj):
    """Rank 0's `obj` on every rank."""
    box = [obj if is_main() else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def share(fns: Sequence[Callable[[], torch.Tensor]], shapes: Sequence[torch.Size],
          dtype: torch.dtype, device: torch.device) -> List[torch.Tensor]:
    """Compute fns[i]() on rank i % G only, and return every result on every rank (exact
    copies: one all_reduce(SUM) of a buffer holding each value at its owner and zeros
    elsewhere, and x + 0 = x). Each fns[i]() must return a tensor of shapes[i]."""
    sizes = [int(torch.Size(s).numel()) for s in shapes]
    buf = torch.zeros(sum(sizes), dtype=dtype, device=_comm_device())
    off, g, r = 0, world(), rank()
    for i, (fn, k) in enumerate(zip(fns, sizes)):
        if i % g == r:
            v = fn()
            if tuple(v.shape) != tuple(shapes[i]):
                raise RuntimeError(f"[rsqr.dist] share: item {i} has shape {tuple(v.shape)}, "
                                   f"declared {tuple(shapes[i])}")
            buf[off:off + k] = v.reshape(-1).to(buf.device, dtype)
        off += k
    dist.all_reduce(buf)
    out, off = [], 0
    for s, k in zip(shapes, sizes):
        out.append(buf[off:off + k].view(s).to(device))
        off += k
    return out


def gather_rows(t: torch.Tensor) -> List[torch.Tensor]:
    """Each rank's [n_r, ...] tensor (n_r may differ by rank), on every rank, in rank order,
    on t's device."""
    dev = _comm_device()
    n = torch.tensor([t.shape[0]], dtype=torch.int64, device=dev)
    ns = [torch.empty_like(n) for _ in range(world())]
    dist.all_gather(ns, n)
    ns = [int(v.item()) for v in ns]
    m = max(ns)
    buf = torch.zeros((m,) + tuple(t.shape[1:]), dtype=t.dtype, device=dev)
    buf[:t.shape[0]] = t.to(dev)
    out = [torch.empty_like(buf) for _ in ns]
    dist.all_gather(out, buf)
    return [o[:k].to(t.device) for o, k in zip(out, ns)]


# ── the guard: every rank holds the same state ───────────────────────────

def fingerprint(model: torch.nn.Module, observers: Optional[Dict] = None) -> torch.Tensor:
    """A cheap per-step summary of `model`'s state: per parameter and buffer, the float64 sum
    and the float64 sum of absolute values; then every observer's (lo, hi). Identical
    tensors give identical sums (the reduction is deterministic for a given shape), so a
    rank whose weights, BN statistics or ranges differ shows up here."""
    vals = []
    with torch.no_grad():
        for _, t in list(model.named_parameters()) + list(model.named_buffers()):
            if t.is_floating_point():
                d = t.detach().double()
                vals += [d.sum(), d.abs().sum()]
    dev = vals[0].device if vals else torch.device("cpu")
    v = torch.stack(vals) if vals else torch.zeros(0, dtype=torch.float64, device=dev)
    if observers:
        obs = [float(x) for k in sorted(observers) for x in
               ((observers[k].lo, observers[k].hi) if observers[k].ready else (0.0, 0.0))]
        v = torch.cat([v, torch.tensor(obs, dtype=torch.float64, device=dev)])
    return v


def full_digest(model: torch.nn.Module, observers: Optional[Dict] = None) -> str:
    """sha256 over every parameter's and buffer's bytes (in state_dict order) and every
    observer's (lo, hi) repr: the exact state, for the end-of-round comparison."""
    h = hashlib.sha256()
    for k, t in model.state_dict().items():
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                 if t.numel() else b"")
    for k in sorted(observers or {}):
        o = observers[k]
        h.update(f"{k}|{o.lo!r}|{o.hi!r}".encode())
    return h.hexdigest()


def check_identical(value, what: str) -> None:
    """Raise unless every rank holds exactly the same `value` (a tensor, compared bitwise,
    or a string)."""
    if isinstance(value, str):
        got = [None] * world()
        dist.all_gather_object(got, value)
        bad = [i for i, v in enumerate(got) if v != got[0]]
    else:
        t = value.detach().to(_comm_device())
        _check_equal_sizes(t.numel(), what)
        got = [torch.empty_like(t) for _ in range(world())]
        dist.all_gather(got, t)
        bad = [i for i, v in enumerate(got) if not torch.equal(v, got[0])]
    if bad:
        raise RuntimeError(f"[rsqr.dist] ranks {bad} differ from rank 0 in {what}: the ranks "
                           f"no longer compute one batch together; stopping")

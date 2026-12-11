"""
RSQR training loop: fit a quantization-robust student from a trained model.

Public entry point is `fit(...)`. See the package README for the full contract; in
short: you pass a model whose forward returns a [B, D] feature tensor, plus a standard
torch Dataset whose items are (input, ...). RSQR returns a copy of the model fine-tuned
to reproduce those features under randomly sampled weight/activation bit-widths.
"""

import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, default_collate

from . import dist as _dist
from ._provenance import provenance
from .private_bn import Cell, PrivateBN, add_private_bn
from .ptq import QuantSpec, attach_observers
from .ptq import quantized_forward as _static_quantized_forward

# Hardcoded defaults (not part of the public surface — see README).
_SEED = 42
_NUM_WORKERS = 4
# Seconds the main process waits for the next batch from a dataloader worker before raising
# instead of waiting forever. Workers are fork()ed from a process that already runs CUDA and
# pin-memory threads, so a worker can in principle deadlock on a lock it inherited held; on
# Gefion, with no wall-time limit, that would leave a job hung silently until --time. The
# slowest legitimate Pillar-0 batch is about a minute (~30 s of `_io.with_retry` backoff plus
# 15-35 s of preprocessing under contention; first batch at 48 workers 32.5 s on Gefion),
# so 600 s fires only on a real hang. Shared with rsqr_eval.extract.
LOADER_TIMEOUT = 600.0
_OBS_INIT_BATCHES = 32   # batches used to seed the observers before epoch 1
# Activation-range drift relative to the FP-seeded value. A healthy run barely moves:
# Pillar-0 sits at 1.0x for 20 epochs, STL-10 ViT 1.02-1.09 over 50. A runaway blows
# straight through both thresholds -- Merlin crossed 10x inside 100 optimizer steps and
# reached 1e13x by step 150 -- so these separate the two cleanly and are not near anything
# a working run does.
_OBS_DRIFT_WARN = 10.0
_OBS_DRIFT_ABORT = 100.0


def _pbar(iterable, **kwargs):
    """tqdm when available, throttled when the output is not a terminal.

    Interactive use is unchanged. When stderr is redirected (a Slurm log), tqdm's
    0.1s default refresh writes one chunk per update — 98% of a real 10-epoch CT run's
    log, ~24k chunks against 42 real lines. There we refresh at most once every
    RSQR_PROGRESS_INTERVAL seconds (default 300; set 0 to drop bars entirely), which
    keeps a long job observably alive without burying the epoch lines that matter.
    """
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    if not sys.stderr.isatty():
        try:
            interval = float(os.environ.get("RSQR_PROGRESS_INTERVAL", "300"))
        except ValueError:
            interval = 300.0
        if interval <= 0:
            return iterable
        # miniters=0 keeps time, not iteration count, as the sole refresh trigger.
        kwargs.update(mininterval=interval, miniters=0)
    return tqdm(iterable, **kwargs)


def _cosine_loss(z_student: torch.Tensor, z_teacher: torch.Tensor) -> torch.Tensor:
    return 1 - F.cosine_similarity(z_student, z_teacher.detach()).mean()


def _freeze_bn(model: nn.Module) -> int:
    """Put every BatchNorm layer in eval mode with frozen affine params.

    QIT interleaves FP and quantized passes, which corrupts BN running stats; freezing
    prevents that and removes any need for post-hoc recalibration. Must be re-applied
    after each .train() call, which recursively re-enables update mode. Returns the
    number of BN layers frozen (0 for LayerNorm models — a silent no-op).
    """
    count = 0
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
            m.weight.requires_grad_(False)
            m.bias.requires_grad_(False)
            count += 1
    return count


def _active_stochastic_layers(model: nn.Module) -> List[str]:
    """Modules that would make the student's train-mode forward random.

    RSQR trains in train() mode against an eval-mode teacher cache, so an active dropout
    or stochastic-depth layer would change the function being matched, step by step.
    None is active on any backbone in scope (Pillar-0's `drop_path_rate` never reaches its
    blocks), and this keeps a config or library change from switching one on silently.
    Covers torch dropout, timm `DropPath`, torchvision `StochasticDepth`, and a float
    `attn_drop` handed to SDPA as `dropout_p` (Pillar-0's attention, which applies it even
    in eval).
    """
    found = []
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.dropout._DropoutNd):
            if m.p > 0:
                found.append(name)
        elif type(m).__name__ in ("DropPath", "StochasticDepth"):
            p = getattr(m, "drop_prob", getattr(m, "p", None))
            if p is None or p > 0:
                found.append(name)
        elif isinstance(getattr(m, "attn_drop", None), float) and m.attn_drop > 0:
            found.append(name)
    return found


# ── bit-width sampler ──────────────────────────────────────────────────────────

class BitWidthSampler:
    """I.i.d. uniform sampler over the full (w_bits, a_bits) Cartesian grid.

    Each draw is one cell chosen uniformly at random, independent of earlier draws, from
    Python's unseeded `random`. The archive drew without replacement (every cell once
    per round of len(configs)); both have the same expected objective, only the variance
    differs, and i.i.d. is the simpler one to state. `configs` returns all pairs in fixed
    order — used to drive deterministic validation.
    """

    def __init__(self, w_bits_range: Tuple[int, int], a_bits_range: Tuple[int, int]):
        self._all: List[Tuple[int, int]] = list(product(
            range(w_bits_range[0], w_bits_range[1] + 1),
            range(a_bits_range[0], a_bits_range[1] + 1),
        ))

    def sample(self) -> Tuple[int, int]:
        return random.choice(self._all)

    @property
    def configs(self) -> List[Tuple[int, int]]:
        return list(self._all)


class _SharedDraw:
    """Several GPUs (METHOD §3): the cell is drawn on rank 0 only and every rank uses that
    draw. The other ranks never call the wrapped sampler, so a counting wrapper underneath
    counts each step once (on rank 0)."""

    def __init__(self, base):
        self.base = base

    def sample(self) -> Tuple[int, int]:
        c = self.base.sample() if _dist.is_main() else None
        return tuple(_dist.broadcast_object(c))

    @property
    def configs(self) -> List[Tuple[int, int]]:
        return self.base.configs


def _rank_slice(items, global_batch: int, per_rank: int):
    """Several GPUs: this rank's items of a list laid out as consecutive batches of
    `global_batch` (batch k = items[k*global_batch:(k+1)*global_batch]); rank r gets the r-th
    slice of `per_rank` of every batch. The list must hold whole batches."""
    items = list(items)
    if len(items) % global_batch:
        raise ValueError(f"{len(items)} items do not form whole batches of {global_batch}")
    r = _dist.rank()
    return [items[k + r * per_rank + j] for k in range(0, len(items), global_batch)
            for j in range(per_rank)]


# ── dataset wrappers ───────────────────────────────────────────────────────────

class _Inputs(Dataset):
    """Yields (model_input,) for a list of base-dataset indices, in fixed order.

    Used for the teacher-feature caching pass. Only the first element of each base
    item is kept — labels/metadata are ignored.
    """
    def __init__(self, base: Dataset, indices):
        self.base = base
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return (self.base[self.indices[i]][0],)


class _Aligned(Dataset):
    """Yields (model_input, cache_pos) so each item carries the row of the teacher
    cache it should be matched against, surviving DataLoader shuffling."""
    def __init__(self, base: Dataset, subset_idx, positions):
        self.base = base
        self.subset_idx = subset_idx
        self.positions = positions

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        pos = int(self.positions[i])
        return self.base[self.subset_idx[pos]][0], pos


def _make_collate(user_collate: Optional[Callable]):
    """Wrap an (input, pos) batch: batch the inputs (via the user's collate_fn if
    given, else default_collate) and stack the positions into a long tensor."""
    def collate(items):
        xs = [it[0] for it in items]
        pos = torch.tensor([it[1] for it in items], dtype=torch.long)
        batched = user_collate(xs) if user_collate is not None else default_collate(xs)
        return batched, pos
    return collate


def _inputs_collate(user_collate: Optional[Callable]):
    def collate(items):
        xs = [it[0] for it in items]
        return (user_collate(xs) if user_collate is not None else default_collate(xs),)
    return collate


# ── feature caching ────────────────────────────────────────────────────────────

@torch.no_grad()
def _cache_teacher_features(teacher, loader, device, use_amp) -> torch.Tensor:
    teacher.eval()
    feats = []
    for (x,) in _pbar(loader, desc="caching teacher features", leave=False):
        x = x.to(device)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feats.append(teacher(x).cpu().float())
        else:
            feats.append(teacher(x).cpu())
    return torch.cat(feats)  # [N, D], row k == subset position k (loader is unshuffled)


def _cache_teacher_features_split(teacher, dataset, subset_idx, batch_size, collate_fn,
                                  loader_kw, device, use_amp) -> torch.Tensor:
    """Several GPUs: rank r computes rows r, r+G, r+2G, ... of the cache (each scan's
    features are computed alone, as on one GPU at batch 1), then every rank assembles all
    rows in subset order."""
    g, r, n = _dist.world(), _dist.rank(), len(subset_idx)
    mine = DataLoader(_Inputs(dataset, [subset_idx[i] for i in range(r, n, g)]),
                      batch_size=batch_size, shuffle=False,
                      collate_fn=_inputs_collate(collate_fn), **loader_kw)
    part = _cache_teacher_features(teacher, mine, device, use_amp)
    parts = _dist.gather_rows(part.to(device))
    full = torch.empty((n,) + tuple(part.shape[1:]), dtype=part.dtype)
    for rr, p in enumerate(parts):
        full[rr::g] = p.cpu()
    return full


# ── train / val steps ──────────────────────────────────────────────────────────

@contextmanager
def _in_cell(cell, inner):
    """`inner` with `Cell.now` = cell, so private BNs use that cell's statistics."""
    prev, Cell.now = Cell.now, cell
    try:
        with inner:
            yield
    finally:
        Cell.now = prev


def _quant_ctx(student, w_bits, a_bits, observers, update_observers,
               exempt=(), exempt_bits=8, w_policy="minmax"):
    """Quantized-forward context for the training quantizer.

    Activation ranges come from the EMA-percentile observers, which is what the
    evaluation-time static quantizer will also see. Weights are clipped by `w_policy`
    (minmax, or mse: searched again on every entry, without gradient through the clip).
    Private BNs, if any, are told which cell is running.
    """
    spec = QuantSpec(w_bits=w_bits, a_bits=a_bits, w_policy=w_policy,
                     a_policy="percentile")
    return _in_cell((w_bits, a_bits), _static_quantized_forward(
        [student], spec, calibration=None, observers=observers,
        update_observers=update_observers, exempt=exempt, exempt_bits=exempt_bits))


@torch.no_grad()
def _init_observers(student, loader, observers, device, use_amp, n_batches,
                    exempt=(), exempt_bits=8):
    """Seed the EMA observers before training, so epoch 1 does not quantize against an
    arbitrary initial range. Observed at full precision — the ranges describe the
    activations themselves, not any particular bit-width.
    """
    student.eval()
    for i, (x, _pos) in enumerate(loader):
        if i >= n_batches:
            break
        x = x.to(device)
        spec = QuantSpec(w_bits=None, a_bits=None)
        ctx = _static_quantized_forward([student], spec, calibration=None,
                                        observers=observers, update_observers=True,
                                        exempt=exempt, exempt_bits=exempt_bits)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), ctx:
                student(x)
        else:
            with ctx:
                student(x)
    ready = sum(1 for o in observers.values() if o.ready)
    print(f"[rsqr] observers seeded on {min(n_batches, i + 1)} batches "
          f"({ready}/{len(observers)} layers)")


def _train_epoch(student, loader, optimizer, sampler, teacher_cache,
                 device, use_amp, observers, exempt=(), exempt_bits=8,
                 accum_steps=1, on_step=None, w_policy="minmax"):
    """One epoch. `accum_steps` micro-batches are accumulated into each optimizer step.

    A fresh (w, a) config is drawn per *micro*-batch, not per update. That is the point of
    the knob: RSQR's objective is an expectation over data *and* over the bit grid, and at
    accum_steps=1 each update follows a single cell of that grid, so consecutive steps chase
    objectives that genuinely conflict (the w4a4 gradient against the w8a8 one) instead of
    their average. Accumulating over a fresh draw per micro-batch makes the applied gradient
    an unbiased estimate of the expectation itself.

    The returned loss stays the plain mean over micro-batches, so it is comparable across
    accum_steps settings; only the scaling applied to `backward()` changes.

    `on_step`, if given, is called after every optimizer step (gradients already zeroed).
    It is the attachment point for the private `_probe` hook of `fit`.
    """
    student.train()
    _freeze_bn(student)
    n_batches = len(loader)
    total, n = 0.0, 0
    optimizer.zero_grad()
    for i, (x, pos) in enumerate(_pbar(loader, desc="  batches", leave=False)):
        # Trailing window is short when accum_steps does not divide the epoch; scale by its
        # real size so its update is a mean like every other, not a systematically small one.
        window = min(accum_steps, n_batches - (i // accum_steps) * accum_steps)
        x = x.to(device)
        z_teacher = teacher_cache[pos].to(device)
        w_bits, a_bits = sampler.sample()
        # Observers track the drifting activation distributions during training only.
        ctx = _quant_ctx(student, w_bits, a_bits, observers, update_observers=True,
                         exempt=exempt, exempt_bits=exempt_bits, w_policy=w_policy)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), ctx:
                z = student(x)
            loss = _cosine_loss(z.float(), z_teacher)
        else:
            with ctx:
                z = student(x)
            loss = _cosine_loss(z, z_teacher)
        (loss / window).backward()
        total += loss.item()
        n += 1
        if (i + 1) % accum_steps == 0 or (i + 1) == n_batches:
            optimizer.step()
            optimizer.zero_grad()
            if on_step is not None:
                on_step()
    return total / max(n, 1)


class _PassOrder:
    """Seeded pass-by-pass order over `n` training positions, handed out in slices.

    Step mode trains in rounds of a fixed number of optimizer steps
    that cross pass boundaries. Each pass is one `torch.randperm` from the loader's seeded
    generator, so every scan is seen once per pass in a reproducible order, exactly as an
    epoch's shuffle would; `take(k)` returns the next k positions, starting the next pass
    when the current one runs out. Each round then gets its own loader over its slice, so
    the round's workers (and their queued volumes) are gone before validation starts.
    At batch size > 1 a batch can straddle two passes and so hold one scan twice; Pillar-0
    trains at batch 1, where this cannot happen.
    """
    def __init__(self, n, generator):
        self.n, self.g, self.buf = n, generator, []
        self.passes = 0

    def take(self, k):
        out = []
        while len(out) < k:
            if not self.buf:
                self.buf = torch.randperm(self.n, generator=self.g).tolist()
                self.passes += 1
            m = min(k - len(out), len(self.buf))
            out += self.buf[:m]
            self.buf = self.buf[m:]
        return out


def _train_steps(student, loader, n_steps, optimizer, scheduler, sampler, teacher_cache,
                 device, use_amp, observers, exempt=(), exempt_bits=8, accum_steps=1,
                 on_step=None, w_policy="minmax", timing=None):
    """`n_steps` optimizer steps over `loader`, which yields exactly
    `n_steps * accum_steps` micro-batches. The LR scheduler is stepped after every
    optimizer step (step mode). Otherwise the same update as `_train_epoch`: a fresh (w, a)
    cell per micro-batch, observers updated, the mean micro-batch loss returned.

    Several GPUs (METHOD §3): `loader` holds this rank's slice of every batch and `sampler`
    hands every rank the same cell; before each optimizer step the gradients are averaged
    over the ranks, and after it every rank's state is compared (`_dist.check_identical`).
    `timing`, if a list, gets one (seconds for the step, seconds of it spent waiting for
    data) per optimizer step."""
    student.train()
    _freeze_bn(student)
    total, n = 0.0, 0
    several = _dist.enabled()
    params = list(student.parameters())
    optimizer.zero_grad()
    t_step = t_ask = time.perf_counter()
    wait = 0.0
    for i, (x, pos) in enumerate(_pbar(loader, desc="  batches", leave=False)):
        wait += time.perf_counter() - t_ask
        x = x.to(device)
        z_teacher = teacher_cache[pos].to(device)
        w_bits, a_bits = sampler.sample()
        ctx = _quant_ctx(student, w_bits, a_bits, observers, update_observers=True,
                         exempt=exempt, exempt_bits=exempt_bits, w_policy=w_policy)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), ctx:
                z = student(x)
            loss = _cosine_loss(z.float(), z_teacher)
        else:
            with ctx:
                z = student(x)
            loss = _cosine_loss(z, z_teacher)
        (loss / accum_steps).backward()
        total += loss.item()
        n += 1
        if (i + 1) % accum_steps == 0:
            if several:
                _dist.reduce_grads(params)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            if several:
                _dist.check_identical(_dist.fingerprint(student, observers),
                                      "weights, BN statistics or activation ranges after an "
                                      "optimizer step")
            if on_step is not None:
                on_step()
            if timing is not None:
                now = time.perf_counter()
                timing.append((now - t_step, wait))
                t_step, wait = now, 0.0
        t_ask = time.perf_counter()
    if n != n_steps * accum_steps:
        raise RuntimeError(f"round fed {n} micro-batches, expected {n_steps * accum_steps}")
    return total / max(n, 1)


@torch.no_grad()
def _validate_epoch(student, loader, configs, teacher_cache, device, use_amp, observers,
                    exempt=(), exempt_bits=8, w_policy="minmax"):
    """Deterministic val: batch i is evaluated at configs[i % len(configs)], giving
    every bit-width equal representation and a stable, reproducible val loss.

    Observers are frozen here — validation must not move the ranges it is measuring
    against, or the signal would depend on the order val batches happen to arrive in.
    """
    student.eval()
    total, n = 0.0, 0
    for i, (x, pos) in enumerate(loader):
        x = x.to(device)
        z_teacher = teacher_cache[pos].to(device)
        w_bits, a_bits = configs[i % len(configs)]
        ctx = _quant_ctx(student, w_bits, a_bits, observers, update_observers=False,
                         exempt=exempt, exempt_bits=exempt_bits, w_policy=w_policy)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16), ctx:
                z = student(x)
            total += _cosine_loss(z.float(), z_teacher).item()
        else:
            with ctx:
                z = student(x)
            total += _cosine_loss(z, z_teacher).item()
        n += 1
    # Several GPUs: local batch i is this rank's slice of batch i, at the same cell on every
    # rank, and the slices are equal in size, so the mean over ranks is the whole mean.
    return _dist.mean_scalar(total / max(n, 1)) if _dist.enabled() else total / max(n, 1)


@torch.no_grad()
def _fp_fidelity(student, loader, teacher_cache, device, use_amp):
    """Full-precision cosine to the teacher over the val set: raw and centred.

    The validation grid holds only quantized cells, so without this nothing during training
    shows how the student's own function drifts from the teacher. Eval mode, i.e. the
    function `extract` measures, which with BatchNorm frozen is the training function
    too. Centred cosine is the one to read on features with a dominant shared
    mean direction (Merlin's distinct scans sit at raw cosine 0.99), where raw cosine stays
    high for a student whose geometry has gone.
    """
    student.eval()
    zs, zt = [], []
    for x, pos in loader:
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = student(x.to(device))
        else:
            z = student(x.to(device))
        zs.append(z.float().cpu())
        zt.append(teacher_cache[pos].float())
    zs, zt = torch.cat(zs), torch.cat(zt)
    if _dist.enabled():           # several GPUs: every rank's rows (the centring needs all)
        zs = torch.cat(_dist.gather_rows(zs.to(device))).cpu()
        zt = torch.cat(_dist.gather_rows(zt.to(device))).cpu()
    raw = F.cosine_similarity(zs, zt).mean().item()
    cen = F.cosine_similarity(zs - zs.mean(0), zt - zt.mean(0)).mean().item()
    return {"val_fp_cos": raw, "val_fp_cos_centred": cen}


def _probe_context(student, dataset, subset_idx, train_pos, val_pos, teacher_cache,
                   batch_size, collate, device, use_amp, observers, exempt, exempt_bits,
                   total_steps, w_policy="minmax"):
    """What the private `_probe` hook of `fit` gets to see (see `fit`'s docstring).

    The val inputs are staged on `device` once, by indexing the dataset directly: a
    DataLoader would draw its base seed from torch's global RNG on every pass, and the
    probe must leave the training trajectory bit-for-bit unchanged. That also takes
    dataloading off the per-probe cost entirely.

    The probe's forwards run in fp32 whatever training runs in: its values become a figure,
    and every reported number is computed in fp32. The teacher cache it may compare against
    stays as cached (bf16 on CUDA); that is ~1e-4 in ||psi - phi||^2 on unit features
    (6.7e-5 ResNet18, 1.4e-4 ViT-B/16, CPU bf16 as a proxy on STL-10), ~7x below the 1e-3
    the probe's own checks allow.
    """
    def staged(ds):
        inputs, pos = [], []
        for s in range(0, len(ds), batch_size):
            x, p = collate([ds[i] for i in range(s, min(s + batch_size, len(ds)))])
            inputs.append(x.to(device))
            pos.append(p)
        return inputs, pos

    def make_forward(inputs):
        @torch.no_grad()
        def forward(w_bits, a_bits):
            """Student features [N, D] (float32, CPU) under the training quantizer at
            (w_bits, a_bits) — both None is full precision. Observers are read, never
            moved. One context per cell, so each weight is quantized once, not once per
            batch."""
            was_training = student.training
            student.eval()
            zs = []
            try:
                ctx = (nullcontext() if w_bits is None and a_bits is None else
                       _quant_ctx(student, w_bits, a_bits, observers,
                                  update_observers=False,
                                  exempt=exempt, exempt_bits=exempt_bits,
                                  w_policy=w_policy))
                with ctx:
                    for x in inputs:
                        zs.append(student(x).float().cpu())
            finally:
                student.train(was_training)
                _freeze_bn(student)
            return torch.cat(zs)
        return forward

    def stage(extra):
        """Forward over a dataset outside the fit (`extra[i][0]` is the input), staged on
        `device` once like the val set. Indexes the dataset directly, so no RNG moves."""
        inputs, _ = staged(_Aligned(extra, list(range(len(extra))), range(len(extra))))
        return make_forward(inputs)

    inputs, pos = staged(_Aligned(dataset, subset_idx, val_pos))
    return SimpleNamespace(teacher_cache=teacher_cache,
                           train_pos=torch.as_tensor(np.asarray(train_pos), dtype=torch.long),
                           probe_pos=torch.cat(pos), forward=make_forward(inputs),
                           stage=stage, total_steps=total_steps)


def _observer_summary(observers):
    """Compact snapshot of where the ranges currently sit, logged each epoch so drift is
    auditable rather than assumed.

    Attention-probability (`::p`) observers are left out: P lives in [0, 1] whatever the
    network does, so it cannot drift, and counting it (~10% of Pillar-0's observers) only
    dilutes the median the drift-abort guard reads. It also keeps the summary the same
    set of observers the archive's runs logged.
    """
    obs = [o for k, o in observers.items() if o.ready and not k.endswith("::p")]
    los = [o.lo for o in obs]
    his = [o.hi for o in obs]
    if not los:
        return None
    return {"n_ready": len(los),
            "lo_median": float(np.median(los)), "hi_median": float(np.median(his)),
            "hi_max": float(np.max(his)), "lo_min": float(np.min(los))}


def _observer_state(observers):
    """Every observer's (lo, hi) plus their shared settings, for the checkpoint (C5)."""
    any_obs = next(iter(observers.values()), None)
    return {"ranges": {k: o.state() for k, o in observers.items()},
            "momentum": getattr(any_obs, "momentum", None),
            "percentile": getattr(any_obs, "percentile", None)}


def _write_artifacts(out, epoch, avg, state_dict, loss_curve, meta, observer_state,
                     quant=None):
    """Persist the current best checkpoint + loss curve so far.

    Called every time a new best is found (not just at the end), so a walltime kill
    or node fault on a long run loses at most the epochs since the last improvement,
    never the whole run — state_dict is already CPU-resident, so this is a plain
    torch.save, no extra device transfer. The observer ranges of the same epoch go in
    with the weights: provenance for the selected student.
    """
    torch.save({"epoch": epoch, "student": state_dict, "observers": observer_state,
                "quant": quant}, out / "checkpoint_best.pt")
    _write_results(out, epoch, avg, loss_curve, meta)


def _write_results(out, epoch, avg, loss_curve, meta):
    """results.json alone. Written every epoch — it is small, and a curve that stops at the
    last improvement hides exactly the epochs where a run goes wrong."""
    with open(out / "results.json", "w") as f:
        json.dump({**meta, "best_epoch": epoch, "best_avg_val": avg,
                   "loss_curve": loss_curve}, f, indent=2)


# ── public API ───────────────────────────────────────────────────────────────

def _teacher_cache_key(caller_key, seed, n_dataset, subset_idx, precision) -> str:
    """Identity of a teacher cache: whose features, over which samples, in which order,
    computed in which precision.

    `subset_idx` is a seeded permutation, so it carries the row order; the caller's key
    carries what `fit` cannot see (which teacher, which named scans). Positions alone are
    not enough: every replicate trains on a Subset of the same length, so their positions
    coincide exactly while the scans behind them do not. `precision` ("bf16" under CUDA
    autocast, else "fp32") is part of it too: the same teacher's features
    differ by ~1e-3 between the two, so a cache written on one device type is not the
    target set of a run on another.
    """
    h = hashlib.sha256()
    h.update(f"{caller_key or ''}|seed={seed}|n={n_dataset}|precision={precision}|"
             .encode())
    h.update(np.asarray(subset_idx, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def _key_path(cache_file: Path) -> Path:
    return cache_file.with_name(cache_file.name + ".key")


def _write_teacher_cache_key(cache_file: Path, key: str) -> None:
    tmp = _key_path(cache_file).with_name(_key_path(cache_file).name + f".tmp.{os.getpid()}")
    tmp.write_text(key + "\n")
    os.replace(tmp, _key_path(cache_file))


def _check_teacher_cache_key(cache_file: Path, key: str) -> None:
    """Refuse a cache written for a different teacher, sample set, seed or precision.

    A cache without a key cannot be shown to match, so it is refused too: failing closed
    costs one recomputation, failing open costs a whole training run against the wrong
    targets.
    """
    path = _key_path(cache_file)
    if not path.exists():
        raise ValueError(
            f"teacher cache at {cache_file} carries no key, so it cannot be shown to match "
            f"this run's teacher, scans and seed. Delete it or point at a fresh path.")
    stored = path.read_text().strip()
    if stored != key:
        raise ValueError(
            f"teacher cache at {cache_file} was written for key {stored} but this run is "
            f"{key}: a different teacher, scan set, seed or precision (bf16 on CUDA vs "
            f"fp32 elsewhere). Its rows are the wrong targets "
            f"for this run even though the shape matches — delete it or use a per-run path.")


def fit(
    model: nn.Module,
    dataset: Dataset,
    *,
    w_bits: Tuple[int, int] = (2, 8),
    a_bits: Tuple[int, int] = (4, 8),
    epochs: int = 15,
    lr: float = 1e-4,
    batch_size: int = 16,
    accum_steps: int = 1,
    n_train: int = -1,
    val_frac: float = 0.1,
    val_dataset: Optional[Dataset] = None,
    max_steps: Optional[int] = None,
    val_every: Optional[int] = None,
    collate_fn: Optional[Callable] = None,
    output_dir: Optional[str] = None,
    device: Optional[torch.device] = None,
    early_stopping: bool = True,
    val_window: int = 3,
    patience: int = 10,
    teacher_cache_path: Optional[str] = None,
    teacher_cache_key: Optional[str] = None,
    seed: int = _SEED,
    exempt: Sequence[str] = (),
    exempt_bits: int = 8,
    bn: str = "frozen",
    w_clip: str = "minmax",
    checkpoint: str = "best",
    num_workers: int = _NUM_WORKERS,
    prefetch_factor: int = 2,
    pin_memory: bool = True,
    loader_timeout: float = LOADER_TIMEOUT,
    _probe=None,
) -> nn.Module:
    """Fine-tune a quantization-robust copy of `model`.

    Args:
        model:      nn.Module whose forward returns a [B, D] feature tensor. Left
                    untouched — RSQR trains a deepcopy.
        dataset:    torch Dataset; dataset[i][0] is fed to the model (rest ignored).
        w_bits:     inclusive (min, max) weight bit-width range to sample over.
        a_bits:     inclusive (min, max) activation bit-width range to sample over.
        epochs:     max epochs (early stopping may halt sooner). Ignored in step mode.
        max_steps, val_every:
                    step mode: train for `max_steps`
                    optimizer steps in rounds of `val_every`, validating after each round;
                    the cosine runs over `max_steps` and is stepped after every optimizer
                    step. Training crosses pass boundaries without a break (`_PassOrder`).
                    `val_window` and `patience` then count rounds, and the selected
                    checkpoint is the middle round of the best window. Both or neither;
                    without them, the epoch mode below is unchanged.
        lr:         Adam learning rate.
        batch_size: batch size for RSQR's internal loaders.
        accum_steps:
                    micro-batches accumulated per optimizer step, giving an effective batch
                    of `batch_size * accum_steps` at the memory cost of `batch_size`. Needed
                    for models too large to batch (Pillar-0 peaks at 34 GB with batch_size=1):
                    a fresh bit-width config is drawn per micro-batch, so the applied gradient
                    averages over the bit grid instead of following one cell at a time. NOTE
                    it also divides the number of optimizer steps per epoch by `accum_steps`,
                    so a fixed epoch budget travels correspondingly less far — raise `lr`
                    (or `epochs`) with it or the run will simply underfit.
        n_train:    cap on samples used (-1 = all).
        val_frac:   fraction held out for the early-stopping signal. Ignored when
                    `val_dataset` is given.
        val_dataset:
                    an explicit early-stopping set (e.g. a fixed subset of Merlin's
                    official val). Every one of the `n_train`
                    sampled items of `dataset` is then trained on (no `val_frac` cut), and
                    validation runs on all of `val_dataset`. The teacher cache covers both,
                    training rows first. Its key separates such a run from a `val_frac` run
                    and records the val count, but `fit` cannot see WHICH items are in
                    `val_dataset`: the caller's `teacher_cache_key` must name them (`train`
                    does), or two runs with equal-sized val sets would share a cache.
        collate_fn: optional; batches a list of model inputs. Only needed for datasets
                    that require custom batching (variable-size inputs).
        output_dir: if given, save best checkpoint + loss curve here; else write nothing.
        device:     defaults to CUDA if available, then Apple-Silicon MPS, else CPU.
        early_stopping:
                    on by default. False runs the full `epochs` budget; the
                    returned student is the selected checkpoint either way. Note that
                    `CosineAnnealingLR(T_max=epochs)` anneals to zero at `epochs`
                    regardless of when training stops, so an early stop selects a
                    checkpoint at a non-annealed LR.
        val_window: epochs in the moving average of validation loss. The selected
                    checkpoint is the middle epoch of the best window.
        patience:   stop after this many full windows without a new best. The earliest
                    possible stop is epoch `val_window + patience` (13 with the defaults),
                    so the values belong with the training budget.
        teacher_cache_path:
                    optional .pt path for the cached teacher features. Written if absent,
                    loaded if present — and only if its `<path>.key` sidecar exists and
                    matches this run; a cache without one is refused. The cache depends on
                    the teacher, the samples, `seed` (which fixes the row order) and the
                    precision it was computed in (bf16 on CUDA, else fp32), so runs sharing
                    all four can reuse it — which also removes a source of run-to-run
                    variation.
        teacher_cache_key:
                    caller's identity for the teacher and the samples (the harness hashes
                    the teacher checkpoint and the ordered scan names). Combined with
                    `seed`, the subset order and the precision into a key stored beside
                    the cache, and a
                    cache whose key differs is refused. Without it, two replicates with the
                    same number of training scans would share a cache by row count alone —
                    same shape, wrong teacher targets, nothing raised.
        seed:       seeds the label-free 90/10 split, the row order of the teacher cache,
                    the batch order, and torch's global RNG. It deliberately does NOT
                    touch Python's `random`, which drives `BitWidthSampler`: the per-step
                    (w, a) draw stays nondeterministic by design, so a run is reproducible
                    in its data but not in its bit-width sequence.
        exempt, exempt_bits:
                    layer-name patterns (fnmatch) held at `exempt_bits` or more in every
                    cell, e.g. the stem conv that sees the raw input.
        bn:         "frozen" (default): every torch BatchNorm stays in eval mode at its
                    published statistics. "private": every torch BatchNorm of the student
                    is replaced by a `PrivateBN` with one set of running statistics per
                    (w, a) cell, all starting from the published ones; a quantized training
                    pass normalises with the batch's statistics and updates the sampled
                    cell's set (the BN's momentum), FP passes use the published statistics,
                    gamma and beta stay frozen. A model without BatchNorm is unaffected.
        w_clip:     weight clipping range in training: "minmax" (default) or "mse" (the
                    per-channel range with the smallest quantization error, searched again
                    at every step without gradient through the clip). At 2 bits minmax
                    rounds most weights of a typical CNN to zero.
        checkpoint: "best" (default): the checkpoint selected by the moving average of
                    validation loss (see `val_window`). "final": no selection and no early
                    stopping; the student after the last step is returned and saved
                    (validation is then logging only).
        num_workers: dataloader worker processes (teacher-cache pass, training and
                    validation). Throughput only: the batch order comes from the seeded
                    sampler in the main process, so results do not depend on it. Raise it
                    when preprocessing on the CPU is slower than the GPU step (Pillar-0's
                    official preprocessing costs ~15 s of CPU per scan).
        prefetch_factor: finished batches each worker may hold ready (PyTorch's default,
                    2). Ignored without workers. Throughput and host RAM only. With large
                    inputs this sets the RAM bill: a Pillar-0 input is 2.49 GB, so 12
                    workers at 2 keep up to ~60 GB of finished volumes queued (job 408
                    was killed by the host-RAM limit). 1 halves that.
        pin_memory: copy each batch into page-locked host memory before the GPU
                    transfer (CUDA only). Speeds up small, frequent transfers; for one
                    2.49 GB volume every ~2 s it saves little and costs a second copy of
                    every queued volume in RAM, so the Pillar-0 runs may turn it off.
                    Neither knob changes results.
        loader_timeout: seconds to wait for a worker's next batch before raising
                    (`LOADER_TIMEOUT`, 600 s); a hung worker then fails the run loudly
                    instead of holding it until the wall clock. Ignored without workers;
                    0 waits forever (PyTorch's default). Changes no result.
        _probe:    PRIVATE, not part of the public surface; None (the default) changes
                    nothing. A measurement hook for studying training dynamics
                    (`rsqr_eval.decomp.Probe` is the one user). `_probe.setup(ctx)` is
                    called once after epoch 0, with the teacher cache, the train/val
                    positions, `total_steps`, and `ctx.forward(w_bits, a_bits)`, which runs
                    the val set through the student under the exact training quantizer
                    (observers frozen, no grad); `ctx.stage(ds)` returns the same kind of
                    forward over another dataset, e.g. a holdout. setup returns the set of optimizer steps to
                    measure at; `_probe(step)` is then called at those steps (0 = before any
                    update) and once at the last step actually run. It must not touch the
                    student or any RNG: an instrumented run follows the same trajectory as
                    an uninstrumented one, which `tests/test_decomp.py` asserts bitwise.

    Returns:
        The trained student (a new nn.Module; the input `model` is unchanged), in eval
        mode. It carries what `rsqr.quantized` needs to run it at a cell
        (`student.rsqr_quant`: the activation ranges of its observers, the weight clip, the
        exemptions); the checkpoint in `output_dir` holds the same.
    """
    if bn not in ("frozen", "private"):
        raise ValueError(f"bn must be 'frozen' or 'private', got {bn!r}")
    if w_clip not in ("minmax", "mse"):
        raise ValueError(f"w_clip must be 'minmax' or 'mse', got {w_clip!r}")
    if checkpoint not in ("best", "final"):
        raise ValueError(f"checkpoint must be 'best' or 'final', got {checkpoint!r}")
    if checkpoint == "final":
        early_stopping = False
    if accum_steps < 1:
        raise ValueError(f"accum_steps must be >= 1, got {accum_steps}")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}")
    if prefetch_factor < 1:
        raise ValueError(f"prefetch_factor must be >= 1, got {prefetch_factor}")
    if not loader_timeout >= 0:                  # also refuses NaN
        raise ValueError(f"loader_timeout must be >= 0 seconds, got {loader_timeout}")
    step_mode = max_steps is not None or val_every is not None
    if step_mode and (max_steps is None or val_every is None):
        raise ValueError("max_steps and val_every go together (step mode)")
    if step_mode and not (1 <= val_every <= max_steps):
        raise ValueError(f"need 1 <= val_every <= max_steps, got val_every={val_every}, "
                         f"max_steps={max_steps}")
    n_rounds = -(-max_steps // val_every) if step_mode else epochs
    if val_window < 1 or patience < 1:
        raise ValueError(f"val_window and patience must be >= 1, got {val_window}, "
                         f"{patience}")
    if a_bits is None:
        raise ValueError("a_bits must be an inclusive (min, max) activation bit-width "
                         "range; weight-only training is not supported")
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")  # Apple Silicon GPU (Metal)
        else:
            device = torch.device("cpu")
    use_amp = device.type == "cuda"  # bf16 autocast: CUDA only (safe/off elsewhere)
    pin = bool(pin_memory) and device.type == "cuda"
    # One set of loader settings for all three loaders; PyTorch refuses prefetch_factor
    # without worker processes.
    loader_kw = {"num_workers": num_workers, "pin_memory": pin}
    if num_workers > 0:
        loader_kw["prefetch_factor"] = prefetch_factor
        loader_kw["timeout"] = float(loader_timeout)
    # Several GPUs computing one batch (METHOD §3): `batch_size` is each rank's share and
    # the batch one process would form is `global_batch`. Only rank 0 writes files.
    several, n_ranks = _dist.enabled(), _dist.world()
    global_batch = batch_size * n_ranks
    if several:
        if not step_mode:
            raise ValueError("several GPUs: step mode only (max_steps / val_every)")
        if accum_steps != 1:
            raise ValueError("several GPUs: accum_steps must be 1 (the GPUs form the batch)")
        if _probe is not None:
            raise ValueError("several GPUs: the _probe hook is not supported")
    out = Path(output_dir) if output_dir and _dist.is_main() else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    # ── copies: frozen teacher, trainable student; original model untouched ──
    teacher = copy.deepcopy(model).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(model).to(device)
    stochastic = _active_stochastic_layers(student)
    if stochastic:
        raise ValueError(
            f"{len(stochastic)} active dropout / stochastic-depth layer(s), e.g. "
            f"{stochastic[0]!r}: the student would match the teacher's features through a "
            f"random function. Build the model with them at 0.")

    cells = list(product(range(w_bits[0], w_bits[1] + 1), range(a_bits[0], a_bits[1] + 1)))
    if bn == "private":
        add_private_bn(student, cells)
    n_private = sum(isinstance(m, PrivateBN) for m in student.modules())
    n_bn = _freeze_bn(student)

    # ── seeding: data order reproducible, bit-width draw not ────────────────
    # `random` is left alone on purpose -- see the `seed` docstring.
    torch.manual_seed(seed)
    loader_gen = torch.Generator().manual_seed(seed)

    # ── subset + label-free 90/10 split (random, seeded) ────────────────────
    rng = np.random.default_rng(seed)
    all_idx = rng.permutation(len(dataset))
    n_subset = len(dataset) if n_train < 0 else min(n_train, len(dataset))
    subset_idx = all_idx[:n_subset].tolist()

    if val_dataset is None:
        perm = rng.permutation(n_subset)
        n_tr = int((1.0 - val_frac) * n_subset)
        train_pos, val_pos = perm[:n_tr], perm[n_tr:]
    else:
        # Explicit early-stopping set: one indexable view over train then val, so the
        # cache, the loaders and the probe context keep working on (subset_idx, positions).
        # Every sampled training item is trained on; every val item is validated.
        n_base = len(dataset)
        dataset = ConcatDataset([dataset, val_dataset])
        subset_idx = subset_idx + list(range(n_base, n_base + len(val_dataset)))
        train_pos = np.arange(n_subset)
        val_pos = np.arange(n_subset, n_subset + len(val_dataset))
    # Validation evaluates batch i at configs[i % len(configs)]; with fewer batches than
    # cells some cells are never validated and the selection signal ignores them (C5).
    # Checked before the teacher pass, which on a CT backbone costs an hour.
    n_cells = (w_bits[1] - w_bits[0] + 1) * (a_bits[1] - a_bits[0] + 1)
    n_val_batches = -(-len(val_pos) // global_batch)
    if n_val_batches < n_cells:
        raise ValueError(
            f"{n_val_batches} validation batches ({len(val_pos)} samples at batch_size "
            f"{global_batch}) for {n_cells} bit-width cells: some cells would never be "
            f"validated. Lower batch_size, raise val_frac, or narrow the w_bits/a_bits "
            f"ranges.")
    if several and len(val_pos) % global_batch:
        raise ValueError(f"several GPUs: {len(val_pos)} validation samples do not form whole "
                         f"batches of {global_batch}")

    # ── cache teacher features once over the whole subset, in order ─────────
    cache_loader = DataLoader(
        _Inputs(dataset, subset_idx), batch_size=batch_size, shuffle=False,
        collate_fn=_inputs_collate(collate_fn), **loader_kw)

    t_mark = time.perf_counter()
    cache_file = Path(teacher_cache_path) if teacher_cache_path else None
    precision = "bf16" if use_amp else "fp32"
    cache_key = _teacher_cache_key(teacher_cache_key, seed, len(dataset), subset_idx,
                                   precision)
    if cache_file is not None and cache_file.exists():
        teacher_cache = torch.load(cache_file, map_location="cpu", weights_only=True)
        if teacher_cache.shape[0] != len(subset_idx):
            raise ValueError(
                f"teacher cache at {cache_file} has {teacher_cache.shape[0]} rows but this "
                f"run needs {len(subset_idx)}. The cache is only valid for the same model, "
                f"dataset and n_train — delete it or point at a different path.")
        _check_teacher_cache_key(cache_file, cache_key)
        print(f"[rsqr] loaded teacher cache {tuple(teacher_cache.shape)} from {cache_file}")
        cache_rows = 0
    else:
        teacher_cache = (_cache_teacher_features_split(teacher, dataset, subset_idx,
                                                       batch_size, collate_fn, loader_kw,
                                                       device, use_amp) if several else
                         _cache_teacher_features(teacher, cache_loader, device, use_amp))
        cache_rows = len(subset_idx)
        if cache_file is not None and _dist.is_main():
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            # Write-then-rename: sibling runs sharing this cache may finish caching at the
            # same moment, and rename is atomic on POSIX, so a reader either sees the old
            # file or a complete new one — never a half-written tensor. The contents are
            # identical across those runs anyway (same model, data and seed), so whichever
            # write lands last is equally correct. The key goes down first: a cache that
            # appears before its key would be refused as keyless by a reader in between.
            tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
            torch.save(teacher_cache, tmp)
            _write_teacher_cache_key(cache_file, cache_key)
            os.replace(tmp, cache_file)
            print(f"[rsqr] wrote teacher cache {tuple(teacher_cache.shape)} to {cache_file}")

    timing_setup = {"teacher_cache_s": round(time.perf_counter() - t_mark, 1),
                    "teacher_cache_rows_computed": cache_rows}
    collate = _make_collate(collate_fn)
    train_loader = DataLoader(
        _Aligned(dataset, subset_idx, train_pos), batch_size=batch_size, shuffle=True,
        collate_fn=collate, generator=loader_gen, **loader_kw)
    val_loader = DataLoader(
        _Aligned(dataset, subset_idx,
                 _rank_slice(val_pos, global_batch, batch_size) if several else val_pos),
        batch_size=batch_size, shuffle=False, collate_fn=collate, **loader_kw)

    if several:
        print(f"[rsqr] several GPUs: {n_ranks} ranks x batch {batch_size} = batch "
              f"{global_batch}; private BN and observers over the whole batch, gradients "
              f"averaged, state compared after every step")
    print(f"[rsqr] device={device.type} amp={use_amp} bn_frozen={n_bn} "
          f"bn_private={n_private} w_clip={w_clip} checkpoint={checkpoint} "
          f"| n_train={len(train_pos)} n_val={len(val_pos)} "
          f"| w_bits={tuple(w_bits)} a_bits={tuple(a_bits)} "
          f"feat_dim={teacher_cache.shape[1]}")
    print(f"[rsqr] early_stopping={early_stopping}")
    if accum_steps > 1:
        steps = -(-len(train_pos) // (batch_size * accum_steps))
        print(f"[rsqr] accum_steps={accum_steps} -> effective batch "
              f"{batch_size * accum_steps}, {steps} optimizer steps/epoch "
              f"(vs {-(-len(train_pos) // batch_size)} at accum_steps=1)")

    # One observer per quantizable layer. An activation *range* does not depend on the
    # bit-width, so a single set serves every config the sampler will draw.
    observers = attach_observers(student)
    t_mark = time.perf_counter()
    # Seeded from the train loader: it is what the model actually trains on, and it is the
    # larger of the two, so more of the network is exercised before epoch 1.
    if several:
        # The batches one process would take from `train_loader` (batch `global_batch`),
        # this rank's slice of each. Iterating `train_loader` draws one int64 (the loader's
        # base seed) and then one permutation from `loader_gen`; drawn here the same way,
        # so the training order after this is the one a single process would follow.
        torch.empty((), dtype=torch.int64).random_(generator=loader_gen)
        perm = torch.randperm(len(train_pos), generator=loader_gen).tolist()
        k = min(_OBS_INIT_BATCHES, len(perm) // global_batch) * global_batch
        seed_loader = DataLoader(
            _Aligned(dataset, subset_idx,
                     _rank_slice([train_pos[i] for i in perm[:k]], global_batch,
                                 batch_size)),
            batch_size=batch_size, shuffle=False, collate_fn=collate, **loader_kw)
        _init_observers(student, seed_loader, observers, device, use_amp,
                        _OBS_INIT_BATCHES, exempt=exempt, exempt_bits=exempt_bits)
    else:
        _init_observers(student, train_loader, observers, device, use_amp,
                        _OBS_INIT_BATCHES, exempt=exempt, exempt_bits=exempt_bits)
    obs_seed = _observer_summary(observers)
    timing_setup["observer_seed_s"] = round(time.perf_counter() - t_mark, 1)

    # ── optimizer / scheduler / sampler ─────────────────────────────────────
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    # Epoch mode: T_max in epochs, stepped once per epoch (C2b as of 2026-11-09). Step mode:
    # T_max in optimizer steps, stepped after every one (C2b, 2026-11-11).
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_steps if step_mode else max(epochs, 1), eta_min=0)
    sampler = BitWidthSampler(tuple(w_bits), tuple(a_bits))
    if several:
        sampler = _SharedDraw(sampler)
    configs = sampler.configs

    # ── training with moving-average early stopping ─────────────────────────
    val_history: deque = deque(maxlen=val_window)
    # (epoch, cpu state_dict, observer state): the observers of the selected epoch are
    # saved with its weights.
    state_buffer: deque = deque(maxlen=val_window)
    best_avg = float("inf")
    best_state = best_obs = None
    best_epoch = -1
    no_improve = 0
    loss_curve = []
    # Step mode ignores `epochs`; record it as unset rather than as a budget that was not run.
    epochs_rec = None if step_mode else epochs
    meta = {"w_bits": list(w_bits), "a_bits": list(a_bits), "epochs": epochs_rec, "lr": lr,
            "batch_size": batch_size, "accum_steps": accum_steps,
            "n_train": len(train_pos), "n_val": len(val_pos),
            "early_stopping": early_stopping, "val_window": val_window,
            "patience": patience, "n_bn": n_bn, "n_private_bn": n_private,
            "w_clip": w_clip, "checkpoint": checkpoint, "num_workers": num_workers,
            "prefetch_factor": prefetch_factor, "pin_memory": pin,
            "loader_timeout": float(loader_timeout) if num_workers > 0 else None,
            "val_set": "val_frac" if val_dataset is None else "explicit",
            "lr_schedule": "per_step" if step_mode else "per_epoch",
            "max_steps": max_steps, "val_every": val_every, "n_rounds": n_rounds,
            "seed": seed, "teacher_cache_key": cache_key,
            "teacher_cache_precision": precision,
            # Only on several GPUs, so a single-GPU run's results.json is as it always was.
            **({"world_size": n_ranks, "global_batch": global_batch,
                "timing": timing_setup} if several else {}),
            "provenance": provenance(config={
                "w_bits": list(w_bits),
                "a_bits": list(a_bits),
                "epochs": epochs_rec, "lr": lr,
                "batch_size": batch_size, "accum_steps": accum_steps,
                "n_train": n_train, "val_frac": val_frac,
                "early_stopping": early_stopping, "val_window": val_window,
                "patience": patience,
                # Only when set, so a val_frac run keeps the config hash it always had.
                **({} if val_dataset is None else {"n_val_explicit": len(val_dataset)}),
                **({} if not step_mode else {"max_steps": max_steps,
                                             "val_every": val_every}),
                # Only when not the default, so earlier runs keep their config hash.
                **({} if bn == "frozen" else {"bn": bn}),
                **({} if w_clip == "minmax" else {"w_clip": w_clip}),
                **({} if checkpoint == "best" else {"checkpoint": checkpoint}),
                **({"world_size": n_ranks} if several else {})},
                seeds={"rsqr_split": seed, "torch": seed,
                       "bit_width_draw": "unseeded (Python random, by design)"})}
    observer_curve = []
    # How to run the student at a cell (rsqr.quantized), saved with every checkpoint.
    quant = {"w_policy": w_clip, "exempt": list(exempt), "exempt_bits": exempt_bits}

    # ── epoch 0: the student before any update ──────────────────────────────
    # A baseline the curve otherwise lacks, and a plumbing check: the student is an exact
    # copy of the teacher, so val_fp_cos_centred must read 1.0 here. Record-only — kept out
    # of the early-stopping window.
    t_mark = time.perf_counter()
    val0 = _validate_epoch(student, val_loader, configs, teacher_cache, device, use_amp,
                           observers, exempt=exempt, exempt_bits=exempt_bits,
                           w_policy=w_clip)
    t_val = time.perf_counter() - t_mark
    fid0 = _fp_fidelity(student, val_loader, teacher_cache, device, use_amp)
    loss_curve.append({"epoch": 0, "train_loss": None, "val_loss": val0, **fid0,
                       **({"timing": {"val_s": round(t_val, 1), "fp_fidelity_s": round(
                           time.perf_counter() - t_mark - t_val, 1)}} if several else {})})
    if obs_seed is not None:
        observer_curve.append({"epoch": 0, **obs_seed})
    unit = "round" if step_mode else "epoch"
    print(f"[rsqr] {unit}   0/{n_rounds}  (untrained)  val={val0:.4f}  "
          f"fp_cos={fid0['val_fp_cos']:.4f}  fp_cos_c={fid0['val_fp_cos_centred']:.4f}")
    if out is not None:
        _write_results(out, best_epoch, best_avg, loss_curve,
                       {**meta, "observer_curve": observer_curve})

    on_step, step = None, [0]
    if _probe is not None:
        total_steps = (max_steps if step_mode
                       else epochs * -(-len(train_loader) // accum_steps))
        probe_steps = set(_probe.setup(_probe_context(
            student, dataset, subset_idx, train_pos, val_pos, teacher_cache, batch_size,
            collate, device, use_amp, observers, exempt, exempt_bits, total_steps,
            w_policy=w_clip)))
        probed = {0}
        _probe(0)

        def on_step():
            step[0] += 1
            if step[0] in probe_steps:
                probed.add(step[0])
                _probe(step[0])

    order = _PassOrder(len(train_pos), loader_gen) if step_mode else None
    steps_done = 0
    # `epoch` is the round index in step mode (one round = val_every optimizer steps).
    for epoch in range(1, n_rounds + 1):
        if step_mode:
            n_steps = min(val_every, max_steps - steps_done)
            # Several GPUs: the global order (the same on every rank), cut into batches of
            # global_batch, this rank's slice of each.
            take = order.take(n_steps * accum_steps * global_batch)
            if several:
                take = _rank_slice(take, global_batch, batch_size)
            round_loader = DataLoader(
                _Aligned(dataset, subset_idx, [train_pos[i] for i in take]),
                batch_size=batch_size, shuffle=False, collate_fn=collate, **loader_kw)
            t_mark, step_times = time.perf_counter(), []
            train_loss = _train_steps(student, round_loader, n_steps, optimizer, scheduler,
                                      sampler, teacher_cache, device, use_amp, observers,
                                      exempt=exempt, exempt_bits=exempt_bits,
                                      accum_steps=accum_steps, on_step=on_step,
                                      w_policy=w_clip, timing=step_times)
            t_train = time.perf_counter() - t_mark
            if several:
                train_loss = _dist.mean_scalar(train_loss)
            steps_done += n_steps
        else:
            train_loss = _train_epoch(student, train_loader, optimizer, sampler,
                                      teacher_cache, device, use_amp, observers,
                                      exempt=exempt, exempt_bits=exempt_bits,
                                      accum_steps=accum_steps, on_step=on_step,
                                      w_policy=w_clip)
        t_mark = time.perf_counter()
        val_loss = _validate_epoch(student, val_loader, configs,
                                   teacher_cache, device, use_amp, observers,
                                   exempt=exempt, exempt_bits=exempt_bits,
                                   w_policy=w_clip)
        t_val = time.perf_counter() - t_mark
        if not step_mode:
            scheduler.step()
        snap = _observer_summary(observers)
        if snap is not None:
            observer_curve.append({"epoch": epoch, **snap})

        val_history.append(val_loss)
        state_buffer.append(
            (epoch, {k: v.detach().cpu().clone() for k, v in student.state_dict().items()},
             _observer_state(observers)))
        avg = sum(val_history) / len(val_history)
        window_full = len(val_history) == val_window
        is_best = checkpoint == "best" and window_full and avg < best_avg

        if is_best:
            best_avg = avg
            no_improve = 0
            # Centered pick: the middle epoch of the improving window.
            best_epoch, best_state, best_obs = state_buffer[val_window // 2]
        elif window_full and checkpoint == "best":
            no_improve += 1

        t_mark = time.perf_counter()
        fid = _fp_fidelity(student, val_loader, teacher_cache, device, use_amp)
        t_fid = time.perf_counter() - t_mark
        if several:
            # The exact state (every byte of every weight and buffer, every range) once per
            # round, on top of the per-step checksums.
            _dist.check_identical(_dist.full_digest(student, observers),
                                  f"the full state at the end of round {epoch}")
        loss_curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                           **fid, **({"step": steps_done, "passes": order.passes,
                                      "lr": optimizer.param_groups[0]["lr"]}
                                     if step_mode else {}),
                           **({"timing": {"train_s": round(t_train, 1),
                                          "val_s": round(t_val, 1),
                                          "fp_fidelity_s": round(t_fid, 1),
                                          "step_s": [round(a, 3) for a, _ in step_times],
                                          "data_wait_s": [round(b, 3) for _, b in step_times]}}
                              if several else {})})

        # ── divergence guards ────────────────────────────────────────────────
        # The cosine loss is scale-invariant, so it cannot see a student whose activations
        # are running away; job 9345 read train=0.020 while its features grew 1e21x and
        # then overflowed. These two checks watch the thing the loss is blind to. Both
        # only ever *stop* a run that is already lost -- neither changes training.
        if not np.isfinite(train_loss) or not np.isfinite(val_loss):
            raise RuntimeError(
                f"[rsqr] non-finite loss at epoch {epoch} (train={train_loss}, "
                f"val={val_loss}). The student has diverged; every later epoch would burn "
                f"GPU on a dead model. Best-so-far artifacts are already on disk, but note "
                f"a checkpoint selected shortly before an overflow is usually dead too — "
                f"check the observer curve rather than trusting best_epoch.")
        if obs_seed is not None and observer_curve:
            grown = observer_curve[-1]["hi_median"] / max(obs_seed["hi_median"], 1e-12)
            if not np.isfinite(grown) or grown > _OBS_DRIFT_ABORT:
                raise RuntimeError(
                    f"[rsqr] activation ranges have grown {grown:.3g}x since seeding "
                    f"(median hi {obs_seed['hi_median']:.4g} -> "
                    f"{observer_curve[-1]['hi_median']:.4g}) at epoch {epoch}, over the "
                    f"{_OBS_DRIFT_ABORT}x abort threshold. The loss cannot see this: a "
                    f"uniform per-layer gain leaves feature *direction* untouched. On a "
                    f"network with no normalisation this compounds with depth until it "
                    f"overflows. If this backbone has BatchNorm, its frozen statistics are "
                    f"the likely cause: frozen, they no longer anchor the scale of the "
                    f"weights before them.")
            if grown > _OBS_DRIFT_WARN:
                print(f"[rsqr] WARNING activation ranges {grown:.3g}x their seeded value "
                      f"— the loss cannot see this. Watch for a runaway.")
        marker = f"  *best* (avg={avg:.4f})" if is_best else (
                 f"  (avg={avg:.4f})" if window_full else "")
        print(f"[rsqr] {unit} {epoch:3d}/{n_rounds}  "
              + (f"step {steps_done}  " if step_mode else "") +
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"fp_cos={fid['val_fp_cos']:.4f}  "
              f"fp_cos_c={fid['val_fp_cos_centred']:.4f}{marker}")

        if out is not None:
            if is_best:
                _write_artifacts(out, best_epoch, best_avg, best_state, loss_curve,
                                 {**meta, "observer_curve": observer_curve}, best_obs, quant)
            else:
                _write_results(out, best_epoch, best_avg, loss_curve,
                               {**meta, "observer_curve": observer_curve})

        if early_stopping and window_full and no_improve >= patience:
            print(f"[rsqr] early stop: windowed val loss stalled {patience} {unit}s "
                  f"(best avg={best_avg:.4f} @ {unit} {best_epoch})")
            break

    # An early stop ends the run off the schedule; measure the last state actually reached
    # (before the best checkpoint is restored below).
    if _probe is not None and step[0] not in probed:
        _probe(step[0])

    # ── load best weights into the student we return ────────────────────────
    if best_state is not None:
        student.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"[rsqr] restored best student (epoch {best_epoch}, avg val={best_avg:.4f})")
        if out is not None:
            # Already written incrementally at the epoch that produced it (see loop);
            # rewritten here so the final loss_curve on disk includes trailing non-best
            # epochs, and marked `completed`: an incremental write from a run killed at
            # the wall clock looks the same otherwise.
            _write_artifacts(out, best_epoch, best_avg, best_state, loss_curve,
                             {**meta, "observer_curve": observer_curve, "completed": True},
                             best_obs, quant)
    else:
        print("[rsqr] returning the final student" if checkpoint == "final" else
              "[rsqr] no full early-stopping window completed; returning final student")
        best_obs = _observer_state(observers)
        if out is not None:
            torch.save({"epoch": best_epoch, "student": student.state_dict(),
                        "observers": best_obs, "quant": quant},
                       out / "checkpoint_best.pt")
            with open(out / "results.json", "w") as f:
                json.dump({**meta, "observer_curve": observer_curve,
                           "best_epoch": best_epoch, "best_avg_val": best_avg,
                           "loss_curve": loss_curve, "completed": True}, f, indent=2)

    if out is not None:
        print(f"[rsqr] wrote {out/'checkpoint_best.pt'} and {out/'results.json'}")

    student.eval()
    student.rsqr_quant = {"observers": best_obs, **quant}
    return student

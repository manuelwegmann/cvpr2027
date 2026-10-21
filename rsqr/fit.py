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
from torch.utils.data import DataLoader, Dataset, default_collate

from ._provenance import provenance
from .ptq import QuantSpec, attach_observers
from .ptq import quantized_forward as _static_quantized_forward

# Hardcoded defaults (not part of the public surface — see README).
_SEED = 42
_VAL_WINDOW = 3       # epochs in the moving-average window for early stopping
_PATIENCE = 10        # stop if the windowed avg val loss stalls this many epochs
_NUM_WORKERS = 4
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


# ── bit-width sampler ──────────────────────────────────────────────────────────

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


# ── train / val steps ──────────────────────────────────────────────────────────

def _quant_ctx(student, w_bits, a_bits, observers, update_observers,
               exempt=(), exempt_bits=8):
    """Quantized-forward context for the training quantizer.

    Activation ranges come from the EMA-percentile observers, which is what the
    evaluation-time static quantizer will also see.
    """
    # A weight-only cell has no activation range to learn or apply. Observing anyway would
    # cost a percentile reduction per tensor and drag attention through the patched SDPA
    # wrapper, for a forward whose activations stay in full precision either way.
    if a_bits is None:
        update_observers = False
    spec = QuantSpec(w_bits=w_bits, a_bits=a_bits,
                     w_granularity="per_channel", w_policy="minmax",
                     a_policy="percentile")
    return _static_quantized_forward([student], spec, calibration=None,
                                     observers=observers,
                                     update_observers=update_observers,
                                     exempt=exempt, exempt_bits=exempt_bits)


@torch.no_grad()
def _init_observers(student, loader, observers, device, use_amp, n_batches,
                    exempt=(), exempt_bits=8, freeze_bn=True):
    """Seed the EMA observers before training, so epoch 1 does not quantize against an
    arbitrary initial range. Observed at full precision — the ranges describe the
    activations themselves, not any particular bit-width.

    Seeded under the BatchNorm mode training will actually use (see `_bn_batch_stats`).
    That context also holds momentum at 0: this used to leave it at 0.1, so on a BN-live
    run the seeding batches moved the running statistics before step 0 and the student no
    longer started as an exact copy of the teacher.
    """
    student.eval()
    with _bn_batch_stats(student, freeze_bn):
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
                 device, use_amp, freeze_bn, observers, exempt=(), exempt_bits=8,
                 accum_steps=1, on_step=None):
    """One epoch. `accum_steps` micro-batches are accumulated into each optimizer step.

    A fresh (w, a) config is drawn per *micro*-batch, not per update. That is the point of
    the knob: RSQR's objective is an expectation over data *and* over the bit grid, and at
    accum_steps=1 each update follows a single cell of that grid, so consecutive steps chase
    objectives that genuinely conflict (the w4a4 gradient against the w8a8 one) instead of
    their average. Accumulating over a fresh draw per micro-batch makes the applied gradient
    an unbiased estimate of the expectation itself. With accum_steps equal to the grid size
    the sampler's without-replacement cycle aligns with the window, so each update is exactly
    one sweep of every config against a different sample.

    The returned loss stays the plain mean over micro-batches, so it is comparable across
    accum_steps settings; only the scaling applied to `backward()` changes.

    `on_step`, if given, is called after every optimizer step (gradients already zeroed).
    It is the attachment point for the private `_probe` hook of `fit`.
    """
    student.train()
    if freeze_bn:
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
                         exempt=exempt, exempt_bits=exempt_bits)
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


@contextmanager
def _bn_batch_stats(student, bn_is_frozen):
    """On a BN-live run, normalise by batch statistics without touching the running buffers.

    Used wherever a no_grad pass must see the function *training* sees: observer seeding
    (so the ranges describe the network being trained) and validation (so it quantizes
    against those same ranges -- in eval mode the two diverge, which is what distorted
    checkpoint selection on Merlin). momentum=0 because train-mode BatchNorm updates its
    buffers even under no_grad, which would silently fold seeding or validation batches
    into the student's statistics. A no-op when BatchNorm is frozen or absent.

    This is self-consistency with training, not with deployment: eval-mode BN is what
    `extract` measures, and `_fp_fidelity` reports that side.
    """
    if bn_is_frozen:
        yield
        return
    saved = []
    for m in student.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            saved.append((m, m.training, m.momentum))
            m.train()
            m.momentum = 0.0
    try:
        yield
    finally:
        for m, was_training, momentum in saved:
            m.train(was_training)
            m.momentum = momentum


@torch.no_grad()
def _validate_epoch(student, loader, configs, teacher_cache, device, use_amp, observers,
                    exempt=(), exempt_bits=8, bn_is_frozen=True):
    """Deterministic val: batch i is evaluated at configs[i % len(configs)], giving
    every bit-width equal representation and a stable, reproducible val loss.

    Observers are frozen here — validation must not move the ranges it is measuring
    against, or the signal would depend on the order val batches happen to arrive in.
    """
    student.eval()
    total, n = 0.0, 0
    with _bn_batch_stats(student, bn_is_frozen):
        for i, (x, pos) in enumerate(loader):
            x = x.to(device)
            z_teacher = teacher_cache[pos].to(device)
            w_bits, a_bits = configs[i % len(configs)]
            ctx = _quant_ctx(student, w_bits, a_bits, observers, update_observers=False,
                             exempt=exempt, exempt_bits=exempt_bits)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16), ctx:
                    z = student(x)
                total += _cosine_loss(z.float(), z_teacher).item()
            else:
                with ctx:
                    z = student(x)
                total += _cosine_loss(z, z_teacher).item()
            n += 1
    return total / max(n, 1)


@torch.no_grad()
def _fp_fidelity(student, loader, teacher_cache, device, use_amp):
    """Full-precision cosine to the teacher over the val set: raw and centred.

    The validation grid holds only quantized cells, so without this nothing during training
    shows how the student's own function drifts from the teacher. Eval mode, i.e. the
    function `extract` measures; for frozen or absent BatchNorm that is the training
    function too. Centred cosine is the one to read on features with a dominant shared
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
    raw = F.cosine_similarity(zs, zt).mean().item()
    cen = F.cosine_similarity(zs - zs.mean(0), zt - zt.mean(0)).mean().item()
    return {"val_fp_cos": raw, "val_fp_cos_centred": cen}


def _probe_context(student, dataset, subset_idx, train_pos, val_pos, teacher_cache,
                   batch_size, collate, device, use_amp, observers, exempt, exempt_bits,
                   bn_is_frozen, total_steps):
    """What the private `_probe` hook of `fit` gets to see (see `fit`'s docstring).

    The val inputs are staged on `device` once, by indexing the dataset directly: a
    DataLoader would draw its base seed from torch's global RNG on every pass, and the
    probe must leave the training trajectory bit-for-bit unchanged. That also takes
    dataloading off the per-probe cost entirely.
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
                with _bn_batch_stats(student, bn_is_frozen):
                    ctx = (nullcontext() if w_bits is None and a_bits is None else
                           _quant_ctx(student, w_bits, a_bits, observers,
                                      update_observers=False,
                                      exempt=exempt, exempt_bits=exempt_bits))
                    with ctx:
                        for x in inputs:
                            if use_amp:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                    z = student(x)
                            else:
                                z = student(x)
                            zs.append(z.float().cpu())
            finally:
                student.train(was_training)
                if bn_is_frozen:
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
    auditable rather than assumed."""
    los = [o.lo for o in observers.values() if o.ready]
    his = [o.hi for o in observers.values() if o.ready]
    if not los:
        return None
    return {"n_ready": len(los),
            "lo_median": float(np.median(los)), "hi_median": float(np.median(his)),
            "hi_max": float(np.max(his)), "lo_min": float(np.min(los))}


def _write_artifacts(out, epoch, avg, state_dict, loss_curve, meta):
    """Persist the current best checkpoint + loss curve so far.

    Called every time a new best is found (not just at the end), so a walltime kill
    or node fault on a long run loses at most the epochs since the last improvement,
    never the whole run — state_dict is already CPU-resident, so this is a plain
    torch.save, no extra device transfer.
    """
    torch.save({"epoch": epoch, "student": state_dict}, out / "checkpoint_best.pt")
    _write_results(out, epoch, avg, loss_curve, meta)


def _write_results(out, epoch, avg, loss_curve, meta):
    """results.json alone. Written every epoch — it is small, and a curve that stops at the
    last improvement hides exactly the epochs where a run goes wrong."""
    with open(out / "results.json", "w") as f:
        json.dump({**meta, "best_epoch": epoch, "best_avg_val": avg,
                   "loss_curve": loss_curve}, f, indent=2)


# ── public API ───────────────────────────────────────────────────────────────

def _teacher_cache_key(caller_key, seed, n_dataset, subset_idx) -> str:
    """Identity of a teacher cache: whose features, over which samples, in which order.

    `subset_idx` is a seeded permutation, so it carries the row order; the caller's key
    carries what `fit` cannot see (which teacher, which named scans). Positions alone are
    not enough: every replicate trains on a Subset of the same length, so their positions
    coincide exactly while the scans behind them do not.
    """
    h = hashlib.sha256()
    h.update(f"{caller_key or ''}|seed={seed}|n={n_dataset}|".encode())
    h.update(np.asarray(subset_idx, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def _key_path(cache_file: Path) -> Path:
    return cache_file.with_name(cache_file.name + ".key")


def _write_teacher_cache_key(cache_file: Path, key: str) -> None:
    tmp = _key_path(cache_file).with_name(_key_path(cache_file).name + f".tmp.{os.getpid()}")
    tmp.write_text(key + "\n")
    os.replace(tmp, _key_path(cache_file))


def _check_teacher_cache_key(cache_file: Path, key: str, legacy_ok: bool) -> None:
    """Refuse a cache written for a different teacher, sample set or seed.

    A cache without a key predates this check. It is accepted only under the contract it
    was written under -- no caller key and the historical seed -- and refused otherwise:
    failing closed costs one recomputation, failing open costs a whole training run
    against the wrong targets.
    """
    path = _key_path(cache_file)
    if not path.exists():
        if legacy_ok:
            print(f"[rsqr] teacher cache {cache_file} has no key (written before keys "
                  f"existed); accepted under the legacy seed-{_SEED} contract")
            return
        raise ValueError(
            f"teacher cache at {cache_file} carries no key, so it cannot be shown to match "
            f"this run's teacher, scans and seed. Delete it or point at a fresh path.")
    stored = path.read_text().strip()
    if stored != key:
        raise ValueError(
            f"teacher cache at {cache_file} was written for key {stored} but this run is "
            f"{key}: a different teacher, scan set or seed. Its rows are the wrong targets "
            f"for this run even though the shape matches — delete it or use a per-run path.")


def fit(
    model: nn.Module,
    dataset: Dataset,
    *,
    w_bits: Tuple[int, int] = (2, 8),
    a_bits: Optional[Tuple[int, int]] = (4, 8),
    epochs: int = 15,
    lr: float = 1e-4,
    batch_size: int = 16,
    accum_steps: int = 1,
    n_train: int = -1,
    val_frac: float = 0.1,
    collate_fn: Optional[Callable] = None,
    output_dir: Optional[str] = None,
    device: Optional[torch.device] = None,
    early_stopping: bool = True,
    freeze_bn: bool = True,
    teacher_cache_path: Optional[str] = None,
    teacher_cache_key: Optional[str] = None,
    seed: int = _SEED,
    exempt: Sequence[str] = (),
    exempt_bits: int = 8,
    _probe=None,
) -> nn.Module:
    """Fine-tune a quantization-robust copy of `model`.

    Args:
        model:      nn.Module whose forward returns a [B, D] feature tensor. Left
                    untouched — RSQR trains a deepcopy.
        dataset:    torch Dataset; dataset[i][0] is fed to the model (rest ignored).
        w_bits:     inclusive (min, max) weight bit-width range to sample over.
        a_bits:     inclusive (min, max) activation bit-width range to sample over, or
                    None for a weight-only run (activations stay in full precision).
        epochs:     max epochs (early stopping may halt sooner).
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
        val_frac:   fraction held out for the early-stopping signal.
        collate_fn: optional; batches a list of model inputs. Only needed for datasets
                    that require custom batching (variable-size inputs).
        output_dir: if given, save best checkpoint + loss curve here; else write nothing.
        device:     defaults to CUDA if available, then Apple-Silicon MPS, else CPU.
        early_stopping:
                    False runs the full `epochs` budget. Use it when the LR schedule
                    matters: `CosineAnnealingLR(T_max=epochs)` anneals to zero at `epochs`
                    regardless of when training stops, so an early stop selects a
                    checkpoint at a non-annealed LR, and two runs that stop at different
                    epochs are not directly comparable.
        freeze_bn:  put every BatchNorm in eval mode for training (the default, and what
                    every backbone before Merlin used). Set False to train with BatchNorm
                    live, i.e. normalising by *batch* statistics.

                    This is not a stylistic knob. Train-mode BatchNorm divides each channel
                    by its own batch std, which makes the network's function exactly
                    invariant to the scale of every preceding conv weight. Freeze it and
                    that invariance is gone: the buffers become constants, and because the
                    cosine loss is itself scale-invariant, the overall-gain direction
                    becomes a flat direction of the objective that Adam walks freely. On a
                    shallow CNN this leaks slowly (STL-10 ResNet18, 20 layers, observer
                    drift x0.85-x3.8 over 50 epochs). On Merlin -- 155 layers, no other
                    normalisation -- it compounds to overflow: measured x4.8e13 activation
                    growth and a non-finite feature norm within 150 optimizer steps, while
                    the loss still read 0.02 because it cannot see scale. `../qit` hit the
                    same wall and made freezing opt-in for exactly this reason (its
                    `--freeze_bn` help: "empirically causes divergence on Merlin").

                    Live BatchNorm means the running statistics drift during training, so
                    the student's own final buffers -- not the teacher's -- are part of what
                    it learned and must be what is folded for evaluation.
        teacher_cache_path:
                    optional .pt path for the cached teacher features. Written if absent,
                    loaded if present. The cache depends on the teacher, the samples, and
                    `seed` (which fixes the row order), so runs sharing all three can reuse
                    it — which also removes a source of run-to-run variation.
        teacher_cache_key:
                    caller's identity for the teacher and the samples (the harness hashes
                    the teacher checkpoint and the ordered scan names). Combined with
                    `seed` and the subset order into a key stored beside the cache, and a
                    cache whose key differs is refused. Without it, two replicates with the
                    same number of training scans would share a cache by row count alone —
                    same shape, wrong teacher targets, nothing raised.
        seed:       seeds the label-free 90/10 split, the row order of the teacher cache,
                    the batch order, and torch's global RNG. It deliberately does NOT
                    touch Python's `random`, which drives `BitWidthSampler`: the per-step
                    (w, a) draw stays nondeterministic by design, so a run is reproducible
                    in its data but not in its bit-width sequence.
        _probe:     PRIVATE, not part of the public surface; None (the default) changes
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
        The trained student (a new nn.Module; the input `model` is unchanged).
    """
    if accum_steps < 1:
        raise ValueError(f"accum_steps must be >= 1, got {accum_steps}")
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")  # Apple Silicon GPU (Metal)
        else:
            device = torch.device("cpu")
    use_amp = device.type == "cuda"  # bf16 autocast: CUDA only (safe/off elsewhere)
    pin = device.type == "cuda"
    out = Path(output_dir) if output_dir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    # ── copies: frozen teacher, trainable student; original model untouched ──
    teacher = copy.deepcopy(model).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(model).to(device)

    # `freeze_bn` is what the caller asked for; `bn_is_frozen` is what actually happened.
    # They differ on a model with no BatchNorm at all (a folded T*), where the request is
    # moot -- worth keeping distinct so results.json does not report a BN-free checkpoint
    # as having trained with "BatchNorm live".
    n_bn = sum(1 for m in student.modules()
               if isinstance(m, nn.modules.batchnorm._BatchNorm))
    n_frozen = _freeze_bn(student) if freeze_bn else 0
    bn_is_frozen = n_frozen > 0
    if n_bn and not bn_is_frozen:
        print(f"[rsqr] BatchNorm LIVE on {n_bn} layers (freeze_bn=False): batch statistics "
              f"anchor the activation scale, and the running buffers will drift — fold the "
              f"student's OWN final buffers for evaluation, never the teacher's.")

    # ── seeding: data order reproducible, bit-width draw not ────────────────
    # `random` is left alone on purpose -- see the `seed` docstring.
    torch.manual_seed(seed)
    loader_gen = torch.Generator().manual_seed(seed)

    # ── subset + label-free 90/10 split (random, seeded) ────────────────────
    rng = np.random.default_rng(seed)
    all_idx = rng.permutation(len(dataset))
    n_subset = len(dataset) if n_train < 0 else min(n_train, len(dataset))
    subset_idx = all_idx[:n_subset].tolist()

    perm = rng.permutation(n_subset)
    n_tr = int((1.0 - val_frac) * n_subset)
    train_pos, val_pos = perm[:n_tr], perm[n_tr:]

    # ── cache teacher features once over the whole subset, in order ─────────
    cache_loader = DataLoader(
        _Inputs(dataset, subset_idx), batch_size=batch_size, shuffle=False,
        num_workers=_NUM_WORKERS, pin_memory=pin, collate_fn=_inputs_collate(collate_fn))

    cache_file = Path(teacher_cache_path) if teacher_cache_path else None
    cache_key = _teacher_cache_key(teacher_cache_key, seed, len(dataset), subset_idx)
    if cache_file is not None and cache_file.exists():
        teacher_cache = torch.load(cache_file, map_location="cpu", weights_only=True)
        if teacher_cache.shape[0] != n_subset:
            raise ValueError(
                f"teacher cache at {cache_file} has {teacher_cache.shape[0]} rows but this "
                f"run needs {n_subset}. The cache is only valid for the same model, "
                f"dataset and n_train — delete it or point at a different path.")
        _check_teacher_cache_key(cache_file, cache_key,
                                 legacy_ok=teacher_cache_key is None and seed == _SEED)
        print(f"[rsqr] loaded teacher cache {tuple(teacher_cache.shape)} from {cache_file}")
    else:
        teacher_cache = _cache_teacher_features(teacher, cache_loader, device, use_amp)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            # Write-then-rename: sibling runs sharing this cache may finish caching at the
            # same moment, and rename is atomic on POSIX, so a reader either sees the old
            # file or a complete new one — never a half-written tensor. The contents are
            # identical across those runs anyway (same model, data and seed), so whichever
            # write lands last is equally correct.
            tmp = cache_file.with_suffix(f".tmp.{os.getpid()}")
            torch.save(teacher_cache, tmp)
            os.replace(tmp, cache_file)
            _write_teacher_cache_key(cache_file, cache_key)
            print(f"[rsqr] wrote teacher cache {tuple(teacher_cache.shape)} to {cache_file}")

    collate = _make_collate(collate_fn)
    train_loader = DataLoader(
        _Aligned(dataset, subset_idx, train_pos), batch_size=batch_size, shuffle=True,
        num_workers=_NUM_WORKERS, pin_memory=pin, collate_fn=collate,
        generator=loader_gen)
    val_loader = DataLoader(
        _Aligned(dataset, subset_idx, val_pos), batch_size=batch_size, shuffle=False,
        num_workers=_NUM_WORKERS, pin_memory=pin, collate_fn=collate)

    print(f"[rsqr] device={device.type} amp={use_amp} bn_frozen={n_frozen} "
          f"| n_train={len(train_pos)} n_val={len(val_pos)} "
          f"| w_bits={tuple(w_bits)} "
          f"a_bits={'fp (weight-only)' if a_bits is None else tuple(a_bits)} "
          f"feat_dim={teacher_cache.shape[1]}")
    print(f"[rsqr] early_stopping={early_stopping}")
    if accum_steps > 1:
        steps = -(-len(train_pos) // (batch_size * accum_steps))
        print(f"[rsqr] accum_steps={accum_steps} -> effective batch "
              f"{batch_size * accum_steps}, {steps} optimizer steps/epoch "
              f"(vs {-(-len(train_pos) // batch_size)} at accum_steps=1)")

    # One observer per quantizable layer. An activation *range* does not depend on the
    # bit-width, so a single set serves every config the sampler will draw.
    obs_seed = None
    observers = attach_observers(student)
    if a_bits is not None:
        # Seeded from the train loader: it is what the model actually trains on, and it
        # is the larger of the two, so more of the network is exercised before epoch 1.
        _init_observers(student, train_loader, observers, device, use_amp,
                        _OBS_INIT_BATCHES, exempt=exempt, exempt_bits=exempt_bits,
                        freeze_bn=bn_is_frozen)
        obs_seed = _observer_summary(observers)

    # ── optimizer / scheduler / sampler ─────────────────────────────────────
    optimizer = torch.optim.Adam(student.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=0)
    sampler = BitWidthSampler(tuple(w_bits), None if a_bits is None else tuple(a_bits))
    configs = sampler.configs

    # ── training with moving-average early stopping ─────────────────────────
    val_history: deque = deque(maxlen=_VAL_WINDOW)
    state_buffer: deque = deque(maxlen=_VAL_WINDOW)  # (epoch, cpu state_dict)
    best_avg = float("inf")
    best_state = None
    best_epoch = -1
    no_improve = 0
    loss_curve = []
    meta = {"w_bits": list(w_bits), "a_bits": None if a_bits is None else list(a_bits), "epochs": epochs, "lr": lr,
            "batch_size": batch_size, "accum_steps": accum_steps,
            "n_train": len(train_pos), "n_val": len(val_pos),
            "early_stopping": early_stopping,
            "freeze_bn": freeze_bn, "bn_is_frozen": bn_is_frozen, "n_bn": n_bn,
            "seed": seed, "teacher_cache_key": cache_key,
            "provenance": provenance(config={
                "w_bits": list(w_bits),
                "a_bits": None if a_bits is None else list(a_bits),
                "epochs": epochs, "lr": lr,
                "batch_size": batch_size, "accum_steps": accum_steps,
                "n_train": n_train, "val_frac": val_frac,
                "early_stopping": early_stopping,
                "freeze_bn": freeze_bn},
                seeds={"rsqr_split": seed, "torch": seed,
                       "bit_width_draw": "unseeded (Python random, by design)"})}
    observer_curve = []

    # ── epoch 0: the student before any update ──────────────────────────────
    # A baseline the curve otherwise lacks, and a plumbing check: with BatchNorm frozen or
    # absent the student is an exact copy of the teacher, so val_fp_cos_centred must read
    # 1.0 here. Record-only — kept out of the early-stopping window.
    val0 = _validate_epoch(student, val_loader, configs, teacher_cache, device, use_amp,
                           observers, exempt=exempt, exempt_bits=exempt_bits,
                           bn_is_frozen=bn_is_frozen)
    fid0 = _fp_fidelity(student, val_loader, teacher_cache, device, use_amp)
    loss_curve.append({"epoch": 0, "train_loss": None, "val_loss": val0, **fid0})
    if obs_seed is not None:
        observer_curve.append({"epoch": 0, **obs_seed})
    print(f"[rsqr] epoch   0/{epochs}  (untrained)  val={val0:.4f}  "
          f"fp_cos={fid0['val_fp_cos']:.4f}  fp_cos_c={fid0['val_fp_cos_centred']:.4f}")
    if out is not None:
        _write_results(out, best_epoch, best_avg, loss_curve,
                       {**meta, "observer_curve": observer_curve})

    on_step, step = None, [0]
    if _probe is not None:
        total_steps = epochs * -(-len(train_loader) // accum_steps)
        probe_steps = set(_probe.setup(_probe_context(
            student, dataset, subset_idx, train_pos, val_pos, teacher_cache, batch_size,
            collate, device, use_amp, observers, exempt, exempt_bits, bn_is_frozen,
            total_steps)))
        probed = {0}
        _probe(0)

        def on_step():
            step[0] += 1
            if step[0] in probe_steps:
                probed.add(step[0])
                _probe(step[0])

    for epoch in range(1, epochs + 1):
        train_loss = _train_epoch(student, train_loader, optimizer, sampler,
                                  teacher_cache, device, use_amp, bn_is_frozen, observers,
                                  exempt=exempt, exempt_bits=exempt_bits,
                                  accum_steps=accum_steps, on_step=on_step)
        val_loss = _validate_epoch(student, val_loader, configs,
                                   teacher_cache, device, use_amp, observers,
                                   exempt=exempt, exempt_bits=exempt_bits,
                                   bn_is_frozen=bn_is_frozen)
        scheduler.step()
        snap = _observer_summary(observers)
        if snap is not None:
            observer_curve.append({"epoch": epoch, **snap})

        val_history.append(val_loss)
        state_buffer.append(
            (epoch, {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}))
        avg = sum(val_history) / len(val_history)
        window_full = len(val_history) == _VAL_WINDOW
        is_best = window_full and avg < best_avg

        if is_best:
            best_avg = avg
            no_improve = 0
            # Centered pick: the middle epoch of the improving window.
            best_epoch, best_state = state_buffer[_VAL_WINDOW // 2]
        elif window_full:
            no_improve += 1

        fid = _fp_fidelity(student, val_loader, teacher_cache, device, use_amp)
        loss_curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                           **fid})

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
                    f"overflows. If this backbone has BatchNorm, freeze_bn=True is the "
                    f"likely cause — see the freeze_bn docstring.")
            if grown > _OBS_DRIFT_WARN:
                print(f"[rsqr] WARNING activation ranges {grown:.3g}x their seeded value "
                      f"— the loss cannot see this. Watch for a runaway.")
        marker = f"  *best* (avg={avg:.4f})" if is_best else (
                 f"  (avg={avg:.4f})" if window_full else "")
        print(f"[rsqr] epoch {epoch:3d}/{epochs}  "
              f"train={train_loss:.4f}  val={val_loss:.4f}  "
              f"fp_cos={fid['val_fp_cos']:.4f}  "
              f"fp_cos_c={fid['val_fp_cos_centred']:.4f}{marker}")

        if out is not None:
            if is_best:
                _write_artifacts(out, best_epoch, best_avg, best_state, loss_curve,
                                 {**meta, "observer_curve": observer_curve})
            else:
                _write_results(out, best_epoch, best_avg, loss_curve,
                               {**meta, "observer_curve": observer_curve})

        if early_stopping and window_full and no_improve >= _PATIENCE:
            print(f"[rsqr] early stop: windowed val loss stalled {_PATIENCE} epochs "
                  f"(best avg={best_avg:.4f} @ epoch {best_epoch})")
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
            # rewritten here only so the final loss_curve on disk includes trailing
            # non-best epochs run after it.
            _write_artifacts(out, best_epoch, best_avg, best_state, loss_curve,
                             {**meta, "observer_curve": observer_curve})
    else:
        print("[rsqr] no full early-stopping window completed; returning final student")
        if out is not None:
            torch.save({"epoch": best_epoch, "student": student.state_dict()},
                       out / "checkpoint_best.pt")
            with open(out / "results.json", "w") as f:
                json.dump({**meta, "observer_curve": observer_curve,
                           "best_epoch": best_epoch, "best_avg_val": best_avg,
                           "loss_curve": loss_curve}, f, indent=2)

    if out is not None:
        print(f"[rsqr] wrote {out/'checkpoint_best.pt'} and {out/'results.json'}")

    return student

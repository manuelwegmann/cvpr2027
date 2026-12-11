"""Published backbone against an RSQR student with private BatchNorm, down to W2A4.
Backbones: Merlin and Pillar-0, both with private BN (one set of running statistics per
bit-width cell). Pillar-0 trains on the 8 GPUs of one node (torchrun), one scan per GPU, as one
batch of 8 (METHOD §3, "Several GPUs").

Models, with identical calibration and probing:
    teacher   the backbone as released.
    student   a copy fine-tuned with rsqr.fit over the bit-width grid (--setup main: w 2-8 x
              a 4-8, 35 cells, 1 pass; --setup main3: the same for 3 passes; --setup a2:
              w 2-8 x a 2-8, 49 cells, 3 passes, four more evaluation cells; --setup
              a2_1pass: a2 for 1 pass; --setup low_1pass: w 2-4 x a 2-4, 9 cells, 1 pass,
              evaluated at fp and five low cells). Each BatchNorm holds one set of running statistics
              per cell: Merlin's 155, Pillar-0's 8 (all in the stem).

Training variants (each in its own --out; the result is evaluated as that --out's student):
    train --train-cell W A       every step at one cell instead of sampling the grid.
    train --no-weight-updates    the student's training run with the optimizer's step
                                 removed (no_weight_updates): private statistics and
                                 activation ranges form as in training, the weights stay the
                                 teacher's (checked bitwise).

Steps, run from addons/privbn_lowbit with the PYTHONPATH of submit.sh. --backbone (default
merlin) and --setup (default main) must be the same on every step of a run:

    python -m privbn_lowbit scans   --out <out>                    # CPU, once
    python -m privbn_lowbit train   --out <out>                    # 1 GPU (Merlin)
    torchrun --standalone --nproc-per-node=8 -m privbn_lowbit train --backbone pillar0 ...
    python -m privbn_lowbit select  --out <out> --model teacher    # 1 GPU: calibration, clip
    python -m privbn_lowbit extract --out <out> --model teacher    # 1 GPU (beside training)
    python -m privbn_lowbit select  --out <out> --model student    # after train
    python -m privbn_lowbit extract --out <out> --model student
    python -m privbn_lowbit probe   --out <out>                    # CPU; writes summary.md
    python -m privbn_lowbit report  --out <out>                    # summary.md only

--smoke on any step but scans: a few steps and scans, into <out>/smoke/ (plumbing only).

Evaluation outputs (calib/, selection.*.json, features/, probe_results.csv, summary.md) go to
<out>/eval_qw/ unless --eval-dir names another folder; the student is read from
<out>/train/. Options:
    extract --ranges calibrated   (default) each cell's activation ranges from `select`:
                                  the cell's histograms and the chosen clip.
    extract --ranges observers    the student's training observers from its checkpoint,
                                  frozen, the same for every cell; `select` is not run.
    --bn-from DST=SRC             (select/extract, student) evaluate cell DST with cell
                                  SRC's private statistics, or with SRC 'estimated': DST's
                                  own statistics estimated after training by `bnstats`.
                                  Copied in memory after loading; the checkpoint is not
                                  changed.
    bnstats                       estimate the student's private statistics per cell after
                                  training, the way training sets them.

Add-on patches, in this module's processes only:
    - rsqr.fit._quant_ctx is replaced by one that clips weights by MSE (searched on every
      step) instead of minmax, and tells the private BNs which cell is running. Everything
      else about it (activation observers, exemptions) is rsqr.fit's.
    - Merlin's in-block gradient checkpointing is off (private_bn.no_block_checkpoint): its
      recompute runs outside the quantized context, giving full-precision gradients.
    - Pillar-0 (WORLD = 8 GPUs, one scan each): rsqr.fit runs its several-GPU mode (METHOD
      §3). The MSE weight range is cached while a layer's weight tensor is unchanged
      (WCACHE), and each new range is searched once, on one GPU (layers split over the
      GPUs), and shared (`prefill_shared`); same numbers as every GPU searching it.
    - ACCUM > 1 (no backbone uses it now): batch BATCH with ACCUM micro-batches accumulated
      per optimizer step; rsqr.fit.BitWidthSampler holds one cell for all micro-batches of a
      step (StepSampler).
"""
import argparse
import importlib
import json
import os
import platform
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

import private_bn as pbn

SEED = 20261118
EFFECTIVE_BATCH = 8             # scans per optimizer step, every backbone
W_GRID, A_GRID = (2, 8), (4, 8)
GRID_CELLS = [(w, a) for w in range(W_GRID[0], W_GRID[1] + 1)
              for a in range(A_GRID[0], A_GRID[1] + 1)]                 # 35 cells
EVAL_CELLS = [(8, 8), (4, 4), (2, 8), (2, 4)]                           # plus fp
PASSES = 1                      # passes over official train
LR = 1e-5
ROUNDS = 8                      # validation rounds over the run (logging only)
N_ES = len(GRID_CELLS) * EFFECTIVE_BATCH  # 280 scans: fit validates scan i at cell i % 35
N_ES_BASE = 280                 # the main run's es scans: the first 280 of the seeded draw

# Per setup. configure_setup() binds GRID_CELLS, EVAL_CELLS, PASSES and N_ES from these;
# every function reads them at call time. 'main' is the module defaults. 'a2': activations
# sampled from 2 bits up (w 2-8 x a 2-8, 49 cells, one private BN set each), 3 passes over
# official train, four more evaluation cells; all else as 'main', including the activation
# range rule (one EMA percentile range per layer, shared by all cells). fit needs one
# validation batch per cell, so es grows to 49 x 8 = 392: main's 280 plus the next 112 of
# the same draw after the select scans, which leaves calib and select (the teacher's
# calibration and clip selection) as in main.
SETUPS = {
    "main": dict(A_GRID=(4, 8), EXTRA_EVAL=(), PASSES=1),
    "a2": dict(A_GRID=(2, 8), EXTRA_EVAL=((8, 2), (4, 2), (2, 2), (3, 3)), PASSES=3),
    # 'main3': main's grid, cells, scans and es, for 3 passes (5,688 steps), the same budget
    # as a2, so main3 and a2 differ in the activation grid only.
    "main3": dict(A_GRID=(4, 8), EXTRA_EVAL=(), PASSES=3),
    # 'a2_1pass': a2 for one pass (1,896 steps), the budget of main, so a2_1pass and main
    # differ in the activation grid only. Lists as a2's.
    "a2_1pass": dict(A_GRID=(2, 8), EXTRA_EVAL=((8, 2), (4, 2), (2, 2), (3, 3)), PASSES=1),
    # 'low_1pass' (agreed 2026-12-08): weights AND activations sampled from 2-4 bits only
    # (9 cells, one private BN set each), one pass (1,896 steps, main's budget). Evaluated
    # at fp and the a2 setups' cells inside this grid (EVAL replaces main's four: W8A8 and
    # W2A8 lie outside it and would keep published BN). es = 9 x 8 = 72, the first 72 of
    # main's draw; select and calib as main's. All else as main.
    "low_1pass": dict(W_GRID=(2, 4), A_GRID=(2, 4),
                      EVAL=((4, 4), (2, 4), (4, 2), (2, 2), (3, 3)), PASSES=1),
}
SETUP = "main"
OBS_SEED_SCANS = 32 * EFFECTIVE_BATCH     # observers seeded on 256 FP scans (fit: 32 batches)
N_SELECT = 256                  # clip-selection scans
CLIPS = (99.0, 99.9, 99.99)     # activation clip candidates (two-sided percentiles)
W_POLICY = "mse"
MIN_POS = MIN_NEG = 50
PROBE_FOLDS, PROBE_REPEATS = 5, 5
MODELS = ("teacher", "student")            # the pair probe/report compare
EVAL_DIR = "eval_qw"            # histograms recorded with the cell's quantized weights
QUANT_SCANS = Path(__file__).resolve().parents[2] / "runs/backbone_compare/quant/scans.json"

SMOKE_STEPS, SMOKE_VAL_EVERY = 40, 20
SMOKE_CALIB, SMOKE_SELECT, SMOKE_EVAL = 8, 16, 60
SMOKE_MIN, SMOKE_FOLDS, SMOKE_REPEATS = 5, 3, 1


def _pillar0_exempt():
    from rsqr_eval.models.pillar0 import HIGH_PRECISION_LAYERS
    return tuple(HIGH_PRECISION_LAYERS)


# Per backbone. configure() binds these to the module names below; every function reads
# the names at call time. Merlin's values are the module defaults.
BACKBONES = {
    "merlin": dict(
        BACKBONE="merlin", BATCH=8, ACCUM=1, WORLD=1, PRIVATE_BN=True, N_BN=155, WCACHE=False,
        SMOKE_VAL_EVERY=SMOKE_VAL_EVERY,
        EXEMPT=("i3.conv1",), EXEMPT_BITS=8, EVAL_BATCH=4,
        TITLE="Published Merlin vs RSQR student with private BN",
        HIST_PASS=("the cell's weights quantized (symmetric per channel, MSE clip; stem at "
                   "8 bit), activations FP, the cell's BN statistics"),
        BN_EVAL={"teacher": "published running statistics",
                 "student": "fp: published statistics; cell: that cell's private statistics"}),
    # Pillar-0 (agreed 2026-12-07): private BN as Merlin; batch 8 formed by 8 GPUs of one
    # node, one scan each (a batch-1 step alone peaks at 40 GiB). The smoke trains 40 steps
    # in one round, so the steady-state step time is measured over one long stretch.
    "pillar0": dict(
        BACKBONE="pillar0", BATCH=1, ACCUM=1, WORLD=8, PRIVATE_BN=True, N_BN=8, WCACHE=True,
        SMOKE_VAL_EVERY=40,
        EXEMPT=_pillar0_exempt, EXEMPT_BITS=8, EVAL_BATCH=1,
        TITLE="Published Pillar-0 vs RSQR student with private BN",
        HIST_PASS=("the cell's weights quantized (symmetric per channel, MSE clip; stem conv "
                   "and positional-embedding MLPs at 8 bit), activations FP, the cell's BN "
                   "statistics"),
        BN_EVAL={"teacher": "published running statistics",
                 "student": "fp: published statistics; cell: that cell's private statistics"}),
}


def configure(backbone="merlin"):
    """Bind the module-level names of `backbone` (BATCH, ACCUM, EXEMPT, ...)."""
    g = globals()
    for k, v in BACKBONES[backbone].items():
        g[k] = v() if callable(v) else v


configure("merlin")

BASE_EVAL_CELLS = tuple(EVAL_CELLS)
BASE_W_GRID = tuple(W_GRID)


def configure_setup(setup="main"):
    """Bind the names of `setup` (SETUPS): the weight (default 2-8) and activation grids
    and so GRID_CELLS and N_ES, the evaluation cells (the setup's EVAL, else main's four
    then the setup's extra ones) and PASSES."""
    s = SETUPS[setup]
    g = globals()
    g["SETUP"], g["A_GRID"], g["PASSES"] = setup, tuple(s["A_GRID"]), s["PASSES"]
    g["W_GRID"] = tuple(s.get("W_GRID", BASE_W_GRID))
    g["GRID_CELLS"] = [(w, a) for w in range(W_GRID[0], W_GRID[1] + 1)
                       for a in range(A_GRID[0], A_GRID[1] + 1)]
    g["EVAL_CELLS"] = (list(s["EVAL"]) if "EVAL" in s
                       else [*BASE_EVAL_CELLS, *s.get("EXTRA_EVAL", ())])
    g["N_ES"] = len(GRID_CELLS) * EFFECTIVE_BATCH
    assert set(EVAL_CELLS) <= set(GRID_CELLS), (EVAL_CELLS, GRID_CELLS)


configure_setup("main")


def _check_setup(lists, where):
    """The run's lists were made for the active setup: scans.json records a setup other
    than main ('setup'; main's files have none), and es must hold N_ES scans. Catches a
    step run without the --setup its run was made with."""
    got = lists.get("setup", "main")
    if got != SETUP or len(lists.get("es", ())) != N_ES:
        raise SystemExit(f"[privbn_lowbit] {where} was made for setup {got!r} "
                         f"({len(lists.get('es', ()))} es scans); this step runs setup "
                         f"{SETUP!r} ({N_ES}). Pass --setup {got} on every step.")


def key(cell):
    return "fp" if cell is None else f"w{cell[0]}a{cell[1]}"


def train_ranges(train_cell=None):
    """(w_bits, a_bits) ranges handed to rsqr.fit: the grid, or one fixed cell (--train-cell,
    the same cell on every step). The student's network is the same either way (Merlin: one private BN set per grid cell); a fixed-cell run updates
    that cell's statistics only, and the other cells' sets stay at the published ones."""
    if train_cell is None:
        return W_GRID, A_GRID
    c = tuple(train_cell)
    if c not in GRID_CELLS:
        raise SystemExit(f"[privbn_lowbit] train cell {c} is not in the grid")
    return (c[0], c[0]), (c[1], c[1])


def _fit():
    return importlib.import_module("rsqr.fit")       # `rsqr.fit` the attribute is a function


# ── the training-quantizer patch ───────────────────────────────────────────

@contextmanager
def _in_cell(cell, inner):
    prev, pbn.Cell.now = pbn.Cell.now, cell
    try:
        with inner:
            yield
    finally:
        pbn.Cell.now = prev


class VersionedRanges(dict):
    """A weight_range_cache for training. rsqr.ptq caches a layer's weight range under
    (id(layer), spec); this cache answers only while that layer's weight tensor is the one
    the range was computed from, i.e. its in-place version counter is unchanged. Any write
    to the weight (the optimizer's step, load_state_dict) bumps the counter and the range
    is searched again. So the ranges are exactly those of a search on every entry; only the
    repeats within an optimizer step (its micro-batches) and within a validation round are
    saved. hits/misses are counted for status.json."""

    def __init__(self):
        super().__init__()
        self.reset()

    def __contains__(self, k):
        e = dict.get(self, k)
        ok = e is not None and e[0]() is not None and e[1] == e[0]()._version
        if ok:
            self.hits += 1
        else:
            self.misses += 1
        return ok

    def __getitem__(self, k):
        return dict.__getitem__(self, k)[2]

    def bind(self, model):
        """Map id(layer) -> its weight, so __setitem__ can stamp the version. Drops every
        entry: the cache belongs to one network (rsqr.fit trains a deepcopy)."""
        import weakref
        from rsqr.ptq import QUANTIZABLE
        self.clear()
        self._w = {id(m): weakref.ref(m.weight) for m in model.modules()
                   if isinstance(m, QUANTIZABLE)}
        self.model_id = id(model)
        return self

    def reset(self):
        self.clear()
        self._w, self.model_id = {}, None
        self.hits = self.misses = 0

    def __setitem__(self, k, v):
        w = self._w[k[0]]
        dict.__setitem__(self, k, (w, w()._version, v))

    def fresh(self, k):
        """Like `k in self`, without counting a hit or a miss."""
        e = dict.get(self, k)
        return e is not None and e[0]() is not None and e[1] == e[0]()._version


WRANGE = VersionedRanges()


def _dist():
    return importlib.import_module("rsqr.dist")


def prefill_shared(student, base_spec, exempt, exempt_bits):
    """Several GPUs: before a quantized forward, every layer whose MSE weight range is not
    in WRANGE for its current weights (after an optimizer step: all of them) gets it searched
    once, on one rank (layers dealt round-robin in module order), and the result copied to
    every rank (rsqr.dist.share: exact). The forward then finds every range in the cache.
    The values are those every rank would compute itself (same function, same weights,
    which the per-step guard checks are the same on every rank); only the repeats are
    saved. Every rank must call this at the same point (it is a collective)."""
    from rsqr.ptq import QUANTIZABLE, layer_spec, weight_absmax
    d = _dist()
    if base_spec.w_bits is None:
        return
    todo = []
    for name, layer in student.named_modules():
        if not isinstance(layer, QUANTIZABLE):
            continue
        sp = layer_spec(name, base_spec, exempt, exempt_bits)
        if sp.w_bits is not None and not WRANGE.fresh((id(layer), sp)):
            todo.append((layer, sp))
    d._check_equal_sizes(len(todo), "layers whose weight range is due")
    if not todo:
        return

    def search(layer, sp):
        def fn():
            with torch.no_grad():
                return weight_absmax(layer.weight, sp)
        return fn
    vals = d.share([search(l, sp) for l, sp in todo],
                   [torch.Size((l.weight.shape[0], 1)) for l, _ in todo],
                   torch.float32, todo[0][0].weight.device)
    for (layer, sp), v in zip(todo, vals):
        WRANGE[(id(layer), sp)] = v.to(layer.weight.dtype)


def _init_several():
    """Pillar-0 (WORLD > 1): join the torchrun process group (NCCL, one GPU per process).
    Only rank 0 prints and writes; the others' stdout and progress bars are silenced.
    Returns whether this run is a several-GPU run."""
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if WORLD == 1:
        if ws > 1:
            raise SystemExit(f"[privbn_lowbit] {BACKBONE} trains on one GPU; launched with "
                             f"WORLD_SIZE={ws}")
        return False
    if ws != WORLD:
        raise SystemExit(f"[privbn_lowbit] {BACKBONE} trains on {WORLD} GPUs as one batch: "
                         f"launch with torchrun --standalone --nproc-per-node={WORLD} "
                         f"(WORLD_SIZE={ws})")
    import datetime
    import torch.distributed as tdist
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    tdist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30),
                             device_id=torch.device("cuda", local))
    if tdist.get_rank() != 0:
        sys.stdout = open(os.devnull, "w")
        os.environ["RSQR_PROGRESS_INTERVAL"] = "0"
    return True


def node_memory_peak_gib():
    """Peak memory of this job's cgroup (all processes of the job: every rank and every
    loader worker), from cgroup v2's memory.peak, in GiB; None where it cannot be read."""
    try:
        rel = open("/proc/self/cgroup").read().strip().split("::", 1)[1]
    except (OSError, IndexError):
        return None
    p = Path("/sys/fs/cgroup") / rel.lstrip("/")
    best = None
    while p != Path("/sys/fs/cgroup") and p != p.parent:
        f = p / "memory.peak"
        if f.exists():
            try:
                v = int(f.read_text().split()[0]) / 2**30
                best = v if best is None else max(best, v)
            except (OSError, ValueError):
                pass
            if p.name.startswith("job_"):
                break
        p = p.parent
    return best


def _track(student):
    """Point the weight-range cache and the step guard at the network rsqr.fit is
    training (its deepcopy of the model), the first time the quantizer sees it."""
    if WRANGE.model_id == id(student):
        return
    from rsqr.ptq import QUANTIZABLE
    WRANGE.bind(student)
    StepSampler.watch = tuple(m.weight for m in student.modules()
                              if isinstance(m, QUANTIZABLE) and m.weight.requires_grad)


class StepSampler:
    """rsqr.fit.BitWidthSampler drawn once per optimizer step: each draw is held for ACCUM
    consecutive micro-batches, so all scans of one step run the same cell, as in one batch.
    fit feeds whole steps per round (it raises otherwise), so the count stays aligned.

    Guard: every new draw after the first must find the watched weights changed since the
    previous draw (the optimizer stepped in between). If version counters did not move on
    writes, VersionedRanges would serve stale ranges; this raises instead."""

    watch = ()                                # weight tensors, set by train()

    def __init__(self, base, accum):
        self.base, self.accum, self.n, self.cell, self._v = base, accum, 0, None, None

    def _versions(self):
        return tuple(w._version for w in self.watch)

    def sample(self):
        if self.n % self.accum == 0:
            v = self._versions()
            if self._v is not None and self.watch and v == self._v:
                raise RuntimeError("[privbn_lowbit] weights unchanged between optimizer steps "
                                   "(version counters); the weight-range cache would be stale")
            self._v = v
            self.cell = self.base.sample()
        self.n += 1
        return self.cell

    @property
    def configs(self):
        return self.base.configs


def patch_fit():
    """Replace rsqr.fit._quant_ctx: rsqr.fit's own quantizer except that weights are
    clipped by MSE (searched again on each entry, i.e. each step, without gradient)
    instead of minmax, and the private BNs are told which cell is running. With WCACHE
    the MSE range is kept while the weights are unchanged (VersionedRanges). With
    ACCUM > 1, rsqr.fit.BitWidthSampler holds one cell per optimizer step (StepSampler)
    and the observers are seeded on OBS_SEED_SCANS scans. Idempotent."""
    rf = _fit()
    if ACCUM > 1 and not getattr(rf.BitWidthSampler, "_privbn_lowbit", False):
        base_cls = rf.BitWidthSampler

        def sampler(w_bits, a_bits):
            return StepSampler(base_cls(w_bits, a_bits), ACCUM)
        sampler._privbn_lowbit = True
        rf.BitWidthSampler = sampler
    # Batches of the whole batch (BATCH x WORLD scans): Merlin 32 x 8, Pillar-0 32 x (8 x 1).
    rf._OBS_INIT_BATCHES = OBS_SEED_SCANS // (BATCH * WORLD)
    if getattr(rf._quant_ctx, "_privbn_lowbit", False):
        return
    from rsqr.ptq import QuantSpec

    def ctx(student, w_bits, a_bits, observers, update_observers, exempt=(), exempt_bits=8,
            w_policy=None):
        # w_policy (fit's w_clip) is not read: the add-on's quantizer is W_POLICY always.
        spec = QuantSpec(w_bits=w_bits, a_bits=a_bits, w_policy=W_POLICY,
                         a_policy="percentile")
        if WCACHE or ACCUM > 1:
            _track(student)
        if WCACHE and _dist().enabled():
            prefill_shared(student, spec, exempt, exempt_bits)
        cache = ({"freeze_weights": True, "weight_range_cache": WRANGE} if WCACHE else {})
        return _in_cell((w_bits, a_bits), rf._static_quantized_forward(
            [student], spec, calibration=None, observers=observers,
            update_observers=update_observers, exempt=exempt, exempt_bits=exempt_bits,
            **cache))

    ctx._privbn_lowbit = True
    rf._quant_ctx = ctx


# ── models ─────────────────────────────────────────────────────────────────

def build(model: str, cells=None):
    """'teacher': the backbone as released. 'student' (untrained): the same, with private
    BN for Merlin over `cells` (default GRID_CELLS); for Pillar-0 the same network (its BNs
    are frozen by rsqr.fit)."""
    from bbc import models
    if model not in MODELS:
        raise SystemExit(f"[privbn_lowbit] unknown model {model!r}")
    if BACKBONE == "merlin":
        pbn.no_block_checkpoint()
    net = models.get(BACKBONE).build()
    n_bn = sum(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in net.modules())
    if n_bn != N_BN:
        raise RuntimeError(f"[privbn_lowbit] {BACKBONE} has {n_bn} BatchNorms, expected {N_BN}")
    if model == "student" and PRIVATE_BN:
        n = pbn.add_private_bn(net, GRID_CELLS if cells is None else cells)
        if n != N_BN:
            raise RuntimeError(f"[privbn_lowbit] replaced {n} BatchNorms, expected {N_BN}")
    return net


def load(model: str, root: Path, dev):
    """The model as evaluated: the teacher, or the final student of `train`. fp32, eval.

    A student trained under another setup (e.g. the main-grid fixed-W2A4 student evaluated
    at low_1pass's cells) holds private statistics for other cells than GRID_CELLS. It is
    built over GRID_CELLS plus its own cells; grid cells it does not hold start at the
    published statistics, as an untrained cell's do, and are listed in `net.absent_cells`
    (select/extract refuse to evaluate them unless --bn-from gives them statistics)."""
    from rsqr.private_bn import cells_in
    net = build(model)
    absent = []
    if model == "student":
        path = root / "train" / "checkpoint_best.pt"
        if not path.exists():
            raise SystemExit(f"[privbn_lowbit] no student at {path}; run train first")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["epoch"] != -1:
            raise SystemExit(f"[privbn_lowbit] {path} is round {ck['epoch']}, not the final "
                             f"student")
        have = cells_in(ck["student"]) if PRIVATE_BN else []
        if not have or set(have) == set(GRID_CELLS):
            net.load_state_dict(ck["student"], strict=True)
        else:
            absent = [c for c in GRID_CELLS if c not in have]
            net = build(model, [*GRID_CELLS, *(c for c in have if c not in GRID_CELLS)])
            miss, unexp = net.load_state_dict(ck["student"], strict=False)
            want = {f"{n}.{s}_{key(c)}" for n, _ in _private_bns(net) for c in absent
                    for s in ("mean", "var")}
            if unexp or set(miss) != want:
                raise RuntimeError(f"[privbn_lowbit] {path}: unexpected keys {list(unexp)[:3]}, "
                                   f"missing {sorted(set(miss) ^ want)[:3]}")
            print(f"[privbn_lowbit] {path} holds no private statistics for "
                  f"{[key(c) for c in absent]} (trained under another setup): published "
                  f"statistics there until --bn-from replaces them", flush=True)
    net.absent_cells = absent
    net.to(dev).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    assert all(p.dtype == torch.float32 for p in net.parameters())
    return net


def qspec(cell, clip):
    from rsqr.ptq import QuantSpec
    return QuantSpec(w_bits=cell[0], a_bits=cell[1], w_policy=W_POLICY,
                     a_policy="percentile", a_percentile=float(clip))


def wspec(cell):
    """Weights as in the cell, activations FP: the pass the histograms are recorded in."""
    from rsqr.ptq import QuantSpec
    return QuantSpec(w_bits=cell[0], a_bits=None, w_policy=W_POLICY)


def record_histograms(net, cell, xs, dev, wcache=None, n=None):
    """Activation histograms of `net` at `cell` on the scans `xs` (a list, or an iterable
    of `n` scans): the cell's weights quantized, activations FP, the cell's BN statistics
    (Cell.now = cell).

    Not FP weights: a private-BN student's cell statistics belong to its quantized weights
    only. FP weights with W2 statistics are a network the student never ran; on Merlin its
    activations grow to ~1e13 by layer4, so every clip range is astronomic and the
    quantized features come out constant. The teacher is recorded the same way so that
    calibration stays identical for both models."""
    from rsqr.ptq import calibrate, quantized_forward
    n = len(xs) if n is None else n
    prev, pbn.Cell.now = pbn.Cell.now, cell
    try:
        with quantized_forward([net], wspec(cell), None, weight_range_cache=wcache,
                               exempt=EXEMPT, exempt_bits=EXEMPT_BITS):
            cal = calibrate(net, ((x,) for x in xs), n_batches=-1, device=dev)
    finally:
        pbn.Cell.now = prev
    if cal.n_batches != n:
        raise SystemExit(f"[privbn_lowbit] calibrated on {cal.n_batches} of {n} scans")
    return cal


def drift(model, cells=None):
    """How far each cell's private statistics moved from the published ones: per cell and
    stage, the median over BNs of the median over channels of |log(var_cell / var_pub)| and |mean shift| / sigma_pub."""
    out = {}
    for c in (GRID_CELLS if cells is None else cells):
        rows = {s: ([], []) for s in pbn.STAGES}
        for name, m in model.named_modules():
            if isinstance(m, pbn.PrivateBN):
                mean, var = m.stats(c)
                sd = (m.running_var + m.eps).sqrt()
                rows[pbn.stage_of(name)][0].append(
                    float(((var + m.eps) / (m.running_var + m.eps)).log().abs().median()))
                rows[pbn.stage_of(name)][1].append(
                    float(((mean - m.running_mean).abs() / sd).median()))
        out[key(c)] = {s: [float(np.median(v)), float(np.median(mu))]
                       for s, (v, mu) in rows.items() if v}
    return out


# ── scans ──────────────────────────────────────────────────────────────────

def _official():
    """(train, val, test): sorted names of the project's Merlin index per official split."""
    from bbc.scans import split_of
    from rsqr_eval.data import merlin_index
    names = merlin_index.build().names
    split = split_of()
    return tuple(sorted(n for n in names if split.get(n) == s) for s in ("train", "val", "test"))


def make_scans(out, quant_scans=QUANT_SCANS, labels_csv=None, same_as=None):
    """Fix the scan lists and the admitted conditions once, from label counts only.
    `same_as`: another run's scans.json the new lists must equal (Pillar-0 uses Merlin's)."""
    from bbc.scans import admit
    out = Path(out)
    for f in ("scans.json", "conditions.json"):
        if (out / f).exists():
            raise SystemExit(f"[privbn_lowbit] {out / f} exists; the lists are fixed once. "
                             f"Remove it deliberately to redo.")
    train, val, test = _official()
    q = json.load(open(quant_scans))
    if q["val"] != val or q["test"] != test:
        raise SystemExit(f"[privbn_lowbit] {quant_scans}: val/test differ from the index")
    calib = q["calib"]
    if not set(calib) <= set(val):
        raise SystemExit("[privbn_lowbit] calibration scans outside official val")
    rest = sorted(set(val) - set(calib))
    perm = np.random.default_rng(SEED).permutation(rest).tolist()
    # es: the first N_ES_BASE of the draw, then (setup a2) the ones after select, so that
    # select is the same 256 scans in every setup. Main: es = perm[:280], as always. A
    # smaller grid (low_1pass, 72) takes the first N_ES of main's es.
    after = N_ES_BASE + N_SELECT
    es = sorted(perm[:min(N_ES, N_ES_BASE)] + perm[after:after + max(0, N_ES - N_ES_BASE)])
    sel = sorted(perm[N_ES_BASE:after])
    if len(es) != N_ES:
        raise SystemExit(f"[privbn_lowbit] {len(es)} es scans, need {N_ES}")
    adm_v, cnt_v = admit(val, labels_csv, MIN_POS, MIN_NEG)
    adm_t, cnt_t = admit(test, labels_csv, MIN_POS, MIN_NEG)
    admitted = [c for c in adm_v if c in set(adm_t)]
    out.mkdir(parents=True, exist_ok=True)
    if same_as is not None:          # another run's lists: must be these, exactly
        ref = json.load(open(same_as))
        mine = {"train": train, "val": val, "test": test, "calib": calib, "es": es,
                "select": sel}
        # A run of another setup: main's 280 es may lie inside this one's (a2's 392), or
        # this one's inside them (low_1pass's 72); every other list must be equal.
        sub_es = (ref.get("setup", "main") != SETUP and isinstance(ref.get("es"), list) and
                  len(ref["es"]) == N_ES_BASE and
                  (set(ref["es"]) <= set(es) or set(es) <= set(ref["es"])))
        bad = [k for k in mine if ref.get(k) != mine[k] and not (k == "es" and sub_es)]
        if bad:
            raise SystemExit(f"[privbn_lowbit] {same_as}: lists differ ({bad})")
    es_rule = (f"es ({N_ES}) and select ({N_SELECT}) = the first and next of "
               f"numpy default_rng({SEED}).permutation(sorted(val - calib))"
               if N_ES == N_ES_BASE else
               f"select ({N_SELECT}) = positions {N_ES_BASE}-{after - 1} and es ({N_ES}) = "
               f"positions 0-{N_ES - 1} of numpy default_rng({SEED}).permutation(sorted(val "
               f"- calib)) (setup {SETUP}: main's select, the first {N_ES} of main's es)"
               if N_ES < N_ES_BASE else
               f"select ({N_SELECT}) = positions {N_ES_BASE}-{after - 1} and es ({N_ES}) = "
               f"positions 0-{N_ES_BASE - 1} and {after}-{after + N_ES - N_ES_BASE - 1} of "
               f"numpy default_rng({SEED}).permutation(sorted(val - calib)) (setup {SETUP}: "
               f"main's es and select, plus the next {N_ES - N_ES_BASE} for es)")
    json.dump({"train": train, "val": val, "test": test, "calib": calib, "es": es,
               "select": sel, **({"setup": SETUP} if SETUP != "main" else {}),
               "rule": (f"official split of the project's index; calib = bbc.quant's "
                        f"{len(calib)} val scans ({q.get('calib_rule')}); {es_rule}")},
              open(out / "scans.json", "w"), indent=1)
    json.dump({"rule": f"n_pos >= {MIN_POS} and n_neg >= {MIN_NEG} on official val AND on "
                       f"official test, -1 masked",
               "admitted": admitted,
               "counts_val": cnt_v.to_dict(orient="records"),
               "counts_test": cnt_t.to_dict(orient="records")},
              open(out / "conditions.json", "w"), indent=1)
    print(f"[privbn_lowbit] train {len(train)}, val {len(val)} (calib {len(calib)}, es "
          f"{len(es)}, select {len(sel)}), test {len(test)}; {len(admitted)} conditions "
          f"admitted -> {out}")


def _root(args) -> Path:
    """Training outputs (train/) live here."""
    return Path(args.out) / ("smoke" if args.smoke else "")


def _eval_root(args) -> Path:
    """Evaluation outputs: calib/, selection.*.json, features/, probe_results.csv,
    summary.md. EVAL_DIR unless --eval-dir names another folder."""
    return _root(args) / (getattr(args, "eval_dir", None) or EVAL_DIR)


ESTIMATED = "estimated"
BNSTATS = "bnstats"                 # <out>/train/bnstats.pt, .json: written by `bnstats`


def _bn_dir(root):
    """Where `bnstats` writes, and --bn-from ...=estimated reads, the student's estimates:
    beside its checkpoint."""
    return root / "train"


def parse_bn_from(items):
    """['w2a8=w2a4', 'w4a4=estimated'] -> {(2, 8): (2, 4), (4, 4): 'estimated'}: evaluate
    cell DST with cell SRC's private statistics, or with DST's own statistics estimated after
    training by `bnstats` (train/bnstats.pt). DST an evaluation cell, SRC a grid cell or
    'estimated', DST != SRC."""
    import re
    out = {}
    for it in items or ():
        m = re.fullmatch(rf"w(\d)a(\d)=(?:w(\d)a(\d)|({ESTIMATED}))", it)
        if not m:
            raise SystemExit(f"[privbn_lowbit] --bn-from {it!r}: expected e.g. w2a8=w2a4 "
                             f"or w4a4={ESTIMATED}")
        dst = (int(m[1]), int(m[2]))
        src = m[5] if m[5] else (int(m[3]), int(m[4]))
        if dst not in EVAL_CELLS or (isinstance(src, tuple) and src not in GRID_CELLS) or \
                dst == src or dst in out:
            raise SystemExit(f"[privbn_lowbit] --bn-from {it!r}: DST must be one of "
                             f"{[key(c) for c in EVAL_CELLS]} (once), SRC a grid cell or "
                             f"{ESTIMATED}, DST != SRC")
        out[dst] = src
    return out


def _src_key(src):
    return src if isinstance(src, str) else key(src)


def _src_txt(s, private=True):
    """'w2a4' -> "w2a4's private" ("w2a4's"), 'estimated' -> 'its own, estimated after
    training,'."""
    if s == ESTIMATED:
        return "its own, estimated after training,"
    return f"{s}'s" + (" private" if private else "")


def _private_bns(net):
    return [(n, m) for n, m in net.named_modules() if isinstance(m, pbn.PrivateBN)]


def bn_from(net, mapping, est=None):
    """Copy into cell DST's private running statistics, for every private BN of `net` (in
    place, in memory): cell SRC's, or (SRC 'estimated') DST's entry in `est` ({cell key:
    {BN name: (mean, var)}}, from train/bnstats.pt). Returns the number of BNs changed.
    gamma/beta are shared by all cells, so after this DST normalises exactly as SRC (or the
    estimate) does."""
    if not mapping:
        return 0
    if not PRIVATE_BN:
        raise SystemExit(f"[privbn_lowbit] --bn-from needs private BN ({BACKBONE} has none)")
    n = 0
    with torch.no_grad():
        for name, m in _private_bns(net):
            for dst, src in mapping.items():
                if src == ESTIMATED:
                    sb = est[key(dst)][name]
                else:
                    sb = m.stats(src)
                for a, b in zip(m.stats(dst), sb):
                    if a.shape != b.shape:
                        raise RuntimeError(f"[privbn_lowbit] {name}: shape {tuple(b.shape)} "
                                           f"for {tuple(a.shape)}")
                    a.copy_(b)
            n += 1
    if n != N_BN:
        raise RuntimeError(f"[privbn_lowbit] --bn-from changed {n} BNs, expected {N_BN}")
    return n


def _bn_from_args(args, m):
    """The --bn-from mapping for model `m`: ({dst: src}, {'w2a8': 'w2a4'}, est, info).
    est: the estimated statistics when any SRC is 'estimated' (else None); info: their
    file and sha256, for the provenance (else {})."""
    from bbc.extract import sha256
    mp = parse_bn_from(getattr(args, "bn_from", None))
    if mp and m == "teacher":
        raise SystemExit("[privbn_lowbit] --bn-from applies to the student")
    est, info = None, {}
    if ESTIMATED in mp.values():
        f = _bn_dir(_root(args)) / f"{BNSTATS}.pt"
        if not f.exists():
            raise SystemExit(f"[privbn_lowbit] no {f}; run bnstats first")
        z = torch.load(f, map_location="cpu", weights_only=True)
        if z.get("model", "student") != m:
            raise SystemExit(f"[privbn_lowbit] {f} holds {z.get('model')}'s estimates, not {m}'s")
        est = z["cells"]
        missing = [key(d) for d, s in mp.items() if s == ESTIMATED and key(d) not in est]
        if missing:
            raise SystemExit(f"[privbn_lowbit] {f} has no estimate for {missing}")
        info = {"bn_file": str(f), "bn_file_sha256": sha256(f)}
    return mp, {key(d): _src_key(s) for d, s in mp.items()}, est, info


def _require_stats(net, mapping):
    """Refuse to evaluate a cell the loaded student holds no private statistics for
    (`net.absent_cells`, see `load`), or to copy one, unless --bn-from gives it estimated
    statistics: without them it would run with the published ones, silently."""
    absent = set(getattr(net, "absent_cells", ()))
    bad = sorted(key(c) for c in EVAL_CELLS if c in absent and mapping.get(c) != ESTIMATED)
    bad += sorted(f"{key(d)}={key(s)}" for d, s in mapping.items()
                  if isinstance(s, tuple) and s in absent)
    if bad:
        raise SystemExit(f"[privbn_lowbit] the student's checkpoint holds no private "
                         f"statistics for {bad}: pass --bn-from <cell>={ESTIMATED} (after "
                         f"bnstats)")


def _lists(args):
    lists = json.load(open(Path(args.out) / "scans.json"))
    _check_setup(lists, Path(args.out) / "scans.json")
    if args.smoke:
        lists = {**lists, "train": lists["train"][:SMOKE_STEPS * EFFECTIVE_BATCH],
                 "calib": lists["calib"][:SMOKE_CALIB],
                 "select": lists["select"][:SMOKE_SELECT],
                 "val": lists["val"][:SMOKE_EVAL], "test": lists["test"][:SMOKE_EVAL]}
    return lists


def _paths():
    return pbn.merlin_paths()


def _device(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not getattr(args, "allow_cpu", False):
        raise SystemExit("[privbn_lowbit] no GPU (pass --allow-cpu for a CPU test)")
    torch.backends.cuda.matmul.allow_tf32 = False      # evaluation in fp32
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return dev


def _loader(names, args, batch_size=1):
    from torch.utils.data import DataLoader
    from bbc import models
    from bbc.extract import _Scans
    from rsqr.fit import LOADER_TIMEOUT
    return DataLoader(_Scans(names, _paths(), models.get(BACKBONE).preprocess),
                      batch_size=batch_size, shuffle=False, num_workers=args.workers,
                      prefetch_factor=args.prefetch if args.workers else None,
                      timeout=LOADER_TIMEOUT if args.workers else 0)


# ── train ──────────────────────────────────────────────────────────────────

@contextmanager
def no_weight_updates():
    """train --no-weight-updates: the teacher run through the student's training with no
    weight updates, so that everything else training does reaches it too.

    For the duration of rsqr.fit, torch.optim.Adam is a subclass whose step() counts the
    call and writes nothing (the draws per cell are counted by count_draws, as in every
    run). All
    else is rsqr.fit's training, unchanged: the same scans in the same order (seeded), one
    sampled cell per step (rsqr.fit draws with Python's unseeded `random`, so not the
    student's draws but the same distribution), the quantized forward in training mode (each private
    BN normalises with the batch's statistics and updates the sampled cell's running
    statistics, momentum 0.1), the observer updates (momentum 0.99), the loss and its
    gradients (computed, then cleared by zero_grad), the LR schedule (it acts on nothing),
    validation and the saved final checkpoint with its observers. Yields the record:
    optimizer steps skipped."""
    rec = {"optimizer_steps": 0}
    adam = torch.optim.Adam

    class NoStepAdam(adam):
        def step(self, closure=None):
            rec["optimizer_steps"] += 1                 # the weights are never written
            return None

    torch.optim.Adam = NoStepAdam
    try:
        yield rec
    finally:
        torch.optim.Adam = adam


@contextmanager
def count_draws(accum=1):
    """Every training run: count rsqr.fit's cell draws, one per optimizer step. With
    accum > 1 a draw is held for `accum` micro-batches (StepSampler), so the first call of
    each step is counted. Each draw is one update of that cell's private statistics. Yields
    {cell key: draws}, every cell of the run's grid included (0 if never drawn)."""
    rf = _fit()
    counts, sampler = {}, rf.BitWidthSampler

    class CountingSampler:
        def __init__(self, w_bits, a_bits):
            self.base, self.n = sampler(w_bits, a_bits), 0
            for c in self.base.configs:
                counts.setdefault(key(c), 0)

        def sample(self):
            c = self.base.sample()
            if self.n % accum == 0:
                counts[key(c)] += 1
            self.n += 1
            return c

        @property
        def configs(self):
            return self.base.configs

    rf.BitWidthSampler = CountingSampler
    try:
        yield counts
    finally:
        rf.BitWidthSampler = sampler


def _weights_unchanged(net, ref, ck_path):
    """Every parameter of `net` (fit's returned network) and of the saved checkpoint
    bitwise equal to `ref` (the teacher's, taken before fit)."""
    sd = {k: p.detach().cpu() for k, p in net.named_parameters()}
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)["student"]
    return {"returned": set(sd) == set(ref) and all(torch.equal(sd[k], v) for k, v in ref.items()),
            "saved": all(k in ck and torch.equal(ck[k], v) for k, v in ref.items())}


def train(args):
    no_upd = bool(getattr(args, "no_weight_updates", False))
    if no_upd and not PRIVATE_BN:
        raise SystemExit(f"[privbn_lowbit] --no-weight-updates needs private BN ({BACKBONE} "
                         f"has none, so only the observers would move)")
    several = _init_several()
    try:
        _train(args, no_upd, several)
    finally:
        if several:
            import torch.distributed as tdist
            tdist.destroy_process_group()


def _train(args, no_upd, several):
    from bbc import models
    from bbc.extract import _Scans
    d = _dist()
    main_rank = d.is_main()
    spec = models.get(BACKBONE)
    lists = _lists(args)
    paths = _paths()
    odir = _root(args) / "train"
    odir.mkdir(parents=True, exist_ok=True)
    per_step = BATCH * ACCUM * WORLD                    # = EFFECTIVE_BATCH
    assert per_step == EFFECTIVE_BATCH, (BATCH, ACCUM, WORLD)
    # A pass is every train scan once (smoke: SMOKE_STEPS steps' worth); PASSES of them,
    # each a fresh seeded shuffle of the same n_train scans (rsqr.fit's _PassOrder). n_train
    # divides by the step, so no step straddles two passes.
    steps_per_pass = len(lists["train"]) // per_step
    steps = PASSES * steps_per_pass
    val_every = min(SMOKE_VAL_EVERY * PASSES, steps) if args.smoke else -(-steps // ROUNDS)
    n_train = steps_per_pass * per_step
    w_rng, a_rng = train_ranges(getattr(args, "train_cell", None))
    n_cells = (w_rng[1] - w_rng[0] + 1) * (a_rng[1] - a_rng[0] + 1)

    patch_fit()
    model = build("student")
    ref = {k: p.detach().cpu().clone() for k, p in model.named_parameters()} if no_upd else None
    WRANGE.reset()                     # bound to fit's student on its first quantized pass
    StepSampler.watch = ()
    t0, status = time.time(), "completed"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[privbn_lowbit] {BACKBONE} student: " +
          (f"batch {per_step} on {WORLD} GPUs ({BATCH} scan{'s' if BATCH > 1 else ''} each), "
           if WORLD > 1 else f"batch {BATCH} x {ACCUM} accumulated, ") +
          f"{steps} optimizer steps ({n_train} of {len(lists['train'])} train scans, each "
          f"{'once' if PASSES == 1 else f'{PASSES} times'}), lr {LR:g}, grid w {w_rng} x a "
          f"{a_rng} ({n_cells} cell"
          f"{'s, one per step' if n_cells > 1 else ', every step'}), weight clip {W_POLICY}{' (cached per weight version)' if WCACHE else ''}, "
          f"observers seeded on {OBS_SEED_SCANS} scans, validate every {val_every} on "
          f"{len(lists['es'])} scans, {args.workers} loader workers"
          f"{' per GPU' if WORLD > 1 else ''}, prefetch "
          f"{args.prefetch}" + ("; NO WEIGHT UPDATES (the optimizer's step is removed; "
                                "everything else as training)" if no_upd else ""), flush=True)
    rec, unchanged, draws = {}, None, {}
    try:
        with (no_weight_updates() if no_upd else nullcontext({})) as rec, \
                count_draws(ACCUM) as draws:
            student = _fit().fit(
                model, _Scans(lists["train"], paths, spec.preprocess),
                w_bits=w_rng, a_bits=a_rng, lr=LR, batch_size=BATCH, accum_steps=ACCUM,
                n_train=n_train, max_steps=steps, val_every=val_every,
                val_dataset=_Scans(lists["es"], paths, spec.preprocess), early_stopping=False,
                # No selection: a window longer than the run never fills, so fit returns and
                # saves the final student (with its final observer ranges).
                val_window=-(-steps // val_every) + 1,
                teacher_cache_path=str(odir / "teacher_cache.pt"),
                output_dir=str(odir), seed=SEED, exempt=EXEMPT, exempt_bits=EXEMPT_BITS,
                # The student already holds its private BNs (build), so fit adds none.
                bn="private" if PRIVATE_BN else "frozen", w_clip=W_POLICY,
                num_workers=args.workers, prefetch_factor=args.prefetch, pin_memory=False)
        # Rank 0 checks and writes for the whole batch (every rank holds the same student).
        if no_upd and main_rank:
            unchanged = _weights_unchanged(student, ref, odir / "checkpoint_best.pt")
            print(f"[privbn_lowbit] no weight updates: {rec['optimizer_steps']} optimizer "
                  f"steps skipped; weights bitwise the teacher's (returned / saved): "
                  f"{unchanged['returned']} / {unchanged['saved']}", flush=True)
        if draws and main_rank:
            print(f"[privbn_lowbit] draws per evaluation cell: " +
                  ", ".join(f"{key(c)} {draws.get(key(c), 0)}" for c in EVAL_CELLS) +
                  f"; over all {len(draws)} cells {min(draws.values())} to "
                  f"{max(draws.values())}, total {sum(draws.values())} of {steps} steps",
                  flush=True)
        if PRIVATE_BN and main_rank:
            json.dump(drift(student.cpu()), open(odir / "private_drift.json", "w"), indent=1)
    except RuntimeError as e:     # fit's divergence guards: an outcome, not a crash
        # Out of memory, and ranks that no longer hold the same state, are crashes: the job
        # fails and nothing downstream runs.
        if "out of memory" in str(e).lower() or "[rsqr.dist]" in str(e):
            raise
        status = f"aborted: {e}"
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    if several:                        # the largest over the GPUs
        got = [None] * WORLD
        import torch.distributed as tdist
        tdist.all_gather_object(got, peak)
        peak = max(got)
    if not main_rank:
        return
    json.dump({"status": status, "backbone": BACKBONE, "batch": BATCH * WORLD, "accum": ACCUM,
               **({"world_size": WORLD, "batch_per_gpu": BATCH,
                   "node_memory_peak_gib": node_memory_peak_gib()} if WORLD > 1 else {}),
               **({"setup": SETUP, "passes": PASSES} if SETUP != "main" else {}),
               "steps": steps, "val_every": val_every,
               "n_train": n_train, "lr": LR, "w_grid": w_rng, "a_grid": a_rng,
               "w_policy": W_POLICY, "seed": SEED, "workers": args.workers,
               "prefetch": args.prefetch, "obs_seed_scans": OBS_SEED_SCANS,
               "bn": "private per cell" if PRIVATE_BN else "frozen, published statistics",
               **({"weight_range_cache": {"hits": WRANGE.hits, "misses": WRANGE.misses}}
                  if WCACHE else {}),
               **({"weight_updates": "none", "optimizer_steps_skipped":
                   rec.get("optimizer_steps"),
                   "weights_unchanged": unchanged} if no_upd else {}),
               "cell_draws": draws, "draws_total": sum(draws.values()),
               **({"bn_momentum": mom} if (mom := next(
                   (m.momentum for m in model.modules() if isinstance(m, pbn.PrivateBN)),
                   None)) is not None else {}),
               "peak_gib": peak, "wall_s": round(time.time() - t0),
               "slurm_job": os.environ.get("SLURM_JOB_ID")},
              open(odir / "status.json", "w"), indent=1)
    print(f"[privbn_lowbit] train: {status.splitlines()[0]}; peak "
          f"{'-' if peak is None else f'{peak:.1f} GiB'}; {time.time() - t0:.0f} s", flush=True)
    if no_upd and status == "completed":               # plumbing: fail the job, stop the chain
        bad = ([] if unchanged and all(unchanged.values()) else ["the weights changed"]) + \
              ([] if rec.get("optimizer_steps") == steps else
               [f"{rec.get('optimizer_steps')} optimizer steps skipped, expected {steps}"])
        if bad:
            raise SystemExit("[privbn_lowbit] --no-weight-updates: " + "; ".join(bad) +
                             f" ({odir / 'status.json'})")


# ── bnstats: private statistics estimated after training ─────────────────

BN_STATS_SEED = SEED + 23           # draws the scans of the statistics pass


def restore_observers(net, state):
    """The activation observers as the checkpoint saved them (rsqr.fit._observer_state):
    one per quantizable layer of `net`, and (Pillar-0) one per part of every attention site
    (keys 'sdpa#i[...]::q|k|v|p', created by the training's seeding pass, not by
    attach_observers), with the trained (lo, hi). The layer observers must be exactly the
    model's quantizable layers; an attention site that runs without one raises in the
    quantized forward."""
    from rsqr.ptq import EMAPercentileObserver, attach_observers
    obs = attach_observers(net, momentum=state["momentum"], percentile=state["percentile"])
    attn = {k for k in state["ranges"] if "::" in k}
    if set(obs) != set(state["ranges"]) - attn:
        raise SystemExit("[privbn_lowbit] the checkpoint's observers do not match the model's "
                         "quantizable layers")
    bad = sorted(k for k in attn if not k.startswith("sdpa#") or
                 k.rsplit("::", 1)[1] not in ("q", "k", "v", "p"))
    if bad:
        raise SystemExit(f"[privbn_lowbit] unexpected observer keys in the checkpoint: {bad[:3]}")
    for k in sorted(attn):
        obs[k] = EMAPercentileObserver(state["momentum"], state["percentile"])
    for k, o in obs.items():
        o.lo, o.hi = state["ranges"][k]["lo"], state["ranges"][k]["hi"]
    return obs


def _stat_distance(a, b, pub):
    """Per stage: median over BNs of the median over channels of |log(var_a / var_b)| and of
    |mean_a - mean_b| in published sigma (the measure of `drift`). a, b, pub:
    {BN name: (mean, var, eps)}."""
    rows = {st: ([], []) for st in pbn.STAGES}
    for name, (ma, va, eps) in a.items():
        mb, vb, _ = b[name]
        _, vp, _ = pub[name]
        rows[pbn.stage_of(name)][0].append(float(((va + eps) / (vb + eps)).log().abs().median()))
        rows[pbn.stage_of(name)][1].append(float(((ma - mb).abs() / (vp + eps).sqrt()).median()))
    return {st: [float(np.median(v)), float(np.median(mu))] for st, (v, mu) in rows.items() if v}


def bnstats(args):
    """Private BN statistics for the student's cells, estimated after training the way
    training sets them (used for cells a run did not train, e.g. a fixed-cell student's):
    per cell, start from the published statistics, then UPDATES forward passes of
    EFFECTIVE_BATCH training scans in rsqr.fit's training mode (student.train(), torch BNs
    frozen; the private BNs normalise with the batch's statistics and update the cell's
    running statistics with their momentum, 0.1) under the add-on's training quantizer
    (MSE weight clip, activation ranges from the checkpoint's observers, frozen) and
    bf16 autocast, as in training. No optimizer step; the weights do not change.
    UPDATES = training steps / grid cells (54): what a sampled cell got on average.

    The same scans, in the same order, for every cell. Writes train/bnstats.pt (the
    estimates) and train/bnstats.json (provenance; per cell and stage, the distance of the
    estimate to the cell's trained statistics, to W2A4's trained ones and to the published
    ones). The checkpoint is not changed; `select`/`extract --bn-from w4a4=estimated` use
    the estimates."""
    import random
    from bbc.extract import sha256
    if not PRIVATE_BN:
        raise SystemExit(f"[privbn_lowbit] bnstats needs private BN ({BACKBONE} has none)")
    rf = _fit()
    patch_fit()
    root = _root(args)
    lists = _lists(args)
    model = "student"
    odir = _bn_dir(root)
    out_pt, out_js = odir / f"{BNSTATS}.pt", odir / f"{BNSTATS}.json"
    if out_pt.exists():
        raise SystemExit(f"[privbn_lowbit] {out_pt} exists; move it first")
    cells = [parse_cell(c) for c in (args.cells or [key(c) for c in EVAL_CELLS])]
    steps_per_pass = len(lists["train"]) // EFFECTIVE_BATCH
    steps = PASSES * steps_per_pass
    updates = args.updates or max(1, round(steps / len(GRID_CELLS)))
    names = random.Random(BN_STATS_SEED).sample(lists["train"], updates * EFFECTIVE_BATCH)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not getattr(args, "allow_cpu", False):
        raise SystemExit("[privbn_lowbit] no GPU (pass --allow-cpu for a CPU test)")
    use_amp = dev.type == "cuda"                          # as rsqr.fit

    ck_path = root / "train" / "checkpoint_best.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    net = load("student", root, dev)
    observers = restore_observers(net, ck["observers"])
    obs_txt = "frozen at the checkpoint's"
    obs0 = {k: (o.lo, o.hi) for k, o in observers.items()}
    params0 = {k: v.detach().clone() for k, v in net.named_parameters()}
    bns = _private_bns(net)
    snap = lambda c: {n: (*(t.detach().cpu().clone() for t in m.stats(c)), m.eps)
                      for n, m in bns}
    pub = {n: (m.running_mean.detach().cpu().clone(), m.running_var.detach().cpu().clone(),
               m.eps) for n, m in bns}
    trained = {c: snap(c) for c in set(cells) | {(2, 4)}}
    print(f"[privbn_lowbit] {BACKBONE} {model} bnstats: cells {[key(c) for c in cells]}, "
          f"{updates} updates of {EFFECTIVE_BATCH} train scans each (same scans for every "
          f"cell), start: published statistics, momentum {bns[0][1].momentum}, observers "
          f"{obs_txt}, amp {use_amp}", flush=True)

    est, report_ = {}, {}
    t0 = time.time()
    for c in cells:
        tc = time.time()
        with torch.no_grad():
            for _, m in bns:                              # start where training started
                for a, b in zip(m.stats(c), (m.running_mean, m.running_var)):
                    a.copy_(b)
        net.train()
        rf._freeze_bn(net)                                # rsqr.fit's training mode
        n = 0
        try:
            with torch.no_grad():
                for x, ns in _loader(names, args, EFFECTIVE_BATCH):
                    if len(ns) != EFFECTIVE_BATCH:
                        raise RuntimeError(f"[privbn_lowbit] batch of {len(ns)}")
                    x = x.to(dev, non_blocking=True)
                    ctx = rf._quant_ctx(net, c[0], c[1], observers, update_observers=False,
                                        exempt=EXEMPT, exempt_bits=EXEMPT_BITS)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16), ctx:
                            net(x)
                    else:
                        with ctx:
                            net(x)
                    n += 1
        finally:
            net.eval()
            pbn.Cell.now = None
        if n != updates:
            raise RuntimeError(f"[privbn_lowbit] {n} updates, expected {updates}")
        e = snap(c)
        est[key(c)] = {k: (v[0], v[1]) for k, v in e.items()}
        med = lambda d: float(np.median([v[0] for v in d.values()]))
        report_[key(c)] = {"to_trained_same_cell": _stat_distance(e, trained[c], pub),
                           "to_trained_w2a4": _stat_distance(e, trained[(2, 4)], pub),
                           "to_published": _stat_distance(e, pub, pub),
                           "trained_to_published": _stat_distance(trained[c], pub, pub),
                           "wall_s": round(time.time() - tc)}
        r = report_[key(c)]
        print(f"[privbn_lowbit] {key(c)}: {n} updates in {time.time() - tc:.0f} s; median "
              f"|log var ratio| over stages: estimate vs trained {med(r['to_trained_same_cell']):.3f}, "
              f"vs trained w2a4 {med(r['to_trained_w2a4']):.3f}, vs published "
              f"{med(r['to_published']):.3f} (trained vs published "
              f"{med(r['trained_to_published']):.3f})", flush=True)

    if any(not torch.equal(v, params0[k]) for k, v in net.named_parameters()):
        raise RuntimeError("[privbn_lowbit] the weights changed during bnstats")
    if {k: (o.lo, o.hi) for k, o in observers.items()} != obs0:
        raise RuntimeError("[privbn_lowbit] the observers changed during bnstats")
    odir.mkdir(parents=True, exist_ok=True)
    torch.save({"cells": est, "updates": updates, "batch": EFFECTIVE_BATCH, "scans": names,
                "model": model}, out_pt)
    json.dump({"backbone": BACKBONE, "model": model, "cells": [key(c) for c in cells],
               "updates": updates,
               "batch": EFFECTIVE_BATCH, "momentum": bns[0][1].momentum,
               "start": "published statistics",
               "mode": "rsqr.fit training mode, no optimizer step; training quantizer (MSE "
                       f"weight clip, observers {obs_txt}); " +
                       ("bf16 autocast" if use_amp else "fp32"),
               "scan_seed": BN_STATS_SEED, "scans": names,
               **({"absent_from_checkpoint": [key(c) for c in net.absent_cells]}
                  if getattr(net, "absent_cells", None) else {}),
               "measure": "per stage: median over BNs of the median over channels of "
                          "|log(var_a / var_b)| / |mean_a - mean_b| in published sigma",
               "distances": report_,
               "checkpoint": str(ck_path), "checkpoint_sha256": sha256(ck_path),
               "bnstats_sha256": sha256(out_pt),
               "wall_s": round(time.time() - t0), "host": platform.node(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__},
              open(out_js, "w"), indent=1)
    print(f"[privbn_lowbit] -> {out_pt}, {out_js}")


def parse_cell(s):
    import re
    m = re.fullmatch(r"w(\d)a(\d)", s)
    c = (int(m[1]), int(m[2])) if m else None
    if c not in GRID_CELLS:
        raise SystemExit(f"[privbn_lowbit] {s!r} is not a grid cell (e.g. w4a4)")
    return c


# ── select: calibration and the activation clip ────────────────────────────

def _stream(names, args):
    """The scans as [1, *input] CPU tensors, in `names` order, loaded as they are used
    (a held Pillar-0 scan is 2.5 GB; 320 of them do not fit in RAM)."""
    k = 0
    for x, ns in _loader(names, args):
        assert list(ns) == names[k:k + 1], (list(ns), names[k:k + 1])
        k += 1
        yield x
    assert k == len(names), (k, len(names))


def _cosines(a, b):
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=1)


def select(args):
    """For one model, per cell: activation histograms on the calibration scans
    (record_histograms: the cell's quantized weights, FP activations, the cell's BN
    statistics, which for the teacher are the published ones), then the clip among CLIPS
    whose quantized features have the highest mean raw cosine to the teacher's FP features
    on the selection scans. The same procedure for both models, run per model so that the
    teacher's evaluation does not wait for training.

    Scans are streamed, not held: per cell one pass over the calibration scans, then one
    over the selection scans that runs the teacher's FP (first cell only) and every clip on
    each scan. Same forwards, same order of scans as holding them."""
    from rsqr.ptq import quantized_forward
    root, eroot = _root(args), _eval_root(args)
    lists = _lists(args)
    dev = _device(args)
    m = args.model
    cells = list(EVAL_CELLS)
    cdir = eroot / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mp, mp_k, est, bn_info = _bn_from_args(args, m)
    net = load(m, root, dev)
    _require_stats(net, mp)
    bn_from(net, mp, est)
    teacher = net if m == "teacher" else load("teacher", root, dev)
    n_cal, n_sel = len(lists["calib"]), len(lists["select"])
    print(f"[privbn_lowbit] {BACKBONE} {m}: cells {[key(c) for c in cells]}, {n_cal} "
          f"calibration and {n_sel} selection scans (streamed)" +
          (f"; private statistics {mp_k} (cell: taken from)" if mp else ""), flush=True)

    res = {"model": m, "clips": list(CLIPS),
           "score": "mean raw cosine to the teacher's FP features",
           "histograms": HIST_PASS, "n_calib": n_cal, "n_select": n_sel,
           **({"bn_from": mp_k} if mp else {}), **bn_info, "cells": {}}
    wcache, target = {}, None
    with torch.no_grad():
        for c in cells:
            tc = time.time()
            cal = record_histograms(net, c, _stream(lists["calib"], args), dev, wcache,
                                    n=n_cal)
            cal.save(str(cdir / f"{m}.{key(c)}.npz"))
            print(f"[privbn_lowbit] {m} {key(c)}: histograms in {time.time() - tc:.0f} s",
                  flush=True)
            feats, tgt = {p: [] for p in CLIPS}, []
            for x in _stream(lists["select"], args):
                x = x.to(dev)
                if target is None:
                    pbn.Cell.now = None
                    tgt.append(teacher(x).cpu())
                pbn.Cell.now = c
                try:
                    for p in CLIPS:
                        with quantized_forward([net], qspec(c, p), cal,
                                               weight_range_cache=wcache, exempt=EXEMPT,
                                               exempt_bits=EXEMPT_BITS):
                            feats[p].append(net(x).cpu())
                finally:
                    pbn.Cell.now = None
            if target is None:
                target = torch.cat(tgt)
            cos = {p: float(_cosines(torch.cat(feats[p]), target).mean()) for p in CLIPS}
            best = max(CLIPS, key=lambda p: cos[p])               # a tie keeps the first
            his = [cal.hists[n].range_for(qspec(c, best))[1] for n in cal.hists]
            res["cells"][key(c)] = {"clip": best, "cosine": {f"{p:g}": cos[p] for p in CLIPS},
                                    "upper_range_median": float(np.median(his)),
                                    "upper_range_max": float(np.max(his))}
            print(f"[privbn_lowbit] {m} {key(c)}: " + "  ".join(
                f"p{p:g} {cos[p]:.4f}" for p in CLIPS) + f"  -> p{best:g}  (upper range over "
                f"layers: median {np.median(his):.3g}, max {np.max(his):.3g}; "
                f"{time.time() - tc:.0f} s)", flush=True)
    del teacher
    res.update({"wall_s": round(time.time() - t0), "host": platform.node(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__})
    json.dump(res, open(eroot / f"selection.{m}.json", "w"), indent=1)
    print(f"[privbn_lowbit] -> {eroot / f'selection.{m}.json'}")


# ── extract ────────────────────────────────────────────────────────────────

RANGES = ("calibrated", "observers")      # extract --ranges


def _observer_ranges(net, ck_path):
    """The student's activation ranges as training left them: the checkpoint's EMA
    observers (rsqr.fit saves the final ones with the final student), restored onto `net`
    and frozen. Returns (observers, provenance)."""
    from bbc.extract import sha256
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    if "observers" not in ck:
        raise SystemExit(f"[privbn_lowbit] {ck_path} holds no observers")
    obs = restore_observers(net, ck["observers"])
    info = {"source": str(ck_path), "sha256": sha256(ck_path),
            "momentum": ck["observers"]["momentum"], "percentile": ck["observers"]["percentile"],
            "summary": _fit()._observer_summary(obs)}
    return obs, info


def extract(args):
    """Features of `args.model` on val then test: fp, then every evaluation cell.

    --ranges calibrated (default): each cell's activation ranges come from `select` (the
    cell's histograms and the chosen clip). --ranges observers (the student only): from the student's training observers in its checkpoint, frozen, for
    every cell; no histograms and no clip selection, so `select` is not run. The weight
    quantizer (MSE clip per bit width, stem at 8 bit) and the BN statistics (including
    --bn-from) are the same in both."""
    from bbc import models
    from bbc.extract import _save, sha256
    from rsqr.ptq import Calibration, QuantSpec, quantized_forward
    root, eroot = _root(args), _eval_root(args)
    lists = _lists(args)
    dev = _device(args)
    m = args.model
    ranges = getattr(args, "ranges", None) or "calibrated"
    if ranges not in RANGES:
        raise SystemExit(f"[privbn_lowbit] --ranges {ranges!r}: one of {RANGES}")
    if ranges == "observers" and m != "student":
        raise SystemExit(f"[privbn_lowbit] --ranges observers: the student only ({m} has no "
                         f"trained observers)")
    batch = args.batch or EVAL_BATCH
    names = lists["val"] + lists["test"]
    fdir = eroot / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    final, partial = fdir / f"{m}.npz", fdir / f"{m}.partial.npz"
    if final.exists():
        print(f"[privbn_lowbit] {final} exists; nothing to do")
        return
    mp, mp_k, est, bn_info = _bn_from_args(args, m)
    obs, obs_info = None, None
    if ranges == "calibrated":
        selj = json.load(open(eroot / f"selection.{m}.json"))
        if selj.get("bn_from", {}) != mp_k:
            raise SystemExit(f"[privbn_lowbit] --bn-from {mp_k} differs from the selection's "
                             f"{selj.get('bn_from', {})}")
        if selj.get("bn_file_sha256") != bn_info.get("bn_file_sha256"):
            raise SystemExit(f"[privbn_lowbit] {BNSTATS}.pt is not the one the selection used")
        sel = selj["cells"]
        cals = {c: Calibration.load(str(eroot / "calib" / f"{m}.{key(c)}.npz"))
                for c in EVAL_CELLS}
        specs = {c: qspec(c, sel[key(c)]["clip"]) for c in EVAL_CELLS}
    else:
        if (eroot / f"selection.{m}.json").exists():
            raise SystemExit(f"[privbn_lowbit] {eroot} holds a calibrated selection for {m}; "
                             f"observer ranges go to their own --eval-dir")
        cals = {c: None for c in EVAL_CELLS}
    net = load(m, root, dev)
    _require_stats(net, mp)
    bn_from(net, mp, est)
    if ranges == "observers":
        obs, obs_info = _observer_ranges(net, root / "train" / "checkpoint_best.pt")
        specs = {c: QuantSpec(w_bits=c[0], a_bits=c[1], w_policy=W_POLICY, a_policy="percentile",
                              a_percentile=float(obs_info["percentile"])) for c in EVAL_CELLS}
    cols = ["fp", *(key(c) for c in EVAL_CELLS)]

    done, feats = [], {p: [] for p in cols}
    if partial.exists():
        z = np.load(partial)
        done = list(z["names"])
        feats = {p: list(z[f"X_{p}"]) for p in cols}
        print(f"[privbn_lowbit] resuming: {len(done)} scans already in {partial}")
    todo = [n for n in names if n not in set(done)]
    rng_txt = (f"clips { {key(c): sel[key(c)]['clip'] for c in EVAL_CELLS} }"
               if ranges == "calibrated" else
               f"activation ranges: the checkpoint's observers, frozen ({obs_info['summary']})")
    print(f"[privbn_lowbit] {BACKBONE} {m}: {len(todo)} of {len(names)} scans, cells "
          f"{cols}, {rng_txt}, batch {batch}, {args.workers} workers" +
          (f"; private statistics {mp_k} (cell: taken from)" if mp else ""), flush=True)

    wcache, n_bad, t0, k = {}, 0, time.time(), 0
    cos_sum = {key(c): 0.0 for c in EVAL_CELLS}
    with torch.no_grad():
        for x, ns in _loader(todo, args, batch):
            x = x.to(dev, non_blocking=True)
            pbn.Cell.now = None
            out = {"fp": net(x).float().cpu()}
            for c in EVAL_CELLS:
                pbn.Cell.now = c
                try:
                    with quantized_forward([net], specs[c], cals[c], observers=obs,
                                           weight_range_cache=wcache,
                                           exempt=EXEMPT, exempt_bits=EXEMPT_BITS):
                        out[key(c)] = net(x).float().cpu()
                finally:
                    pbn.Cell.now = None
            for p, f in out.items():
                if not torch.isfinite(f).all():
                    n_bad += 1
                    print(f"[privbn_lowbit] WARNING non-finite {p} features in {list(ns)}")
                feats[p].extend(f.numpy())
            for c in EVAL_CELLS:
                cos_sum[key(c)] += float(_cosines(out["fp"], out[key(c)]).sum())
            done.extend(ns)
            k_prev, k = k, k + len(ns)
            if k // 200 > k_prev // 200 or k == len(todo):
                _save(str(partial), done, feats)
                print(f"[privbn_lowbit] {len(done)}/{len(names)}  "
                      f"{(time.time() - t0) / k:.3f} s/scan  mean cos(own fp, cell): " +
                      " ".join(f"{q} {v / k:.4f}" for q, v in cos_sum.items()), flush=True)

    if [n for n in names if n not in set(done)]:
        raise SystemExit("[privbn_lowbit] scans missing at the end; partial file kept")
    order = {n: i for i, n in enumerate(done)}
    _save(str(final), names, {p: [rows[order[n]] for n in names] for p, rows in feats.items()})
    spread = {p: float(np.std(np.stack(rows), axis=0).mean()) for p, rows in feats.items()}
    print("[privbn_lowbit] feature spread over scans (std, mean over dims): " +
          " ".join(f"{p} {v:.3g}" for p, v in spread.items()), flush=True)
    if partial.exists():
        partial.unlink()
    spec = models.get(BACKBONE)
    ckpt = root / "train" / "checkpoint_best.pt"
    json.dump({
        "backbone": BACKBONE, "model": m, "cells": cols, "n_val": len(lists["val"]),
        "n_test": len(lists["test"]),
        "quant_specs": {key(c): specs[c].to_dict() for c in EVAL_CELLS},
        "exempt": list(EXEMPT), "exempt_bits": EXEMPT_BITS,
        "bn": BN_EVAL[m] + "".join(f"; {d}: {_src_txt(s)} statistics"
                                    for d, s in mp_k.items()),
        **({"bn_from": mp_k} if mp else {}), **bn_info,
        "activation_ranges": ("calibrated: the cell's histograms and selected clip"
                              if ranges == "calibrated" else
                              "observers: the student checkpoint's training observers (EMA "
                              "of the two-sided percentile), frozen, the same for every cell; "
                              "no calibration, no clip selection"),
        **({"observers": obs_info} if obs_info else {}),
        "calibration": ({key(c): str(eroot / "calib" / f"{m}.{key(c)}.npz") for c in EVAL_CELLS}
                        if ranges == "calibrated" else None),
        "histograms": HIST_PASS if ranges == "calibrated" else None,
        "weights": spec.checkpoint, "weights_sha256": sha256(spec.checkpoint),
        **({"student_checkpoint": str(ckpt), "student_sha256": sha256(ckpt)}
           if m == "student" else {}),
        "precision": "fp32, no autocast, TF32 off (fake-quant in fp32)", "batch": batch,
        "non_finite_batches": n_bad, "feature_spread": spread, "torch": torch.__version__,
        "python": sys.version.split()[0], "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "wall_s": round(time.time() - t0, 1),
    }, open(fdir / f"{m}.json", "w"), indent=1)
    print(f"[privbn_lowbit] wrote {final}")


# ── probe ──────────────────────────────────────────────────────────────────

def _probe_one(Xv, yv, Xt, yt, fold_sets):
    from threadpoolctl import threadpool_limits
    from rsqr_eval.probing import val_fit_auc
    with threadpool_limits(1):
        try:
            r, _ = val_fit_auc(Xv, yv, Xt, yt, fold_sets)
            return r["auc"], r["cv_auc"], r["best_C"], ""
        except ValueError as e:
            return float("nan"), float("nan"), float("nan"), str(e)


def probe(args):
    """The linear probe, as bbc.quant: C by stratified CV on val (5 folds x 5 repeats),
    refit on all of val, scored once on test; folds seeded per condition, shared by every
    (model, cell)."""
    import pandas as pd
    from joblib import Parallel, delayed
    from bbc.scans import admit
    from rsqr_eval import labels as L
    from rsqr_eval.probing import folds_for
    eroot = _eval_root(args)
    lists = _lists(args)
    val, test = lists["val"], lists["test"]
    nv = len(val)
    cells = []
    for m in _models(args):
        z = np.load(eroot / "features" / f"{m}.npz")
        if list(z["names"]) != val + test:
            raise SystemExit(f"[privbn_lowbit] {m}.npz: scan order differs from scans.json")
        for k in ["fp", *(key(c) for c in EVAL_CELLS)]:
            X = z[f"X_{k}"].astype(np.float64)
            if not np.isfinite(X).all():
                raise SystemExit(f"[privbn_lowbit] {m} {k}: non-finite features")
            cells.append((m, k, X[:nv], X[nv:]))
    if args.smoke:
        a_v, _ = admit(val, None, SMOKE_MIN, SMOKE_MIN)
        a_t, _ = admit(test, None, SMOKE_MIN, SMOKE_MIN)
        admitted = [c for c in a_v if c in set(a_t)]
        n_folds, repeats = SMOKE_FOLDS, SMOKE_REPEATS
        if not admitted:
            print("[privbn_lowbit] smoke: no condition with enough labels; probe skipped")
            return
    else:
        admitted = json.load(open(Path(args.out) / "conditions.json"))["admitted"]
        n_folds, repeats = PROBE_FOLDS, PROBE_REPEATS
    Yv, conds = L.load(val)
    Yt, conds_t = L.load(test)
    assert conds == conds_t
    tasks, meta = [], []
    for ci, c in enumerate(admitted):
        j = conds.index(c)
        mv, mt = Yv[:, j] != L.MISSING, Yt[:, j] != L.MISSING
        yv, yt = Yv[mv, j].astype(int), Yt[mt, j].astype(int)
        folds = folds_for(yv, n_folds, repeats, SEED + 1000 * ci)
        for m, k, Xv, Xt in cells:
            tasks.append(delayed(_probe_one)(Xv[mv], yv, Xt[mt], yt, folds))
            meta.append({"model": m, "cell": k, "condition": c,
                         "n_pos_val": int(yv.sum()), "n_neg_val": int((1 - yv).sum()),
                         "n_pos_test": int(yt.sum()), "n_neg_test": int((1 - yt).sum())})
    print(f"[privbn_lowbit] {len(cells)} feature sets x {len(admitted)} conditions = "
          f"{len(tasks)} probes; C by {n_folds}-fold x {repeats} CV on val, fit on val, "
          f"scored on test; {args.jobs} jobs", flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=5)(tasks)
    df = pd.DataFrame(meta)
    df["auroc"], df["cv_auc"], df["best_C"], df["error"] = zip(*res)
    df.to_csv(eroot / "probe_results.csv", index=False)
    report(args)


# ── report ─────────────────────────────────────────────────────────────────

def _models(args):
    """The two models probe/report compare: (reference, other)."""
    return MODELS


def _compare(args):
    """--compare LABEL=PROBE_CSV ...: other runs' probe results to set beside this one."""
    out = {}
    for it in getattr(args, "compare", None) or ():
        lab, sep, f = it.partition("=")
        if not sep or not lab or lab in out:
            raise SystemExit(f"[privbn_lowbit] --compare {it!r}: expected LABEL=probe_results.csv")
        out[lab] = Path(f)
    return out


def _f(v, fmt=".3f"):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def report(args):
    """summary.md: the numbers."""
    import pandas as pd
    root, eroot = _root(args), _eval_root(args)
    cols = ["fp", *(key(c) for c in EVAL_CELLS)]
    models = _models(args)
    other = models[1]
    L = [f"# {TITLE}", ""]
    sj = Path(args.out) / "scans.json"
    if sj.exists():
        _check_setup(json.load(open(sj)), sj)
    setup_txt = (f"; setup {SETUP}: grid w {W_GRID[0]}-{W_GRID[1]} x a {A_GRID[0]}-{A_GRID[1]}, "
                 f"{PASSES} pass{'es' if PASSES > 1 else ''}") if SETUP != "main" else ""
    L[0] += setup_txt

    st_f, res_f = root / "train" / "status.json", root / "train" / "results.json"
    if st_f.exists():
        st = json.load(open(st_f))
        res = json.load(open(res_f)) if res_f.exists() else {}
        acc = st.get("accum", 1)
        wg, ag = st.get("w_grid", W_GRID), st.get("a_grid", A_GRID)
        fixed = wg[0] == wg[1] and ag[0] == ag[1]
        noupd = st.get("weight_updates") == "none"
        # A student trained under another setup, evaluated here at this setup's cells: its
        # es scans (and so its validation table) are that setup's, not this one's.
        st_setup = st.get("setup", "main")
        elsewhere = st_setup != SETUP
        if noupd:
            L[0] = (f"# Published {BACKBONE.capitalize()} vs the same weights run through "
                    f"RSQR training without weight updates" + setup_txt)
        if elsewhere:
            L[0] = L[0][:len(L[0]) - len(setup_txt)] + (
                f"; trained under setup {st_setup}, evaluated at setup {SETUP}'s cells")
        if fixed:
            L[0] += f", trained at fixed W{wg[0]}A{ag[0]}"
        wu = st.get("weights_unchanged") or {}
        draws = st.get("cell_draws") or {}
        L += ["## Training", "",
              (f"Every step at W{wg[0]}A{ag[0]} (no sampling); the other cells' private "
               f"statistics stay at the published ones. " if fixed else "") +
              f"Status: {st['status'].splitlines()[0]}. {st['steps']} steps of "
              f"{st['batch'] * acc}" + (f" ({acc} accumulated batches of {st['batch']}, one "
                                         f"cell per step)" if acc > 1 else "") +
              (f" on {st['world_size']} GPUs ({st.get('batch_per_gpu', 1)} scan per GPU, "
               f"one batch)" if st.get("world_size", 1) > 1 else "") +
              f" ({st['n_train']} scans" +
              (f", each seen {st['passes']} times" if st.get("passes", 1) > 1 else "") + "), " +
              (f"no weight updates (the optimizer's step removed: loss and gradients "
               f"computed as in training, never applied; "
               f"{st.get('optimizer_steps_skipped')} steps skipped; weights bitwise the "
               f"teacher's, returned / saved: {wu.get('returned')} / {wu.get('saved')})"
               if noupd else f"lr {st['lr']:g}") +
              f", weight clip {st['w_policy']}, "
              f"BN {st.get('bn', 'private per cell')}, {st['workers']} workers; wall "
              f"{st['wall_s'] / 3600:.2f} h, peak {_f(st.get('peak_gib'), '.1f')} GiB.", ""]
        private = str(st.get("bn", "private per cell")).startswith("private")
        if draws:
            mom = st.get("bn_momentum", 0.1)
            left = (lambda n: f" ({100 * (1 - mom) ** n:.1f}%)") if private else (lambda n: "")
            L += ["Draws per evaluation cell (one optimizer step each" +
                  (f"; each draw is one momentum-{mom:g} update of that cell's private "
                   f"statistics, which started at the published ones; in brackets the share "
                   f"of the published statistics still in them, (1 − {mom:g})^draws" if private
                   else "") + "): " +
                  ", ".join(f"{key(c)} {draws.get(key(c), 0)}{left(draws.get(key(c), 0))}"
                            for c in EVAL_CELLS) +
                  f"; over all {len(draws)} cells drawn: {min(draws.values())} to "
                  f"{max(draws.values())}.", ""]
        if noupd:
            L += ["Below, 'student' is this run's network: the teacher's weights with the "
                  "private statistics and activation ranges this run formed.", ""]
        if elsewhere:
            L += [f"Trained under setup {st_setup} (training log: that run's summary); its "
                  f"checkpoint is evaluated here at setup {SETUP}'s cells.", ""]
        L += [] if elsewhere else [
              f"Per validation round on the {N_ES} es scans (" +
              (f"all at W{wg[0]}A{ag[0]}" if fixed else
               f"{N_ES // len(GRID_CELLS)} per cell") + "). Val loss: "
              "1 − cos to the teacher. Centred FP cos: the student's FP features against "
              "the teacher's. Activation range: median / largest upper observer range over "
              "the quantized layers, relative to the seeded value.", "",
              "| round | step | val loss | centred FP cos | act. range median | "
              "act. range max |", "|---|---|---|---|---|---|"]
        obs = {o["epoch"]: o for o in res.get("observer_curve", [])}
        o0 = obs.get(0)
        for r in ([] if elsewhere else res.get("loss_curve", [])):
            o = obs.get(r["epoch"])
            L.append(f"| {r['epoch']} | {r.get('step', 0)} | {r['val_loss']:.4f} | "
                     f"{r.get('val_fp_cos_centred', float('nan')):.4f} | "
                     f"{_f(o['hi_median'] / o0['hi_median'], '.3g') if o and o0 else '–'} | "
                     f"{_f(o['hi_max'] / o0['hi_max'], '.3g') if o and o0 else '–'} |")
        L.append("")
    dr = root / "train" / "private_drift.json"
    if dr.exists():
        d = json.load(open(dr))
        L += ["## Private statistics against the published ones", "",
              "Per stage: median over BNs of the median over channels of "
              "|log(var_cell / var_published)| / |mean shift| in published σ.", "",
              "| cell | " + " | ".join(pbn.STAGES) + " |", "|---|" + "---|" * len(pbn.STAGES)]
        for c in cols[1:]:
            L.append(f"| {c} | " + " | ".join(
                f"{d[c][s][0]:.3f} / {d[c][s][1]:.3f}" if s in d.get(c, {}) else "–"
                for s in pbn.STAGES) + " |")
        L.append("")
    sels =[json.load(open(eroot / f"selection.{m}.json")) for m in models
            if (eroot / f"selection.{m}.json").exists()]
    fjs = {m: json.load(open(eroot / "features" / f"{m}.json")) for m in models
           if (eroot / "features" / f"{m}.json").exists()}
    mp_k = next((s["bn_from"] for s in sels if s.get("bn_from")), None) or \
        next((j["bn_from"] for j in fjs.values() if j.get("bn_from")), {})
    obs_m = [m for m, j in fjs.items() if str(j.get("activation_ranges", "")).startswith("observers")]
    if obs_m:
        L[0] += "; activation ranges from training"
        L[1:1] = ["", "Activation ranges: " + ", ".join(
            f"the {m}'s come from its training observers (checkpoint, frozen, the same for every "
            f"cell; no calibration or clip selection)" for m in obs_m) + "; " + ", ".join(
            f"the {m}'s are calibrated and selected as in the clip table" for m in models
            if m not in obs_m) + "."]
    if mp_k:
        L[0] += "; " + ", ".join(f"{d} evaluated with {_src_txt(s, private=False)} statistics"
                                 for d, s in mp_k.items())
        L[1:1] = ["", f"Evaluation: the {other}'s " + ", ".join(
            f"{d} column uses {_src_txt(s)} BN statistics" for d, s in mp_k.items()) +
            " (copied in memory after loading); every other cell its own, fp the published "
            "ones."]
    if sels:
        s0 = sels[0]
        L += ["## Activation clip", "",
              f"Mean raw cosine to the teacher's FP features on {s0['n_select']} val scans, "
              f"calibrated on {s0['n_calib']}; the highest is used. Histograms recorded "
              f"with {HIST_PASS}.", "",
              "Upper range: the chosen clip's upper activation range over the quantized "
              "layers, median / largest.", "",
              "| model | cell | " + " | ".join(f"p{p:g}" for p in s0["clips"]) +
              " | chosen | upper range |",
              "|---|---|" + "---|" * (len(s0["clips"]) + 2)]
        for s in sels:
            for c, v in s["cells"].items():
                if c not in cols:        # a copied selection may hold more cells
                    continue
                L.append(f"| {s['model']} | {c} | " + " | ".join(
                    f"{v['cosine'][f'{p:g}']:.4f}" for p in s["clips"]) +
                    f" | p{v['clip']:g} | {_f(v.get('upper_range_median'), '.3g')} / "
                    f"{_f(v.get('upper_range_max'), '.3g')} |")
        L.append("")
    pr = eroot / "probe_results.csv"
    if pr.exists():
        r = pd.read_csv(pr)
        r = r[r.cell.isin(cols)]
        wide = r.pivot_table(index="condition", columns=["model", "cell"], values="auroc",
                             sort=False)
        n = r.condition.nunique()
        L += [f"## Test AUROC, mean over {n} conditions", "",
              "| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for m in models:
            L.append(f"| {m} | " + " | ".join(
                _f(wide[(m, c)].mean()) if (m, c) in wide.columns else "–" for c in cols) + " |")
        head, lab = "Student", "the student"
        L += ["", f"{head} − teacher at the same cell: mean over conditions, and in how many "
              f"conditions {lab} is higher.", "",
              f"| cell | mean difference | {other} higher |", "|---|---|---|"]
        for c in cols:
            if (other, c) in wide.columns and ("teacher", c) in wide.columns:
                d = (wide[(other, c)] - wide[("teacher", c)]).dropna()
                L.append(f"| {c} | {d.mean():+.3f} | {int((d > 0).sum())}/{len(d)} |")
        L += _compare_section(args, r, wide, cols, other)
        cnt = r.drop_duplicates("condition").set_index("condition")
        L += ["", "Per condition (positives / negatives on val and test):", "",
              "| condition | val | test | " + " | ".join(
                  f"{m} {c}" for c in cols for m in models) + " | " +
              " | ".join(f"Δ {c}" for c in cols) + " |",
              "|---|---|---|" + "---|" * (3 * len(cols))]
        for cond in wide.index:
            row = cnt.loc[cond]
            vals = [_f(wide.loc[cond].get((m, c), float("nan"))) for c in cols for m in models]
            diffs = [f"{wide.loc[cond][(other, c)] - wide.loc[cond][('teacher', c)]:+.3f}"
                     if (other, c) in wide.columns and ("teacher", c) in wide.columns
                     else "–" for c in cols]
            L.append(f"| {cond} | {row.n_pos_val} / {row.n_neg_val} | "
                     f"{row.n_pos_test} / {row.n_neg_test} | " + " | ".join(vals) + " | " +
                     " | ".join(diffs) + " |")
        errs = r[r.error.fillna("") != ""]
        if len(errs):
            L += ["", "Probes that could not be fit:", ""] + [
                f"- {e.model} {e.cell} {e.condition}: {e.error}" for e in errs.itertuples()]
        L.append("")
    eroot.mkdir(parents=True, exist_ok=True)
    (eroot / "summary.md").write_text("\n".join(L))
    print(f"[privbn_lowbit] -> {eroot / 'summary.md'}")


def _compare_section(args, r, wide, cols, other):
    """Lines for --compare: each listed run's student, mean test AUROC per cell, and the
    paired difference to this run's `other` (mean, and in how many conditions the student
    is higher). Also the largest difference between that run's teacher AUROCs and this
    run's, per cell (the teacher's features and probe are the same, so 0 is expected)."""
    import pandas as pd
    cmp_ = _compare(args)
    if not cmp_:
        return []
    L = ["", f"## Beside the students (their runs' probe_results.csv)", "",
         "Mean test AUROC over the same conditions.", "",
         "| model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m in ("teacher", other):
        L.append(f"| {m} (this run) | " + " | ".join(
            _f(wide[(m, c)].mean()) if (m, c) in wide.columns else "–" for c in cols) + " |")
    other_w, checks = {}, []
    for lab, f in cmp_.items():
        o = pd.read_csv(f)
        o = o[o.cell.isin(cols)]
        w = o.pivot_table(index="condition", columns=["model", "cell"], values="auroc",
                          sort=False).reindex(wide.index)
        if w.isna().all().all():
            raise SystemExit(f"[privbn_lowbit] {f}: no conditions in common")
        other_w[lab] = w
        L.append(f"| {lab} | " + " | ".join(
            _f(w[("student", c)].mean()) if ("student", c) in w.columns else "–"
            for c in cols) + " |")
        checks.append((lab, max(float((w[("teacher", c)] - wide[("teacher", c)]).abs().max())
                                for c in cols if ("teacher", c) in w.columns)))
    L += ["", f"Student − {other} at the same cell: mean over conditions / in how many "
          f"conditions the student is higher.", "",
          "| student | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for lab, w in other_w.items():
        row = []
        for c in cols:
            if ("student", c) in w.columns and (other, c) in wide.columns:
                d = (w[("student", c)] - wide[(other, c)]).dropna()
                row.append(f"{d.mean():+.3f} / {int((d > 0).sum())}/{len(d)}")
            else:
                row.append("–")
        L.append(f"| {lab} | " + " | ".join(row) + " |")
    L += ["", "Largest |teacher AUROC there − teacher AUROC here| over conditions and cells: " +
          ", ".join(f"{lab} {v:.2g}" for lab, v in checks) + "."]
    return L


# ── cli ────────────────────────────────────────────────────────────────────

def main(argv=None):
    pbn.quiet()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("scans", "train", "bnstats", "select", "extract", "probe", "report"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--backbone", choices=tuple(BACKBONES), default="merlin")
        s.add_argument("--setup", choices=tuple(SETUPS), default="main",
                       help="main (w 2-8 x a 4-8, 1 pass), main3 (main for 3 passes), "
                            "a2 (a 2-8, 3 passes, extra evaluation cells), a2_1pass (a2 "
                            "for 1 pass) or low_1pass (w 2-4 x a 2-4, 1 pass); the same on "
                            "every step of a run")
        s.add_argument("--smoke", action="store_true")
        if name in ("train", "bnstats", "select", "extract"):
            s.add_argument("--workers", type=int, default=24)
            s.add_argument("--prefetch", type=int, default=2)
        if name == "train":
            s.add_argument("--train-cell", type=int, nargs=2, default=None,
                           metavar=("W", "A"),
                           help="train at this one cell on every step instead of sampling "
                                "the grid (ablation)")
            s.add_argument("--no-weight-updates", action="store_true",
                           help="the training run with the optimizer's step removed: the "
                                "teacher's weights, private statistics and activation "
                                "ranges formed as in training (Merlin)")
        if name == "bnstats":
            s.add_argument("--allow-cpu", action="store_true")
            s.add_argument("--cells", nargs="+", default=None,
                           help="cells to estimate (default: the evaluation cells)")
            s.add_argument("--updates", type=int, default=None,
                           help="momentum updates per cell (default: training steps / grid "
                                "cells, 54)")
        if name in ("select", "extract"):
            s.add_argument("--allow-cpu", action="store_true")
            s.add_argument("--bn-from", nargs="+", default=None, metavar="DST=SRC",
                           help="student: evaluate cell DST with cell SRC's private BN "
                                "statistics, or DST's own estimated by bnstats: e.g. "
                                "w2a8=w2a4 w4a4=estimated")
        if name in ("select", "extract", "probe", "report"):
            s.add_argument("--eval-dir", default=None,
                           help=f"evaluation folder under --out (default {EVAL_DIR})")
        if name in ("select", "extract"):
            s.add_argument("--model", required=True, choices=MODELS)
        if name in ("probe", "report"):
            s.add_argument("--compare", nargs="+", default=None, metavar="LABEL=CSV",
                           help="report: other runs' probe_results.csv, their student set "
                                "beside this run's models")
        if name == "extract":
            s.add_argument("--batch", type=int, default=None,
                           help="default: the backbone's (Merlin 4, Pillar-0 1)")
            s.add_argument("--ranges", choices=RANGES, default="calibrated",
                           help="activation ranges: calibrated (select's histograms and clip) "
                                "or observers (the student's training observers from its "
                                "checkpoint; no select needed)")
        if name == "scans":
            s.add_argument("--same-as", default=None,
                           help="another run's scans.json the lists must equal")
        if name == "probe":
            s.add_argument("--jobs", type=int, default=int(
                os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = ap.parse_args(argv)
    configure(a.backbone)
    if a.setup != "main" and a.backbone != "merlin":
        raise SystemExit(f"[privbn_lowbit] --setup {a.setup} is Merlin's")
    configure_setup(a.setup)
    if a.step == "scans":
        if a.smoke:
            raise SystemExit("[privbn_lowbit] scans has no smoke mode; the lists are shared")
        make_scans(a.out, same_as=a.same_as)
    else:
        {"train": train, "bnstats": bnstats, "select": select, "extract": extract,
         "probe": probe, "report": report}[a.step](a)


if __name__ == "__main__":
    main()

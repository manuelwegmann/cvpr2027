"""BatchNorm pilot (add-on, not METHOD): how should Merlin's BatchNorm be handled so that
RSQR can train it, keeping the published statistics for full precision?

Training arms (`train --arm`). Each starts as exactly the published network.

    frozen   BN in eval mode, published statistics, affine frozen (today's `rsqr.fit`).
    fixnorm  as `frozen`, plus every BN-feeding conv keeps its published per-output-channel
             weight norms: rows are rescaled back after every optimizer step (in a forward
             pre-hook). Removes the "overall gain" direction the cosine loss cannot see.
    folded   published statistics folded into the convs (not run by default: the same
             function as `frozen`, plus free biases; kept for reference).
    privbn   private BatchNorm: in every quantized training pass, BN normalises with the
             statistics of the batch (real batch, default 8 scans, one bit-width cell per
             batch); full precision keeps the published statistics. Gradients flow through
             the batch statistics, so each BN-feeding conv is scale-invariant again. The
             statistics a cell uses at inference are re-estimated after training (eval).

Evaluation (`eval`) quantizes every model with the backbone comparison's PTQ (MSE weight
clip, p99 activation clip from a FP calibration on 64 val scans) at fp, w8a8, w4a4, w3a3 and
w2a4, and adds a second row per model, `<model>+bn`: the same PTQ with the BN statistics
re-estimated for each cell under that cell's quantization on the calibration scans (pooled
per-scan moments, RECAL_PASSES passes, since each BN depends on the ones before it).
`eval` with no arms evaluates the published model alone (+bn row included): the
no-training test of how much of the quantization loss is BN-statistics mismatch.

`memprobe` measures peak GPU memory and step time of a training step at several real
batch sizes (random inputs of Merlin's shape, w4a4), without gradient checkpointing.

Steps (from addons/bn_pilot; submit.sh prints the job commands):

    python -m bn_pilot scans    --out ../../runs/bn_pilot           # CPU, once
    python -m bn_pilot memprobe --out ../../runs/bn_pilot --arm privbn
    python -m bn_pilot train    --out ../../runs/bn_pilot --arm frozen
    python -m bn_pilot eval     --out ../../runs/bn_pilot --arms frozen fixnorm privbn
    python -m bn_pilot report   --out ../../runs/bn_pilot           # eval runs it too

Training is `rsqr.fit` unchanged (the pilot patches, in its own process only: Merlin's
block checkpointing off, and `rsqr.fit._quant_ctx` wrapped to tell `privbn` which cell is
active). Settings: grid w, a in [4, 8] (C1), Adam, per-step cosine, stem held at 8 bit,
lr 3e-6 (A10's 3e-5 wrecked Merlin within 4 steps in the 2026-11-16 smoke runs). Every arm
sees the same 1,600 official-train scans once. All other scans are official val; test is
not touched.
"""

import argparse
import copy
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARMS = ("frozen", "fixnorm", "folded", "privbn")
BATCH = {"frozen": 1, "fixnorm": 1, "folded": 1, "privbn": 8}
SEED = 20261116
N_TRAIN = 1600
N_ES = 64                      # early-stopping val at batch 1: >= 25 batches, one per cell
N_EVAL = 256
LR = 3e-6                      # pilot value; METHOD A10's 3e-5 broke Merlin (smoke 2026-11-16)
W_BITS = (4, 8)                # METHOD C1
A_BITS = (4, 8)
SMOKE_BITS = (4, 5)            # smoke: 4 cells, so few validation batches are needed
EXEMPT = ("i3.conv1",)         # Merlin's stem, as in bbc.quant
EXEMPT_BITS = 8
EVAL_CELLS = ("w8a8", "w4a4", "w3a3", "w2a4")
RECAL_PASSES = 3
NORM_LOG_EVERY = 10
GAMMA_MIN = 1e-2               # channels with |gamma| below this are left out of BN stats
STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")
QUANT_SCANS = "runs/backbone_compare/quant/scans.json"
MERLIN_SHAPE = (224, 224, 160)


def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


def _n_cells(bits):
    return (bits[1] - bits[0] + 1) ** 2


# ── process-level patches ──────────────────────────────────────────────────

def no_block_checkpoint():
    """Turn off the gradient checkpointing inside Merlin's residual blocks.

    merlin-vlm's `Bottleneck.forward` runs its body through `torch.utils.checkpoint`
    whenever the input requires grad (never in inference, always in training). The
    backward pass then re-runs each block's forward after `fit` has left the quantized
    context, i.e. in full precision: the student would get FP gradients through every
    block instead of gradients through the quantized network. Idempotent; this process only.
    """
    import types
    from bbc.models import _merlin_i3res as M
    M.checkpoint = types.SimpleNamespace(checkpoint=lambda fn, *a, **_k: fn(*a))


def quiet():
    """Silence three MONAI messages that every data-loader worker repeats: the Orientationd
    default-argument FutureWarning and the two nvImageCodec notices (no DICOM is read).
    Set in the main process; forked workers inherit the filters and the logger level."""
    import logging
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning,
                            message=r"monai\.transforms\.spatial\.dictionary Orientationd")
    warnings.filterwarnings("ignore", category=UserWarning,
                            message=r"NvImgCodecPydicomReader")
    logging.getLogger("monai.data.nvimgcodec_pydicom_plugin").setLevel(logging.ERROR)


def _fit_module():
    """The `rsqr.fit` module (`rsqr` re-exports a function of the same name)."""
    import importlib
    return importlib.import_module("rsqr.fit")


class Cell:
    """Process-wide state read by PrivateBN. `cell` is the (w, a) of the quantized pass
    running now (None outside one); `batch_stats` is True only while `fit` trains privbn."""
    cell = None
    batch_stats = False


def track_cells():
    """Wrap `rsqr.fit._quant_ctx` (the one place `fit` enters a quantized pass, training
    and validation) so that `Cell.cell` holds the active (w, a). Idempotent."""
    rf = _fit_module()
    orig = rf._quant_ctx
    if getattr(orig, "_bn_pilot", False):
        return

    @contextmanager
    def ctx(student, w_bits, a_bits, *a, **k):
        prev = Cell.cell
        Cell.cell = (w_bits, a_bits)
        try:
            with orig(student, w_bits, a_bits, *a, **k):
                yield
        finally:
            Cell.cell = prev

    ctx._bn_pilot = True
    rf._quant_ctx = ctx


# ── model arms ─────────────────────────────────────────────────────────────

def row_norms(w: torch.Tensor) -> torch.Tensor:
    return w.detach().flatten(1).norm(dim=1)


def _project_hook(mod, _args):
    """Rescale every output row of `mod.weight` back to its published norm. Only on a
    trainable weight (the student); the teacher's weights are frozen and left alone."""
    w = mod.weight
    if not w.requires_grad:
        return
    with torch.no_grad():
        n = row_norms(w).clamp_min(1e-12)
        w.mul_((mod.fixnorm_g.to(w.device) / n).to(w.dtype).view(-1, *[1] * (w.dim() - 1)))


def add_fixnorm(model: nn.Module) -> int:
    """Attach the fixed-norm projection to every conv that feeds a BatchNorm."""
    from rsqr.ptq import conv_bn_pairs
    n = 0
    for _cname, conv, _bname, _bn, _parent, _attr in conv_bn_pairs(model):
        conv.register_buffer("fixnorm_g", row_norms(conv.weight).clone())
        conv.register_forward_pre_hook(_project_hook)
        n += 1
    return n


class PrivateBN(nn.BatchNorm3d):
    """BatchNorm3d whose normalisation depends on the pass, not on train/eval mode (fit
    keeps every BN in eval mode and its affine frozen; that still applies).

    - Inside a quantized pass while `Cell.batch_stats` is on (privbn training and its
      validation): normalise with the batch's own statistics, gradients through them.
      The running buffers are not updated.
    - Otherwise (FP passes, the teacher, evaluation): the running buffers, i.e. the
      published statistics unless the evaluation has swapped in re-estimated ones.
    """

    def forward(self, x):
        if Cell.batch_stats and Cell.cell is not None:
            return F.batch_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias,
                            False, 0.0, self.eps)


def add_private_bn(model: nn.Module) -> int:
    """Replace every BatchNorm3d by a PrivateBN with the same parameters and buffers."""
    n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if type(child) is nn.BatchNorm3d:
                new = PrivateBN(child.num_features, eps=child.eps, momentum=child.momentum,
                                affine=child.affine,
                                track_running_stats=child.track_running_stats)
                new.load_state_dict(child.state_dict())
                new.train(child.training)
                setattr(mod, cname, new)       # same key in _modules: order unchanged
                n += 1
    return n


def bn_sites(model: nn.Module):
    """[(conv_name, bn_name, gamma, beta)] of the published (unfolded) model."""
    from rsqr.ptq import conv_bn_pairs
    return [(c, b, bn.weight.detach().clone().cpu(), bn.bias.detach().clone().cpu())
            for c, _conv, b, bn, _p, _a in conv_bn_pairs(model)]


def build_arm(arm: str) -> nn.Module:
    from bbc import models
    from rsqr.ptq import fold_batchnorm
    no_block_checkpoint()
    model = models.get("merlin").build()
    if arm in ("published", "frozen"):
        return model
    if arm == "fixnorm":
        add_fixnorm(model)
        return model
    if arm == "folded":
        with torch.no_grad():
            fold_batchnorm(model)            # published running statistics
        return model
    if arm == "privbn":
        add_private_bn(model)
        return model
    raise SystemExit(f"[bn_pilot] unknown arm {arm!r}")


def stage_of(name: str) -> str:
    for s in STAGES[1:]:
        if f".{s}." in f".{name}":
            return s
    return "stem"


class NormLog:
    """Global optimizer post-step hook: per-row weight norm / published norm of every
    conv that feeds a BN, every `every` steps, to a JSONL file. Rows of the student are
    found by position: `fit` builds Adam over `student.parameters()`, a deepcopy of the
    model this was built from, so the order is the same."""

    def __init__(self, model, conv_names, path, every=NORM_LOG_EVERY):
        names = [n for n, _ in model.named_parameters()]
        want = {f"{c}.weight" for c in conv_names}
        self.pos = [i for i, n in enumerate(names) if n in want]
        if len(self.pos) != len(want):
            raise RuntimeError(f"[bn_pilot] found {len(self.pos)} of {len(want)} conv weights")
        params = list(model.parameters())
        self.ref = [row_norms(params[i]).cpu() for i in self.pos]
        self.stage = [stage_of(names[i]) for i in self.pos]
        self.path, self.every, self.step = Path(path), every, 0
        self.path.write_text("")

    def __call__(self, optimizer, _args, _kwargs):
        self.step += 1
        if self.step % self.every:
            return
        allp = [p for g in optimizer.param_groups for p in g["params"]]
        ratios = [row_norms(allp[i]).float().cpu() / r.clamp_min(1e-12)
                  for i, r in zip(self.pos, self.ref)]
        layer_med = torch.stack([r.median() for r in ratios])
        flat = torch.cat(ratios)
        rec = {"step": self.step,
               "median": float(flat.median()), "max": float(flat.max()),
               "min": float(flat.min()),
               "log_gain": float(layer_med.log().sum()),   # sum over layers of log median
               "stage_median": {s: float(torch.stack([m for m, st in zip(layer_med, self.stage)
                                                      if st == s]).median())
                                for s in STAGES if s in self.stage}}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ── scans ──────────────────────────────────────────────────────────────────

def _official_lists(calib):
    """(official train names, official val names minus `calib`), both sorted."""
    from bbc.scans import split_of
    from rsqr_eval.data import merlin_index
    names = merlin_index.build().names
    split = split_of()
    calib = set(calib)
    return (sorted(n for n in names if split.get(n) == "train"),
            sorted(n for n in names if split.get(n) == "val" and n not in calib))


def _draw(train, val):
    rng = np.random.default_rng(SEED)
    tr = sorted(rng.choice(train, N_TRAIN, replace=False).tolist())
    return tr, rng.permutation(val).tolist()


def make_scans(out, quant_scans):
    path = Path(out) / "scans.json"
    if path.exists():
        raise SystemExit(f"[bn_pilot] {path} exists; the lists are fixed once")
    calib = json.load(open(quant_scans))["calib"]
    train, val = _official_lists(calib)
    tr, v = _draw(train, val)
    es, ev = sorted(v[:N_ES]), sorted(v[N_ES:N_ES + N_EVAL])
    assert not (set(es) & set(ev)) and not (set(calib) & (set(es) | set(ev)))
    Path(out).mkdir(parents=True, exist_ok=True)
    json.dump({"train": tr, "es": es, "eval": ev, "calib": sorted(calib),
               "rule": f"numpy default_rng({SEED}): {N_TRAIN} of official train; "
                       f"{N_ES} early-stopping + {N_EVAL} eval of official val minus the "
                       f"bbc.quant calibration scans (which are the calib list)"},
              open(path, "w"), indent=1)
    print(f"[bn_pilot] train {len(tr)} (of {len(train)}), es {len(es)}, eval {len(ev)}, "
          f"calib {len(calib)} -> {path}")


def es_for(out, n):
    """`n` early-stopping scans. The first N_ES are scans.json's; more (a batched arm needs
    one batch per cell) continue the same seeded permutation past the eval block, so they
    never overlap train, eval or calib. Written once to <out>/es_<n>.json."""
    lists = json.load(open(Path(out) / "scans.json"))
    if n <= len(lists["es"]):
        return lists["es"][:n]
    path = Path(out) / f"es_{n}.json"
    if path.exists():
        return json.load(open(path))["names"]
    train, val = _official_lists(lists["calib"])
    tr, v = _draw(train, val)
    if tr != lists["train"] or sorted(v[:N_ES]) != lists["es"] or \
            sorted(v[N_ES:N_ES + N_EVAL]) != lists["eval"]:
        raise SystemExit("[bn_pilot] cannot reproduce scans.json's draw; refusing to extend")
    extra = v[N_ES + N_EVAL:N_ES + N_EVAL + n - N_ES]
    if len(extra) < n - N_ES:
        raise SystemExit(f"[bn_pilot] only {N_ES + len(extra)} val scans left for {n}")
    names = sorted(lists["es"] + extra)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    json.dump({"names": names, "rule": f"scans.json es + the next {len(extra)} of the same "
                                       f"permutation after the eval block"}, open(tmp, "w"),
              indent=1)
    os.replace(tmp, path)
    return names


def _root(args) -> Path:
    sub = getattr(args, "subdir", None)
    if sub is None:
        sub = "smoke" if getattr(args, "smoke", False) else ""
    return Path(args.out) / sub


def _paths():
    from rsqr_eval.data import merlin_index
    idx = merlin_index.build()
    return dict(zip(idx.names, (s[0] for s in idx.samples)))


# ── train ──────────────────────────────────────────────────────────────────

def train(args):
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from bbc import models
    from bbc.extract import _Scans
    from rsqr.fit import fit

    spec = models.get("merlin")
    lists = json.load(open(Path(args.out) / "scans.json"))
    bs = args.batch_size or BATCH[args.arm]
    bits = SMOKE_BITS if args.smoke else W_BITS
    n_es = _n_cells(bits) * bs if bs > 1 or args.smoke else N_ES
    es = es_for(args.out, n_es)
    tr = lists["train"][:8] if args.smoke else lists["train"]
    if args.smoke:
        steps, val_every = 4, 2
    else:
        steps = args.steps or len(tr) // bs
        val_every = args.val_every or max(1, steps // (16 if bs == 1 else 8))
    paths = _paths()
    odir = _root(args) / args.arm
    odir.mkdir(parents=True, exist_ok=True)

    published = build_arm("published")
    conv_names = [c for c, _b, _g, _be in bn_sites(published)]
    model = build_arm(args.arm)
    track_cells()
    Cell.batch_stats = args.arm == "privbn"
    log = NormLog(model, conv_names, odir / "weight_norms.jsonl",
                  every=1 if args.smoke else NORM_LOG_EVERY)
    handle = register_optimizer_step_post_hook(log)
    ds = _Scans(tr, paths, spec.preprocess)
    val = _Scans(es, paths, spec.preprocess)
    print(f"[bn_pilot] {args.arm}: batch {bs}, {steps} steps ({steps * bs} scans), validate "
          f"every {val_every} on {len(es)} scans, lr {args.lr:g}, grid {bits}", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0, status = time.time(), "completed"
    try:
        fit(model, ds, w_bits=bits, a_bits=bits, lr=args.lr, batch_size=bs,
            max_steps=steps, val_every=val_every, val_dataset=val, early_stopping=False,
            output_dir=str(odir), seed=SEED, exempt=EXEMPT, exempt_bits=EXEMPT_BITS,
            num_workers=args.workers, prefetch_factor=args.prefetch, pin_memory=False)
    except RuntimeError as e:     # fit's divergence guards: the outcome, not a crash
        if "out of memory" in str(e).lower():
            raise
        status = f"aborted: {e}"
        print(f"[bn_pilot] {args.arm} {status}", flush=True)
    finally:
        handle.remove()
        Cell.batch_stats = False
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    json.dump({"arm": args.arm, "status": status, "steps_logged": log.step,
               "lr": args.lr, "batch_size": bs, "max_steps": steps, "val_every": val_every,
               "n_es": len(es), "grid": list(bits),
               "peak_gib": peak, "wall_s": round(time.time() - t0, 1),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__},
              open(odir / "status.json", "w"), indent=1)
    print(f"[bn_pilot] {args.arm}: {status.splitlines()[0]}; {log.step} optimizer steps; "
          f"peak {peak if peak is None else f'{peak:.1f} GiB'}; "
          f"{time.time() - t0:.0f} s", flush=True)


# ── memory / step-time probe ───────────────────────────────────────────────

def memprobe(args):
    """Peak memory and step time of one training step at each real batch size, as `fit`
    runs it (student + teacher on the GPU, Adam, observers, w4a4, bf16), random inputs."""
    rf = _fit_module()
    from rsqr.ptq import QuantSpec, attach_observers
    from rsqr.ptq import quantized_forward as _static_quantized_forward

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not args.allow_cpu:
        raise SystemExit("[bn_pilot] no GPU (pass --allow-cpu for a CPU test)")
    amp = dev.type == "cuda"
    shape = tuple(int(s) for s in args.shape.split(",")) if args.shape else MERLIN_SHAPE
    track_cells()
    model = build_arm(args.arm).to(dev)
    teacher = copy.deepcopy(model).eval()            # resident, as in fit
    for p in teacher.parameters():
        p.requires_grad_(False)
    model.train()
    rf._freeze_bn(model)
    obs = attach_observers(model)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp), \
            _static_quantized_forward([model], QuantSpec(w_bits=None, a_bits=None),
                                      calibration=None, observers=obs, update_observers=True,
                                      exempt=EXEMPT, exempt_bits=EXEMPT_BITS):
        model(torch.rand(1, 1, *shape, device=dev))
    opt = torch.optim.Adam(model.parameters(), lr=1e-12)   # memory and time only
    Cell.batch_stats = args.arm == "privbn"
    rows = []
    for B in [int(b) for b in args.batches.split(",")]:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for _ in range(args.reps):
                x = torch.rand(B, 1, *shape, device=dev)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp), \
                        rf._quant_ctx(model, 4, 4, obs, update_observers=True,
                                      exempt=EXEMPT, exempt_bits=EXEMPT_BITS):
                    z = model(x)
                loss = 1 - F.cosine_similarity(z.float(), torch.ones_like(z.float())).mean()
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - t)
            peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None
            row = {"batch": B, "peak_gib": peak, "step_s": float(np.median(times[1:] or times))}
        except torch.OutOfMemoryError:
            row = {"batch": B, "peak_gib": "OOM", "step_s": None}
        rows.append(row)
        pk, st = row["peak_gib"], row["step_s"]
        pk = f"{pk:.1f} GiB" if isinstance(pk, float) else str(pk)
        st = "–" if st is None else f"{st:.2f} s"
        print(f"[bn_pilot] memprobe {args.arm} batch {B}: peak {pk}, step {st}", flush=True)
        if row["peak_gib"] == "OOM":
            break
    Cell.batch_stats = False
    out = _root(args) / f"memprobe_{args.arm}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    total = torch.cuda.get_device_properties(dev).total_memory / 2**30 if dev.type == "cuda" else None
    json.dump({"arm": args.arm, "shape": list(shape), "cell": "w4a4", "rows": rows,
               "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
               "gpu_total_gib": total, "slurm_job": os.environ.get("SLURM_JOB_ID")},
              open(out, "w"), indent=1)
    print(f"[bn_pilot] wrote {out}")


# ── eval ───────────────────────────────────────────────────────────────────

def _bns(net):
    return [(n, m) for n, m in net.named_modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def bn_state(net):
    return {n: (m.running_mean.detach().clone(), m.running_var.detach().clone())
            for n, m in _bns(net)}


@torch.no_grad()
def load_bn(net, state):
    for n, m in _bns(net):
        m.running_mean.copy_(state[n][0])
        m.running_var.copy_(state[n][1])


def _estimate_pass(bns, run):
    """Hook the BNs in `bns`, call `run()` (forwards over the estimation inputs), then set
    each BN's running statistics to the population moments of its input: pooled over all
    voxels of all scans (= mean of per-scan variances + variance of per-scan means), not
    averaged per-scan normalisations. Returns, per BN, the median over channels of
    |change in log variance| against the statistics it had before."""
    acc = {}

    def mk(n):
        def pre(_m, inp):
            x = inp[0].detach().double()
            d = (0, *range(2, x.dim()))
            a = acc[n]
            a[0] += x.sum(d)
            a[1] += (x * x).sum(d)
            a[2] += x.numel() // x.shape[1]
        return pre

    for n, m in bns:
        z = torch.zeros(m.num_features, dtype=torch.float64, device=m.running_mean.device)
        acc[n] = [z.clone(), z.clone(), 0]
    hs = [m.register_forward_pre_hook(mk(n)) for n, m in bns]
    try:
        run()
    finally:
        for h in hs:
            h.remove()
    meds = []
    for n, m in bns:
        s1, s2, cnt = acc[n]
        if cnt == 0:
            raise RuntimeError(f"[bn_pilot] BN {n} saw no input during re-estimation")
        mean = s1 / cnt
        var = (s2 / cnt - mean * mean).clamp_min(0)
        dv = ((var + m.eps).log() - (m.running_var.double() + m.eps).log()).abs()
        meds.append(float(dv.median()))
        m.running_mean.copy_(mean.to(m.running_mean.dtype))
        m.running_var.copy_(var.to(m.running_var.dtype))
    return meds


@torch.no_grad()
def reestimate(net, xs, ctx_factory, passes=RECAL_PASSES):
    """Re-estimate every BN's running statistics on inputs `xs`, each forward of the whole
    network inside `ctx_factory()` (a quantized_forward for one cell), all BNs at once per
    pass. A BN's input depends on the statistics of every BN before it, so pass k is exact
    only for BNs at most k deep: this converges in as many passes as the longest chain of
    BNs (155 for Merlin). Use `reestimate_staged` for Merlin; this one is the reference,
    and its single pass is the check that a staged estimate is a fixed point.

    Returns (state, per-pass convergence: median and max over BNs of the median over
    channels of |change in log variance|) and leaves `net`'s own statistics unchanged."""
    bns = _bns(net)
    saved = bn_state(net)
    dev = next(net.parameters()).device
    conv = []

    def run():
        with ctx_factory():
            for x in xs:
                net(x.to(dev))

    try:
        for _ in range(passes):
            meds = _estimate_pass(bns, run)
            conv.append({"median": float(np.median(meds)), "max": float(np.max(meds))})
        state = bn_state(net)
    finally:
        load_bn(net, saved)
    return state, conv


@torch.no_grad()
def reestimate_staged(net, xs, ctx_factory):
    """Exact sequential re-estimation for Merlin (`MerlinImageEncoder`), stage by stage.

    The inputs to the current stage (the stem, then each residual block in order) are
    cached for all scans. The stage's BNs are re-estimated in as many passes over the
    stage as it has BNs, which makes every BN in it exact given the stages before. Then
    the stage's outputs become the next stage's inputs. Every layer runs under
    `ctx_factory()`, i.e. quantized exactly as in the full forward. The cache peaks at
    2 x 64 scans x 245 MiB (layer1) on the device.

    Returns (state, check) and leaves `net`'s own statistics unchanged. `check` is one
    further all-BN pass of `reestimate` over the whole network starting from the staged
    statistics: a fixed point moves nothing, so its median/max should be ~0."""
    m = net.i3
    saved = bn_state(net)
    dev = next(net.parameters()).device
    names = {id(mod): n for n, mod in net.named_modules()}

    def bns_of(mod):
        return [(names[id(b)], b) for b in mod.modules()
                if isinstance(b, nn.modules.batchnorm._BatchNorm)]

    def stem(a):
        return m.maxpool(m.relu(m.bn1(m.conv1(a))))

    stages = [(stem, [(names[id(m.bn1)], m.bn1)])] + \
        [(blk, bns_of(blk)) for layer in (m.layer1, m.layer2, m.layer3, m.layer4)
         for blk in layer]
    n_bn = sum(len(b) for _s, b in stages)
    if n_bn != len(_bns(net)):
        raise RuntimeError(f"[bn_pilot] stages cover {n_bn} of {len(_bns(net))} BNs")
    try:
        with ctx_factory():
            acts = []
            for x in xs:                               # MerlinImageEncoder.forward's prologue
                x = x.to(dev).permute(0, 1, 4, 2, 3)
                acts.append(torch.cat((x, x, x), dim=1))
            for fn, bns in stages:
                for _ in range(len(bns)):
                    _estimate_pass(bns, lambda: [fn(a) for a in acts])
                acts = [fn(a) for a in acts]
            del acts
        state = bn_state(net)
        load_bn(net, state)
        _, check = reestimate(net, xs, ctx_factory, passes=1)
    finally:
        load_bn(net, saved)
    return state, check


class BNStats:
    """Per-channel moments of every BN's *output*, standardised by the published affine:
    z = (y - beta) / gamma. If a BN's input matches the statistics it normalises with,
    z has mean 0 and variance 1 per channel. For a folded model the site is the conv the
    BN was folded into, whose output is the BN's output."""

    def __init__(self, model, sites, folded):
        self.key = None
        self.acc = {}
        self.handles = []
        mods = dict(model.named_modules())
        for c, b, g, be in sites:
            keep = g.abs() >= GAMMA_MIN
            self.handles.append(mods[c if folded else b].register_forward_hook(
                self._hook(b, g, be, keep)))

    def _hook(self, name, g, be, keep):
        def hook(_m, _inp, y):
            if self.key is None:
                return
            yd = y.detach().double()
            z = (yd - be.to(yd).view(1, -1, 1, 1, 1)) / g.to(yd).view(1, -1, 1, 1, 1)
            dims = (0, 2, 3, 4)
            s1, s2 = z.sum(dims).cpu(), (z * z).sum(dims).cpu()
            n = z.numel() // z.shape[1]
            k = (self.key, name)
            if k not in self.acc:
                self.acc[k] = [torch.zeros_like(s1), torch.zeros_like(s2), 0, keep]
            a = self.acc[k]
            a[0] += s1
            a[1] += s2
            a[2] += n
        return hook

    def summary(self):
        """{key: {bn_name: (median |mean z|, median |log var z|)}} over kept channels."""
        out = {}
        for (key, name), (s1, s2, n, keep) in self.acc.items():
            m = s1 / n
            v = (s2 / n - m * m).clamp_min(1e-12)
            out.setdefault(key, {})[name] = (float(m[keep].abs().median()),
                                             float(v[keep].log().abs().median()))
        return out

    def remove(self):
        for h in self.handles:
            h.remove()


def evaluate(args):
    from torch.utils.data import DataLoader
    from bbc import models
    from bbc.extract import _Scans
    from bbc.quant import qspec
    from rsqr.fit import LOADER_TIMEOUT
    from rsqr.ptq import calibrate_many, quantized_forward

    spec = models.get("merlin")
    lists = json.load(open(Path(args.out) / "scans.json"))
    if args.smoke:
        lists = {**lists, "eval": lists["eval"][:4], "calib": lists["calib"][:4]}
    paths = _paths()
    root = _root(args)
    edir = root / "eval"
    edir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("[bn_pilot] no GPU (pass --allow-cpu for a CPU smoke run)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False      # scored evaluation in fp32 (B8)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    published = build_arm("published")
    sites = bn_sites(published)
    nets = {"published": published}
    for arm in args.arms:
        ck = root / arm / "checkpoint_best.pt"
        if not ck.exists():
            print(f"[bn_pilot] {arm}: no checkpoint_best.pt, left out of eval")
            continue
        started = root / arm / "weight_norms.jsonl"        # truncated when training starts
        if started.exists() and ck.stat().st_mtime < started.stat().st_mtime - 1:
            print(f"[bn_pilot] {arm}: {ck} predates this arm's last training run (stale, "
                  f"e.g. the run aborted before a checkpoint); left out of eval")
            continue
        net = build_arm(arm)
        sd = torch.load(ck, map_location="cpu", weights_only=True)
        net.load_state_dict(sd["student"], strict=True)
        nets[arm] = net
        print(f"[bn_pilot] {arm}: loaded round {sd['epoch']} from {ck}")
    for n in nets.values():
        n.to(dev).eval()
        for p in n.parameters():
            p.requires_grad_(False)

    def loader(ns):
        return DataLoader(_Scans(ns, paths, spec.preprocess), batch_size=1, shuffle=False,
                          num_workers=args.workers, prefetch_factor=args.prefetch
                          if args.workers else None,
                          timeout=LOADER_TIMEOUT if args.workers else 0)

    t0 = time.time()
    calib_x = [x for x, _n in loader(lists["calib"])]    # held in RAM: reused many times
    calibs = calibrate_many(nets, calib_x, n_batches=-1, device=dev)
    print(f"[bn_pilot] calibrated {len(nets)} models on {len(calib_x)} scans "
          f"in {time.time() - t0:.0f} s", flush=True)

    qs = {t: qspec(t) for t in EVAL_CELLS}
    wcache = {k: {} for k in nets}

    def qctx(k, t):
        return lambda: quantized_forward([nets[k]], qs[t], calibs[k],
                                         weight_range_cache=wcache[k],
                                         exempt=EXEMPT, exempt_bits=EXEMPT_BITS)

    recal, conv = {}, {}
    if not args.no_recal:
        for k, net in nets.items():
            for t in EVAL_CELLS:
                t1 = time.time()
                if hasattr(net, "i3"):
                    recal[(k, t)], conv[f"{k}:{t}"] = reestimate_staged(net, calib_x,
                                                                        qctx(k, t))
                else:
                    recal[(k, t)], conv[f"{k}:{t}"] = reestimate(net, calib_x, qctx(k, t),
                                                                passes=args.recal_passes)
                print(f"[bn_pilot] re-estimated BN of {k} at {t} in {time.time() - t1:.0f} s; "
                      f"check median/max |dlog var|: "
                      + ", ".join(f"{c['median']:.3g}/{c['max']:.3g}" for c in conv[f'{k}:{t}']),
                      flush=True)
    own = {k: bn_state(n) for k, n in nets.items()}

    rows = [r for k in nets for r in ((k, f"{k}+bn") if not args.no_recal else (k,))]
    stats = {k: BNStats(n, sites, folded=(k == "folded")) for k, n in nets.items()}
    feats = {r: {c: [] for c in ("fp",) + EVAL_CELLS} for r in rows}
    t1 = time.time()
    with torch.no_grad():
        for i, (x, _name) in enumerate(loader(lists["eval"]), 1):
            x = x.to(dev, non_blocking=True)
            for k, net in nets.items():
                stats[k].key = "fp"
                f = net(x).float().cpu()[0].numpy()
                feats[k]["fp"].append(f)
                if not args.no_recal:
                    feats[f"{k}+bn"]["fp"].append(f)      # FP keeps the published statistics
                for t in EVAL_CELLS:
                    stats[k].key = t
                    with qctx(k, t)():
                        feats[k][t].append(net(x).float().cpu()[0].numpy())
                    if not args.no_recal:
                        load_bn(net, recal[(k, t)])
                        stats[k].key = f"{t}+bn"
                        with qctx(k, t)():
                            feats[f"{k}+bn"][t].append(net(x).float().cpu()[0].numpy())
                        load_bn(net, own[k])
                stats[k].key = None
            if i % 25 == 0 or i == len(lists["eval"]):
                print(f"[bn_pilot] eval {i}/{len(lists['eval'])}  "
                      f"{(time.time() - t1) / i:.2f} s/scan", flush=True)
    for r in rows:
        np.savez(edir / f"{r}.npz", names=np.array(lists["eval"]),
                 **{f"X_{c}": np.stack(v) for c, v in feats[r].items()})
    for k in nets:
        s = stats[k].summary()
        json.dump({c: v for c, v in s.items() if not c.endswith("+bn")},
                  open(edir / f"{k}.bnstats.json", "w"), indent=1)
        if not args.no_recal:
            json.dump({"fp": s.get("fp", {}),
                       **{c[:-3]: v for c, v in s.items() if c.endswith("+bn")}},
                      open(edir / f"{k}+bn.bnstats.json", "w"), indent=1)
        stats[k].remove()
    json.dump({"models": list(nets), "rows": rows, "cells": ["fp", *EVAL_CELLS],
               "quant_specs": {t: s.to_dict() for t, s in qs.items()},
               "exempt": list(EXEMPT), "exempt_bits": EXEMPT_BITS,
               "recal": None if args.no_recal else
               {"method": "staged, exact per stage (reestimate_staged)",
                "scans": "the calibration scans", "check": conv},
               "n_eval": len(lists["eval"]), "n_calib": len(lists["calib"]),
               "precision": "fp32, TF32 off", "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "wall_s": round(time.time() - t0, 1)},
              open(edir / "provenance.json", "w"), indent=1)
    report(args)


# ── report ─────────────────────────────────────────────────────────────────

def _cos(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-12)
    b = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-12)
    return (a * b).sum(1)


def _train_rows(root):
    rows = []
    for arm in ARMS:
        d = root / arm
        if not (d / "status.json").exists():
            continue
        st = json.load(open(d / "status.json"))
        res = json.load(open(d / "results.json")) if (d / "results.json").exists() else {}
        oc = res.get("observer_curve", [])
        grow = (max(o["hi_median"] for o in oc) / oc[0]["hi_median"]) if len(oc) > 1 else float("nan")
        nl = [json.loads(s) for s in open(d / "weight_norms.jsonl") if s.strip()] \
            if (d / "weight_norms.jsonl").exists() else []
        wmax = max((r["max"] for r in nl), default=float("nan"))
        lg = max((abs(r["log_gain"]) for r in nl), default=float("nan"))
        lc = [r for r in res.get("loss_curve", []) if r.get("epoch", 0) > 0]
        first = next((r for r in res.get("loss_curve", []) if r.get("epoch") == 0), {})
        last = lc[-1] if lc else {}
        status = st["status"].splitlines()[0][:50]
        rows.append(
            f"| {arm} | {status} | {st.get('batch_size', 1)} | {st.get('lr', float('nan')):g} "
            f"| {st['steps_logged']} | {grow:.3g} | {wmax:.3g} | {lg:.3g} "
            f"| {first.get('val_loss', float('nan')):.4f} → {last.get('val_loss', float('nan')):.4f} "
            f"| {last.get('val_fp_cos_centred', float('nan')):.4f} |")
    return rows


def report(args):
    root = _root(args)
    edir = root / "eval"
    lines = ["# BatchNorm pilot (Merlin, published statistics)", ""]
    mp = sorted(root.glob("memprobe_*.json"))
    if mp:
        lines += ["## Memory and step time per real batch (w4a4 training step, no "
                  "checkpointing)", "", "| arm | batch | peak GiB | step s |", "|---|---|---|---|"]
        for f in mp:
            m = json.load(open(f))
            for r in m["rows"]:
                pk = r["peak_gib"] if isinstance(r["peak_gib"], str) else f"{r['peak_gib']:.1f}"
                stp = "–" if r["step_s"] is None else f"{r['step_s']:.2f}"
                lines.append(f"| {m['arm']} | {r['batch']} | {pk} | {stp} |")
        lines.append("")
    tr = _train_rows(root)
    if tr:
        lines += ["## Training", "",
                  "Observer growth: largest median activation range / its seeded value "
                  "(fit aborts above 100). Row-norm ratio: per-row norm / published norm of "
                  "the BN-feeding convs (logged right after a step, so for fixnorm before its "
                  "projection); log gain: largest |sum over layers of log median ratio|. "
                  "Val loss on the early-stopping scans (batch statistics for privbn); "
                  "centred fp cos: the student's FP features against the teacher's.", "",
                  "| arm | status | batch | lr | steps | observer growth | max row-norm ratio "
                  "| log gain | val loss start → end | centred fp cos |",
                  "|---|---|---|---|---|---|---|---|---|---|", *tr, ""]
    prov = json.load(open(edir / "provenance.json")) if (edir / "provenance.json").exists() else None
    if prov and (edir / "published.npz").exists():
        ref = np.load(edir / "published.npz")["X_fp"]
        mu = ref.mean(0)
        cells = prov["cells"]
        rows = prov["rows"]
        lines += [f"## Feature fidelity to the published FP features ({prov['n_eval']} eval "
                  f"scans, PTQ)", "",
                  "Mean cosine to the published model's FP features; centred = both sides "
                  "minus the published FP mean (the stricter of the two). `+bn`: BN "
                  "statistics re-estimated per cell under that cell's quantization on the "
                  f"{prov['n_calib']} calibration scans; FP keeps the published ones.", ""]
        for title, fn in (("raw", lambda z, c: _cos(z[f"X_{c}"], ref)),
                          ("centred", lambda z, c: _cos(z[f"X_{c}"] - mu, ref - mu))):
            lines += [f"| model ({title}) | " + " | ".join(cells) + " |",
                      "|---|" + "---|" * len(cells)]
            for r in rows:
                z = np.load(edir / f"{r}.npz")
                lines.append(f"| {r} | " + " | ".join(f"{fn(z, c).mean():.4f}" for c in cells)
                             + " |")
            lines.append("")
        if prov.get("recal"):
            chk = prov["recal"].get("check") or prov["recal"].get("convergence", {})
            lines += ["Re-estimation check (one more all-BN pass from the estimate; median / "
                      "max over BNs of median |Δ log var|, ~0 = a fixed point): " + "; ".join(
                          f"{k} " + "/".join(f"{c['median']:.2g}/{c['max']:.2g}" for c in v)
                          for k, v in chk.items()), ""]
        lines += ["## Do the BN inputs match the statistics they are normalised with?", "",
                  "Per BN, z = (output − β) / γ per channel; matching statistics give mean 0, "
                  "variance 1. Cell = median over a stage's BNs of the median over channels "
                  "of |mean z| / |log var z|.", "",
                  "| model | cell | " + " | ".join(STAGES) + " |",
                  "|---|---|" + "---|" * len(STAGES)]
        for r in rows:
            f = edir / f"{r}.bnstats.json"
            if not f.exists():
                continue
            s = json.load(open(f))
            for c in cells:
                if r.endswith("+bn") and c == "fp":
                    continue
                by = {st: [v for n, v in s.get(c, {}).items() if stage_of(n) == st]
                      for st in STAGES}
                lines.append(f"| {r} | {c} | " + " | ".join(
                    f"{np.median([v[0] for v in by[st]]):.3f} / "
                    f"{np.median([v[1] for v in by[st]]):.3f}" if by[st] else "–"
                    for st in STAGES) + " |")
    md = "\n".join(lines) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.md").write_text(md)
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scans", "train", "memprobe", "eval", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--smoke", action="store_true",
                       help="a few scans and steps, into <out>/smoke/")
        p.add_argument("--subdir", default=None,
                       help="write under <out>/<subdir>/ (default: smoke/ for --smoke, "
                            "else <out>/ itself); keeps e.g. two learning rates apart")
        if name == "scans":
            p.add_argument("--quant-scans", default=str(_repo() / QUANT_SCANS))
        if name in ("train", "eval"):
            p.add_argument("--workers", type=int, default=24)
            p.add_argument("--prefetch", type=int, default=2)
        if name in ("train", "memprobe"):
            p.add_argument("--arm", required=True, choices=ARMS)
        if name == "train":
            p.add_argument("--batch-size", type=int, default=None,
                           help=f"real batch (default per arm: {BATCH})")
            p.add_argument("--steps", type=int, default=None,
                           help="default: one pass over the 1,600 training scans")
            p.add_argument("--val-every", type=int, default=None,
                           help="default: 16 rounds at batch 1, 8 rounds when batched")
            p.add_argument("--lr", type=float, default=LR)
        if name == "memprobe":
            p.add_argument("--batches", default="1,2,4,8,12,16")
            p.add_argument("--reps", type=int, default=3)
            p.add_argument("--shape", default=None, help="D,H,W (default Merlin's)")
            p.add_argument("--allow-cpu", action="store_true")
        if name == "eval":
            p.add_argument("--allow-cpu", action="store_true")
            p.add_argument("--arms", nargs="*", choices=ARMS, default=[],
                           help="trained arms to evaluate beside the published model "
                                "(none: the published model alone)")
            p.add_argument("--no-recal", action="store_true",
                           help="skip the per-cell BN re-estimation rows")
            p.add_argument("--recal-passes", type=int, default=RECAL_PASSES)
    a = ap.parse_args(argv)
    quiet()
    if a.cmd == "scans":
        make_scans(a.out, a.quant_scans)
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "memprobe":
        memprobe(a)
    elif a.cmd == "eval":
        evaluate(a)
    else:
        report(a)


if __name__ == "__main__":
    sys.exit(main())

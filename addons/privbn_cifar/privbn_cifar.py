"""ImageNet ResNet-18 on CIFAR-10: published teacher, no-update mirror and RSQR student with
private BatchNorm, down to W2A4. The Merlin main setup (addons/privbn_lowbit) on a 2-D
backbone; METHOD.md §4 and §6 hold the agreed choices.

Models, all evaluated at fp, W8A8, W4A4, W2A8 and W2A4:
    teacher    torchvision's ImageNet ResNet-18, classifier dropped (512-d average pool).
               Activation ranges calibrated: histograms on 64 calibration images with the
               cell's quantized weights, clip p99 / p99.9 / p99.99 by mean raw cosine to the
               teacher's FP features on 256 selection images.
    student    rsqr.fit(bn="private", w_clip="mse", checkpoint="final") over w 2-8 x a 4-8
               for --epochs passes over the 45,000 training images; evaluated with its
               training observers.
    noupdate   the same training with the optimizer's step removed
               (privbn_lowbit.no_weight_updates): the teacher's weights with the private
               statistics and activation ranges training forms; evaluated like the student.

Steps, run from addons/privbn_cifar with the PYTHONPATH of submit_cifar.sh:

    python -m privbn_cifar split   --out <out>                              # CPU, once
    python -m privbn_cifar train   --out <out> --model student --epochs N   # 1 GPU
    python -m privbn_cifar train   --out <out> --model noupdate --epochs N  # 1 GPU
    python -m privbn_cifar select  --out <out>                              # teacher, 1 GPU
    python -m privbn_cifar extract --out <out> --model teacher|student|noupdate
    python -m privbn_cifar probe   --out <out>                              # CPU
    python -m privbn_cifar report  --out <out>                              # summary.md

--smoke on every step but split: 40 training steps, few images, into <out>/smoke/.

The training itself is the package's (rsqr.fit with private BN and the MSE weight clip, the
procedure privbn_lowbit's tests check bitwise against the add-on's path); from privbn_lowbit
come only the no-update mirror, the draw counter, the weight check and the drift measure.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SEED = 20261118
BATCH = 8                                   # images per optimizer step
W_GRID, A_GRID = (2, 8), (4, 8)
GRID_CELLS = [(w, a) for w in range(W_GRID[0], W_GRID[1] + 1)
              for a in range(A_GRID[0], A_GRID[1] + 1)]                 # 35 cells
EVAL_CELLS = [(8, 8), (4, 4), (2, 8), (2, 4)]                           # plus fp
LR = 1e-5
W_POLICY = "mse"
EXEMPT, EXEMPT_BITS = ("conv1",), 8         # the stem conv (fnmatch on the full name)
N_BN = 20
CLIPS = (99.0, 99.9, 99.99)

SIZE = 224                                  # 32 -> 224, bilinear
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N_CLASSES = 10
N_VAL_PER_CLASS = 500
N_CALIB, N_SELECT = 64, 256
N_ES = len(GRID_CELLS) * BATCH              # 280: fit validates batch i at cell i % 35
PROBE_FOLDS, PROBE_REPEATS = 5, 5

WEIGHTS = "resnet18-f37072fd.pth"           # torchvision IMAGENET1K_V1
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"

MODELS = ("teacher", "noupdate", "student")
TRAINED = ("student", "noupdate")
EVAL_DIR = "eval"
EVAL_BATCH = 128

SMOKE_STEPS = 40
SMOKE_CALIB, SMOKE_SELECT, SMOKE_VAL, SMOKE_TEST = 8, 16, 200, 200
SMOKE_FOLDS, SMOKE_REPEATS = 3, 1


def key(cell):
    return "fp" if cell is None else f"w{cell[0]}a{cell[1]}"


COLS = ["fp", *(key(c) for c in EVAL_CELLS)]


def _say(*a):
    print("[privbn_cifar]", *a, flush=True)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _list_sha(xs):
    return hashlib.sha256(json.dumps(list(map(int, xs))).encode()).hexdigest()


# ── data ───────────────────────────────────────────────────────────────────

def _data_root():
    from rsqr_eval.data import paths
    return paths.root()


_ARRAYS = {}


def arrays():
    """{'train': (x, y), 'test': (x, y)}: torchvision's CIFAR-10, x uint8 [N, 32, 32, 3]
    in the archive's order, y int64 [N]. Loaded once per process."""
    if not _ARRAYS:
        from torchvision.datasets import CIFAR10
        root = _data_root() / "cifar10"
        for part, train in (("train", True), ("test", False)):
            ds = CIFAR10(str(root), train=train, download=False)
            _ARRAYS[part] = (np.ascontiguousarray(ds.data),
                             np.asarray(ds.targets, dtype=np.int64))
    return _ARRAYS


_MEAN_T = torch.tensor(MEAN).view(3, 1, 1)
_STD_T = torch.tensor(STD).view(3, 1, 1)


def preprocess(img):
    """uint8 [32, 32, 3] -> float32 [3, SIZE, SIZE]: to [0, 1], bilinear upsampling
    (align_corners False, no antialias), ImageNet mean and std."""
    t = img.permute(2, 0, 1).float().div_(255.0)
    t = F.interpolate(t[None], size=(SIZE, SIZE), mode="bilinear", align_corners=False,
                      antialias=False)[0]
    return (t - _MEAN_T) / _STD_T


class Images(Dataset):
    """Items (image,) for the rows `idx` of one CIFAR-10 part, in that order (rsqr.fit
    reads item[0])."""

    def __init__(self, part, idx):
        self.x = torch.from_numpy(arrays()[part][0])
        self.idx = [int(i) for i in idx]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return (preprocess(self.x[self.idx[i]]),)


def _loader(part, idx, args, batch):
    return DataLoader(Images(part, idx), batch_size=batch, shuffle=False,
                      num_workers=args.workers,
                      prefetch_factor=2 if args.workers else None)


def make_split(out):
    """The lists, fixed once: val = a stratified 500 per class of the training images,
    train = the other 45,000; calib, select and es = consecutive slices of one seeded
    permutation of val; test = all 10,000 test images."""
    out = Path(out)
    f = out / "split.json"
    if f.exists():
        raise SystemExit(f"[privbn_cifar] {f} exists; the lists are fixed once. Remove it "
                         f"deliberately to redo.")
    y = arrays()["train"][1]
    n_test = len(arrays()["test"][1])
    rng = np.random.default_rng(SEED)
    val = sorted(int(i) for c in range(N_CLASSES)
                 for i in rng.choice(np.flatnonzero(y == c), N_VAL_PER_CLASS, replace=False))
    train = sorted(set(range(len(y))) - set(val))
    perm = np.random.default_rng(SEED).permutation(val).tolist()
    a, b = N_CALIB, N_CALIB + N_SELECT
    calib, sel, es = sorted(perm[:a]), sorted(perm[a:b]), sorted(perm[b:b + N_ES])
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"train": train, "val": val, "calib": calib, "select": sel, "es": es,
               "n_test": n_test,
               "rule": (f"indices into torchvision's CIFAR-10 training images; val = "
                        f"{N_VAL_PER_CLASS} per class by numpy default_rng({SEED}).choice "
                        f"per class in class order; train = the rest; calib ({N_CALIB}), "
                        f"select ({N_SELECT}) and es ({N_ES}) = consecutive slices of "
                        f"default_rng({SEED}).permutation(val); test = all {n_test} test "
                        f"images"),
               "val_class_counts": np.bincount(y[val], minlength=N_CLASSES).tolist()},
              open(f, "w"), indent=1)
    _say(f"train {len(train)}, val {len(val)} (calib {len(calib)}, select {len(sel)}, es "
         f"{len(es)}), test {n_test} -> {f}")


def _root(args):
    return Path(args.out) / ("smoke" if args.smoke else "")


def _lists(args):
    s = json.load(open(Path(args.out) / "split.json"))
    if args.smoke:
        s = {**s, "train": s["train"][:SMOKE_STEPS * BATCH], "calib": s["calib"][:SMOKE_CALIB],
             "select": s["select"][:SMOKE_SELECT], "val": s["val"][:SMOKE_VAL],
             "n_test": SMOKE_TEST}
    return s


def _device(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not getattr(args, "allow_cpu", False):
        raise SystemExit("[privbn_cifar] no GPU (pass --allow-cpu for a CPU test)")
    torch.backends.cuda.matmul.allow_tf32 = False      # evaluation in fp32
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return dev


# ── model ──────────────────────────────────────────────────────────────────

def weights_path():
    from rsqr_eval.data import paths
    return paths.torch_home() / "hub" / "checkpoints" / WEIGHTS


_CHECKED = {}


def teacher_state():
    """The published weights, sha256-checked once per process."""
    p = weights_path()
    if p not in _CHECKED:
        got = _sha256(p)
        if got != WEIGHTS_SHA256:
            raise SystemExit(f"[privbn_cifar] {p}: sha256 {got}, expected {WEIGHTS_SHA256}")
        _CHECKED[p] = True
    return torch.load(p, map_location="cpu", weights_only=True)


def build():
    """The teacher: ImageNet ResNet-18 with its classifier replaced by the identity, so
    forward returns the 512-d average pool. fp32, eval mode."""
    import torchvision
    net = torchvision.models.resnet18()
    net.load_state_dict(teacher_state(), strict=True)
    net.fc = nn.Identity()
    n_bn = sum(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in net.modules())
    if n_bn != N_BN:
        raise RuntimeError(f"[privbn_cifar] {n_bn} BatchNorms, expected {N_BN}")
    return net.eval()


def _frozen(net, dev):
    net.to(dev).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


# ── train ──────────────────────────────────────────────────────────────────

def _pbl():
    import privbn_lowbit
    return privbn_lowbit


def train(args):
    """rsqr.fit over the grid: student, or the no-update mirror (the same run with the
    optimizer's step removed; fails unless the weights are bitwise the teacher's)."""
    import rsqr
    pbl = _pbl()
    m = args.model
    no_upd = m == "noupdate"
    if args.epochs is None or args.epochs < 1:
        raise SystemExit("[privbn_cifar] train needs --epochs N (N >= 1)")
    # Training precision as Merlin's (rsqr.fit: bf16 autocast on CUDA; TF32 settings left
    # alone). Only evaluation switches TF32 off (_device).
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not args.allow_cpu:
        raise SystemExit("[privbn_cifar] no GPU (pass --allow-cpu for a CPU test)")
    lists = _lists(args)
    odir = _root(args) / m / "train"
    if (odir / "checkpoint_best.pt").exists():
        raise SystemExit(f"[privbn_cifar] {odir / 'checkpoint_best.pt'} exists; move it first")
    odir.mkdir(parents=True, exist_ok=True)
    steps_per_epoch = len(lists["train"]) // BATCH
    n_train = steps_per_epoch * BATCH
    steps = args.epochs * steps_per_epoch
    model = build()
    ref = {k: p.detach().cpu().clone() for k, p in model.named_parameters()} if no_upd else None
    cache_key = (f"resnet18 {WEIGHTS_SHA256[:16]} cifar10 size {SIZE} train "
                 f"{_list_sha(lists['train'])} es {_list_sha(lists['es'])}")
    _say(f"{m}: {steps} optimizer steps of {BATCH} ({args.epochs} epoch"
         f"{'s' if args.epochs > 1 else ''} of {steps_per_epoch} over {n_train} train "
         f"images, a fresh seeded shuffle each), lr {LR:g} cosine per step, grid w {W_GRID} "
         f"x a {A_GRID}, private BN, weight clip {W_POLICY}, validate every epoch on "
         f"{len(lists['es'])} images, {args.workers} workers" +
         ("; NO WEIGHT UPDATES (the optimizer's step is removed; everything else as "
          "training)" if no_upd else ""))
    t0, status, rec, draws, unchanged = time.time(), "completed", {}, {}, None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        with (pbl.no_weight_updates() if no_upd else nullcontext({})) as rec, \
                pbl.count_draws() as draws:
            student = rsqr.fit(
                model, Images("train", lists["train"]), w_bits=W_GRID, a_bits=A_GRID,
                lr=LR, batch_size=BATCH, n_train=n_train, max_steps=steps,
                val_every=steps_per_epoch, val_dataset=Images("train", lists["es"]),
                checkpoint="final", teacher_cache_path=str(odir / "teacher_cache.pt"),
                teacher_cache_key=cache_key, output_dir=str(odir), seed=SEED,
                exempt=EXEMPT, exempt_bits=EXEMPT_BITS, bn="private", w_clip=W_POLICY,
                num_workers=args.workers, prefetch_factor=2, pin_memory=True,
                device=dev)
        if no_upd:
            unchanged = pbl._weights_unchanged(student, ref, odir / "checkpoint_best.pt")
            _say(f"no weight updates: {rec['optimizer_steps']} optimizer steps skipped; "
                 f"weights bitwise the teacher's (returned / saved): "
                 f"{unchanged['returned']} / {unchanged['saved']}")
        _say("draws per evaluation cell: " +
             ", ".join(f"{key(c)} {draws.get(key(c), 0)}" for c in EVAL_CELLS) +
             f"; over all {len(draws)} cells {min(draws.values())} to {max(draws.values())}")
        json.dump(pbl.drift(student.cpu(), GRID_CELLS), open(odir / "private_drift.json", "w"),
                  indent=1)
    except RuntimeError as e:     # fit's divergence guards: an outcome, not a crash
        if "out of memory" in str(e).lower():
            raise
        status = f"aborted: {e}"
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    json.dump({"status": status, "model": m, "epochs": args.epochs, "steps": steps,
               "steps_per_epoch": steps_per_epoch, "batch": BATCH, "n_train": n_train,
               "lr": None if no_upd else LR, "w_grid": W_GRID, "a_grid": A_GRID,
               "w_policy": W_POLICY, "seed": SEED, "bn": "private per cell",
               "bn_momentum": 0.1, "workers": args.workers, "cell_draws": draws,
               **({"weight_updates": "none",
                   "optimizer_steps_skipped": rec.get("optimizer_steps"),
                   "weights_unchanged": unchanged} if no_upd else {}),
               "peak_gib": peak, "wall_s": round(time.time() - t0),
               "s_per_step": round((time.time() - t0) / steps, 4),
               "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
               "torch": torch.__version__},
              open(odir / "status.json", "w"), indent=1)
    _say(f"train {m}: {status.splitlines()[0]}; peak "
         f"{'-' if peak is None else f'{peak:.1f} GiB'}; {time.time() - t0:.0f} s")
    if no_upd and status == "completed":               # plumbing: fail the job
        bad = ([] if unchanged and all(unchanged.values()) else ["the weights changed"]) + \
              ([] if rec.get("optimizer_steps") == steps else
               [f"{rec.get('optimizer_steps')} optimizer steps skipped, expected {steps}"])
        if bad:
            raise SystemExit("[privbn_cifar] noupdate: " + "; ".join(bad))
    if status != "completed":
        raise SystemExit(f"[privbn_cifar] train {m}: {status.splitlines()[0]}")


# ── select: the teacher's calibration and activation clip ──────────────────

def _qspec(cell, clip):
    from rsqr.ptq import QuantSpec
    return QuantSpec(w_bits=cell[0], a_bits=cell[1], w_policy=W_POLICY,
                     a_policy="percentile", a_percentile=float(clip))


def _cosines(a, b):
    return F.cosine_similarity(a.double(), b.double(), dim=1)


def _stack(part, idx):
    ds = Images(part, idx)
    return torch.stack([ds[i][0] for i in range(len(ds))])


def _forward(net, X, dev, batch=EVAL_BATCH):
    return torch.cat([net(X[i:i + batch].to(dev)).float().cpu()
                      for i in range(0, len(X), batch)])


def select(args):
    """The teacher, per cell: histograms on the calibration images (one image per batch)
    with the cell's quantized weights and FP activations, then the clip among CLIPS whose
    quantized features have the highest mean raw cosine to the teacher's FP features on
    the selection images (Merlin main's procedure)."""
    from rsqr.ptq import QuantSpec, calibrate, quantized_forward
    eroot = _root(args) / EVAL_DIR
    cdir = eroot / "calib"
    cdir.mkdir(parents=True, exist_ok=True)
    lists = _lists(args)
    dev = _device(args)
    t0 = time.time()
    net = _frozen(build(), dev)
    Xc, Xs = _stack("train", lists["calib"]), _stack("train", lists["select"])
    res = {"model": "teacher", "clips": list(CLIPS),
           "score": "mean raw cosine to the teacher's FP features",
           "histograms": "the cell's weights quantized (symmetric per channel, MSE clip; "
                         "stem at 8 bit), activations FP, published BN statistics",
           "n_calib": len(Xc), "n_select": len(Xs), "cells": {}}
    wcache = {}
    with torch.no_grad():
        target = _forward(net, Xs, dev)
        for c in EVAL_CELLS:
            with quantized_forward([net], QuantSpec(w_bits=c[0], a_bits=None,
                                                    w_policy=W_POLICY), None,
                                   weight_range_cache=wcache, exempt=EXEMPT,
                                   exempt_bits=EXEMPT_BITS):
                cal = calibrate(net, ((Xc[i:i + 1],) for i in range(len(Xc))), n_batches=-1,
                                device=dev)
            if cal.n_batches != len(Xc):
                raise RuntimeError(f"[privbn_cifar] calibrated on {cal.n_batches} of {len(Xc)}")
            cal.save(str(cdir / f"teacher.{key(c)}.npz"))
            cos = {}
            for p in CLIPS:
                with quantized_forward([net], _qspec(c, p), cal, weight_range_cache=wcache,
                                       exempt=EXEMPT, exempt_bits=EXEMPT_BITS):
                    cos[p] = float(_cosines(_forward(net, Xs, dev), target).mean())
            best = max(CLIPS, key=lambda p: cos[p])               # a tie keeps the first
            his = [cal.hists[n].range_for(_qspec(c, best))[1] for n in cal.hists]
            res["cells"][key(c)] = {"clip": best, "cosine": {f"{p:g}": cos[p] for p in CLIPS},
                                    "upper_range_median": float(np.median(his)),
                                    "upper_range_max": float(np.max(his))}
            _say(f"teacher {key(c)}: " + "  ".join(f"p{p:g} {cos[p]:.4f}" for p in CLIPS) +
                 f"  -> p{best:g}")
    res.update({"wall_s": round(time.time() - t0), "host": platform.node(),
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__})
    json.dump(res, open(eroot / "selection.teacher.json", "w"), indent=1)
    _say(f"-> {eroot / 'selection.teacher.json'}")


# ── extract ────────────────────────────────────────────────────────────────

def _student(m, root, dev):
    """The trained network of `m` (student or noupdate), with its private BNs and its
    training observers (rsqr.load_student); checks the saved quantizer settings."""
    import rsqr
    ck = root / m / "train" / "checkpoint_best.pt"
    if not ck.exists():
        raise SystemExit(f"[privbn_cifar] no {ck}; run train --model {m} first")
    if torch.load(ck, map_location="cpu", weights_only=True)["epoch"] != -1:
        raise SystemExit(f"[privbn_cifar] {ck} is not the final network")
    net = rsqr.load_student(build(), ck, w_clip=W_POLICY, exempt=EXEMPT,
                            exempt_bits=EXEMPT_BITS)
    return _frozen(net, dev), ck


def extract(args):
    """Features of one model on val then test: fp, then every evaluation cell. The
    teacher with its calibrated ranges and selected clip; student and noupdate with their
    training observers (rsqr.quantized), each cell's private statistics, fp the published
    ones. fp32, TF32 off."""
    from rsqr.ptq import Calibration, quantized_forward
    import rsqr
    root, m = _root(args), args.model
    eroot = _root(args) / EVAL_DIR
    fdir = eroot / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    if (fdir / f"{m}.npz").exists():
        raise SystemExit(f"[privbn_cifar] {fdir / f'{m}.npz'} exists; move it first")
    lists = _lists(args)
    dev = _device(args)
    t0 = time.time()
    if m == "teacher":
        net, ck = _frozen(build(), dev), None
        sel = json.load(open(eroot / "selection.teacher.json"))["cells"]
        cals = {c: Calibration.load(str(eroot / "calib" / f"teacher.{key(c)}.npz"))
                for c in EVAL_CELLS}
        ctx = {c: (lambda c=c: quantized_forward(
            [net], _qspec(c, sel[key(c)]["clip"]), cals[c], weight_range_cache={},
            exempt=EXEMPT, exempt_bits=EXEMPT_BITS)) for c in EVAL_CELLS}
        ranges = {key(c): f"calibrated, p{sel[key(c)]['clip']:g}" for c in EVAL_CELLS}
    else:
        net, ck = _student(m, root, dev)
        ctx = {c: (lambda c=c: rsqr.quantized(net, *c)) for c in EVAL_CELLS}
        ranges = {key(c): "training observers, frozen" for c in EVAL_CELLS}
    parts = [("val", "train", lists["val"]), ("test", "test", list(range(lists["n_test"])))]
    feats = {}
    with torch.no_grad():
        for col in COLS:
            rows = []
            with (nullcontext() if col == "fp" else
                  ctx[next(c for c in EVAL_CELLS if key(c) == col)]()):
                for _, part, idx in parts:
                    for (x,) in _loader(part, idx, args, EVAL_BATCH):
                        rows.append(net(x.to(dev)).float().cpu())
            feats[col] = torch.cat(rows)
            if not torch.isfinite(feats[col]).all():
                _say(f"WARNING non-finite {m} {col} features")
            _say(f"{m} {col}: {len(feats[col])} images" + (
                "" if col == "fp" else
                f", mean cos(own fp, {col}) {float(_cosines(feats['fp'], feats[col]).mean()):.4f}"))
    n_val = len(lists["val"])
    np.savez(fdir / f"{m}.npz", val_index=np.asarray(lists["val"]),
             test_index=np.arange(lists["n_test"]),
             **{f"X_{c}": feats[c].numpy() for c in COLS})
    json.dump({"model": m, "cells": COLS, "n_val": n_val, "n_test": lists["n_test"],
               "rows": "val (train-image indices val_index) then test (test_index)",
               "activation_ranges": ranges, "w_policy": W_POLICY, "exempt": list(EXEMPT),
               "exempt_bits": EXEMPT_BITS,
               "bn": ("published running statistics" if m == "teacher" else
                      "fp: published statistics; cell: that cell's private statistics"),
               "weights": str(weights_path()), "weights_sha256": WEIGHTS_SHA256,
               **({"checkpoint": str(ck), "checkpoint_sha256": _sha256(ck)} if ck else {}),
               "cos_own_fp": {c: float(_cosines(feats["fp"], feats[c]).mean()) for c in COLS[1:]},
               "precision": "fp32, no autocast, TF32 off", "batch": EVAL_BATCH,
               "wall_s": round(time.time() - t0, 1), "host": platform.node(),
               "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__,
               "python": sys.version.split()[0]},
              open(fdir / f"{m}.json", "w"), indent=1)
    _say(f"-> {fdir / f'{m}.npz'}")


# ── probe ──────────────────────────────────────────────────────────────────

def _cv_acc(Xv, yv, C, folds):
    """Accuracy of the probe at C on every held-out fold of every repeat."""
    from threadpoolctl import threadpool_limits
    from rsqr_eval.probing import pipeline
    with threadpool_limits(1):
        return [float((pipeline(C).fit(Xv[tr], yv[tr]).predict(Xv[te]) == yv[te]).mean())
                for fs in folds for tr, te in fs]


def _refit(Xv, yv, Xt, yt, C):
    from threadpoolctl import threadpool_limits
    from rsqr_eval.probing import pipeline
    with threadpool_limits(1):
        pred = pipeline(C).fit(Xv, yv).predict(Xt)
    return float((pred == yt).mean()), [float((pred[yt == k] == k).mean())
                                        for k in range(N_CLASSES)]


def probe_sets(sets, yv, yt, n_folds, repeats, jobs):
    """sets: {(model, cell): (Xv, Xt)}. C by mean accuracy over stratified n_folds x
    repeats CV on val (one fold set, seeded SEED, shared by every set; a tie keeps the
    first C of the grid), refit on all of val, top-1 accuracy on test. Rows of results."""
    from joblib import Parallel, delayed
    from rsqr_eval.probing import C_GRID, folds_for
    folds = folds_for(yv, n_folds, repeats, SEED)
    ks = list(sets)
    cv = Parallel(n_jobs=jobs, verbose=5)(
        delayed(_cv_acc)(sets[k][0], yv, C, folds) for k in ks for C in C_GRID)
    means = {k: [float(np.mean(cv[i * len(C_GRID) + j])) for j in range(len(C_GRID))]
             for i, k in enumerate(ks)}
    best = {k: int(np.argmax(means[k])) for k in ks}
    fit = Parallel(n_jobs=jobs)(
        delayed(_refit)(sets[k][0], yv, sets[k][1], yt, C_GRID[best[k]]) for k in ks)
    return [{"model": k[0], "cell": k[1], "top1": acc, "cv_top1": means[k][best[k]],
             "best_C": C_GRID[best[k]],
             **{f"acc_class{c}": a for c, a in enumerate(per)},
             "cv_curve": json.dumps({f"{C:g}": v for C, v in zip(C_GRID, means[k])})}
            for k, (acc, per) in zip(ks, fit)]


def probe(args):
    import pandas as pd
    eroot = _root(args) / EVAL_DIR
    lists = _lists(args)
    yv = arrays()["train"][1][lists["val"]]
    yt = arrays()["test"][1][:lists["n_test"]]
    nv = len(yv)
    sets = {}
    for m in MODELS:
        f = eroot / "features" / f"{m}.npz"
        if not f.exists():
            _say(f"no {f}; {m} left out")
            continue
        z = np.load(f)
        if z["val_index"].tolist() != lists["val"] or len(z["test_index"]) != len(yt):
            raise SystemExit(f"[privbn_cifar] {f}: rows differ from split.json")
        for c in COLS:
            X = z[f"X_{c}"].astype(np.float64)
            if not np.isfinite(X).all():
                raise SystemExit(f"[privbn_cifar] {m} {c}: non-finite features")
            sets[(m, c)] = (X[:nv], X[nv:])
    folds, reps = (SMOKE_FOLDS, SMOKE_REPEATS) if args.smoke else (PROBE_FOLDS, PROBE_REPEATS)
    _say(f"{len(sets)} feature sets; C by {folds}-fold x {reps} CV on val ({nv}), refit on "
         f"val, top-1 on test ({len(yt)}); {args.jobs} jobs")
    rows = probe_sets(sets, yv, yt, folds, reps, args.jobs)
    pd.DataFrame(rows).to_csv(eroot / "probe_results.csv", index=False)
    _say(f"-> {eroot / 'probe_results.csv'}")
    report(args)


# ── report ─────────────────────────────────────────────────────────────────

def _f(v, fmt=".4f"):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, fmt)


def report(args):
    """summary.md: the numbers."""
    import pandas as pd
    root = _root(args)
    eroot = root / EVAL_DIR
    L = ["# ImageNet ResNet-18 on CIFAR-10: teacher, no-update mirror and RSQR student "
         "with private BN", ""]
    for m in TRAINED:
        st_f, res_f = root / m / "train" / "status.json", root / m / "train" / "results.json"
        if not st_f.exists():
            continue
        st = json.load(open(st_f))
        res = json.load(open(res_f)) if res_f.exists() else {}
        draws = st.get("cell_draws") or {}
        wu = st.get("weights_unchanged") or {}
        L += [f"## Training: {m}", "",
              f"Status: {st['status'].splitlines()[0]}. {st['epochs']} epochs, {st['steps']} "
              f"steps of {st['batch']} ({st['n_train']} images per epoch), " +
              (f"no weight updates ({st.get('optimizer_steps_skipped')} optimizer steps "
               f"skipped; weights bitwise the teacher's, returned / saved: "
               f"{wu.get('returned')} / {wu.get('saved')})" if m == "noupdate" else
               f"lr {st['lr']:g} cosine per step") +
              f", weight clip {st['w_policy']}, private BN; wall {st['wall_s'] / 3600:.2f} h "
              f"({st.get('s_per_step')} s/step), peak {_f(st.get('peak_gib'), '.1f')} GiB.", ""]
        if draws:
            L += ["Draws per evaluation cell (each one momentum-0.1 update of that cell's "
                  "private statistics): " +
                  ", ".join(f"{key(c)} {draws.get(key(c), 0)}" for c in EVAL_CELLS) +
                  f"; over all {len(draws)} cells: {min(draws.values())} to "
                  f"{max(draws.values())}.", ""]
        L += [f"Per epoch on the {N_ES} es images ({N_ES // len(GRID_CELLS)} per cell). Val "
              "loss: 1 − cos to the teacher. Centred FP cos: FP features against the "
              "teacher's. Activation range: median / largest upper observer range, relative "
              "to the seeded value.", "",
              "| epoch | step | train loss | val loss | centred FP cos | act. range median | "
              "act. range max |", "|---|---|---|---|---|---|---|"]
        obs = {o["epoch"]: o for o in res.get("observer_curve", [])}
        o0 = obs.get(0)
        for r in res.get("loss_curve", []):
            o = obs.get(r["epoch"])
            L.append(f"| {r['epoch']} | {r.get('step', 0)} | {_f(r.get('train_loss'))} | "
                     f"{r['val_loss']:.4f} | {_f(r.get('val_fp_cos_centred'))} | "
                     f"{_f(o['hi_median'] / o0['hi_median'], '.3g') if o and o0 else '–'} | "
                     f"{_f(o['hi_max'] / o0['hi_max'], '.3g') if o and o0 else '–'} |")
        L.append("")
        dr = root / m / "train" / "private_drift.json"
        if dr.exists():
            d = json.load(open(dr))
            stages = list(next(iter(d.values())).keys())
            L += [f"Private statistics against the published ones ({m}); per stage: median "
                  "over BNs of the median over channels of |log(var_cell / var_published)| "
                  "/ |mean shift| in published σ.", "",
                  "| cell | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
            for c in COLS[1:]:
                L.append(f"| {c} | " + " | ".join(
                    f"{d[c][s][0]:.3f} / {d[c][s][1]:.3f}" for s in stages) + " |")
            L.append("")
    sf = eroot / "selection.teacher.json"
    if sf.exists():
        s = json.load(open(sf))
        L += ["## Teacher activation clip", "",
              f"Mean raw cosine to the teacher's FP features on {s['n_select']} selection "
              f"images, calibrated on {s['n_calib']}; the highest is used.", "",
              "| cell | " + " | ".join(f"p{p:g}" for p in s["clips"]) + " | chosen | "
              "upper range median / max |", "|---|" + "---|" * (len(s["clips"]) + 2)]
        for c, v in s["cells"].items():
            L.append(f"| {c} | " + " | ".join(f"{v['cosine'][f'{p:g}']:.4f}" for p in s["clips"])
                     + f" | p{v['clip']:g} | {v['upper_range_median']:.3g} / "
                     f"{v['upper_range_max']:.3g} |")
        L.append("")
    fj = {m: json.load(open(eroot / "features" / f"{m}.json")) for m in MODELS
          if (eroot / "features" / f"{m}.json").exists()}
    if fj:
        L += ["## Mean cosine of each model's cell features to its own FP features "
              "(val + test)", "", "| model | " + " | ".join(COLS[1:]) + " |",
              "|---|" + "---|" * (len(COLS) - 1)]
        for m, j in fj.items():
            L.append(f"| {m} | " + " | ".join(_f(j["cos_own_fp"].get(c)) for c in COLS[1:]) + " |")
        L.append("")
    pr = eroot / "probe_results.csv"
    if pr.exists():
        r = pd.read_csv(pr)
        acc = {(x.model, x.cell): x.top1 for x in r.itertuples()}
        ms = [m for m in MODELS if any((m, c) in acc for c in COLS)]
        L += ["## Test top-1 accuracy (linear probe fit on val)", "",
              "| model | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
        for m in ms:
            L.append(f"| {m} | " + " | ".join(_f(acc.get((m, c))) for c in COLS) + " |")
        L += ["", "Differences at the same cell (test top-1):", "",
              "| pair | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
        for a, b in (("student", "noupdate"), ("student", "teacher"), ("noupdate", "teacher")):
            if a in ms and b in ms:
                L.append(f"| {a} − {b} | " + " | ".join(
                    f"{acc[(a, c)] - acc[(b, c)]:+.4f}" if (a, c) in acc and (b, c) in acc
                    else "–" for c in COLS) + " |")
        L += ["", "Val CV top-1 at the chosen C / chosen C:", "",
              "| model | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
        cvd = {(x.model, x.cell): (x.cv_top1, x.best_C) for x in r.itertuples()}
        for m in ms:
            L.append(f"| {m} | " + " | ".join(
                f"{cvd[(m, c)][0]:.4f} / {cvd[(m, c)][1]:g}" if (m, c) in cvd else "–"
                for c in COLS) + " |")
        L.append("")
    eroot.mkdir(parents=True, exist_ok=True)
    (eroot / "summary.md").write_text("\n".join(L))
    _say(f"-> {eroot / 'summary.md'}")


# ── cli ────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("split", "train", "select", "extract", "probe", "report"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        s.add_argument("--smoke", action="store_true")
        if name in ("train", "select", "extract"):
            s.add_argument("--workers", type=int, default=8)
            s.add_argument("--allow-cpu", action="store_true")
        if name == "train":
            s.add_argument("--model", required=True, choices=TRAINED)
            s.add_argument("--epochs", type=int, default=None,
                           help="passes over the 45,000 training images (5,625 steps each)")
        if name == "extract":
            s.add_argument("--model", required=True, choices=MODELS)
        if name == "probe":
            s.add_argument("--jobs", type=int, default=int(
                os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = ap.parse_args(argv)
    if a.step == "split":
        if a.smoke:
            raise SystemExit("[privbn_cifar] split has no smoke mode; the lists are shared")
        make_split(a.out)
    else:
        {"train": train, "select": select, "extract": extract, "probe": probe,
         "report": report}[a.step](a)


if __name__ == "__main__":
    main()

"""Private BatchNorm pilot for Merlin (add-on, not METHOD).

Question: does giving every bit-width cell its own BatchNorm statistics, as SP-Nets
(Guerra et al. 2020, "switchable BN") and Any-Precision DNNs (Yu et al. 2021) do, make
RSQR work on a BN backbone, compared with today's single frozen set of published statistics?

Two arms, identical except for BatchNorm:

    shared   one set of BN statistics, the published one, frozen (what rsqr.fit does today).
    private  one set of running statistics per cell (w, a) of the training grid, all
             initialised from the published statistics. In a quantized training pass the
             BN normalises with the batch's statistics and updates its cell's running
             statistics (moving average, the BN's own momentum); in evaluation each cell
             uses its own running statistics. Full precision always uses the published
             statistics, so the teacher is unchanged. gamma and beta are shared and frozen.

Both: rsqr.fit as is, batch 8 (one cell per batch), 1,000 steps, lr 3e-6, grid w, a in
[4, 8], stem held at 8 bit, early stopping off (fit still picks the centre of the best
3-round window). Evaluation uses the training quantizer (minmax weights, the observers'
activation ranges), as the two papers evaluate what they trained, and scores features with
linear probes (nested 5-fold CV AUROC, rsqr_eval.probing) on official val. Test is not
touched.

    python -m bn_pilot scans --out ../../runs/bn_pilot2      # CPU, once
    python -m bn_pilot train --out ../../runs/bn_pilot2 --arm private
    python -m bn_pilot eval  --out ../../runs/bn_pilot2      # features + probes + summary.md

Pilot-only patches, in its own processes: Merlin's in-block gradient checkpointing is
switched off (its recompute ran outside the quantized context, giving FP gradients), and
rsqr.fit._quant_ctx is wrapped to tell the BNs which cell is running.
"""

import argparse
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

ARMS = ("shared", "private")
SEED = 20261116
BATCH = 8
STEPS = 1000
VAL_EVERY = 250
LR = 3e-6                       # 3e-5 (METHOD A10) broke Merlin within 4 steps (2026-11-16)
GRID = (4, 8)                   # METHOD C1
CELLS = [(w, a) for w in range(GRID[0], GRID[1] + 1) for a in range(GRID[0], GRID[1] + 1)]
N_ES = len(CELLS) * BATCH       # fit validates one batch per cell
EVAL_CELLS = [(8, 8), (6, 6), (4, 4)]
EXEMPT = ("i3.conv1",)          # Merlin's stem, as in bbc.quant
EXEMPT_BITS = 8
OBS_SEED_BATCHES = 32           # published baseline: FP batches its observers are seeded on,
                                # as fit seeds a student (32 batches of BATCH train scans)
PROBE_FOLDS, PROBE_INNER = 5, 3
MIN_POS = MIN_NEG = 50          # METHOD A5 admission, on the eval scans
STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


# ── process-level patches ──────────────────────────────────────────────────

def quiet():
    """Silence the MONAI messages every data-loader worker repeats (inherited by forks)."""
    import logging
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning,
                            message=r"monai\.transforms\.spatial\.dictionary Orientationd")
    warnings.filterwarnings("ignore", category=UserWarning, message=r"NvImgCodecPydicomReader")
    logging.getLogger("monai.data.nvimgcodec_pydicom_plugin").setLevel(logging.ERROR)


def no_block_checkpoint():
    """merlin-vlm checkpoints every residual block whenever its input requires grad. The
    recompute then runs after fit has left the quantized context, i.e. in FP. Off."""
    import types
    from bbc.models import _merlin_i3res as M
    M.checkpoint = types.SimpleNamespace(checkpoint=lambda fn, *a, **_k: fn(*a))


def _fit_module():
    import importlib
    return importlib.import_module("rsqr.fit")      # `rsqr` re-exports a function `fit`


class Cell:
    """The (w, a) of the quantized pass running now; None outside one (FP passes)."""
    now = None


def track_cells():
    """Wrap rsqr.fit._quant_ctx, the one place fit enters a quantized pass (training and
    validation), so that Cell.now holds its (w, a). Idempotent."""
    rf = _fit_module()
    orig = rf._quant_ctx
    if getattr(orig, "_bn_pilot", False):
        return

    @contextmanager
    def ctx(student, w_bits, a_bits, *a, **k):
        prev, Cell.now = Cell.now, (w_bits, a_bits)
        try:
            with orig(student, w_bits, a_bits, *a, **k):
                yield
        finally:
            Cell.now = prev

    ctx._bn_pilot = True
    rf._quant_ctx = ctx


# ── private BatchNorm ──────────────────────────────────────────────────────

def _key(cell):
    return f"w{cell[0]}a{cell[1]}"


class PrivateBN(nn.Module):
    """A BatchNorm with one set of running statistics per cell (switchable BN).

    - FP pass (Cell.now is None): the published statistics, never updated.
    - Quantized pass, train mode: normalise with the batch's statistics (gradients flow
      through them) and update this cell's running statistics with the BN's momentum.
    - Quantized pass, eval mode: this cell's running statistics.

    Not a torch BatchNorm subclass on purpose: rsqr.fit puts every torch BN in eval mode
    each step; this one follows the student's train/eval mode like an ordinary BN.
    gamma and beta are the published ones, shared by all cells and frozen."""

    def __init__(self, bn: nn.modules.batchnorm._BatchNorm, cells):
        super().__init__()
        self.eps = bn.eps
        self.momentum = 0.1 if bn.momentum is None else bn.momentum
        self.weight = nn.Parameter(bn.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(bn.bias.detach().clone(), requires_grad=False)
        self.register_buffer("running_mean", bn.running_mean.detach().clone())
        self.register_buffer("running_var", bn.running_var.detach().clone())
        self.cells = [tuple(c) for c in cells]
        for c in self.cells:
            self.register_buffer(f"mean_{_key(c)}", bn.running_mean.detach().clone())
            self.register_buffer(f"var_{_key(c)}", bn.running_var.detach().clone())

    def stats(self, cell):
        return getattr(self, f"mean_{_key(cell)}"), getattr(self, f"var_{_key(cell)}")

    def forward(self, x):
        c = Cell.now
        if c is None:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight,
                                self.bias, False, 0.0, self.eps)
        if tuple(c) not in self.cells:
            raise RuntimeError(f"[bn_pilot] no private BN statistics for cell {c}")
        mean, var = self.stats(c)
        return F.batch_norm(x, mean, var, self.weight, self.bias, self.training,
                            self.momentum, self.eps)


def add_private_bn(model: nn.Module, cells=CELLS) -> int:
    n = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            # Any torch BN: Merlin's are BatchNorm2d with the 3-D input check swapped in.
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                new = PrivateBN(child, cells)
                new.train(child.training)                     # keep the model's mode
                setattr(mod, name, new)                       # same key: order unchanged
                n += 1
    return n


def build(arm: str) -> nn.Module:
    """'published' and 'shared' are the released Merlin; 'private' swaps in PrivateBN."""
    from bbc import models
    no_block_checkpoint()
    model = models.get("merlin").build()
    if arm == "private":
        n = add_private_bn(model)
        if n != 155:
            raise RuntimeError(f"[bn_pilot] replaced {n} BatchNorms, Merlin has 155")
    elif arm not in ("published", "shared"):
        raise SystemExit(f"[bn_pilot] unknown arm {arm!r}")
    return model


def stage_of(name: str) -> str:
    for s in STAGES[1:]:
        if f".{s}." in f".{name}":
            return s
    return "stem"


def private_drift(model):
    """How far each cell's running statistics moved from the published ones: per cell and
    stage, the median over BNs of the median over channels of |log(var_cell / var_pub)| and
    of |mean_cell - mean_pub| / sigma_pub."""
    out = {}
    for c in CELLS:
        rows = {s: ([], []) for s in STAGES}
        for name, m in model.named_modules():
            if isinstance(m, PrivateBN):
                mean, var = m.stats(c)
                sd = (m.running_var + m.eps).sqrt()
                rows[stage_of(name)][0].append(
                    float(((var + m.eps) / (m.running_var + m.eps)).log().abs().median()))
                rows[stage_of(name)][1].append(
                    float(((mean - m.running_mean).abs() / sd).median()))
        out[_key(c)] = {s: [float(np.median(v)), float(np.median(mu))]
                        for s, (v, mu) in rows.items() if v}
    return out


# ── scans ──────────────────────────────────────────────────────────────────

def _official():
    """(official train, official val), sorted names from the project's Merlin index."""
    from bbc.scans import split_of
    from rsqr_eval.data import merlin_index
    names = merlin_index.build().names
    split = split_of()
    return (sorted(n for n in names if split.get(n) == "train"),
            sorted(n for n in names if split.get(n) == "val"))


def make_scans(out):
    path = Path(out) / "scans.json"
    if path.exists():
        raise SystemExit(f"[bn_pilot] {path} exists; the lists are fixed once")
    train, val = _official()
    v = np.random.default_rng(SEED).permutation(val).tolist()
    es, ev = sorted(v[:N_ES]), sorted(v[N_ES:])
    Path(out).mkdir(parents=True, exist_ok=True)
    json.dump({"train": train, "es": es, "eval": ev,
               "rule": f"train = official train (fit draws {STEPS * BATCH} with seed {SEED}); "
                       f"es = {N_ES} of official val, numpy default_rng({SEED}); "
                       f"eval = the rest of official val"}, open(path, "w"), indent=1)
    print(f"[bn_pilot] train {len(train)}, es {len(es)}, eval {len(ev)} -> {path}")


def _paths():
    from rsqr_eval.data import merlin_index
    idx = merlin_index.build()
    return dict(zip(idx.names, (s[0] for s in idx.samples)))


def _lists(args):
    lists = json.load(open(Path(args.out) / "scans.json"))
    if args.smoke:     # plumbing only: a few steps and scans, 4 cells' worth of validation
        lists = {"train": lists["train"][:16], "es": lists["es"][:N_ES],
                 "eval": lists["eval"][:120]}
    return lists


def _root(args) -> Path:
    return Path(args.out) / ("smoke" if args.smoke else "")


# ── train ──────────────────────────────────────────────────────────────────

def train(args):
    from bbc import models
    from bbc.extract import _Scans
    spec = models.get("merlin")
    lists = _lists(args)
    paths = _paths()
    odir = _root(args) / args.arm
    odir.mkdir(parents=True, exist_ok=True)
    steps, val_every = (4, 2) if args.smoke else (STEPS, VAL_EVERY)

    track_cells()
    model = build(args.arm)
    t0, status = time.time(), "completed"
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    print(f"[bn_pilot] {args.arm}: batch {BATCH}, {steps} steps, lr {LR:g}, grid {GRID}, "
          f"validate every {val_every} on {len(lists['es'])} scans", flush=True)
    try:
        student = _fit_module().fit(
            model, _Scans(lists["train"], paths, spec.preprocess),
            w_bits=GRID, a_bits=GRID, lr=LR, batch_size=BATCH, n_train=steps * BATCH,
            max_steps=steps, val_every=val_every,
            val_dataset=_Scans(lists["es"], paths, spec.preprocess), early_stopping=False,
            # No selection: a window longer than the run never fills, so fit returns and
            # saves the final student (with its final observer ranges).
            val_window=-(-steps // val_every) + 1,
            output_dir=str(odir), seed=SEED, exempt=EXEMPT, exempt_bits=EXEMPT_BITS,
            num_workers=args.workers, prefetch_factor=2, pin_memory=False)
        if args.arm == "private":
            json.dump(private_drift(student.cpu()), open(odir / "private_drift.json", "w"),
                      indent=1)
    except RuntimeError as e:     # fit's divergence guards: an outcome, not a crash
        if "out of memory" in str(e).lower():
            raise
        status = f"aborted: {e}"
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    json.dump({"arm": args.arm, "status": status, "batch": BATCH, "steps": steps, "lr": LR,
               "peak_gib": peak, "wall_s": round(time.time() - t0),
               "slurm_job": os.environ.get("SLURM_JOB_ID")},
              open(odir / "status.json", "w"), indent=1)
    print(f"[bn_pilot] {args.arm}: {status.splitlines()[0]}; peak "
          f"{'-' if peak is None else f'{peak:.1f} GiB'}; {time.time() - t0:.0f} s", flush=True)


# ── eval ───────────────────────────────────────────────────────────────────

def _observers_for(net, ckpt_obs, seed_loader, dev):
    """The trained arms: the observer ranges saved with the selected checkpoint. The
    published baseline: seeded on FP scans exactly as fit seeds a student before step 1."""
    from rsqr.ptq import QuantSpec, attach_observers
    from rsqr.ptq import quantized_forward as qf
    obs = attach_observers(net)
    if ckpt_obs is not None:
        ranges = ckpt_obs["ranges"]
        if set(ranges) != set(obs):
            raise SystemExit("[bn_pilot] checkpoint observers do not match the model")
        for k, r in ranges.items():
            obs[k].lo, obs[k].hi = r["lo"], r["hi"]
        return obs
    with torch.no_grad():
        for x, _n in seed_loader:
            with qf([net], QuantSpec(w_bits=None, a_bits=None), calibration=None,
                    observers=obs, update_observers=True, exempt=EXEMPT,
                    exempt_bits=EXEMPT_BITS):
                net(x.to(dev))
    return obs


def evaluate(args):
    from torch.utils.data import DataLoader
    from bbc import models
    from bbc.extract import _Scans
    from rsqr.fit import LOADER_TIMEOUT
    spec = models.get("merlin")
    lists = _lists(args)
    paths = _paths()
    root = _root(args)
    edir = root / "eval"
    edir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not args.allow_cpu:
        raise SystemExit("[bn_pilot] no GPU (pass --allow-cpu for a CPU test)")
    torch.backends.cuda.matmul.allow_tf32 = False      # scored evaluation in fp32 (B8)
    torch.backends.cudnn.allow_tf32 = False
    track_cells()
    rf = _fit_module()

    def loader(names, batch_size=1):
        return DataLoader(_Scans(names, paths, spec.preprocess), batch_size=batch_size,
                          shuffle=False,
                          num_workers=args.workers, prefetch_factor=2 if args.workers else None,
                          timeout=LOADER_TIMEOUT if args.workers else 0)

    nets, obs, cells = {}, {}, {}
    for arm in ("published", *ARMS):
        net = build(arm)
        ck = None
        if arm != "published":
            path = root / arm / "checkpoint_best.pt"
            if not path.exists():
                print(f"[bn_pilot] {arm}: no checkpoint, left out")
                continue
            ck = torch.load(path, map_location="cpu", weights_only=True)
            net.load_state_dict(ck["student"], strict=True)
            which = "final student" if ck["epoch"] == -1 else f"round {ck['epoch']}"
            print(f"[bn_pilot] {arm}: {which} from {path}")
        net.to(dev).eval()
        for p in net.parameters():
            p.requires_grad_(False)
        obs[arm] = _observers_for(net, ck and ck["observers"],
                                  loader(lists["train"][:OBS_SEED_BATCHES * BATCH], BATCH),
                                  dev)
        nets[arm] = net
        cells[arm] = ([None] if arm == "published" else []) + EVAL_CELLS

    feats = {(a, c): [] for a in nets for c in cells[a]}
    t0 = time.time()
    with torch.no_grad():
        for i, (x, _n) in enumerate(loader(lists["eval"]), 1):
            x = x.to(dev, non_blocking=True)
            for a, net in nets.items():
                for c in cells[a]:
                    if c is None:
                        f = net(x)
                    else:
                        with rf._quant_ctx(net, c[0], c[1], obs[a], update_observers=False,
                                           exempt=EXEMPT, exempt_bits=EXEMPT_BITS):
                            f = net(x)
                    feats[(a, c)].append(f.float().cpu()[0].numpy())
            if i % 250 == 0 or i == len(lists["eval"]):
                print(f"[bn_pilot] eval {i}/{len(lists['eval'])}  "
                      f"{(time.time() - t0) / i:.2f} s/scan", flush=True)
    for a in nets:
        np.savez(edir / f"{a}.npz", names=np.array(lists["eval"]),
                 **{f"X_{'fp' if c is None else _key(c)}": np.stack(feats[(a, c)])
                    for c in cells[a]})
    probe(args)


def probe(args):
    """Nested-CV AUROC per (model, cell, condition) on the eval scans (official val)."""
    import pandas as pd
    from joblib import Parallel, delayed
    from bbc.scans import admit
    from rsqr_eval import labels as L
    edir = _root(args) / "eval"
    names, blocks = None, {}
    for f in sorted(edir.glob("*.npz")):
        z = np.load(f)
        names = list(z["names"])
        for k in z.files:
            if k.startswith("X_"):
                blocks[(f.stem, k[2:])] = z[k]
    k = 5 if args.smoke else MIN_POS           # smoke: exercise the code path on few scans
    conds, _counts = admit(names, min_pos=k, min_neg=k)
    if not conds:
        raise SystemExit(f"[bn_pilot] no condition has {k} positives and negatives")
    Y, all_conds = L.load(names)

    def one(model, cell, cond, X, y, seed):
        from threadpoolctl import threadpool_limits
        from rsqr_eval.probing import folds_for, nested_auc
        with threadpool_limits(1):
            auc, _sd = nested_auc(X, y, folds_for(y, PROBE_FOLDS, 1, seed), PROBE_INNER, seed)
        return {"model": model, "cell": cell, "condition": cond, "auroc": auc,
                "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum())}

    tasks = []
    for j, cond in enumerate(conds):
        col = Y[:, all_conds.index(cond)]
        m = col != -1
        for (model, cell), X in blocks.items():
            tasks.append(delayed(one)(model, cell, cond, X[m], col[m].astype(int), SEED + j))
    print(f"[bn_pilot] {len(blocks)} feature sets x {len(conds)} conditions = {len(tasks)} "
          f"probes on {len(names)} scans, {args.jobs} jobs", flush=True)
    res = pd.DataFrame(Parallel(n_jobs=args.jobs, verbose=5)(tasks))
    res.to_csv(edir / "probe_results.csv", index=False)
    report(args)


# ── report ─────────────────────────────────────────────────────────────────

def report(args):
    root = _root(args)
    lines = ["# Private BatchNorm pilot (Merlin)", ""]
    rows = []
    for arm in ARMS:
        d = root / arm
        if not (d / "status.json").exists():
            continue
        st = json.load(open(d / "status.json"))
        res = json.load(open(d / "results.json")) if (d / "results.json").exists() else {}
        lc = res.get("loss_curve", [])
        oc = res.get("observer_curve", [])
        grow = max(o["hi_median"] for o in oc) / oc[0]["hi_median"] if len(oc) > 1 else float("nan")
        v = [r["val_loss"] for r in lc]
        rows.append(f"| {arm} | {st['status'].splitlines()[0][:40]} | "
                    f"{' → '.join(f'{x:.4f}' for x in (v[0], min(v[1:] or v), v[-1])) if v else '–'} "
                    f"| {'final' if res.get('best_epoch') == -1 else res.get('best_epoch', '–')} "
                    f"| {grow:.3g} | "
                    f"{lc[-1].get('val_fp_cos_centred', float('nan')) if lc else float('nan'):.4f} "
                    f"| {st.get('peak_gib') or float('nan'):.1f} |")
    if rows:
        lines += ["## Training", "",
                  "Val loss (1 − cos to the teacher on the early-stopping scans, one batch "
                  "per cell): untrained → best → last. Observer growth: largest median "
                  "activation range over its seeded value. Centred FP cos: the student's FP "
                  "features against the teacher's, last round.", "",
                  "| arm | status | val loss | evaluated | observer growth | "
                  "centred FP cos | peak GiB |", "|---|---|---|---|---|---|---|", *rows, ""]
        lines += ["Per validation round. Activation range: median / largest upper observer "
                  "range over all quantized layers, relative to the seeded value (1 = "
                  "unchanged; a runaway shows here, the cosine loss cannot see it).", "",
                  "| arm | round | step | val loss | centred FP cos | act. range median | "
                  "act. range max |", "|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            f = root / arm / "results.json"
            if not f.exists():
                continue
            res = json.load(open(f))
            obs = {o["epoch"]: o for o in res.get("observer_curve", [])}
            o0 = obs.get(0)
            for r in res.get("loss_curve", []):
                o = obs.get(r["epoch"])
                med = f"{o['hi_median'] / o0['hi_median']:.3g}" if o and o0 else "–"
                mx = f"{o['hi_max'] / o0['hi_max']:.3g}" if o and o0 else "–"
                lines.append(f"| {arm} | {r['epoch']} | {r.get('step', 0)} | "
                             f"{r['val_loss']:.4f} | {r.get('val_fp_cos_centred', float('nan')):.4f} "
                             f"| {med} | {mx} |")
        lines.append("")
    dr = root / "private" / "private_drift.json"
    if dr.exists():
        d = json.load(open(dr))
        lines += ["## How far the private statistics moved from the published ones", "",
                  "Per stage: median over BNs of the median over channels of "
                  "|log(var_cell / var_published)| / |mean shift| in published σ.", "",
                  "| cell | " + " | ".join(STAGES) + " |", "|---|" + "---|" * len(STAGES)]
        for c in ("w8a8", "w6a6", "w4a8", "w8a4", "w4a4"):
            lines.append(f"| {c} | " + " | ".join(
                f"{d[c][s][0]:.3f} / {d[c][s][1]:.3f}" if s in d[c] else "–" for s in STAGES)
                + " |")
        lines.append("")
    pr = root / "eval" / "probe_results.csv"
    if pr.exists():
        import pandas as pd
        r = pd.read_csv(pr)
        n = r.condition.nunique()
        piv = r.pivot_table(index="model", columns="cell", values="auroc", aggfunc="mean")
        order = [c for c in ["fp", *(_key(c) for c in EVAL_CELLS)] if c in piv.columns]
        lines += [f"## Probe AUROC, mean over {n} conditions (nested {PROBE_FOLDS}-fold CV "
                  f"on up to {int((r.n_pos + r.n_neg).max())} official-val scans; training "
                  f"quantizer)", "",
                  "| model | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
        for m in [x for x in ("published", *ARMS) if x in piv.index]:
            lines.append(f"| {m} | " + " | ".join(
                "–" if pd.isna(piv.loc[m, c]) else f"{piv.loc[m, c]:.3f}" for c in order) + " |")
        base = r[r.model == "published"].set_index(["cell", "condition"]).auroc
        lines += ["", "Paired difference to the published model at the same cell (mean over "
                  "conditions, and in how many conditions it is higher):", ""]
        for m in ARMS:
            for c in order[1:]:
                s = r[(r.model == m) & (r.cell == c)].set_index("condition").auroc
                if s.empty or c not in base.index.get_level_values(0):
                    continue
                d = s - base.loc[c].reindex(s.index)
                lines.append(f"- {m} {c}: {d.mean():+.3f} ({int((d > 0).sum())}/{len(d)})")
        cols = [(m, c) for m in ("published", *ARMS) for c in order
                if ((r.model == m) & (r.cell == c)).any()]
        lines += ["", "Per condition (positives / negatives among the eval scans):", "",
                  "| condition | pos / neg | " + " | ".join(f"{m} {c}" for m, c in cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
        a = r.set_index(["condition", "model", "cell"]).auroc
        for cond, g in r.groupby("condition"):
            lines.append(f"| {cond} | {g.n_pos.iloc[0]} / {g.n_neg.iloc[0]} | " + " | ".join(
                f"{a[(cond, m, c)]:.3f}" if (cond, m, c) in a.index else "–" for m, c in cols)
                + " |")
        lines.append("")
    md = "\n".join(lines) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.md").write_text(md)
    print(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("scans", "train", "eval", "probe", "report"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--smoke", action="store_true", help="plumbing only, into <out>/smoke/")
        if name in ("train", "eval"):
            p.add_argument("--workers", type=int, default=24)
        if name == "train":
            p.add_argument("--arm", required=True, choices=ARMS)
        if name in ("eval", "probe"):
            p.add_argument("--jobs", type=int, default=28)
            p.add_argument("--allow-cpu", action="store_true")
    a = ap.parse_args(argv)
    quiet()
    {"scans": lambda: make_scans(a.out), "train": lambda: train(a),
     "eval": lambda: evaluate(a), "probe": lambda: probe(a),
     "report": lambda: report(a)}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())

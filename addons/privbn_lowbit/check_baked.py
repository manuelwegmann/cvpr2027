"""Sanity check of Merlin's quantized evaluation: fake quantization against baked weights.

The evaluation (`privbn_lowbit extract`) quantizes inside `rsqr.ptq.quantized_forward`:
every Linear/Conv's forward is replaced by one that fake-quantizes its input and its weight
on each call. This builds a second model that does not use that mechanism at all, and
compares the two on one validation batch:

    reference   exactly the call `extract` makes: quantized_forward with the run's
                activation ranges (calibrated: the cell's histograms and selected clip;
                observers: the checkpoint's training observers), the MSE weight clip, the
                stem at >= 8 bit, the cell's private BN statistics.
    baked       a deep copy whose Linear/Conv weights are OVERWRITTEN with their quantized
                values, run as an ordinary fp32 model. Activations are quantized by forward
                pre-hooks with the same per-layer (lo, hi). The two grids (symmetric per
                output channel for weights, affine with an integer zero-point for
                activations) are written here from their definitions in METHOD.md, not
                imported from rsqr.ptq. Shared with the reference: the weight clip threshold
                (rsqr.ptq.weight_absmax, checked equal to the one the reference used), the
                activation ranges, and the per-layer bits (rsqr.ptq.layer_spec).

Reported per condition and cell (numbers only):
    e2e          max |reference - baked| over the output features, relative to max
                 |reference|, and the lowest per-scan cosine.
    local        each Linear/Conv of the reference pass, on its own input, against the baked
                 layer on that same input: the largest difference and where it is. A layer
                 is compared on the reference's input, so a fault shows at its own layer
                 and not downstream.
    layers       Linear/Conv calls in the reference pass, and pre-hook calls in the baked
                 pass.
    weights      most distinct values in one output channel of a baked weight, against
                 2^b - 1 at that layer's bits; and max |baked weight - rsqr.ptq's quantized
                 weight|.
    stored       max |reference - the run's saved features| for these scans (the
                 reference reproduces the numbers being checked).
    control      once per condition, at w4a4: one mid-network conv left with its fp weight
                 in the baked model. It shows what a fault looks like in this report: the
                 layers with a nonzero local difference, and the e2e difference.

Merlin only (a 3D CNN: the script raises if attention runs). One GPU, a few minutes. From
addons/privbn_lowbit:

    PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \\
      ../../.venv/bin/python check_baked.py --workers 2
"""
import argparse
import copy
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import private_bn as pbn
import privbn_lowbit as P
from rsqr import ptq
from rsqr.ptq import QUANTIZABLE, QuantSpec, layer_spec, quantized_forward

REPO = Path(__file__).resolve().parents[2]
# (label, model, run, eval dir, activation ranges): the evaluations the reported numbers
# come from.
CONDITIONS = {
    "teacher_calibrated": ("teacher", "runs/privbn_lowbit", "eval_qw", "calibrated"),
    "student_calibrated": ("student", "runs/privbn_lowbit", "eval_qw", "calibrated"),
    "student_observers": ("student", "runs/privbn_lowbit", "eval_qw_obs_ranges", "observers"),
    "noupdate_observers": ("student", "runs/privbn_lowbit_teacher_noupdate",
                           "eval_qw_obs_ranges", "observers"),
}
CONTROL_CELL = (4, 4)
N_SCANS = 4                       # one batch at extract's batch size, first val scans


# ── the two grids, from METHOD.md ──────────────────────────────────────────

def fq_weight(w, absmax, bits):
    """Symmetric grid per output channel: k * s, k in [-qmax, qmax], qmax = 2^(b-1) - 1,
    s = absmax / qmax (absmax: one clip threshold per output channel)."""
    qmax = 2 ** (bits - 1) - 1
    s = absmax.reshape((-1,) + (1,) * (w.dim() - 1)).clamp(min=1e-12) / qmax
    return torch.round((w / s).clamp(-qmax, qmax)) * s


def fq_act(x, lo, hi, bits):
    """Affine grid per tensor: s * (q - z), q in [0, 2^b - 1], with [lo, hi] widened to
    contain 0 and an integer zero-point z (so 0 is on the grid)."""
    levels = 2 ** bits - 1
    lo = torch.as_tensor(lo, dtype=x.dtype, device=x.device).clamp(max=0)
    hi = torch.as_tensor(hi, dtype=x.dtype, device=x.device).clamp(min=0)
    s = (hi - lo).clamp(min=1e-12) / levels
    z = torch.round(-lo / s).clamp(0, levels)
    return (torch.round(x / s) + z).clamp(0, levels).sub(z).mul(s)


def max_levels_per_channel(w):
    f = w.reshape(w.shape[0], -1).sort(dim=1).values
    return int((1 + (f[:, 1:] != f[:, :-1]).sum(dim=1)).max())


# ── the baked model ────────────────────────────────────────────────────────

def quant_layers(net):
    return [(n, m) for n, m in net.named_modules() if isinstance(m, QUANTIZABLE)]


def layer_plan(net, spec, cal, obs, exempt, exempt_bits):
    """{layer: (its spec, lo, hi)}, with the ranges taken as quantized_forward takes them:
    a ready observer first, then the calibration; (None, None) if neither."""
    plan = {}
    for name, _ in quant_layers(net):
        ls = layer_spec(name, spec, exempt, exempt_bits)
        lo = hi = None
        if ls.a_bits is not None:
            if obs is not None and name in obs and obs[name].ready:
                lo, hi = obs[name].lo, obs[name].hi
            elif cal is not None and name in cal.hists:
                lo, hi = cal.hists[name].range_for(ls)
        plan[name] = (ls, lo, hi)
    return plan


def weight_ranges(net, plan):
    """The MSE clip threshold of every layer at its bits: rsqr.ptq.weight_absmax, the same
    function the reference calls (shared on purpose: the clip search is not under test)."""
    with torch.no_grad():
        return {n: ptq.weight_absmax(m.weight, plan[n][0])
                for n, m in quant_layers(net) if plan[n][0].w_bits is not None}


class Baked:
    """A copy of `net` whose Linear/Conv weights are rewritten per cell, with activation
    pre-hooks reading the current plan. No quantized_forward, no patched forward."""

    def __init__(self, net):
        self.src = net
        self.net = copy.deepcopy(net)
        self.plan = None                         # None: fp, no activation quantization
        self.fired = {}
        for name, layer in quant_layers(self.net):
            layer.register_forward_pre_hook(self._pre(name))

    def _pre(self, name):
        def hook(_mod, args):
            self.fired[name] = self.fired.get(name, 0) + 1
            if self.plan is None:
                return None
            ls, lo, hi = self.plan[name]
            if ls.a_bits is None:
                return None
            if lo is None:
                raise RuntimeError(f"baked: layer {name!r} ran with no activation range")
            return (fq_act(args[0], lo, hi, ls.a_bits), *args[1:])
        return hook

    def set_cell(self, plan, absmax, skip=None):
        """Overwrite the weights with their quantized values under `plan` (fp weights for
        plan None, and for the layer `skip`: the negative control)."""
        self.plan = plan
        with torch.no_grad():
            for (name, src), (_, dst) in zip(quant_layers(self.src), quant_layers(self.net)):
                if plan is None or name == skip or plan[name][0].w_bits is None:
                    dst.weight.copy_(src.weight)
                else:
                    dst.weight.copy_(fq_weight(src.weight, absmax[name],
                                               plan[name][0].w_bits))

    def weight_report(self, plan, absmax, skip=None):
        """Most distinct values in one output channel (worst layer, against 2^b - 1), and
        max |baked - rsqr.ptq.quantize_weight| over the layers."""
        worst, d_ptq = None, 0.0
        with torch.no_grad():
            for (name, src), (_, dst) in zip(quant_layers(self.src), quant_layers(self.net)):
                ls = plan[name][0]
                if ls.w_bits is None or name == skip:
                    continue
                n = max_levels_per_channel(dst.weight)
                cap = 2 ** ls.w_bits - 1
                if worst is None or n / cap > worst["levels"] / worst["allowed"]:
                    worst = {"layer": name, "levels": n, "allowed": cap}
                ref = ptq.quantize_weight(src.weight, ls, absmax[name])
                d_ptq = max(d_ptq, float((dst.weight - ref).abs().max()))
        return {"most_levels": worst, "max_abs_vs_ptq_quantize_weight": d_ptq}


@contextmanager
def no_attention():
    """Merlin has no attention; if any runs, the baked model would not quantize it."""
    real = F.scaled_dot_product_attention

    def trip(*a, **k):
        raise RuntimeError("scaled_dot_product_attention ran: this check covers Linear/Conv "
                           "only (Merlin)")
    F.scaled_dot_product_attention = trip
    try:
        yield
    finally:
        F.scaled_dot_product_attention = real


# ── one cell ───────────────────────────────────────────────────────────────

def _diff(ref, out):
    d = (ref - out).abs()
    cos = F.cosine_similarity(ref.flatten(1), out.flatten(1), dim=1)
    return {"max_abs": float(d.max()), "max_rel": float(d.max() / ref.abs().max()),
            "min_cosine": float(cos.min())}


def reference_pass(net, baked, x, spec, cal, obs, exempt, exempt_bits, wcache):
    """`extract`'s quantized forward, with each Linear/Conv also compared, on its own input,
    to the baked layer (`local`). Returns (features, local, calls)."""
    local, calls, hooks = {}, {}, []
    tgts = dict(quant_layers(baked.net))

    def mk(name):
        def hook(_mod, inp, out):
            calls[name] = calls.get(name, 0) + 1
            with ptq._gemm_site():          # the reference's coverage guard is active here
                b = tgts[name](*inp)
            local[name] = max(local.get(name, 0.0), float((b - out).abs().max()))
        return hook
    for name, layer in quant_layers(net):
        hooks.append(layer.register_forward_hook(mk(name)))
    try:
        with quantized_forward([net], spec, cal, observers=obs, weight_range_cache=wcache,
                               exempt=exempt, exempt_bits=exempt_bits):
            y = net(x)
    finally:
        for h in hooks:
            h.remove()
    return y.float(), local, calls


def check_cell(net, baked, x, cell, spec, cal, obs, exempt, exempt_bits, skip=None):
    """Reference against baked at `cell` (None: fp). Returns (report, reference features)."""
    pbn.Cell.now = cell
    try:
        with torch.no_grad():
            if cell is None:
                ref = net(x).float()
                baked.set_cell(None, None)
                baked.fired = {}
                with no_attention():
                    out = baked.net(x).float()
                return {"cell": "fp", "e2e": _diff(ref, out),
                        "layers": {"baked_prehook_calls": sum(baked.fired.values())}}, ref
            plan = layer_plan(net, spec, cal, obs, exempt, exempt_bits)
            absmax = weight_ranges(net, plan)
            baked.set_cell(plan, absmax, skip=skip)
            baked.fired = {}
            wcache = {}
            ref, local, calls = reference_pass(net, baked, x, spec, cal, obs, exempt,
                                               exempt_bits, wcache)
            used = {n: wcache.get((id(m), plan[n][0])) for n, m in quant_layers(net)
                    if n in absmax}
            same_absmax = all(u is not None and torch.equal(u, absmax[n])
                              for n, u in used.items() if n in calls)
            baked.fired = {}
            with no_attention():
                out = baked.net(x).float()
            worst = max(local, key=local.get) if local else None
            rep = {
                "cell": P.key(cell),
                "e2e": _diff(ref, out),
                "local": {"max_abs": local[worst] if worst else None, "at": worst,
                          "nonzero": sorted(n for n, v in local.items() if v > 0)},
                "layers": {"reference_calls": sum(calls.values()),
                           "baked_prehook_calls": sum(baked.fired.values()),
                           "registered": len(plan),
                           "not_run": sorted(n for n in plan if n not in calls)},
                "weights": baked.weight_report(plan, absmax, skip=skip),
                "weight_clip_same_as_reference": same_absmax,
                "quant_spec": spec.to_dict(),
            }
            return rep, ref
    finally:
        pbn.Cell.now = None


# ── a condition ────────────────────────────────────────────────────────────

def other_weight_modules(net):
    """Modules holding a matrix-shaped weight that quantized_forward does not quantize (they
    run in fp in both paths; listed so the scope is visible)."""
    return sorted(f"{n} ({type(m).__name__})" for n, m in net.named_modules()
                  if not isinstance(m, QUANTIZABLE) and isinstance(
                      getattr(m, "weight", None), torch.Tensor) and m.weight.dim() >= 2)


def run_condition(label, args, x, names, dev):
    model, run, edir, ranges = CONDITIONS[label]
    root, eroot = REPO / run, REPO / run / edir
    from rsqr.ptq import Calibration
    net = P.load(model, root, dev)
    if getattr(net, "absent_cells", None):
        raise SystemExit(f"[check_baked] {label}: no private statistics for "
                         f"{net.absent_cells}")
    if any(isinstance(m, nn.MultiheadAttention) for m in net.modules()):
        raise SystemExit("[check_baked] the model has attention; this check is Merlin's")
    cals, obs, specs = {c: None for c in P.EVAL_CELLS}, None, {}
    if ranges == "calibrated":
        selj = json.load(open(eroot / f"selection.{model}.json"))
        if selj.get("bn_from", {}):
            raise SystemExit(f"[check_baked] {label}: the selection used --bn-from")
        for c in P.EVAL_CELLS:
            cals[c] = Calibration.load(str(eroot / "calib" / f"{model}.{P.key(c)}.npz"))
            specs[c] = P.qspec(c, selj["cells"][P.key(c)]["clip"])
    else:
        obs, info = P._observer_ranges(net, root / "train" / "checkpoint_best.pt")
        for c in P.EVAL_CELLS:
            specs[c] = QuantSpec(w_bits=c[0], a_bits=c[1], w_policy=P.W_POLICY,
                                 a_policy="percentile", a_percentile=float(info["percentile"]))
    prov = json.load(open(eroot / "features" / f"{model}.json"))
    if prov.get("bn_from"):
        raise SystemExit(f"[check_baked] {label}: the saved features used --bn-from")
    stored = np.load(eroot / "features" / f"{model}.npz")
    rows = [list(stored["names"]).index(n) for n in names]

    baked = Baked(net)
    cells = [None, *P.EVAL_CELLS]
    reps = []
    for c in cells:
        rep, ref = check_cell(net, baked, x, c, specs.get(c), cals.get(c), obs,
                              P.EXEMPT, P.EXEMPT_BITS)
        st = torch.from_numpy(stored[f"X_{P.key(c)}"][rows]).to(ref.device)
        rep["stored"] = _diff(st, ref)
        reps.append(rep)
        print(f"[check_baked] {label} {rep['cell']}: e2e max|d| {rep['e2e']['max_abs']:.3g}"
              + (f", local max|d| {rep['local']['max_abs']:.3g}" if "local" in rep else "")
              + f", vs stored {rep['stored']['max_abs']:.3g}", flush=True)

    layers = [n for n, _ in quant_layers(net)]
    skip = args.control_layer or layers[len(layers) // 2]
    if skip not in layers:
        raise SystemExit(f"[check_baked] --control-layer {skip!r} is not a Linear/Conv")
    ctrl, _ = check_cell(net, baked, x, CONTROL_CELL, specs[CONTROL_CELL],
                         cals[CONTROL_CELL], obs, P.EXEMPT, P.EXEMPT_BITS, skip=skip)
    ctrl["unbaked_layer"] = skip
    print(f"[check_baked] {label} control ({skip} unbaked, {P.key(CONTROL_CELL)}): e2e "
          f"max|d| {ctrl['e2e']['max_abs']:.3g}, local nonzero at {ctrl['local']['nonzero']}",
          flush=True)
    from bbc.extract import sha256
    ck = root / "train" / "checkpoint_best.pt"
    return {
        "condition": label, "model": model, "run": run, "eval_dir": edir, "ranges": ranges,
        "scans": names, "cells": reps, "control": ctrl,
        "exempt": list(P.EXEMPT), "exempt_bits": P.EXEMPT_BITS,
        "not_quantized_weight_modules": other_weight_modules(net),
        **({"student_checkpoint": str(ck), "student_sha256": sha256(ck)}
           if model == "student" else {}),
    }


def _table(results):
    lines = ["| condition | cell | e2e max abs | e2e max rel | min cos | local max abs | "
             "calls ref / baked | most levels / allowed | vs ptq weight | clip same | "
             "vs stored |", "|" + "---|" * 11]
    for r in results:
        for c in r["cells"]:
            loc = c.get("local", {})
            lay = c["layers"]
            wt = c.get("weights", {})
            ml = wt.get("most_levels")
            lines.append(
                f"| {r['condition']} | {c['cell']} | {c['e2e']['max_abs']:.3g} | "
                f"{c['e2e']['max_rel']:.3g} | {c['e2e']['min_cosine']:.6f} | "
                f"{'' if loc.get('max_abs') is None else format(loc['max_abs'], '.3g')} | "
                f"{lay.get('reference_calls', '')} / {lay['baked_prehook_calls']} | "
                f"{'' if ml is None else f'{ml['levels']} / {ml['allowed']}'} | "
                f"{'' if not wt else format(wt['max_abs_vs_ptq_quantize_weight'], '.3g')} | "
                f"{c.get('weight_clip_same_as_reference', '')} | "
                f"{c['stored']['max_abs']:.3g} |")
    lines += ["", "Negative control (one conv left unbaked at "
              f"{P.key(CONTROL_CELL)}):", ""]
    for r in results:
        k = r["control"]
        lines.append(f"- {r['condition']}: {k['unbaked_layer']} unbaked; e2e max abs "
                     f"{k['e2e']['max_abs']:.3g}; nonzero local difference at "
                     f"{k['local']['nonzero']}")
    return "\n".join(lines)


def main(argv=None):
    pbn.quiet()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS),
                    default=list(CONDITIONS))
    ap.add_argument("--control-layer", default=None,
                    help="the Linear/Conv left unbaked in the control (default: the middle "
                         "one in module order)")
    ap.add_argument("--out-dir", default=str(REPO / "runs/privbn_lowbit/check_baked"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args(argv)
    P.configure("merlin")
    P.configure_setup("main")
    dev = P._device(args)                       # fp32, TF32 off, as extract

    lists = {CONDITIONS[c][1]: json.load(open(REPO / CONDITIONS[c][1] / "scans.json"))
             for c in args.conditions}
    vals = {tuple(v["val"][:N_SCANS]) for v in lists.values()}
    if len(vals) != 1:
        raise SystemExit("[check_baked] the runs' first val scans differ")
    names = list(next(iter(vals)))
    x, got = next(iter(P._loader(names, argparse.Namespace(**vars(args)), N_SCANS)))
    assert list(got) == names, (list(got), names)
    x = x.to(dev)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0, results = time.time(), []
    for label in args.conditions:
        r = run_condition(label, args, x, names, dev)
        r.update({"torch": torch.__version__, "python": sys.version.split()[0],
                  "precision": "fp32, no autocast, TF32 off"})
        json.dump(r, open(out / f"{label}.json", "w"), indent=1)
        results.append(r)
        torch.cuda.empty_cache()
    table = _table(results)
    (out / "summary.md").write_text(
        "# Fake quantization (quantized_forward) against baked weights, Merlin\n\n"
        f"One batch: the first {N_SCANS} val scans. Differences are reference - baked "
        "unless the column says otherwise; 'vs stored' is the reference against the run's "
        "saved features.\n\n" + table + "\n")
    print(table)
    print(f"[check_baked] wrote {out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

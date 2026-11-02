"""Prove, at runtime, that a real extraction cell quantized what it claims to.

Parameter counts and module inventories establish what *could* be quantized. They say
nothing about what actually happened inside `quantized_forward`, and the failures this
project has hit were all of the second kind: layers registered but never executed, a
quantizer that missed `nn.MultiheadAttention`'s packed QKV, attention matmuls routed
through a fused kernel the patch never saw, an exemption that silently applied the wrong
spec to every layer because `spec` was a closure variable.

So this loads a finished run's own checkpoint, calibration and selected policy, runs one
real batch through `quantized_forward`, and measures two things per layer:

  weights      `quantize_weight` is wrapped to record every call -- which layer, what
               bit-width, and how many distinct values came back. Symmetric per-output-
               channel weights at b bits admit at most 2**b - 1 levels per channel (the
               restricted grid [-qmax, qmax], METHOD B2), so a layer claiming 4 bits whose
               weights hold 300 distinct values per channel did not get quantized.

  activations  a forward pre-hook counts distinct values in each layer's *input*. Affine
               activation quantization at a bits puts the input on a grid of at most 2**a
               values, so an input with thousands of levels ran in full precision.

Both are falsifiable from the numbers alone, which is the point: they cannot be satisfied
by a patch that registered but did not fire.

    python -m rsqr_eval.verify_quant --model stl10_resnet18 \\
        --run runs/stl10/resnet18_stock/grid --cell teacher --config w4a4
"""

import argparse
import collections
import importlib
import json
import os

import torch
from torch.utils.data import DataLoader, Subset

from rsqr import ptq
from rsqr.ptq import Calibration, QUANTIZABLE, QuantSpec, quantized_forward
from rsqr_eval.splits import load_ptq_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True, help="an extract output dir")
    ap.add_argument("--cell", default="teacher", help="model name inside that run")
    ap.add_argument("--ckpt", default=None, help="checkpoint; default = the run's teacher")
    ap.add_argument("--config", default="w4a4")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=12)
    args = ap.parse_args()

    backbone = importlib.import_module(f"rsqr_eval.models.{args.model}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sel = json.load(open(os.path.join(args.run, "ptq_selected.json")))
    key = f"{args.cell}::{args.config}"
    if key not in sel["selected"]:
        raise SystemExit(f"{key!r} not in {args.run}/ptq_selected.json; "
                         f"have {sorted(sel['selected'])[:8]}")
    spec = QuantSpec(**sel["selected"][key]["spec"])
    calib = Calibration.load(os.path.join(args.run, "calibration", f"{args.cell}.npz"))
    exempt = tuple(getattr(backbone, "HIGH_PRECISION_LAYERS", ()))
    exempt_bits = int(getattr(backbone, "HIGH_PRECISION_BITS", 8))

    print(f"[verify] {args.model} :: {key}")
    print(f"[verify] spec: w={spec.w_bits} a={spec.a_bits} "
          f"w_policy={spec.w_policy} a_policy={spec.a_policy}({spec.a_percentile})")
    print(f"[verify] exempt: {exempt or '(none)'} @ {exempt_bits} bits")
    print(f"[verify] calibration: {len(calib.hists)} sites")

    model = backbone.build_model(args.ckpt).to(device).eval()
    names = {id(m): n for n, m in model.named_modules()}
    quantizable = {n: m for n, m in model.named_modules() if isinstance(m, QUANTIZABLE)}

    # ── record every weight quantization actually performed ────────────────────
    seen = {}
    real_qw = ptq.quantize_weight

    def spy_qw(w, sp, absmax=None):
        out = real_qw(w, sp, absmax)
        # distinct values per output channel, max over channels
        flat = out.reshape(out.shape[0], -1)
        lv = max(int(torch.unique(flat[i]).numel()) for i in range(min(8, flat.shape[0])))
        seen[id(w)] = (sp.w_bits, lv, tuple(w.shape))
        return out
    ptq.quantize_weight = spy_qw

    # ── record every activation quantization actually performed ────────────────
    # NOT via a forward pre-hook: `quantized_forward` replaces `layer.forward`, and the
    # input quantization happens INSIDE that replacement, so a pre-hook fires first and
    # sees the raw unquantized tensor. Wrapping the quantizer itself is the only place the
    # post-quantization values exist, and it catches the attention q/k/v/P sites too,
    # which belong to no module at all.
    acts = []
    real_qa = ptq._fake_quant_affine

    def spy_qa(x, lo, hi, n_bits):
        out = real_qa(x, lo, hi, n_bits)
        f = out.detach().flatten()
        if f.numel() > 200_000:
            f = f[:: max(1, f.numel() // 200_000)]
        acts.append((tuple(x.shape), n_bits, int(torch.unique(f).numel())))
        return out
    ptq._fake_quant_affine = spy_qa
    handles = []

    ds = backbone.build_dataset()
    split = load_ptq_split(os.path.join(args.run, "ptq_split.json"))
    allnames = [backbone.sample_name(ds, i) for i in range(len(ds))]
    pos = {n: i for i, n in enumerate(allnames)}
    idx = [pos[n] for n in split["holdout_names"][:args.batch]]
    loader = DataLoader(Subset(ds, idx), batch_size=args.batch,
                        collate_fn=lambda b: (torch.stack([x[0] for x in b]),))
    x = next(iter(loader))[0].to(device)

    with torch.no_grad(), quantized_forward([model], spec, calib,
                                            exempt=exempt, exempt_bits=exempt_bits):
        model(x)
    ptq.quantize_weight = real_qw
    ptq._fake_quant_affine = real_qa
    for h in handles:
        h.remove()

    # ── report ─────────────────────────────────────────────────────────────────
    from fnmatch import fnmatch
    rows, bad = [], []
    for n, m in quantizable.items():
        wb, lv, _ = seen.get(id(m.weight), (None, None, None))
        want_w = exempt_bits if any(fnmatch(n, p) for p in exempt) else spec.w_bits
        ok_w = wb == want_w and (lv is None or lv <= 2 ** want_w - 1)
        rows.append((n, wb, lv, want_w, ok_w))
        if not ok_w:
            bad.append(n)

    print(f"\n[verify] WEIGHTS  {'layer':<42s} {'bits':>5s} {'levels':>7s} {'max':>5s}  ok")
    for n, wb, lv, ww, ok_w in rows[:args.max_rows]:
        print(f"[verify]          {n:<42s} {str(wb):>5s} {str(lv):>7s} "
              f"{2 ** ww - 1 if ww else '-':>5}  {'OK' if ok_w else 'FAIL'}")
    if len(rows) > args.max_rows:
        print(f"[verify]          ... {len(rows) - args.max_rows} more")

    print(f"\n[verify] ACTIVATIONS  {len(acts)} quantization calls this forward")
    byb = collections.defaultdict(list)
    for shp, nb, lvls in acts:
        byb[nb].append(lvls)
    for nb in sorted(byb):
        v = byb[nb]
        over = sum(1 for x in v if x > 2 ** nb)
        print(f"[verify]   {nb}-bit: {len(v):3d} calls, levels min {min(v)} max {max(v)}, "
              f"bound {2 ** nb} -> {'OK' if over == 0 else f'{over} OVER BOUND'}")
        if over:
            bad.append(f"activations@{nb}bit")

    ran = sum(1 for r in rows if r[1] is not None)
    print(f"\n[verify] quantizable layers: {len(rows)}")
    print(f"[verify]   weight-quantized this forward: {ran}")
    print(f"[verify]   never executed (no weight quantization call): {len(rows) - ran}")
    bybits = collections.Counter(r[1] for r in rows if r[1] is not None)
    print(f"[verify]   bit-widths actually applied: {dict(bybits)}")
    n_attn = len([k for k in calib.hists if k.startswith("sdpa#")]) // 4   # q, k, v, P
    print(f"[verify]   SDPA sites in calibration: {n_attn}")
    print(f"[verify] VERDICT: {'ALL OK' if not bad else f'{len(bad)} FAILING: {bad[:5]}'}")


if __name__ == "__main__":
    main()

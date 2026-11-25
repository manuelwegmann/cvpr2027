"""GPU benchmark: what does an MSE weight clip, searched on every training step, cost?

Question. RSQR training clips weights at minmax today (rsqr.fit._quant_ctx). Option (b) of
the low-bit private-BN experiment searches the MSE clip instead, on every step, because the
weights move. How much longer does a training step get?

Setup: Merlin with private BN over the experiment's grid (w 2-8, a 4-8), batch 8 of
synthetic 1x224x224x160 inputs, bf16 autocast, cosine loss to fixed random targets, Adam at
lr 1e-5: the same calls as rsqr.fit._train_steps, with only the weight clip policy changed.
No data loading: the pilot's real steps took ~2.7 s, about what the loader delivers, so the
question is also whether the GPU work still fits under that.

Measured per cell, after WARMUP steps, median (and min / max) over REPS:
    step_minmax   one training step, minmax clip (today)
    step_mse      one training step, MSE clip searched at context entry
    search_mse    the MSE search alone over every quantized layer (no forward)
    search_minmax the minmax range alone, for reference
plus the peak GPU memory of each step type.

    python -m bench_wclip --out <json>      (run from addons/privbn_lowbit, see submit_bench.sh)
"""

import argparse
import importlib
import json
import platform
import statistics
import time

import torch

W_GRID, A_GRID = (2, 8), (4, 8)
GRID_CELLS = [(w, a) for w in range(W_GRID[0], W_GRID[1] + 1)
              for a in range(A_GRID[0], A_GRID[1] + 1)]
BENCH_CELLS = [(2, 4), (2, 8), (4, 4), (8, 8)]
BATCH = 8
LR = 1e-5
WARMUP, REPS = 3, 10
SEED = 20261118


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timed(fn, reps, warmup):
    for _ in range(warmup):
        fn()
    _sync()
    out = []
    for _ in range(reps):
        _sync()
        t = time.perf_counter()
        fn()
        _sync()
        out.append(time.perf_counter() - t)
    return {"median_s": statistics.median(out), "min_s": min(out), "max_s": max(out),
            "reps": reps}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=REPS)
    p.add_argument("--warmup", type=int, default=WARMUP)
    p.add_argument("--check", action="store_true",
                   help="CPU plumbing check: batch 2 of 1x64x64x32, one rep, timings meaningless")
    args = p.parse_args(argv)
    if args.check:
        args.reps, args.warmup = 1, 0
    elif not torch.cuda.is_available():
        raise SystemExit("[bench] needs a GPU")

    import bn_pilot as bp
    from bbc import models
    from rsqr.ptq import (QUANTIZABLE, QuantSpec,
                         attach_observers, weight_absmax)
    from rsqr.ptq import quantized_forward as _static_quantized_forward  # as rsqr.fit
    rf = importlib.import_module("rsqr.fit")       # `rsqr.fit` the attribute is a function

    torch.manual_seed(SEED)
    dev = torch.device("cpu" if args.check else "cuda")
    batch, shape = (2, (1, 64, 64, 32)) if args.check else (BATCH, (1, 224, 224, 160))
    bp.no_block_checkpoint()                        # as in the pilot: FP recompute otherwise
    model = models.get("merlin").build()
    n_bn = bp.add_private_bn(model, cells=GRID_CELLS)
    if n_bn != 155:
        raise SystemExit(f"[bench] replaced {n_bn} BatchNorms, Merlin has 155")
    model = model.to(dev)

    x = torch.rand(batch, *shape, device=dev)
    obs = attach_observers(model)

    # Seed the observers on FP passes, as fit does (Cell.now None = published statistics).
    model.eval()
    bp.Cell.now = None
    with torch.no_grad():
        for _ in range(2):
            ctx = _static_quantized_forward([model], QuantSpec(w_bits=None, a_bits=None),
                                            calibration=None, observers=obs,
                                            update_observers=True, exempt=bp.EXEMPT,
                                            exempt_bits=bp.EXEMPT_BITS)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16), ctx:
                z = model(x)
    target = torch.nn.functional.normalize(torch.randn(batch, z.shape[1], device=dev), dim=1)

    model.train()
    rf._freeze_bn(model)                            # torch BNs only; PrivateBN stays in train
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=LR)

    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, QUANTIZABLE)]
    searched = [(n, m) for n, m in layers if n not in bp.EXEMPT]

    def step(w, a, policy):
        def run():
            bp.Cell.now = (w, a)
            spec = QuantSpec(w_bits=w, a_bits=a, w_policy=policy, a_policy="percentile")
            ctx = _static_quantized_forward([model], spec, calibration=None, observers=obs,
                                            update_observers=True, exempt=bp.EXEMPT,
                                            exempt_bits=bp.EXEMPT_BITS)
            with torch.amp.autocast(dev.type, dtype=torch.bfloat16), ctx:
                zz = model(x)
            loss = rf._cosine_loss(zz.float(), target)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            bp.Cell.now = None
        return run

    def search(w, policy):
        def run():
            spec = QuantSpec(w_bits=w, a_bits=4, w_policy=policy)
            with torch.no_grad():
                for _n, m in searched:
                    weight_absmax(m.weight, spec)
        return run

    res = {"gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu-check",
           "torch": torch.__version__, "host": platform.node(), "batch": batch,
           "input": list(shape),
           "n_quantized_layers": len(layers), "n_searched_layers": len(searched),
           "pilot_step_s_measured": 2.7, "cells": {}}
    for w, a in BENCH_CELLS:
        r = {}
        for policy in ("minmax", "mse"):
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            r[f"step_{policy}"] = _timed(step(w, a, policy), args.reps, args.warmup)
            r[f"step_{policy}"]["peak_gib"] = (torch.cuda.max_memory_allocated() / 2**30
                                               if dev.type == "cuda" else float("nan"))
            r[f"search_{policy}"] = _timed(search(w, policy), args.reps, args.warmup)
        r["overhead_s"] = r["step_mse"]["median_s"] - r["step_minmax"]["median_s"]
        res["cells"][f"w{w}a{a}"] = r
        print(f"[bench] w{w}a{a}: step minmax {r['step_minmax']['median_s']:.3f} s, "
              f"step mse {r['step_mse']['median_s']:.3f} s (+{r['overhead_s']:.3f} s); "
              f"search alone mse {r['search_mse']['median_s']:.3f} s, "
              f"minmax {r['search_minmax']['median_s']:.4f} s; peak "
              f"{r['step_minmax']['peak_gib']:.1f} / {r['step_mse']['peak_gib']:.1f} GiB",
              flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"[bench] -> {args.out}")


if __name__ == "__main__":
    main()

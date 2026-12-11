"""Integer deployment of the low_1pass student on one GPU (METHOD §8): correctness, then
memory and latency against the bf16 baseline. Numbers only.

    check   on the first N val scans (default 64): the integer model's features at W4A4 and
            W2A2 (bf16 and fp32 residual stream) against the features the low_1pass
            evaluation stored for those cells; the bf16 baseline against the stored fp
            features; on one scan, per convolution, the share of input codes equal to the
            fake-quant reference's.
    bench   at each batch size (default 1 2 4 8), for the bf16 baseline and the integer
            model per cell and stream: bytes of weights and constants, peak memory of one
            forward, latency (median / p10 / p90 of the timed passes), scans per second,
            and per-convolution kernel times.

From addons/int_deploy, on a GPU node:

    PYTHONPATH=.:../privbn_lowbit:../backbone_compare:../backbone_compare/.pylib:../.. \\
      ../../.venv/bin/python -u run.py --workers 4

Writes runs/int_deploy/low_1pass/{check.json, bench.json, summary.md}.
"""
import argparse
import json
import os
import socket
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import int_merlin as IM
import kernels as K
import private_bn as pbn
import privbn_lowbit as P

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "runs/privbn_lowbit_low_1pass"
CELLS = ((4, 4), (2, 2))
STREAMS = {"bf16": torch.bfloat16, "fp32": torch.float32}


def _cmp(ref, got):
    ref, got = ref.double(), got.double()
    cos = F.cosine_similarity(ref, got, dim=1)
    return {"min_cosine": float(cos.min()), "median_cosine": float(cos.median()),
            "mean_cosine": float(cos.mean()),
            "max_abs_rel": float((ref - got).abs().max() / ref.abs().max())}


def _features(f, X, dev, batch=4):
    out = []
    for i in range(0, len(X), batch):
        out.append(f(X[i:i + batch].to(dev)).float().cpu())
    return torch.cat(out)


# ── check ──

def check(net, obs, kw, ims, base, X, names, dev):
    torch.backends.cudnn.benchmark = False          # as the evaluation
    stored = np.load(RUN / P.EVAL_DIR / "features" / "student.npz")
    rows = [list(stored["names"]).index(n) for n in names]
    res = {"scans": names}
    for cell, im in ims.items():
        k = P.key(cell)
        st = torch.from_numpy(stored[f"X_{k}"][rows])
        r = {}
        for sname, sdt in STREAMS.items():
            with torch.inference_mode():
                got = _features(lambda x: im.forward(x, stream=sdt), X, dev)
            r[f"{sname}_stream_vs_stored"] = _cmp(st, got)
        agree, ref1, int1 = IM.code_agreement(net, im, X[:1].to(dev), obs, **kw)
        worst = min(agree, key=lambda n: agree[n]["equal"])
        r["codes_scan0"] = {
            "layers": len(agree), "min_equal": agree[worst]["equal"], "at": worst,
            "mean_equal": float(np.mean([v["equal"] for v in agree.values()])),
            "max_abs_diff": max(v["max_abs_diff"] for v in agree.values()),
            "per_layer": agree}
        r["reference_vs_stored_scan0"] = _cmp(st[:1], ref1.cpu())
        r["fp32_stream_vs_reference_scan0"] = _cmp(ref1.cpu(), int1.cpu())
        res[k] = r
        print(f"[int_deploy] check {k}: " + ", ".join(
            f"{s} stream min cos {r[f'{s}_stream_vs_stored']['min_cosine']:.6f}"
            for s in STREAMS) + f"; codes equal >= {r['codes_scan0']['min_equal']:.6f} "
            f"({worst})", flush=True)
    with torch.inference_mode():
        got = _features(lambda x: base(x.to(torch.bfloat16)), X, dev)
    res["baseline_bf16_vs_stored_fp"] = _cmp(torch.from_numpy(stored["X_fp"][rows]), got)
    print(f"[int_deploy] check baseline bf16 vs stored fp: min cos "
          f"{res['baseline_bf16_vs_stored_fp']['min_cosine']:.6f}", flush=True)
    return res


# ── bench ──

def _elapsed(pairs):
    return [a.elapsed_time(b) for a, b in pairs]


def _conv_kind(name, ks):
    if name == "i3.conv1":
        return "stem"
    return "x".join(map(str, ks))


def bench_one(label, f, static, X8, args, conv_timer):
    """f(x) -> features. conv_timer(on: bool) -> {layer: [(e0, e1)]} or None."""
    out = []
    for b in args.batches:
        x = X8[:b].contiguous()
        with torch.inference_mode():
            t0 = time.time()
            for _ in range(args.warmup):            # the first pass also autotunes
                f(x)
            torch.cuda.synchronize()
            warm_s = time.time() - t0
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            y = f(x)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            del y
            ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(args.iters)]
            for e0, e1 in ev:
                e0.record()
                f(x)
                e1.record()
            torch.cuda.synchronize()
            ms = sorted(_elapsed(ev))
            per = {}
            for _ in range(args.breakdown):
                conv_timer(True)
                f(x)
                torch.cuda.synchronize()
                for n, pairs in conv_timer(False).items():
                    per.setdefault(n, []).append(sum(_elapsed(pairs)))
        q = np.quantile(ms, [0.1, 0.5, 0.9])
        rec = {"model": label, "batch": b, "static_bytes": static,
               "input_bytes": x.numel() * x.element_size(),
               "allocated_before_bytes": before, "peak_bytes": peak,
               "peak_above_before_bytes": peak - before,
               "latency_ms": {"p10": float(q[0]), "median": float(q[1]), "p90": float(q[2]),
                              "n": len(ms)},
               "scans_per_s": b / (float(q[1]) / 1000.0), "warmup_s": warm_s,
               "per_op_ms": {n: statistics.median(v) for n, v in per.items()}}
        out.append(rec)
        print(f"[int_deploy] bench {label} b={b}: {q[1]:.2f} ms, peak "
              f"{peak / 2**30:.2f} GiB (above before {(peak - before) / 2**30:.2f}), "
              f"static {static / 2**20:.1f} MiB", flush=True)
    return out


def _hook_timer(net):
    """Times every Conv3d of an eager model (cuDNN convolution only) with CUDA events. The
    hooks exist only between timer(True) and timer(False), so the timed passes run without
    them."""
    state = {"t": {}, "handles": []}

    def pre(_m, _a, n):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        state["t"].setdefault(n, []).append([e, None])

    def post(_m, _a, _o, n):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        state["t"][n][-1][1] = e

    def timer(on):
        if on:
            state["t"] = {}
            for n, m in net.named_modules():
                if isinstance(m, torch.nn.Conv3d):
                    state["handles"] += [
                        m.register_forward_pre_hook(lambda mm, a, n=n: pre(mm, a, n)),
                        m.register_forward_hook(lambda mm, a, o, n=n: post(mm, a, o, n))]
            return None
        for h in state["handles"]:
            h.remove()
        state["handles"] = []
        return {n: [tuple(p) for p in v] for n, v in state["t"].items()}
    return timer


def bench(ims, base, X, args, dev):
    torch.backends.cudnn.benchmark = True
    X8 = X[:max(args.batches)].to(dev)
    res = []
    base.to(dev)
    res += bench_one("baseline_bf16", lambda x: base(x.to(torch.bfloat16)), IM.nbytes(base),
                     X8, args, _hook_timer(base))
    base.cpu()
    torch.cuda.empty_cache()
    for cell, im in ims.items():
        im.to(dev)

        def timer(on, im=im):
            if on:
                im.timings = {}
                return None
            t, im.timings = im.timings, None
            return t
        for sname, sdt in STREAMS.items():
            res += bench_one(f"int_{P.key(cell)}_{sname}_stream",
                             lambda x, im=im, sdt=sdt: im.forward(x, stream=sdt),
                             im.nbytes(), X8, args, timer)
        im.to("cpu")
        torch.cuda.empty_cache()
    return res


# ── summary ──

def _kinds(ims, base):
    kinds = {}
    for im in ims.values():
        for q in im.layers():
            kinds[q.name] = _conv_kind(q.name, q.k)
    for n, m in base.named_modules():
        if isinstance(m, torch.nn.Conv3d):
            kinds.setdefault(n, _conv_kind(n, m.kernel_size))
    return kinds


def summary(chk, rows, kinds, prov):
    L = ["# Integer deployment of the low_1pass student (METHOD §8)", "",
         f"GPU: {prov['gpu']}; torch {prov['torch']}, triton {prov['triton']}; job "
         f"{prov['slurm_job']}.", ""]
    if chk:
        L += ["## Correctness", "",
              f"Features on the first {len(chk['scans'])} val scans against the features the "
              "low_1pass evaluation stored (fp32 fake quantization). Codes: on one scan, per "
              "convolution, the share of input codes equal to the reference's.", "",
              "| model | stream | min cos | median cos | max abs rel |", "|---|---|---|---|---|"]
        for c in CELLS:
            r = chk[P.key(c)]
            for s in STREAMS:
                v = r[f"{s}_stream_vs_stored"]
                L.append(f"| int {P.key(c)} | {s} | {v['min_cosine']:.6f} | "
                         f"{v['median_cosine']:.6f} | {v['max_abs_rel']:.3g} |")
        v = chk["baseline_bf16_vs_stored_fp"]
        L += [f"| baseline (vs stored fp) | bf16 | {v['min_cosine']:.6f} | "
              f"{v['median_cosine']:.6f} | {v['max_abs_rel']:.3g} |", "",
              "| cell | layers | codes equal, lowest (layer) | mean | largest code diff | "
              "reference vs stored, scan 0 (max abs rel) |", "|---|---|---|---|---|---|"]
        for c in CELLS:
            r = chk[P.key(c)]
            k = r["codes_scan0"]
            L.append(f"| {P.key(c)} | {k['layers']} | {k['min_equal']:.6f} ({k['at']}) | "
                     f"{k['mean_equal']:.6f} | {k['max_abs_diff']} | "
                     f"{r['reference_vs_stored_scan0']['max_abs_rel']:.3g} |")
        L.append("")
    if rows:
        L += ["## Memory and latency", "",
              "Static: weights and BN constants on the GPU. Peak: largest memory allocated "
              "during one forward, including static and the fp32 input. Latency: CUDA events "
              "per forward after warm-up.", "",
              "| model | batch | static MiB | peak MiB | peak above before MiB | median ms | "
              "p10 ms | p90 ms | scans/s |", "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            lat = r["latency_ms"]
            L.append(f"| {r['model']} | {r['batch']} | {r['static_bytes'] / 2**20:.1f} | "
                     f"{r['peak_bytes'] / 2**20:.0f} | "
                     f"{r['peak_above_before_bytes'] / 2**20:.0f} | {lat['median']:.2f} | "
                     f"{lat['p10']:.2f} | {lat['p90']:.2f} | {r['scans_per_s']:.1f} |")
        L += ["", "Per-operation time (median ms per forward), summed by kind. Integer model: "
              "each convolution kernel includes its folded BN, residual, ReLU and the "
              "rounding of the next codes. Baseline: the cuDNN convolution alone; its BN, "
              "ReLU, residual adds and pooling are in 'rest' (= median forward - convs).", "",
              "| model | batch | stem | 1x1x1 | 3x3x3 | rest |", "|---|---|---|---|---|---|"]
        for r in rows:
            agg = {"stem": 0.0, "1x1x1": 0.0, "3x3x3": 0.0}
            for n, t in r["per_op_ms"].items():
                kd = kinds.get(n)
                if kd in agg:
                    agg[kd] += t
            rest = r["latency_ms"]["median"] - sum(agg.values())
            L.append(f"| {r['model']} | {r['batch']} | {agg['stem']:.2f} | "
                     f"{agg['1x1x1']:.2f} | {agg['3x3x3']:.2f} | {rest:.2f} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    pbn.quiet()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default=str(REPO / "runs/int_deploy/low_1pass"))
    ap.add_argument("--n-check", type=int, default=64)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--breakdown", type=int, default=10)
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prefetch", type=int, default=2)
    args = ap.parse_args(argv)
    if K.INTERPRET:
        raise SystemExit("[int_deploy] TRITON_INTERPRET is set: run on a GPU")
    out = Path(args.out_dir)
    if (out / "summary.md").exists():
        raise SystemExit(f"[int_deploy] {out / 'summary.md'} exists; move it first")
    out.mkdir(parents=True, exist_ok=True)

    P.configure("merlin")
    P.configure_setup("low_1pass")
    dev = P._device(args)                                   # fp32, TF32 off
    from bbc.extract import sha256
    ck = RUN / "train" / "checkpoint_best.pt"
    prov = {"student_checkpoint": str(ck), "student_sha256": sha256(ck),
            "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__,
            "triton": __import__("triton").__version__, "python": sys.version.split()[0],
            "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "args": vars(args)}
    fj = json.load(open(RUN / P.EVAL_DIR / "features" / "student.json"))
    if fj.get("student_sha256") != prov["student_sha256"]:
        raise SystemExit("[int_deploy] the stored features come from another checkpoint")
    print(f"[int_deploy] {prov['gpu']}, student {prov['student_sha256'][:12]}", flush=True)

    net = P.load("student", RUN, dev)
    obs, info = P._observer_ranges(net, ck)
    kw = dict(w_policy=P.W_POLICY, percentile=float(info["percentile"]), exempt=P.EXEMPT,
              exempt_bits=P.EXEMPT_BITS)
    ranges = {n: (o.lo, o.hi) for n, o in obs.items()}
    t0 = time.time()
    ims = {c: IM.export(net, c, ranges, **kw) for c in CELLS}
    base = IM.baseline(net).to(dev)
    prov.update({"export_s": time.time() - t0, "quant": {k: (list(v) if isinstance(v, tuple)
                                                            else v) for k, v in kw.items()},
                 "fp32_student_bytes": IM.nbytes(net)})

    names = json.load(open(RUN / "scans.json"))["val"][:args.n_check]
    xs, got = [], []
    for x, nm in P._loader(names, args, 4):
        xs.append(x)
        got += list(nm)
    if got != names:
        raise SystemExit("[int_deploy] loader order differs from the scan list")
    X = torch.cat(xs)
    print(f"[int_deploy] {len(names)} scans loaded, {tuple(X.shape)}", flush=True)

    chk = None
    if not args.skip_check:
        chk = check(net, obs, kw, ims, base, X, names, dev)
        chk["provenance"] = prov
        json.dump(chk, open(out / "check.json", "w"), indent=1)
    kinds = _kinds(ims, base)
    del net, obs
    base.cpu()
    for im in ims.values():
        im.to("cpu")
    torch.cuda.empty_cache()

    rows = None
    if not args.skip_bench:
        rows = bench(ims, base, X, args, dev)
        json.dump({"rows": rows, "provenance": prov}, open(out / "bench.json", "w"), indent=1)
    text = summary(chk, rows, kinds, prov)
    (out / "summary.md").write_text(text)
    print(text)
    print(f"[int_deploy] wrote {out}", flush=True)


if __name__ == "__main__":
    main()

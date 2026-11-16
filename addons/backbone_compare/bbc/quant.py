"""Published Pillar-0 and Merlin, quantized as released (W4A4 by default): AUROC lost?

Three steps, run from addons/backbone_compare:

    python -m bbc.quant scans   --out runs/backbone_compare                 # CPU, once
    python -m bbc.quant extract --out runs/backbone_compare --model merlin  # GPU, per model
    python -m bbc.quant probe   --out runs/backbone_compare                 # CPU

Other bit-widths: `extract --bits w3a3,w2a4 --skip-fp` computes only those quantized
features, in one pass over the scans, into features/<model>.w3a3+w2a4.npz; the FP features
come from the default run's <model>.npz. Every setting uses the same clipping policies and
the same calibration histograms (<model>.calib.npz): a histogram does not depend on the
bit-width, and the 99th-percentile activation clip read from it does not either. Only the
weight MSE clip is searched per bit-width. 2-bit weights are ternary (METHOD B2).

The weights are used exactly as published. Nothing is fine-tuned, BatchNorm is not folded
and its statistics are not re-estimated: Merlin's BN layers run in full precision with the
published running statistics. Only the post-training quantizer is added (rsqr.ptq, the
project's own), at one setting:

    weights      4 bit (default), symmetric per output channel, clip chosen by MSE (QuantSpec "mse")
    activations  4 bit (default), affine per tensor, clip at the 99th percentile of a calibration
                 histogram, fixed before any scan is scored (QuantSpec "percentile", 99.0)
    scope        every Linear / Conv input and weight, and attention q, k, v and the
                 softmax probabilities (rsqr.ptq; LayerNorm, BN and the pooling stay FP)
    held at 8 bit  the stem conv of each model, whose input is the image itself, as the
                 project does for Pillar-0 (rsqr_eval.models.pillar0.HIGH_PRECISION_LAYERS;
                 also its memoized positional-embedding MLP). Merlin's stem: `i3.conv1`.

Scans: Merlin's official val split (5,018 indexed) and test split (5,082, the scans.json of
the backbone comparison). Calibration uses N_CALIB val scans drawn once with CALIB_SEED;
calibration only records activation histograms, so no label is read.

Probe (rsqr_eval.probing.val_fit_auc, METHOD D4), per (model, precision, condition):
C by stratified 5-fold CV on val (5 repeats; mean per-fold AUROC), refit on all of val with
that C, scored once on test. Each precision's features of a model get their own probe;
the folds are seeded per condition and shared by every cell. Conditions: the comparison's
admitted list (conditions.json). Labels of -1 are masked, on val and test separately.

Outputs, in <out>/quant/:
    scans.json                     val, test and calib name lists (written once)
    features/<model>.npz           names (val then test), X_fp, X_w4a4  [N, D] float32
    features/<model>.<tags>.npz    other bit-widths (--bits, --skip-fp): X_<tag> per tag
    features/<stem>.json           provenance (spec, exemptions, weights sha256, timing)
    features/<model>.calib.npz     the calibration histograms (resumed if present)
    probe_results.csv              one row per (model, precision, condition)
    summary.md                     test AUROC per condition and the mean, FP vs each
"""

import argparse
import copy
import json
import os
import platform
import sys
import time
from fnmatch import fnmatch

import numpy as np
import torch

N_CALIB = 64
CALIB_SEED = 20261113
SEED = 20261111                      # fold seeds, as in bbc.probe
EXEMPT_BITS = 8
DEFAULT_BITS = ("w4a4",)
MODELS = ("pillar0", "merlin")


def qspec(tag="w4a4"):
    """The one policy of this experiment, at the bit-widths `tag` names ('w4a4', 'w2a4')."""
    from rsqr.ptq import QuantSpec, parse_bits
    w, a = parse_bits(tag)
    if w is None or a is None:
        raise SystemExit(f"[quant] {tag!r}: both weights and activations must be quantized")
    return QuantSpec(w_bits=w, a_bits=a, w_policy="mse", a_policy="percentile",
                     a_percentile=99.0)


def variants_of(bits, fp=True):
    """Feature columns of one extract run, and the file stem they are written under:
    the default run (FP + W4A4) keeps the plain <model> stem."""
    tags = list(dict.fromkeys(bits))
    for t in tags:
        qspec(t)                              # validates the tag
    if not tags:
        raise SystemExit("[quant] no bit-width given")
    variants = (["fp"] if fp else []) + tags
    return variants, ("" if variants == ["fp", *DEFAULT_BITS] else "." + "+".join(variants))


def exempt_for(model):
    """Layers held at EXEMPT_BITS: the stem, whose input is the image."""
    if model == "pillar0":
        from rsqr_eval.models.pillar0 import HIGH_PRECISION_LAYERS
        return tuple(HIGH_PRECISION_LAYERS)
    if model == "merlin":
        return ("i3.conv1",)
    raise SystemExit(f"[quant] no exemption list for {model!r}")


def qdir(out):
    return os.path.join(out, "quant")


# ── step 1: scan lists ─────────────────────────────────────────────────────

def make_scans(out, n_calib=N_CALIB, seed=CALIB_SEED):
    from bbc.scans import split_of
    from rsqr_eval.data import merlin_index
    path = os.path.join(qdir(out), "scans.json")
    if os.path.exists(path):
        raise SystemExit(f"[quant] {path} exists; the lists are fixed once. Remove it "
                         f"deliberately to redo.")
    test = json.load(open(os.path.join(out, "scans.json")))["names"]
    split = split_of()
    val = sorted(n for n in merlin_index.build().names if split.get(n) == "val")
    if set(val) & set(test):
        raise SystemExit("[quant] val and test overlap")
    calib = sorted(np.random.default_rng(seed).choice(val, n_calib, replace=False).tolist())
    os.makedirs(qdir(out), exist_ok=True)
    json.dump({"val": val, "test": test, "calib": calib,
               "calib_rule": f"{n_calib} val scans, numpy default_rng({seed}).choice"},
              open(path, "w"), indent=1)
    print(f"[quant] {len(val)} val, {len(test)} test, {len(calib)} calibration scans "
          f"(from val) -> {path}")


# ── step 2: features ───────────────────────────────────────────────────────

def extract(args):
    from torch.utils.data import DataLoader
    from bbc import models
    from bbc.extract import _Scans, _save, sha256
    from rsqr.fit import LOADER_TIMEOUT
    from rsqr.ptq import QUANTIZABLE, Calibration, calibrate, quantized_forward
    from rsqr_eval.data import merlin_index

    spec = models.get(args.model)
    variants, suffix = variants_of(args.bits.split(","), fp=not args.skip_fp)
    tags = [v for v in variants if v != "fp"]
    stem = spec.name + suffix
    lists = json.load(open(os.path.join(qdir(args.out), "scans.json")))
    val, test, calib_names = lists["val"], lists["test"], lists["calib"]
    smoke = args.max_scans > 0
    if smoke:     # a few of each, and a short calibration; never into features/
        val, test, calib_names = (val[:args.max_scans], test[:args.max_scans],
                                  calib_names[:args.max_scans])
    names = val + test
    fdir = os.path.join(qdir(args.out), "features_smoke" if smoke else "features")
    os.makedirs(fdir, exist_ok=True)
    final = os.path.join(fdir, f"{stem}.npz")
    partial = os.path.join(fdir, f"{stem}.partial.npz")
    cpath = os.path.join(fdir, f"{spec.name}.calib.npz")     # shared by every bit-width
    if os.path.exists(final):
        print(f"[quant] {final} exists; nothing to do")
        return

    index = merlin_index.build()
    paths = dict(zip(index.names, (s[0] for s in index.samples)))
    missing = [n for n in names + calib_names if n not in paths]
    if missing:
        raise SystemExit(f"[quant] {len(missing)} scans not in the index, e.g. {missing[:3]}")

    if torch.cuda.is_available():
        gpus = [torch.device(f"cuda:{k}") for k in range(torch.cuda.device_count())]
    elif args.allow_cpu:
        gpus = [torch.device("cpu")]
    else:
        raise SystemExit("[quant] no GPU (pass --allow-cpu for a CPU smoke run)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    # Two copies of the same published network: one stays FP, the other is patched by
    # quantized_forward, once per bit-width in turn. On two GPUs FP and the quantized copy
    # run concurrently on each scan. Without FP, the quantized copy takes the first GPU.
    net_q = spec.build()
    net_fp = copy.deepcopy(net_q) if "fp" in variants else None
    dev_fp = gpus[0]
    dev_q = gpus[1 % len(gpus)] if net_fp is not None else gpus[0]
    nets = [net_q] + ([net_fp] if net_fp is not None else [])
    if net_fp is not None:
        net_fp.to(dev_fp)
    net_q.to(dev_q)
    for n in nets:
        assert not n.training and all(p.dtype == torch.float32 for p in n.parameters())

    exempt = exempt_for(args.model)
    layer_names = [n for n, m in net_q.named_modules() if isinstance(m, QUANTIZABLE)]
    for pat in exempt:
        if not any(fnmatch(n, pat) for n in layer_names):
            raise SystemExit(f"[quant] exemption {pat!r} matches no quantizable layer")
    held = [n for n in layer_names if any(fnmatch(n, p) for p in exempt)]
    p_all = sum(p.numel() for p in net_q.parameters())
    p_q = sum(p.numel() for m in net_q.modules() if isinstance(m, QUANTIZABLE)
              for p in m.parameters(recurse=False))
    qs = {t: qspec(t) for t in tags}
    q = qs[tags[0]]
    print(f"[quant] {spec.name}: {variants} w={q.w_policy} a={q.a_policy}({q.a_percentile:g}); "
          f"{len(layer_names)} quantizable layers, {p_q / p_all:.2%} of parameters; "
          f"held at {EXEMPT_BITS} bit: {held}", flush=True)

    def loader(ns):
        return DataLoader(_Scans(ns, paths, spec.preprocess), batch_size=1, shuffle=False,
                          num_workers=args.workers, pin_memory=dev_q.type == "cuda",
                          prefetch_factor=args.prefetch if args.workers else None,
                          timeout=LOADER_TIMEOUT if args.workers else 0)

    t0 = time.time()
    if os.path.exists(cpath):
        calib = Calibration.load(cpath)
        print(f"[quant] calibration loaded from {cpath} ({calib.n_batches} scans)")
    else:
        calib = calibrate(net_q, loader(calib_names), n_batches=-1, device=dev_q)
        if calib.n_batches != len(calib_names):
            raise SystemExit(f"[quant] calibrated on {calib.n_batches} of "
                             f"{len(calib_names)} scans")
        calib.save(cpath)
        print(f"[quant] calibrated {len(calib.hists)} sites on {calib.n_batches} val scans "
              f"in {time.time() - t0:.0f} s -> {cpath}", flush=True)

    done, feats = [], {p: [] for p in variants}
    if os.path.exists(partial):
        z = np.load(partial)
        done = list(z["names"])
        feats = {p: list(z[f"X_{p}"]) for p in variants}
        print(f"[quant] resuming: {len(done)} scans already in {partial}")
    todo = [n for n in names if n not in set(done)]

    wcache, n_bad, t1 = {}, 0, time.time()
    cos_sum = {t: 0.0 for t in tags}
    with torch.no_grad():
        for i, (x, name) in enumerate(loader(todo), 1):
            out = {}
            if net_fp is not None:
                f_fp = net_fp(x.to(dev_fp, non_blocking=True))   # async on dev_fp
            xq = x.to(dev_q, non_blocking=True)
            for t in tags:
                with quantized_forward([net_q], qs[t], calib, weight_range_cache=wcache,
                                       exempt=exempt, exempt_bits=EXEMPT_BITS):
                    out[t] = net_q(xq).float().cpu()
            if net_fp is not None:
                out = {"fp": f_fp.float().cpu(), **out}
            for p, f in out.items():
                assert f.shape == (1, spec.feat_dim), (p, tuple(f.shape))
                if not torch.isfinite(f).all():
                    n_bad += 1
                    print(f"[quant] WARNING non-finite {p} features on {name[0]}")
                feats[p].append(f[0].numpy())
            if net_fp is not None:
                for t in tags:
                    cos_sum[t] += float(torch.nn.functional.cosine_similarity(out["fp"],
                                                                              out[t]))
            done.append(name[0])
            if i % args.save_every == 0 or i == len(todo):
                _save(partial, done, feats)
            if i % 50 == 0 or i == len(todo):
                cos = "".join(f"  mean cos(fp, {t}) so far {cos_sum[t] / i:.4f}"
                              for t in tags) if net_fp is not None else ""
                print(f"[quant] {len(done)}/{len(names)}  {(time.time() - t1) / i:.2f} s/scan"
                      + cos, flush=True)

    if [n for n in names if n not in set(done)]:
        raise SystemExit("[quant] scans missing at the end; partial file kept")
    order = {n: k for k, n in enumerate(done)}
    _save(final, names, {p: [rows[order[n]] for n in names] for p, rows in feats.items()})
    if os.path.exists(partial):
        os.remove(partial)
    prov = {
        "model": spec.name, "feat_dim": spec.feat_dim, "precisions": variants,
        "quant_spec": q.to_dict(), "quant_specs": {t: s.to_dict() for t, s in qs.items()},
        "exempt": list(exempt), "exempt_layers": held,
        "exempt_bits": EXEMPT_BITS, "bn": "published running statistics, not folded",
        "calibration": {"file": cpath, "n_scans": calib.n_batches,
                        "rule": lists.get("calib_rule")},
        "n_val": len(val), "n_test": len(test),
        "weights": spec.checkpoint, "weights_sha256": sha256(spec.checkpoint),
        "source": spec.source, "features": spec.features,
        "preprocessing": spec.preprocessing,
        "precision": "fp32, no autocast, TF32 off (fake-quant in fp32)",
        "non_finite_rows": n_bad,
        "devices": {**({"fp": str(dev_fp)} if net_fp is not None else {}),
                    **{t: str(dev_q) for t in tags}},
        "torch": torch.__version__, "python": sys.version.split()[0],
        "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "wall_s": round(time.time() - t0, 1),
    }
    json.dump(prov, open(os.path.join(fdir, f"{stem}.json"), "w"), indent=1)
    print(f"[quant] wrote {final} ({len(val)} val + {len(test)} test x {spec.feat_dim}, "
          f"{', '.join(variants)})")


# ── step 3: probes ─────────────────────────────────────────────────────────

def feature_files(out, model):
    """Finished feature files of `model`: <model>.npz and <model>.<tags>.npz."""
    import glob
    fdir = os.path.join(qdir(out), "features")
    fs = glob.glob(os.path.join(fdir, f"{model}.npz")) + \
        glob.glob(os.path.join(fdir, f"{model}.*.npz"))
    return sorted(f for f in fs
                  if not f.endswith((".partial.npz", ".calib.npz", ".tmp.npz")))


def _prec_order(p):
    """fp first, then by weight bits and activation bits, highest first."""
    if p == "fp":
        return (0, 0, 0)
    from rsqr.ptq import parse_bits
    w, a = parse_bits(p)
    return (1, -w, -a)


def _one(Xv, yv, Xt, yt, fold_sets):
    from threadpoolctl import threadpool_limits
    from rsqr_eval.probing import val_fit_auc
    with threadpool_limits(1):
        try:
            r, _ = val_fit_auc(Xv, yv, Xt, yt, fold_sets)
            return r["auc"], r["cv_auc"], r["best_C"], ""
        except ValueError as e:
            return float("nan"), float("nan"), float("nan"), str(e)


def probe(out, labels_csv=None, n_folds=5, repeats=5, jobs=1):
    import pandas as pd
    from joblib import Parallel, delayed
    from rsqr_eval import labels as L
    from rsqr_eval.probing import folds_for

    lists = json.load(open(os.path.join(qdir(out), "scans.json")))
    val, test = lists["val"], lists["test"]
    nv = len(val)
    cells = []
    for m in MODELS:
        files = feature_files(out, m)
        if not files:
            print(f"[quant] no finished features for {m}; skipped")
            continue
        seen = {}
        for f in files:
            z = np.load(f)
            if list(z["names"]) != val + test:
                raise SystemExit(f"[quant] {f}: scan order differs from scans.json")
            for k in z.files:
                if not k.startswith("X_"):
                    continue
                p = k[2:]
                if p in seen:
                    raise SystemExit(f"[quant] {m} {p} is in both {seen[p]} and {f}")
                seen[p] = f
                X = z[k].astype(np.float64)
                if not np.isfinite(X).all():
                    raise SystemExit(f"[quant] {f}:{k} has non-finite features")
                cells.append((m, p, X[:nv], X[nv:]))
        print(f"[quant] {m}: {', '.join(seen)} from {', '.join(map(os.path.basename, files))}")
    cells.sort(key=lambda c: (MODELS.index(c[0]), _prec_order(c[1])))
    if not cells:
        raise SystemExit("[quant] no finished feature files")

    admitted = L.resolve_conditions(os.path.join(out, "conditions.json"))
    Yv, conds = L.load(val, labels_csv)
    Yt, conds_t = L.load(test, labels_csv)
    assert conds == conds_t
    tasks, meta = [], []
    for ci, c in enumerate(admitted):
        k = conds.index(c)
        mv, mt = Yv[:, k] != L.MISSING, Yt[:, k] != L.MISSING
        yv, yt = Yv[mv, k].astype(int), Yt[mt, k].astype(int)
        folds = folds_for(yv, n_folds, repeats, SEED + 1000 * ci)   # shared by all cells
        for m, p, Xv, Xt in cells:
            tasks.append(delayed(_one)(Xv[mv], yv, Xt[mt], yt, folds))
            meta.append({"model": m, "precision": p, "condition": c,
                         "n_pos_val": int(yv.sum()), "n_neg_val": int((1 - yv).sum()),
                         "n_pos_test": int(yt.sum()), "n_neg_test": int((1 - yt).sum())})
    print(f"[quant] {len(cells)} cells x {len(admitted)} conditions = {len(tasks)} probes; "
          f"C by {n_folds}-fold x {repeats} CV on val, fit on val, scored on test; "
          f"{jobs} jobs", flush=True)
    res = Parallel(n_jobs=jobs, verbose=5)(tasks)
    df = pd.DataFrame(meta)
    df["auroc"], df["cv_auc"], df["best_C"], df["error"] = zip(*res)
    df.to_csv(os.path.join(qdir(out), "probe_results.csv"), index=False)
    return report(out, df)


def report(out, df):
    import pandas as pd
    from bbc.probe import _md
    wide = df.pivot_table(index="condition", columns=["model", "precision"], values="auroc",
                          sort=False)
    models = [m for m in MODELS if m in wide.columns.get_level_values(0)]
    precs = {m: sorted(wide[m].columns, key=_prec_order) for m in models}
    rows = []
    for m in models:
        if "fp" not in precs[m]:
            continue
        for p in precs[m]:
            if p == "fp":
                continue
            d = wide[(m, p)] - wide[(m, "fp")]
            rows.append({"model": m, "precision": p, "fp": wide[(m, "fp")].mean(),
                         "quantized": wide[(m, p)].mean(), "quantized - fp": d.mean(),
                         "worst condition": d.idxmin(), "worst drop": d.min(),
                         "n_conditions": int(d.notna().sum())})
    summ = pd.DataFrame(rows)
    per = wide.copy()
    per.columns = [f"{m}:{p}" for m, p in per.columns]
    cols = []
    for m in models:
        for p in precs[m]:
            cols.append(f"{m}:{p}")
            if p != "fp" and "fp" in precs[m]:
                per[f"{m}:{p}-fp"] = per[f"{m}:{p}"] - per[f"{m}:fp"]
                cols.append(f"{m}:{p}-fp")
    per = per[cols]
    with open(os.path.join(qdir(out), "summary.md"), "w") as fh:
        fh.write("## Published weights, FP vs quantized: test AUROC, mean over conditions\n\n")
        fh.write(_md(summ) + "\n\n## Per condition\n\n")
        fh.write(_md(per.reset_index()) + "\n")
        errs = df[df.error != ""]
        if len(errs):
            fh.write("\n## Probes that could not be fit\n\n")
            fh.write(_md(errs[["model", "precision", "condition", "error"]]) + "\n")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("scans")
    s.add_argument("--out", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--out", required=True)
    e.add_argument("--model", required=True, choices=MODELS)
    e.add_argument("--bits", default=",".join(DEFAULT_BITS),
                   help="comma list of quantized settings, e.g. w3a3,w2a4 (default w4a4)")
    e.add_argument("--skip-fp", action="store_true",
                   help="quantized features only (FP comes from the default run)")
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--prefetch", type=int, default=2)
    e.add_argument("--save-every", type=int, default=100)
    e.add_argument("--max-scans", type=int, default=-1,
                   help="smoke: first N val, N test and N calibration scans")
    e.add_argument("--allow-cpu", action="store_true")
    p = sub.add_parser("probe")
    p.add_argument("--out", required=True)
    p.add_argument("--labels", default=None)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--jobs", type=int,
                   default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = ap.parse_args(argv)
    if a.step == "scans":
        make_scans(a.out)
    elif a.step == "extract":
        extract(a)
    else:
        probe(a.out, a.labels, a.folds, a.repeats, a.jobs)


if __name__ == "__main__":
    main()

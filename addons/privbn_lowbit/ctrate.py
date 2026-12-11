"""Merlin-trained models on CT-RATE (chest CT from another site): features and probes.

The question: how do the Merlin models do on scans from another source? Nothing is
adapted to CT-RATE: Merlin's own preprocessing, the published BN statistics. The probe is
refit on CT-RATE (METHOD §5 with the fit set in place of val and the scoring set in place
of test); probes fit on Merlin are not transferred. METHOD §6 "CT-RATE" has the data rule.

Scans: `scripts/ctrate/manifest.csv`, one soft-tissue volume per patient: fit = its 5,000
official-train patients, score = its 1,203 official-valid patients. Files under
`rsqr_eval.data.paths.ctrate()` (data/ctrate). Scan names are the volume names without
`.nii.gz` (e.g. `valid_1_a_2`).

Steps, from addons/privbn_lowbit with the PYTHONPATH of submit_ctrate.sh:

    python -m ctrate scans   --out <out>                    # CPU, once: lists + conditions
    python -m ctrate extract --out <out> --model teacher    # 1 GPU: fp features
    python -m ctrate probe   --out <out>                    # CPU: probes + summary.md

Models:
- `teacher`: the published Merlin (privbn_lowbit.load), at fp, published BN statistics.
- `noupdate`, `main3`: two Merlin-trained private-BN checkpoints, at w8a8, w4a4 and w2a4
  (QUANT_CELLS; no fp). `noupdate` is the published teacher run through the sampled
  student's training without weight updates (runs/privbn_lowbit_teacher_noupdate), `main3`
  the sampled student after 3 passes (runs/privbn_lowbit_main3). Each runs exactly as in its
  Merlin evaluation (`privbn_lowbit extract --ranges observers`): weights quantized per
  channel with the MSE clip (stem at 8 bit), activation ranges from the checkpoint's
  training observers (frozen), the cell's private BN statistics. All of it was fixed on
  Merlin; nothing is estimated on CT-RATE. The checkpoint must be the one that Merlin
  evaluation used (sha256 against its features/student.json), with the same quantizer specs.

--eval-dir D puts features, probe_results.csv and summary.md under <out>/D (the lists stay
in <out>), so a second evaluation does not touch the first: the quantized models go to
<out>/quant. --smoke on extract: the first 8 fit and 8 score scans into <out>/smoke/[D]
(plumbing only; probe has no smoke).
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

import privbn_lowbit as pbl

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "scripts" / "ctrate" / "manifest.csv"
LABEL_FILES = {"train": "dataset/multi_abnormality_labels/train_predicted_labels.csv",
               "valid": "dataset/multi_abnormality_labels/valid_predicted_labels.csv"}
SPLIT_OF = {"fit": "train", "score": "valid"}   # our set -> CT-RATE's official split
MODELS = ("teacher", "noupdate", "main3")
QUANT_CELLS = ((8, 8), (4, 4), (2, 4))         # the quantized models' cells (no fp)
# Merlin-trained checkpoints: run folder (train/checkpoint_best.pt) and its Merlin
# evaluation with the training observer ranges (features/student.json, probe_results.csv).
SOURCES = {"noupdate": ("runs/privbn_lowbit_teacher_noupdate", "eval_qw_obs_ranges"),
           "main3": ("runs/privbn_lowbit_main3", "eval_qw")}
LABEL = {"teacher": "published Merlin", "noupdate": "no-update teacher",
         "main3": "main3 student"}
COMPARE = ("main3", "noupdate")                # report: first minus second, per cell
MIN_POS = MIN_NEG = 50
SMOKE_N = 8


def _data_root() -> Path:
    from rsqr_eval.data import paths
    return paths.ctrate()


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_manifest(manifest=MANIFEST):
    """{'fit': [row, ...], 'score': [...]} in manifest order; row: name, path, bytes, ..."""
    rows = list(csv.DictReader(open(manifest)))
    out = {"fit": [], "score": []}
    inv = {v: k for k, v in SPLIT_OF.items()}
    for r in rows:
        if r["split"] not in inv:
            raise SystemExit(f"[ctrate] {manifest}: unknown split {r['split']!r}")
        r["name"] = r["volume"].removesuffix(".nii.gz")
        out[inv[r["split"]]].append(r)
    return out


def read_labels(root: Path):
    """name -> {condition: 0/1}, conditions in the files' column order (both files must
    have the same columns)."""
    labels, conds = {}, None
    for split, f in LABEL_FILES.items():
        with open(root / f) as fh:
            rd = csv.DictReader(fh)
            c = [k for k in rd.fieldnames if k != "VolumeName"]
            if conds is None:
                conds = c
            elif c != conds:
                raise SystemExit(f"[ctrate] {f}: columns differ from the other label file")
            for r in rd:
                labels[r["VolumeName"].removesuffix(".nii.gz")] = {k: int(r[k]) for k in c}
    return labels, conds


def label_matrix(names, labels, conds):
    """[n, n_conditions] int array; every value 0 or 1 (CT-RATE has no 'not determinable')."""
    missing = [n for n in names if n not in labels]
    if missing:
        raise SystemExit(f"[ctrate] {len(missing)} scans have no label row, e.g. {missing[:3]}")
    Y = np.array([[labels[n][c] for c in conds] for n in names], dtype=int)
    if not np.isin(Y, (0, 1)).all():
        raise SystemExit("[ctrate] labels other than 0/1")
    return Y


def make_scans(out, manifest=MANIFEST, root=None):
    """Fix scans.json (fit/score lists) and conditions.json once, from the manifest and the
    label counts. Every volume must be on disk at the manifest's size."""
    out, root = Path(out), Path(root or _data_root())
    for f in ("scans.json", "conditions.json"):
        if (out / f).exists():
            raise SystemExit(f"[ctrate] {out / f} exists; the lists are fixed once. Remove it "
                             f"deliberately to redo.")
    man = read_manifest(manifest)
    bad = [r["path"] for s in man.values() for r in s
           if not (root / r["path"]).is_file() or (root / r["path"]).stat().st_size != int(r["bytes"])]
    if bad:
        raise SystemExit(f"[ctrate] {len(bad)} volumes missing or of the wrong size under "
                         f"{root}, e.g. {bad[:3]}")
    labels, conds = read_labels(root)
    lists = {s: [r["name"] for r in rows] for s, rows in man.items()}
    pats = {s: {r["patient"] for r in rows} for s, rows in man.items()}
    if len(pats["fit"]) != len(lists["fit"]) or len(pats["score"]) != len(lists["score"]):
        raise SystemExit("[ctrate] more than one volume per patient")
    if pats["fit"] & pats["score"]:
        raise SystemExit("[ctrate] a patient is in both sets")
    counts, admitted = {}, []
    for s in ("fit", "score"):
        Y = label_matrix(lists[s], labels, conds)
        counts[s] = [{"condition": c, "n_pos": int(Y[:, j].sum()),
                      "n_neg": int((1 - Y[:, j]).sum())} for j, c in enumerate(conds)]
    for j, c in enumerate(conds):
        if all(counts[s][j]["n_pos"] >= MIN_POS and counts[s][j]["n_neg"] >= MIN_NEG
               for s in ("fit", "score")):
            admitted.append(c)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**lists, "manifest": str(manifest), "manifest_sha256": _sha256(manifest),
               "rule": "scripts/ctrate/manifest.csv: fit = its train rows (5,000 patients), "
                       "score = its valid rows (all eligible official-valid patients); one "
                       "volume per patient; METHOD §6 'CT-RATE'"},
              open(out / "scans.json", "w"), indent=1)
    json.dump({"rule": f"n_pos >= {MIN_POS} and n_neg >= {MIN_NEG} on the fit set AND on the "
                       f"score set",
               "admitted": admitted, "counts_fit": counts["fit"],
               "counts_score": counts["score"]},
              open(out / "conditions.json", "w"), indent=1)
    print(f"[ctrate] fit {len(lists['fit'])}, score {len(lists['score'])}; {len(admitted)} of "
          f"{len(conds)} conditions admitted -> {out}")


def _root(args) -> Path:
    """Where features, probe_results.csv and summary.md go: <out>[/smoke][/<eval-dir>]."""
    return (Path(args.out) / ("smoke" if getattr(args, "smoke", False) else "")
            / (getattr(args, "eval_dir", None) or ""))


def _lists(args):
    lists = json.load(open(Path(args.out) / "scans.json"))
    if _sha256(lists["manifest"]) != lists["manifest_sha256"]:
        raise SystemExit(f"[ctrate] {lists['manifest']} changed since scans.json was written")
    if getattr(args, "smoke", False):
        lists = {**lists, "fit": lists["fit"][:SMOKE_N], "score": lists["score"][:SMOKE_N]}
    return lists


def _paths(names, manifest):
    """Scan name -> volume path under the data root, from `manifest` (scans.json's)."""
    root = _data_root()
    p = {r["name"]: str(root / r["path"]) for s in read_manifest(manifest).values() for r in s}
    return {n: p[n] for n in names}


def _loader(names, manifest, args, batch_size):
    from torch.utils.data import DataLoader
    from bbc import models
    from bbc.extract import _Scans
    from rsqr.fit import LOADER_TIMEOUT
    return DataLoader(_Scans(names, _paths(names, manifest), models.get(pbl.BACKBONE).preprocess),
                      batch_size=batch_size, shuffle=False, num_workers=args.workers,
                      prefetch_factor=args.prefetch if args.workers else None,
                      timeout=LOADER_TIMEOUT if args.workers else 0)


def _source(m):
    """(run folder, checkpoint path, its Merlin evaluation's features/student.json) of a
    quantized model."""
    run, ev = SOURCES[m]
    run = REPO / run
    return run, run / "train" / "checkpoint_best.pt", run / ev / "features" / "student.json"


def quant_specs(percentile):
    """The cells' quantizer specs, as privbn_lowbit's `extract --ranges observers` builds
    them: weights per channel with the MSE clip, activations from the observers."""
    from rsqr.ptq import QuantSpec
    return {c: QuantSpec(w_bits=c[0], a_bits=c[1], w_policy=pbl.W_POLICY,
                         a_policy="percentile", a_percentile=float(percentile))
            for c in QUANT_CELLS}


def check_source(m, ck_sha, specs, ref):
    """The checkpoint is the one the Merlin evaluation `ref` (its features/student.json)
    used, that evaluation ran on the training observers, and the specs are its specs."""
    if ck_sha != ref["student_sha256"]:
        raise SystemExit(f"[ctrate] {m}: checkpoint sha256 {ck_sha[:12]} is not the one its "
                         f"Merlin evaluation used ({ref['student_sha256'][:12]})")
    if not str(ref.get("activation_ranges", "")).startswith("observers"):
        raise SystemExit(f"[ctrate] {m}: its Merlin evaluation did not use the training "
                         f"observers")
    for c, s in specs.items():
        if s.to_dict() != ref["quant_specs"][pbl.key(c)]:
            raise SystemExit(f"[ctrate] {m} {pbl.key(c)}: spec {s.to_dict()} differs from the "
                             f"Merlin evaluation's {ref['quant_specs'][pbl.key(c)]}")


def _obs_state(obs):
    return {k: (o.lo, o.hi) for k, o in obs.items()}         # as privbn_lowbit.bnstats


def extract(args):
    """Features of `args.model` on fit then score scans -> <root>/features/<model>.npz
    (names, X_<cell>) and <model>.json (provenance). teacher: fp. noupdate / main3: each
    of QUANT_CELLS (module docstring). Resumes from <model>.partial.npz."""
    from bbc import models
    from bbc.extract import _save, sha256
    from rsqr.ptq import quantized_forward
    root = _root(args)
    lists = _lists(args)
    dev = pbl._device(args)
    m = args.model
    names = lists["fit"] + lists["score"]
    fdir = root / "features"
    fdir.mkdir(parents=True, exist_ok=True)
    final, partial = fdir / f"{m}.npz", fdir / f"{m}.partial.npz"
    if final.exists():
        print(f"[ctrate] {final} exists; nothing to do")
        return
    batch = args.batch or pbl.EVAL_BATCH
    spec = models.get(pbl.BACKBONE)
    if m == "teacher":
        net = pbl.load("teacher", root, dev)
        cols, obs = ["fp"], None

        def forward(x):
            return {"fp": net(x)}

        prov = {"bn": pbl.BN_EVAL["teacher"], "weights": spec.checkpoint,
                "weights_sha256": sha256(spec.checkpoint)}
        what = "fp"
    else:
        run, ck, ref_f = _source(m)
        ref = json.load(open(ref_f))
        ck_sha = sha256(ck)
        net = pbl.load("student", run, dev)
        obs, obs_info = pbl._observer_ranges(net, ck)
        specs = quant_specs(obs_info["percentile"])
        check_source(m, ck_sha, specs, ref)
        obs0 = _obs_state(obs)
        cols, wcache = [pbl.key(c) for c in QUANT_CELLS], {}

        def forward(x):
            out = {}
            for c in QUANT_CELLS:
                pbl.pbn.Cell.now = c
                try:
                    with quantized_forward([net], specs[c], None, observers=obs,
                                           weight_range_cache=wcache, exempt=pbl.EXEMPT,
                                           exempt_bits=pbl.EXEMPT_BITS):
                        out[pbl.key(c)] = net(x)
                finally:
                    pbl.pbn.Cell.now = None
            return out

        prov = {"source_run": str(run), "checkpoint": str(ck), "checkpoint_sha256": ck_sha,
                "merlin_eval": str(ref_f.parent.parent),
                "quant_specs": {pbl.key(c): s.to_dict() for c, s in specs.items()},
                "exempt": list(pbl.EXEMPT), "exempt_bits": pbl.EXEMPT_BITS,
                "bn": "each cell's private statistics from Merlin training, unchanged",
                "activation_ranges": "the checkpoint's training observers (EMA of the "
                                     "two-sided percentile), frozen, the same for every cell; "
                                     "no calibration, no clip selection",
                "observers": obs_info, "weights": spec.checkpoint,
                "weights_sha256": sha256(spec.checkpoint)}
        what = f"cells {cols}, {obs_info['summary']}"
    done, feats = [], {p: [] for p in cols}
    if partial.exists():
        z = np.load(partial)
        done, feats = list(z["names"]), {p: list(z[f"X_{p}"]) for p in cols}
        print(f"[ctrate] resuming: {len(done)} scans already in {partial}")
    todo = [n for n in names if n not in set(done)]
    print(f"[ctrate] {pbl.BACKBONE} {m} {what}: {len(todo)} of {len(names)} scans, batch "
          f"{batch}, {args.workers} workers", flush=True)
    n_bad, t0, k = 0, time.time(), 0
    with torch.no_grad():
        for x, ns in _loader(todo, lists["manifest"], args, batch):
            out = forward(x.to(dev, non_blocking=True))
            for p, f in out.items():
                f = f.float().cpu()
                if not torch.isfinite(f).all():
                    n_bad += 1
                    print(f"[ctrate] WARNING non-finite {p} features in {list(ns)}")
                feats[p].extend(f.numpy())
            done.extend(ns)
            k_prev, k = k, k + len(ns)
            if k // 200 > k_prev // 200 or k == len(todo):
                _save(str(partial), done, feats)
                print(f"[ctrate] {len(done)}/{len(names)}  {(time.time() - t0) / k:.3f} s/scan",
                      flush=True)
    if [n for n in names if n not in set(done)]:
        raise SystemExit("[ctrate] scans missing at the end; partial file kept")
    if obs is not None and _obs_state(obs) != obs0:
        raise RuntimeError("[ctrate] the observer ranges changed during extraction")
    order = {n: i for i, n in enumerate(done)}
    _save(str(final), names, {p: [rows[order[n]] for n in names] for p, rows in feats.items()})
    spread = {p: float(np.std(np.stack(rows), axis=0).mean()) for p, rows in feats.items()}
    if partial.exists():
        partial.unlink()
    json.dump({
        "dataset": "CT-RATE", "backbone": pbl.BACKBONE, "model": m, "cells": cols,
        "n_fit": len(lists["fit"]), "n_score": len(lists["score"]),
        "manifest_sha256": lists["manifest_sha256"],
        "preprocessing": f"{pbl.BACKBONE}'s own (bbc.models.{pbl.BACKBONE}.preprocess), unchanged",
        **prov,
        "precision": "fp32, no autocast, TF32 off" + (" (fake-quant in fp32)" if obs else ""),
        "batch": batch, "non_finite_batches": n_bad,
        "feature_spread": spread if obs is not None else spread["fp"],
        "torch": torch.__version__, "python": sys.version.split()[0], "host": platform.node(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"), "wall_s": round(time.time() - t0, 1),
    }, open(fdir / f"{m}.json", "w"), indent=1)
    print("[ctrate] feature spread (std over scans, mean over dims): " +
          " ".join(f"{p} {v:.3g}" for p, v in spread.items()) + f"; wrote {final}", flush=True)


def probe(args):
    """METHOD §5's probe: C by stratified 5-fold x 5-repeat CV on the fit set, refit on all of
    it, scored once on the score set; folds seeded per condition (privbn_lowbit's SEED +
    1000 x condition index), shared by every (model, cell)."""
    import pandas as pd
    from joblib import Parallel, delayed
    from rsqr_eval.probing import folds_for
    root = _root(args)
    lists = _lists(args)
    fit, score = lists["fit"], lists["score"]
    nf = len(fit)
    sets = []
    for m in MODELS:
        f = root / "features" / f"{m}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if list(z["names"]) != fit + score:
            raise SystemExit(f"[ctrate] {f}: scan order differs from scans.json")
        for k in [c[2:] for c in z.files if c.startswith("X_")]:
            X = z[f"X_{k}"].astype(np.float64)
            if not np.isfinite(X).all():
                raise SystemExit(f"[ctrate] {m} {k}: non-finite features")
            sets.append((m, k, X[:nf], X[nf:]))
    if not sets:
        raise SystemExit(f"[ctrate] no features under {root / 'features'}")
    admitted = json.load(open(Path(args.out) / "conditions.json"))["admitted"]
    labels, conds = read_labels(_data_root())
    Yf, Ys = label_matrix(fit, labels, conds), label_matrix(score, labels, conds)
    tasks, meta = [], []
    for ci, c in enumerate(admitted):
        j = conds.index(c)
        yf, ys = Yf[:, j], Ys[:, j]
        folds = folds_for(yf, pbl.PROBE_FOLDS, pbl.PROBE_REPEATS, pbl.SEED + 1000 * ci)
        for m, k, Xf, Xs in sets:
            tasks.append(delayed(pbl._probe_one)(Xf, yf, Xs, ys, folds))
            meta.append({"model": m, "cell": k, "condition": c,
                         "n_pos_fit": int(yf.sum()), "n_neg_fit": int((1 - yf).sum()),
                         "n_pos_score": int(ys.sum()), "n_neg_score": int((1 - ys).sum())})
    print(f"[ctrate] {len(sets)} feature sets x {len(admitted)} conditions = {len(tasks)} "
          f"probes; C by {pbl.PROBE_FOLDS}-fold x {pbl.PROBE_REPEATS} CV on the fit set, fit "
          f"on it, scored on the score set; {args.jobs} jobs", flush=True)
    res = Parallel(n_jobs=args.jobs, verbose=5)(tasks)
    df = pd.DataFrame(meta)
    df["auroc"], df["cv_auc"], df["best_C"], df["error"] = zip(*res)
    df.to_csv(root / "probe_results.csv", index=False)
    report(args)


def merlin_reference(m):
    """{cell: mean test AUROC on Merlin} of a quantized model, from its Merlin evaluation
    (the model is 'student' there; mean over that run's admitted Merlin conditions), and
    the number of conditions; ({}, 0) when that file is missing."""
    import pandas as pd
    run, ev = SOURCES[m]
    f = REPO / run / ev / "probe_results.csv"
    if not f.exists():
        return {}, 0
    r = pd.read_csv(f)
    r = r[r.model == "student"]
    return r.groupby("cell").auroc.mean().to_dict(), r.condition.nunique()


def _describe(models):
    """One plain sentence per model present."""
    out = []
    if "teacher" in models:
        out.append("published Merlin: fp, the published BN statistics.")
    if any(m in SOURCES for m in models):
        out.append(
            "no-update teacher (published Merlin weights run through the sampled student's "
            "training without weight updates, so it holds private BN statistics and observer "
            "ranges; runs/privbn_lowbit_teacher_noupdate) and main3 student (the sampled "
            "student after 3 passes over Merlin train; runs/privbn_lowbit_main3): each cell "
            "runs exactly as in the Merlin evaluation, weights quantized per channel with the "
            "MSE clip (stem at 8 bit), activation ranges from the checkpoint's training "
            "observers (frozen), the cell's private BN statistics. All fixed on Merlin; "
            "nothing estimated on CT-RATE.")
    return out


def report(args):
    """summary.md: AUROC per (model, cell, condition), the mean over conditions, for the
    quantized models their Merlin means beside, and COMPARE[0] minus COMPARE[1] per cell."""
    import pandas as pd
    root = _root(args)
    r = pd.read_csv(root / "probe_results.csv")
    sets = list(dict.fromkeys(zip(r.model, r.cell)))
    models = list(dict.fromkeys(r.model))
    lists = _lists(args)
    nc = r.condition.nunique()
    L = ["# Merlin models on CT-RATE (probe refit on CT-RATE)", "",
         f"Probe fit on {len(lists['fit'])} CT-RATE official-train patients, scored on "
         f"{len(lists['score'])} official-valid patients; one soft-tissue volume per patient "
         f"(manifest sha256 {lists['manifest_sha256'][:12]}). Merlin's own preprocessing, "
         f"unchanged. C by 5-fold x 5-repeat CV on the fit set.", "", "Models:", ""]
    L += [f"- {t}" for t in _describe(models)]
    L += ["", f"## Score-set AUROC, mean over {nc} conditions", "",
          "| model | cell | mean AUROC |", "|---|---|---|"]
    for m, k in sets:
        L.append(f"| {LABEL.get(m, m)} | {k} | {r[(r.model == m) & (r.cell == k)].auroc.mean():.3f} |")
    qm = [m for m in models if m in SOURCES]
    if qm:
        cells = [k for k in dict.fromkeys(r[r.model.isin(qm)].cell)]
        L += ["", "Beside the Merlin evaluation of the same checkpoints (Merlin official test, "
              "mean over Merlin's admitted conditions; different conditions and labels, so "
              "the two columns are not the same task):", "",
              "| model | " + " | ".join(f"CT-RATE {k} | Merlin {k}" for k in cells) + " |",
              "|---|" + "---|---|" * len(cells)]
        for m in qm:
            ref, n_ref = merlin_reference(m)
            ct = {k: r[(r.model == m) & (r.cell == k)].auroc.mean() for k in cells}
            L.append(f"| {LABEL[m]} ({nc} / {n_ref} conditions) | " +
                     " | ".join(f"{pbl._f(ct[k])} | {pbl._f(ref.get(k))}" for k in cells) + " |")
    a_, b_ = COMPARE
    pair = a_ in models and b_ in models
    if pair:
        cells = [k for m, k in sets if m == a_ and (b_, k) in sets]
        L += ["", f"{LABEL[a_]} minus {LABEL[b_]} at the same cell: mean over conditions, and "
              f"in how many conditions the first is higher.", "",
              "| cell | mean difference | higher |", "|---|---|---|"]
        for k in cells:
            x = r[(r.model == a_) & (r.cell == k)].set_index("condition").auroc
            y = r[(r.model == b_) & (r.cell == k)].set_index("condition").auroc
            d = (x - y.reindex(x.index)).dropna()
            L.append(f"| {k} | {d.mean():+.3f} | {int((d > 0).sum())}/{len(d)} |")
    L += ["", "Per condition (positives / negatives on the fit and score sets"
          + (f"; Δ = {LABEL[a_]} − {LABEL[b_]}" if pair else "")
          + "; CV AUROC on the fit set at the chosen C):", ""]
    dcols = [k for m, k in sets if pair and m == a_ and (b_, k) in sets]
    L += ["| condition | fit | score | " + " | ".join(f"{LABEL.get(m, m)} {k}" for m, k in sets)
          + "".join(f" | Δ {k}" for k in dcols) + " | "
          + " | ".join(f"CV {LABEL.get(m, m)} {k}" for m, k in sets) + " |",
          "|---|---|---|" + "---|" * (2 * len(sets) + len(dcols))]
    for c, g in r.groupby("condition", sort=False):
        row = g.iloc[0]
        a = {(x.model, x.cell): x for x in g.itertuples()}
        L.append(f"| {c} | {row.n_pos_fit} / {row.n_neg_fit} | {row.n_pos_score} / "
                 f"{row.n_neg_score} | " +
                 " | ".join(pbl._f(a[s].auroc) if s in a else "–" for s in sets) +
                 "".join(f" | {a[(a_, k)].auroc - a[(b_, k)].auroc:+.3f}" for k in dcols) +
                 " | " + " | ".join(pbl._f(a[s].cv_auc) if s in a else "–" for s in sets) + " |")
    errs = r[r.error.fillna("") != ""]
    if len(errs):
        L += ["", "Probes that could not be fit:", ""] + [
            f"- {e.model} {e.cell} {e.condition}: {e.error}" for e in errs.itertuples()]
    L.append("")
    (root / "summary.md").write_text("\n".join(L))
    print(f"[ctrate] -> {root / 'summary.md'}")


def main(argv=None):
    pbl.pbn.quiet()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("scans", "extract", "probe", "report"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
        if name != "scans":
            s.add_argument("--eval-dir", default=None,
                           help="features, probes and summary under <out>/<eval-dir>")
        if name == "extract":
            s.add_argument("--model", required=True, choices=MODELS)
            s.add_argument("--workers", type=int, default=24)
            s.add_argument("--prefetch", type=int, default=2)
            s.add_argument("--batch", type=int, default=None, help="default: Merlin's 4")
            s.add_argument("--allow-cpu", action="store_true")
            s.add_argument("--smoke", action="store_true")
        if name == "probe":
            s.add_argument("--jobs", type=int, default=int(
                os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1)))
    a = ap.parse_args(argv)
    pbl.configure("merlin")
    pbl.configure_setup("main")
    if a.step == "scans":
        make_scans(a.out)
    else:
        {"extract": extract, "probe": probe, "report": report}[a.step](a)


if __name__ == "__main__":
    main()

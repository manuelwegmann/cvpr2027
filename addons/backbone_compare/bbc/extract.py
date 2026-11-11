"""Step 2: frozen features, full precision, for one backbone: pretrained + random init.

    python -m bbc.extract --model merlin --out runs/backbone_compare [--workers 12]

Every scan in scans.json goes through the backbone's own preprocessing once, and the
pretrained network and its randomly initialized copies (`--random-seeds`, default one
seed) all see that same tensor in the same pass, so the two rows of a backbone differ by
weights only.

Forward only: eval mode, torch.inference_mode(), batch size 1, no gradients.

Several GPUs: if the job has more than one, the variants are spread over them round-robin
(pretrained on cuda:0, random_s0 on cuda:1, ...) and run concurrently on each scan, since
kernel launches are asynchronous. Same arithmetic, roughly 1/k the GPU time.

Precision: float32 weights and activations, no autocast, TF32 off for matmul and cuDNN.
This is the "full precision" of the comparison, and it is what the main pipeline's fp
cell uses (rsqr_eval.extract runs no autocast).

Output, in <out>/features/:
    <model>.npz   names [N], and one [N, D] float32 matrix per variant: X_pretrained,
                  X_random_s0, ...
    <model>.json  provenance: weights file + sha256 + source, preprocessing, feature
                  definition, seeds, device, versions, timings, non-finite count

Smoke runs (--max-scans N) write to <out>/features_smoke/ instead, which bbc.probe ignores.

Resumable: progress is saved every --save-every scans to <model>.partial.npz (atomic
replace); a rerun picks up from the scans already done. A finished <model>.npz is never
overwritten.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from bbc import models


def _nullctx():
    import contextlib
    return contextlib.nullcontext()


class _Scans(Dataset):
    def __init__(self, names, paths, preprocess):
        self.names, self.paths, self.preprocess = names, paths, preprocess

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        return self.preprocess(self.paths[self.names[i]]), self.names[i]


def sha256(path, chunk=1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def _save(path, names, feats):
    tmp = path + ".tmp.npz"
    np.savez(tmp, names=np.array(names), **{f"X_{v}": np.stack(rows) if rows else
                                            np.zeros((0, 0), np.float32)
                                            for v, rows in feats.items()})
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, choices=models.NAMES)
    ap.add_argument("--out", required=True, help="dir holding scans.json (from bbc.scans)")
    ap.add_argument("--random-seeds", default="0",
                    help="comma list of seeds for the random-init copies ('' for none)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--prefetch", type=int, default=2,
                    help="preprocessed scans queued per worker (DataLoader prefetch_factor)")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-scans", type=int, default=-1, help="smoke runs only")
    ap.add_argument("--allow-cpu", action="store_true")
    args = ap.parse_args(argv)

    from rsqr.fit import LOADER_TIMEOUT
    from rsqr_eval.data import merlin_index
    from rsqr_eval.extract import randomize

    spec = models.get(args.model)
    # A smoke run (--max-scans) writes beside, never into, the real features: a truncated
    # <model>.npz there would make the full run skip that model.
    fdir = os.path.join(args.out, "features_smoke" if args.max_scans > 0 else "features")
    os.makedirs(fdir, exist_ok=True)
    final = os.path.join(fdir, f"{spec.name}.npz")
    partial = os.path.join(fdir, f"{spec.name}.partial.npz")
    if os.path.exists(final):
        print(f"[extract] {final} exists; nothing to do")
        return

    names = json.load(open(os.path.join(args.out, "scans.json")))["names"]
    if args.max_scans > 0:
        names = names[:args.max_scans]
    index = merlin_index.build()
    paths = dict(zip(index.names, (s[0] for s in index.samples)))
    missing = [n for n in names if n not in paths]
    if missing:
        raise SystemExit(f"[extract] {len(missing)} scans of scans.json are not in the scan "
                         f"index, e.g. {missing[:3]}")

    seeds = [int(s) for s in args.random_seeds.split(",") if s.strip()]
    variants = ["pretrained"] + [f"random_s{s}" for s in seeds]

    done, feats = [], {v: [] for v in variants}
    if os.path.exists(partial):
        z = np.load(partial)
        if sorted(k[2:] for k in z.files if k.startswith("X_")) != sorted(variants):
            raise SystemExit(f"[extract] {partial} holds other variants than {variants}")
        done = list(z["names"])
        feats = {v: list(z[f"X_{v}"]) for v in variants}
        print(f"[extract] resuming: {len(done)} scans already in {partial}")
    todo = [n for n in names if n not in set(done)]

    if torch.cuda.is_available():
        gpus = [torch.device(f"cuda:{k}") for k in range(torch.cuda.device_count())]
    elif args.allow_cpu:
        gpus = []
    else:
        raise SystemExit("[extract] no GPU (pass --allow-cpu for a CPU smoke run)")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    nets = {"pretrained": spec.build()}
    for s in seeds:
        nets[f"random_s{s}"] = randomize(spec.build(), seed=s).eval()
    dev = {v: gpus[k % len(gpus)] if gpus else torch.device("cpu")
           for k, v in enumerate(nets)}
    for v, n in nets.items():
        n.to(dev[v])
        assert not n.training and all(p.dtype == torch.float32 for p in n.parameters())

    loader = DataLoader(_Scans(todo, paths, spec.preprocess), batch_size=1, shuffle=False,
                        num_workers=args.workers, pin_memory=bool(gpus),
                        prefetch_factor=args.prefetch if args.workers else None,
                        timeout=LOADER_TIMEOUT if args.workers else 0,
                        persistent_workers=False)
    n_bad, t0, t_gpu = 0, time.time(), 0.0
    print(f"[extract] {spec.name}: {len(todo)} scans to go, {args.workers} workers "
          f"(prefetch {args.prefetch}), variants on "
          f"{ {v: str(d) for v, d in dev.items()} }", flush=True)
    with torch.inference_mode():
        for i, (x, name) in enumerate(loader, 1):
            t = time.time()
            # Launch every variant first (async on its own GPU), then collect: with one
            # GPU this is sequential as before, with k GPUs the variants overlap.
            outs = {}
            for v, net in nets.items():
                d = dev[v]
                with torch.cuda.device(d) if d.type == "cuda" else _nullctx():
                    outs[v] = net(x.to(d, non_blocking=True))
            for v, out in outs.items():
                f = out.float().cpu()
                assert f.shape == (1, spec.feat_dim), (v, tuple(f.shape))
                if not torch.isfinite(f).all():
                    n_bad += 1
                    print(f"[extract] WARNING non-finite features: {v} on {name[0]}")
                feats[v].append(f[0].numpy())
            t_gpu += time.time() - t
            done.append(name[0])
            if i % args.save_every == 0 or i == len(todo):
                _save(partial, done, feats)
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[extract] {len(done)}/{len(names)}  {el / i:.2f} s/scan wall, "
                      f"{t_gpu / i:.2f} s/scan forward (all variants)", flush=True)

    if [n for n in names if n not in set(done)]:
        raise SystemExit("[extract] scans missing at the end; partial file kept")
    order = {n: k for k, n in enumerate(done)}
    idx = [order[n] for n in names]
    _save(final, names, {v: [rows[k] for k in idx] for v, rows in feats.items()})
    if os.path.exists(partial):
        os.remove(partial)

    prov = {
        "model": spec.name, "feat_dim": spec.feat_dim, "variants": variants,
        "random_init": "rsqr_eval.extract.randomize(build(), seed) (METHOD D6 rule)",
        "weights": spec.checkpoint, "weights_sha256": sha256(spec.checkpoint),
        "source": spec.source, "features": spec.features,
        "preprocessing": spec.preprocessing, "n_scans": len(names),
        "precision": "fp32, no autocast, TF32 off", "non_finite_rows": n_bad,
        "devices": {v: (f"{d} {torch.cuda.get_device_name(d)}" if d.type == "cuda"
                        else "cpu") for v, d in dev.items()},
        "workers": args.workers, "prefetch": args.prefetch,
        "torch": torch.__version__, "python": sys.version.split()[0],
        "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "wall_s": round(time.time() - t0, 1),
    }
    json.dump(prov, open(os.path.join(fdir, f"{spec.name}.json"), "w"), indent=1)
    print(f"[extract] wrote {final} ({len(names)} x {spec.feat_dim}, {len(variants)} variants"
          f"{f', {n_bad} NON-FINITE rows' if n_bad else ''})")


if __name__ == "__main__":
    main()

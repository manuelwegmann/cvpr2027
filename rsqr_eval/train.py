"""Stage 1 — fit an RSQR student for any backbone.

    python -m rsqr_eval.train --model pillar0 --w-bits 4 8 --a-bits 4 8 \
        --ckpt runs/<rN>/T_star.pt --split runs/<rN>/ptq_split.json --seed <N> \
        --out runs/<rN>/s_rand

`--seed` is the replicate seed and must be the one the split was carved with (METHOD C8).

Backbone-agnostic: it asks `rsqr_eval.models.<name>` for a model and a dataset and hands
both to `rsqr.fit`. Replaces the CT-CLIP-specific `examples/ctclip_merlin.py`.

Training uses only the split's `train_names`, so the PTQ calibration and policy-selection
scans are excluded from every model's training set — the property that lets the evaluation
claim no model was calibrated on data it fit.

Early stopping: a split from Merlin's official column carries `earlystop_names` (a fixed
1,000 of official val, METHOD C5), and the student is validated on exactly those, training on
every train scan. A split without them keeps the label-free 90/10 cut inside train.
"""

import argparse
import hashlib
import os
import sys

import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rsqr                                                   # noqa: E402
from rsqr.fit import LOADER_TIMEOUT                           # noqa: E402
from rsqr_eval import _slurm, models                          # noqa: E402
from rsqr_eval.splits import (assert_checkpoint_split,         # noqa: E402
                              load_ptq_split, split_fingerprint,
                              write_training_split)


def teacher_cache_key(model_name, ckpt, names):
    """Identity of the teacher and the ordered scans a teacher cache is computed over.

    The checkpoint is hashed by CONTENT, not path: rerunning fold_bn rewrites T_star.pt in
    place, and a path-keyed cache would then outlive the teacher it was computed from.
    """
    h = hashlib.sha256()
    h.update(f"model={model_name}|".encode())
    if ckpt:
        with open(ckpt, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
    else:
        h.update(b"pretrained")
    for n in names:
        h.update(b"\0" + str(n).encode())
    return h.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help=f"backbone module; available: {', '.join(models.available())}")
    ap.add_argument("--split", required=True, help="ptq_split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-bits", type=int, nargs=2, default=[4, 8], metavar=("MIN", "MAX"))
    ap.add_argument("--a-bits", type=int, nargs=2, default=[4, 8], metavar=("MIN", "MAX"))
    ap.add_argument("--epochs", type=int, default=20,
                    help="epoch mode's budget; ignored with --max-steps")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="step mode (METHOD A4/C2b, Pillar-0: 36540): train this many "
                         "optimizer steps, the cosine stepped after each one; needs "
                         "--val-every")
    ap.add_argument("--val-every", type=int, default=None,
                    help="step mode (METHOD C5, Pillar-0: 3654): validate after every this "
                         "many optimizer steps; --val-window and --patience then count "
                         "these rounds")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum-steps", type=int, default=1,
                    help="micro-batches per optimizer step; effective batch is "
                         "batch-size * accum-steps at the memory cost of batch-size. A "
                         "fresh bit-width config is drawn per micro-batch, so the update "
                         "averages over the bit grid rather than following one cell. It "
                         "also divides optimizer steps per epoch by this factor, so raise "
                         "--lr (or --epochs) alongside it.")
    ap.add_argument("--early-stopping", action=argparse.BooleanOptionalAction, default=True,
                    help="on by default (METHOD C5); --no-early-stopping runs the full "
                         "budget (--max-steps, or --epochs). The checkpoint is the selected "
                         "one either way.")
    ap.add_argument("--val-window", type=int, default=3,
                    help="epochs (rounds in step mode) in the moving average of validation "
                         "loss; the checkpoint is the middle one of the best window")
    ap.add_argument("--patience", type=int, default=5,
                    help="epochs (rounds in step mode) with a full window but no new best "
                         "before stopping. Pillar-0 passes 3 rounds explicitly (METHOD C5, "
                         "2026-11-11; the earliest stop is round val-window + patience = 6).")
    ap.add_argument("--workers", type=int, default=4,
                    help="dataloader worker processes. Throughput only (the batch order is "
                         "seeded in the main process). Give the job at least workers + 2 "
                         "CPUs and ~6 GB RAM per worker for Pillar-0 (one 2.49 GB volume "
                         "being built plus two queued); examples/pillar0_seeds.sh does.")
    ap.add_argument("--prefetch-factor", type=int, default=2,
                    help="finished batches each worker may hold ready (PyTorch default 2). "
                         "Throughput and host RAM only; 1 halves the queued Pillar-0 "
                         "volumes (2.49 GB each).")
    ap.add_argument("--no-pin-memory", dest="pin_memory", action="store_false",
                    help="skip the page-locked copy of each batch before the GPU transfer. "
                         "Saves one host-RAM copy of every queued volume; results unchanged.")
    ap.add_argument("--loader-timeout", type=float, default=LOADER_TIMEOUT,
                    help="seconds to wait for a dataloader worker's next batch before "
                         "failing (default %(default)g; 0 = wait forever). A hung worker "
                         "then ends the job instead of holding it until the wall clock.")
    ap.add_argument("--ckpt", default=None,
                    help="teacher checkpoint to distil FROM. Without it the PRETRAINED "
                         "backbone is used, which for Pillar-0 is not the teacher the "
                         "evaluation compares against: T* carries recalibrated BatchNorm "
                         "folded into its convs, and distilling from the pretrained model "
                         "instead reproduces the exact defect the folded teacher exists "
                         "to remove.")
    ap.add_argument("--teacher-cache", default=None,
                    help="shared teacher-feature cache; identical across students with the "
                         "same model/data/split, so computing it once saves hours and "
                         "guarantees every student trains against identical targets")
    ap.add_argument("--max-samples", type=int, default=-1,
                    help="cap train scans (smoke runs). The split's early-stopping scans "
                         "are never capped: a Pillar-0 smoke run still caches and validates "
                         "all 1,000 (~8-20 min per validation pass)")
    ap.add_argument("--seed", type=int, required=True,
                    help="the replicate seed (METHOD C8): seeds the label-free 90/10 split "
                         "(when the split names no early-stopping scans), batch order and "
                         "torch RNG. The per-step bit-width draw is "
                         "deliberately NOT seeded. Required: no default.")
    ap.add_argument("--decomp", action="store_true",
                    help="track the principal-component decomposition of the objective "
                         "during training (rsqr_eval.decomp): writes <out>/decomp.npz. "
                         "Measurement only -- the training trajectory is unchanged. The "
                         "schedule spans --epochs; a run that stops early loses the later "
                         "points (the last step reached is always measured).")
    ap.add_argument("--decomp-points", type=int, default=25,
                    help="log-spaced optimizer steps to measure at, incl. 0 and the last")
    ap.add_argument("--decomp-cells", nargs="+", default=None, metavar="CELL",
                    help="cells to measure, e.g. fp w8a8 w4a4 (default: the D3 grid, "
                         "fp w8a8 w6a6 w4a4 w3a4 w3a3)")
    ap.add_argument("--decomp-probe", choices=["val", "holdout"], default="holdout",
                    help="rows the decomposition's moments are taken on: the split's "
                         "holdout_names (default, METHOD F1: the images the extract grid "
                         "is scored on) or the fit's label-free val rows (what the first "
                         "ResNet18 run used). Training never sees either; the basis always "
                         "comes from the train rows.")
    _slurm.add_argument(ap)
    return ap


def main():
    args = build_parser().parse_args()
    if (args.max_steps is None) != (args.val_every is None):
        sys.exit("[train] --max-steps and --val-every go together (step mode)")

    if _slurm.handle(args, "train"):
        return

    probe = None
    if args.decomp:
        from rsqr_eval import decomp
        cells = args.decomp_cells or list(decomp.DEFAULT_CELLS)
        for c in cells:                  # a malformed cell fails here, before the load
            decomp.parse_cell(c)
        os.makedirs(args.out, exist_ok=True)

    backbone = models.load(args.model)
    split = load_ptq_split(args.split)
    # One replicate seed carves the split and seeds training (METHOD C8).
    if split.get("seed") is not None and int(split["seed"]) != args.seed:
        sys.exit(f"[train] --split {args.split} was carved with seed {split['seed']} but "
                 f"--seed is {args.seed}: one replicate seed drives split and training")

    dataset = backbone.build_dataset()
    by_name = {backbone.sample_name(dataset, i): i for i in range(len(dataset))}
    missing = [n for n in split["train_names"] if n not in by_name]
    if missing:
        print(f"[train] WARNING: {len(missing)} train scans not found in the dataset")
    idx = [by_name[n] for n in split["train_names"] if n in by_name]
    if args.max_samples > 0:
        idx = idx[:args.max_samples]

    # METHOD C5 (2026-11-11): the split's early-stopping scans, all of them. A missing one
    # is fatal: a validation set that silently shrinks is not the one registered.
    stop_names = list(split.get("earlystop_names", ()))
    if "val_names" in split and not stop_names:
        sys.exit(f"[train] {args.split} is an official split (val_names) without "
                 f"early-stopping scans; falling back to a 90/10 cut of train would not "
                 f"be METHOD C5")
    stop_idx = None
    if stop_names:
        lost = [n for n in stop_names if n not in by_name]
        if lost:
            sys.exit(f"[train] {len(lost)} early-stopping scans are not in the dataset, "
                     f"e.g. {lost[:3]}")
        stop_idx = [by_name[n] for n in stop_names]
        if set(stop_idx) & set(idx):
            sys.exit("[train] early-stopping and train scans overlap")

    if args.decomp:
        holdout = None
        if args.decomp_probe == "holdout":
            hold = [by_name[n] for n in split["holdout_names"] if n in by_name]
            if set(hold) & set(idx):
                raise SystemExit("[train] holdout and train scans overlap; refusing to "
                                 "measure the decomposition on training data")
            if args.max_samples > 0:
                hold = hold[:args.max_samples]
            holdout = Subset(dataset, hold)
            print(f"[train] decomp moments on {len(hold)} holdout images")
        probe = decomp.Probe(os.path.join(args.out, "decomp.npz"), cells,
                             args.decomp_points, holdout=holdout)

    print(f"[train] model={args.model} | fitting on {len(idx)} scans "
          f"(calib {len(split['calib_names'])} + dev {len(split['dev_names'])} excluded); "
          + (f"early stopping on the split's {len(stop_idx)} early-stopping scans"
             if stop_idx is not None else "early stopping on a 90/10 cut of them"))
    print(f"[train] w_bits={tuple(args.w_bits)} a_bits={tuple(args.a_bits)} "
          + (f"max_steps={args.max_steps} val_every={args.val_every} "
             if args.max_steps is not None else f"epochs={args.epochs} ") +
          f"eff_batch={args.batch_size * args.accum_steps}")

    # T* carries the split it was calibrated under (fold_bn writes ptq_split.json beside
    # it). Distilling from another replicate's T* puts that replicate's calibration scans
    # -- possibly this replicate's holdout -- into every training target.
    if args.ckpt:
        assert_checkpoint_split(args.ckpt, split, tag="train")
    model = backbone.build_model(args.ckpt)
    print(f"[train] teacher: {args.ckpt or 'PRETRAINED backbone (no --ckpt given)'}")

    train_names = [backbone.sample_name(dataset, i) for i in idx]
    # The cache also holds the early-stopping rows; they enter the key only when present,
    # so a 90/10 run keeps the key it always had.
    key_names = (train_names if stop_idx is None
                 else train_names + ["|earlystop|"] + stop_names)
    cache_key = teacher_cache_key(args.model, args.ckpt, key_names)
    write_training_split(args.out, split, args.split, args.seed, len(idx))
    print(f"[train] split {split_fingerprint(split)} | seed {args.seed} | "
          f"teacher+scans id {cache_key[:12]}")
    n_params = sum(p.numel() for p in model.parameters())
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[train] {n_params / 1e6:.2f}M params on {gpu}")

    rsqr.fit(
        model, Subset(dataset, idx),
        val_dataset=None if stop_idx is None else Subset(dataset, stop_idx),
        w_bits=tuple(args.w_bits),
        a_bits=tuple(args.a_bits),
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        max_steps=args.max_steps, val_every=args.val_every,
        accum_steps=args.accum_steps,
        n_train=-1, output_dir=args.out,
        early_stopping=args.early_stopping,
        val_window=args.val_window, patience=args.patience,
        teacher_cache_path=args.teacher_cache,
        teacher_cache_key=cache_key,
        seed=args.seed,
        # Same high-precision layers the evaluation stage uses. If these differed, the
        # student would be trained under a scope it is never evaluated under.
        exempt=tuple(getattr(backbone, "HIGH_PRECISION_LAYERS", ())),
        exempt_bits=int(getattr(backbone, "HIGH_PRECISION_BITS", 8)),
        num_workers=args.workers,
        prefetch_factor=args.prefetch_factor,
        pin_memory=args.pin_memory,
        loader_timeout=args.loader_timeout,
        _probe=probe,
    )
    print(f"[train] wrote {args.out}/checkpoint_best.pt")


if __name__ == "__main__":
    main()

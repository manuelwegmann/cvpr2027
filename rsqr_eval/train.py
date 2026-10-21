"""Stage 1 — fit an RSQR student for any backbone.

    python -m rsqr_eval.train --model ctclip --w-bits 4 8 --a-bits 4 8 \
        --split runs/paper/ptq_split.json --out runs/paper/s_rand --submit

Backbone-agnostic: it asks `rsqr_eval.models.<name>` for a model and a dataset and hands
both to `rsqr.fit`. Replaces the CT-CLIP-specific `examples/ctclip_merlin.py`.

Training uses only the split's `train_names`, so the PTQ calibration and policy-selection
scans are excluded from every model's training set — the property that lets the evaluation
claim no model was calibrated on data it fit.
"""

import argparse
import hashlib
import os
import sys

import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rsqr                                                   # noqa: E402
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help=f"backbone module; available: {', '.join(models.available())}")
    ap.add_argument("--split", required=True, help="ptq_split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-bits", type=int, nargs=2, default=[4, 8], metavar=("MIN", "MAX"))
    ap.add_argument("--a-bits", nargs="+", default=["4", "8"], metavar="MIN MAX | fp",
                    help="activation bit range, or 'fp' for a weight-only run. 'fp' is "
                         "the same full-precision-activation cell the eval stage spells "
                         "w<bits>afp, so the student trains under the scope it is scored "
                         "under.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum-steps", type=int, default=1,
                    help="micro-batches per optimizer step; effective batch is "
                         "batch-size * accum-steps at the memory cost of batch-size. A "
                         "fresh bit-width config is drawn per micro-batch, so the update "
                         "averages over the bit grid rather than following one cell. It "
                         "also divides optimizer steps per epoch by this factor, so raise "
                         "--lr (or --epochs) alongside it.")
    ap.add_argument("--quantizer", default="observer", choices=["observer", "dynamic"])
    ap.add_argument("--no-freeze-bn", dest="freeze_bn", action="store_false",
                    help="Train with BatchNorm live (batch statistics) instead of frozen. "
                         "Required on Merlin: frozen BatchNorm removes the only anchor on "
                         "activation scale in a 155-layer CNN, and the scale-invariant "
                         "cosine loss cannot see the resulting runaway (measured: x4.8e13 "
                         "in 150 steps, then overflow). No effect on LayerNorm backbones.")
    ap.add_argument("--early-stopping", action="store_true",
                    help="off by default: a fixed budget lets the cosine LR schedule "
                         "complete and keeps students comparable")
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
    ap.add_argument("--max-samples", type=int, default=-1, help="cap train scans (smoke runs)")
    ap.add_argument("--seed", type=int, default=42,
                    help="seeds the label-free 90/10 split, batch order and torch RNG. The "
                         "per-step bit-width draw is deliberately NOT seeded. Default 42 "
                         "reproduces every run made before seeds were exposed.")
    ap.add_argument("--decomp", action="store_true",
                    help="track the principal-component decomposition of the objective "
                         "during training (rsqr_eval.decomp): writes <out>/decomp.npz. "
                         "Measurement only -- the training trajectory is unchanged.")
    ap.add_argument("--decomp-points", type=int, default=25,
                    help="log-spaced optimizer steps to measure at, incl. 0 and the last")
    ap.add_argument("--decomp-cells", nargs="+", default=None, metavar="CELL",
                    help="cells to measure, e.g. fp w8a8 w4a4 (default: fp + the extract "
                         "grid, fp w8a8 w6a6 w4a6 w4a4 w2a4)")
    ap.add_argument("--decomp-probe", choices=["val", "holdout"], default="val",
                    help="rows the decomposition's moments are taken on: the fit's "
                         "label-free val rows (default, what the first ResNet18 run used) "
                         "or the split's holdout_names, i.e. the images the extract grid "
                         "is scored on. Training never sees either; the basis always comes "
                         "from the train rows.")
    _slurm.add_argument(ap)
    args = ap.parse_args()

    if _slurm.handle(args, "train"):
        return

    if [t.lower() for t in args.a_bits] in (["fp"], ["none"]):
        args.a_bits = None
    elif len(args.a_bits) == 2:
        args.a_bits = [int(t) for t in args.a_bits]
    else:
        ap.error("--a-bits takes two integers or 'fp'")

    probe = None
    if args.decomp:
        from rsqr_eval import decomp
        cells = args.decomp_cells or list(decomp.DEFAULT_CELLS)
        bits = [decomp.parse_cell(c) for c in cells]
        # A weight-only run never seeds activation observers, so a cell with activation
        # bits would silently run its activations in FP and be mislabelled.
        if args.a_bits is None and any(a is not None for _, a in bits):
            ap.error("--decomp-cells with activation bits on a weight-only (--a-bits fp) run")
        os.makedirs(args.out, exist_ok=True)

    backbone = models.load(args.model)
    split = load_ptq_split(args.split)

    dataset = backbone.build_dataset()
    by_name = {backbone.sample_name(dataset, i): i for i in range(len(dataset))}
    missing = [n for n in split["train_names"] if n not in by_name]
    if missing:
        print(f"[train] WARNING: {len(missing)} train scans not found in the dataset")
    idx = [by_name[n] for n in split["train_names"] if n in by_name]
    if args.max_samples > 0:
        idx = idx[:args.max_samples]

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
          f"(calib {len(split['calib_names'])} + dev {len(split['dev_names'])} excluded)")
    a_desc = "fp (weight-only)" if args.a_bits is None else tuple(args.a_bits)
    print(f"[train] w_bits={tuple(args.w_bits)} a_bits={a_desc} "
          f"epochs={args.epochs} quantizer={args.quantizer} "
          f"eff_batch={args.batch_size * args.accum_steps}")

    # T* carries the split it was calibrated under (fold_bn writes ptq_split.json beside
    # it). Distilling from another replicate's T* puts that replicate's calibration scans
    # -- possibly this replicate's holdout -- into every training target.
    if args.ckpt:
        assert_checkpoint_split(args.ckpt, split, tag="train")
    model = backbone.build_model(args.ckpt)
    print(f"[train] teacher: {args.ckpt or 'PRETRAINED backbone (no --ckpt given)'}")

    train_names = [backbone.sample_name(dataset, i) for i in idx]
    cache_key = teacher_cache_key(args.model, args.ckpt, train_names)
    write_training_split(args.out, split, args.split, args.seed, len(idx))
    print(f"[train] split {split_fingerprint(split)} | seed {args.seed} | "
          f"teacher+scans id {cache_key[:12]}")
    n_params = sum(p.numel() for p in model.parameters())
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[train] {n_params / 1e6:.2f}M params on {gpu}")

    rsqr.fit(
        model, Subset(dataset, idx),
        w_bits=tuple(args.w_bits),
        a_bits=None if args.a_bits is None else tuple(args.a_bits),
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        accum_steps=args.accum_steps,
        n_train=-1, output_dir=args.out,
        quantizer=args.quantizer,
        early_stopping=args.early_stopping,
        freeze_bn=args.freeze_bn,
        teacher_cache_path=args.teacher_cache,
        teacher_cache_key=cache_key,
        seed=args.seed,
        # Same high-precision layers the evaluation stage uses. If these differed, the
        # student would be trained under a scope it is never evaluated under.
        exempt=tuple(getattr(backbone, "HIGH_PRECISION_LAYERS", ())),
        exempt_bits=int(getattr(backbone, "HIGH_PRECISION_BITS", 8)),
        _probe=probe,
    )
    print(f"[train] wrote {args.out}/checkpoint_best.pt")


if __name__ == "__main__":
    main()

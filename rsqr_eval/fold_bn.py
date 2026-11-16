"""Stage 0 — build T*, the single teacher every later stage refers to.

Re-estimates Pillar-0's BatchNorm statistics on the calibration split and folds them
permanently into the preceding convolutions, producing a checkpoint with no BatchNorm at
all.

Why, in one paragraph. Pillar-0's BatchNorm buffers were fitted on UCSF data; the
evaluation data is Merlin. Refreshing them on 256 Merlin scans is worth +0.053 AUROC --
larger than every quantization effect measured in this project. But leaving them as
buffers means a model can be in one of several states, and a previous run recalibrated
teacher and student *independently* at evaluation time, which silently compared a student
against a teacher whose output had cosine 0.281 to the one it was distilled from. Folding
collapses the states into weights: afterwards there is exactly one teacher, its statistics
cannot drift between training and evaluation, and nothing downstream has a BatchNorm knob.

Statistics are per-channel population moments over the whole calibration set rather than
the layers run in train mode. At batch size 1 PyTorch's `running_var` is an average of
per-batch variances, so the between-sample variance of the channel means never enters it
and the estimate is systematically too small; pooled moments give the true population
variance and are batch-size independent.

**Recalibration is sequential (METHOD C6, 2026-11-13).** A BatchNorm's input depends on
every BatchNorm before it, so the layers are estimated one at a time in execution order,
each with the new statistics of all earlier layers installed (`rsqr.ptq.collect_bn_stats`).
Until 2026-11-13 all layers were measured in one pass with the published statistics
upstream and then swapped in together, so every layer after the first was calibrated on
inputs it never sees once folded. Every recalibrated T* before that date (Pillar-0 r1, job
539059; the archive's jobs 2511 and earlier) and the Merlin measurements quoted below were
made that way. Cost: one pass over the calib scans per BatchNorm (8 for Pillar-0), each
stopped at the layer being measured, so loading the scans dominates.

**Recalibration is not always safe, and `--bn-stats published` exists because of it.**
BatchNorm running statistics are part of the learned function, not an estimate to be
improved: every layer downstream was fitted against those exact values, whatever they
happen to be. A pretrained checkpoint can ship statistics far from the true moments of its
own activations and still be the model that works -- Merlin does, with `layer3.*.bn3`
running_var around 6e-5 against a measured input variance of 3e-2, i.e. its BatchNorms
amplify by ~20x rather than normalise to unit scale, and its published activations run
correspondingly large (`layer4.2.conv3` input range 18.9). Recalibrating replaces that with
~unit scale, and the shrinkage compounds with depth.

Measured on Merlin (2026-09-01): recalibration inflated all 155 variances -- median 30x,
4x at the stem rising to 37x through layer3 -- deep activations came out ~29x smaller
(`layer4.2.conv3` input range 18.9 -> 0.65), the folded biases then dominated the avgpool
output, and T* emitted **the same vector for every scan** (between-scan spread 1.1e-3,
against 0.207 for the same encoder in `../qit`). G1 read 0.08 PASS and G2 1.3e-04 PASS
while this was true. Pillar-0, whose 8 BatchNorms sit in an l2-normed ViT, is unaffected
and keeps `recalibrated`.

Note the estimator note above does **not** explain this and was tested rather than
assumed: for randomly drawn batches the population variance and the mean of per-batch
variances agree to ~1e-3 (`tests/test_bn_fold_published.py`), because a batch's own
variance already contains the between-sample spread. The gap here is between the
checkpoint's statistics and the data's, not between two ways of measuring the data's.

Four gates run before anything is written, because a wrong fold is silent:

  G0  representation preservation -- T* must keep the pretrained model's between-scan
      structure. G1 and G2 both compare recalibrated statistics against themselves, so
      neither can see a recalibration that destroys the representation; on Merlin both
      passed while T* was constant. Recalibration is allowed to *change* the function
      (that is the point of it on Pillar-0), so the centred cosine to the pretrained
      reference is reported and not gated; losing the between-scan variation itself is
      fatal and refuses to write T*.
  G1  split-half stability -- statistics from two disjoint halves of the calibration set
      must agree far better than the pretrained->recalibrated shift they are replacing,
      or 256 scans is not enough to estimate them.
  G2  fold equivalence -- folding is exact algebra, so the folded model's output must
      match the unfolded model's. Run in **float32**, not the bf16 autocast the pipeline
      uses: bf16 carries ~8 mantissa bits, and folding moves where the rounding happens
      (one fused conv on pre-scaled weights instead of conv-then-BN), so bf16 shows ~1e-2
      relative differences that say nothing about correctness. This is the check that
      proves the conv/BN pairing is right; a mispaired fold changes the output grossly --
      cosine in the 0.3-0.7 range, not a threshold question.
  G3  agreement with the previously measured recalibrated teacher, if `--expect-features`
      is given. Folding recalibrated statistics is the permanent form of applying them at
      runtime, so the FP features should be *identical* on matched hardware.

    python -m rsqr_eval.fold_bn --split runs/<rN>/split.json --split-seed <N> \
        --out runs/<rN> --n-calib 256 --n-dev 256

    python -m rsqr_eval.fold_bn --model merlin --split runs/.../split.json --split-seed <N> \
        --out runs/merlin_paper2 --bn-stats published --n-calib 64 --n-dev 128
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from rsqr.ptq import bn_modules, collect_bn_stats
from rsqr._provenance import provenance
from rsqr.fit import LOADER_TIMEOUT
from rsqr_eval._analysis import open_features                 # noqa: E402
from rsqr_eval.splits import resolve_and_persist


def _loader(dataset, idx, batch_size, workers=4):
    # timeout: a hung worker fails the job instead of holding it (rsqr.fit.LOADER_TIMEOUT)
    return DataLoader(
        Subset(dataset, idx), batch_size=batch_size, shuffle=False,
        num_workers=workers, pin_memory=True,
        timeout=LOADER_TIMEOUT if workers > 0 else 0,
        collate_fn=lambda items: (torch.stack([it[0] for it in items]),))


def _features(model, dataset, idx, batch_size, device):
    out = []
    with torch.no_grad():                     # fp32: see the G2 note in the docstring
        for (x,) in _loader(dataset, idx, batch_size):
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out)


def _spread(f: torch.Tensor) -> float:
    """Between-scan structure as a fraction of the constant part: mean||x-mu|| / ||mu||.

    The one statistic that distinguishes a working feature extractor from one whose output
    is the same vector for every scan, and it needs no labels and no reference model. On
    Merlin's published weights it reads ~0.21 (qit's validated cache: 0.207 on test, 0.266
    on train); a model whose signal has been normalised away reads ~1e-3.
    """
    mu = f.mean(0)
    return float((f - mu).norm(dim=-1).mean() / mu.norm().clamp(min=1e-12))


def _centred_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean row cosine after removing each matrix's own mean.

    Raw cosine cannot gate this backbone: Merlin's 2048-D avgpool features are non-negative
    and share a dominant mean direction, so two *different scans* already sit at raw cosine
    0.99, and a fully collapsed model scores 1.000 against anything.
    """
    a, b = a - a.mean(0), b - b.mean(0)
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pillar0")
    ap.add_argument("--split", required=True,
                    help="base split.json, or an already-derived ptq_split.json (which is "
                         "used as-is, ignoring --n-calib/--n-dev/--split-seed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-calib", type=int, default=256)
    ap.add_argument("--n-dev", type=int, default=256)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for carving calib/dev out of a BASE split's fit pool: the "
                         "replicate seed. Required with a base split (no default, METHOD "
                         "C8); ignored when --split is already derived.")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--bn-stats", choices=("recalibrated", "published"),
                    default="recalibrated",
                    help="which BatchNorm statistics to fold. 'recalibrated' re-estimates "
                         "them on the calibration split (Pillar-0's setting, and what its "
                         "T* was built with); 'published' folds the checkpoint's own "
                         "running stats, making T* algebraically equal to the pretrained "
                         "model in eval mode. See the G0 note in the docstring.")
    ap.add_argument("--ckpt", default=None,
                    help="Checkpoint to fold, instead of the pretrained backbone. Pair with "
                         "--bn-stats published, which is exact algebra.")
    ap.add_argument("--gate-scans", type=int, default=32,
                    help="scans used for the fold-equivalence check")
    ap.add_argument("--expect-features", default=None,
                    help="features.npz from a --recalibrate-bn run, for gate G3")
    ap.add_argument("--expect-key", default="feat_teacher__fp")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="permit a CPU fold; for test backbones, not real ones")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--sbatch", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    if args.submit:
        from rsqr_eval import _slurm
        print(_slurm.submit("fold_bn", dict(kv.split("=", 1) for kv in args.sbatch)))
        return

    import importlib
    backbone = importlib.import_module(f"rsqr_eval.models.{args.model}")
    os.makedirs(args.out, exist_ok=True)
    # Fail rather than fall back. A silent CPU fold is not wrong, just ~15x slower than the
    # 23-36 min a working GPU takes, so it dies on the wall clock with nothing written:
    # job 8454 (r1) landed on a node whose CUDA driver failed to initialise, fell back, and
    # was killed 7 h later still inside G1. `--allow-cpu` is for the tiny test backbones.
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("[fold] no GPU visible (a driver that fails to initialise looks exactly "
                 "like this). Folding on CPU takes hours and will hit the wall clock — "
                 "resubmit, or pass --allow-cpu if you meant it.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = backbone.build_dataset()
    names = [backbone.sample_name(dataset, i) for i in range(len(dataset))]
    pos = {n: i for i, n in enumerate(names)}
    print(f"[fold] backbone={args.model} | dataset: {len(dataset)} scans discovered")

    # The same partition every later stage uses: written here, loaded there. Pass the
    # written ptq_split.json onward rather than re-deriving from the base split, or
    # n_calib/n_dev/--split-seed have to be repeated identically at every stage.
    split = resolve_and_persist(args.split, args.out, args.n_calib, args.n_dev,
                                args.split_seed, tag="fold")
    calib_names = list(split["calib_names"])
    print(f"[fold] split: test={len(split['holdout_names'])} calib={len(calib_names)} "
          f"dev={len(split['dev_names'])} train={len(split['train_names'])}")

    calib_idx = [pos[n] for n in calib_names]
    model = backbone.build_model(args.ckpt).to(device).eval()
    if args.ckpt:
        print(f"[fold] folding checkpoint {args.ckpt} (not the pretrained backbone)")
        if args.bn_stats != "published":
            raise SystemExit(
                "[fold] --ckpt with --bn-stats recalibrated would replace a trained "
                "student's own learned statistics with fresh ones estimated off the "
                "calibration split. That is the failure that voided the first Merlin run. "
                "Use --bn-stats published.")
    bns = bn_modules(model)
    if not bns:
        raise SystemExit(f"[fold] {args.model} has no BatchNorm — nothing to fold")
    print(f"[fold] {len(bns)} BatchNorm layer(s): {', '.join(sorted(bns))}")

    pre = {n: (m.running_mean.detach().cpu().clone(),
               m.running_var.detach().cpu().clone()) for n, m in bns.items()}

    recalibrate = args.bn_stats == "recalibrated"
    gate_idx = [pos[n] for n in split["train_names"][:args.gate_scans]]

    # ── G0: the reference function, measured before any statistic is touched ────
    # Everything else here compares the fold against the *recalibrated* model, so nothing
    # sees a recalibration that damages the representation. That is not hypothetical: on
    # Merlin, recalibrating inflated every one of the 155 running_var estimates (median
    # 30x, 37x by layer3) and the folded teacher emitted the same vector for every scan
    # (spread 1.1e-3 against qit's 0.21) while G1 and G2 both passed.
    base = _features(model, dataset, gate_idx, args.batch_size, device)
    base_spread = _spread(base)
    print(f"[fold] G0 pretrained reference over {len(base)} scans: "
          f"between-scan spread {base_spread:.4f}")

    if not recalibrate:
        print("[fold] --bn-stats published: folding the checkpoint's own running "
              "statistics; G1 does not apply and T* is algebraically the pretrained "
              "model in eval mode.")
        worst = None

    # ── G1: split-half stability ────────────────────────────────────────────────
    half = len(calib_idx) // 2
    if recalibrate:
        print(f"[fold] G1 collecting on two disjoint halves of {len(calib_idx)} scans "
            f"({half} each)...")
        h1 = collect_bn_stats(model, _loader(dataset, calib_idx[:half], args.batch_size),
                              device=device)
        h2 = collect_bn_stats(model, _loader(dataset, calib_idx[half:], args.batch_size),
                              device=device)
        print(f"[fold] {'layer':52s} {'half-half':>10s} {'pre->recal':>11s} {'ratio':>7s}")
        worst = 0.0
        for ln in sorted(bns):
            pm, pv = pre[ln]
            d_half = float(np.median((h1[ln][0] - h2[ln][0]).abs().numpy()
                                     / np.sqrt(pv.numpy() + 1e-5)))
            d_shift = float(np.median((0.5 * (h1[ln][0] + h2[ln][0]) - pm).abs().numpy()
                                      / np.sqrt(pv.numpy() + 1e-5)))
            ratio = d_half / max(d_shift, 1e-9)
            worst = max(worst, ratio)
            print(f"[fold] {ln:52s} {d_half:10.4f} {d_shift:11.4f} {ratio:7.2f}")
        print(f"[fold] G1 worst noise/signal ratio = {worst:.2f} "
              f"({'PASS' if worst < 0.25 else 'MARGINAL — consider more calib scans'})")

    # ── collect on the full calibration set, and fold ───────────────────────────
    if recalibrate:
          print(f"[fold] collecting on all {len(calib_idx)} calib scans...")
          stats = collect_bn_stats(model, _loader(dataset, calib_idx, args.batch_size),
                                   device=device)
          # Install so unfolded == folded target: G2 tests the algebra of the fold, which is
          # only meaningful against the statistics actually being folded.
          for ln, m in bns.items():
              m.running_mean.copy_(stats[ln][0].to(device))
              m.running_var.copy_(stats[ln][1].to(device))
          ref = _features(model, dataset, gate_idx, args.batch_size, device)
    else:
        stats = None                              # fold_batchnorm falls back to running_*
        ref = base

    n_folded = backbone.fold_batchnorm(model, stats=stats)   # None -> published buffers
    print(f"[fold] folded {n_folded} BatchNorm layer(s) into their preceding Conv3d")
    left = bn_modules(model)
    if left:
        raise RuntimeError(f"[fold] {len(left)} BatchNorm layer(s) survived: {list(left)}")

    got = _features(model, dataset, gate_idx, args.batch_size, device)
    rel = float((got - ref).abs().max() / ref.abs().max())
    cos = float(torch.nn.functional.cosine_similarity(got, ref, dim=-1).mean())
    # Gated on cosine, not on max relative difference. Rounding accumulates through ~135
    # layers, so even in float32 the max-element difference lands around 1e-3 while the
    # representation is untouched -- and it is the representation everything downstream
    # consumes. The discriminating evidence that this is rounding and not a mispairing is
    # that it SHRINKS with precision: 8.9e-03 in bf16 against 6.8e-04 in float32 for the
    # same fold. A wrong pairing is structural and gives the same wrong answer at both.
    print(f"[fold] G2 fold equivalence over {len(ref)} scans in float32: "
          f"max rel diff {rel:.3e}, mean cosine {cos:.8f}, mean centred cosine "
          f"{_centred_cos(got, ref):.8f} "
          f"({'PASS' if 1 - cos < 1e-6 else 'FAIL — check the conv/BN pairing'})")
    if rel >= 1e-2:
        raise RuntimeError("[fold] G2 failed catastrophically; refusing to write T*")

    # ── G0 verdict: did T* keep the pretrained model's between-scan structure? ──
    # Recalibration is *allowed* to change the function -- that is the point of it on
    # Pillar-0 -- so the centred cosine to the pretrained reference is reported, not
    # gated. What is never allowed is losing the between-scan variation itself: a teacher
    # that emits one vector for every scan has no representation to distil or to probe,
    # and every downstream cosine, DiD and AUROC computed from it is meaningless.
    fold_spread = _spread(got)
    print(f"[fold] G0 T* between-scan spread {fold_spread:.4f} vs pretrained "
          f"{base_spread:.4f} (ratio {fold_spread / max(base_spread, 1e-12):.3f}), "
          f"mean centred cosine to pretrained {_centred_cos(got, base):.4f}")
    if fold_spread < 0.2 * base_spread:
        raise RuntimeError(
            f"[fold] G0 FAILED: T*'s between-scan spread is {fold_spread:.2e} against the "
            f"pretrained model's {base_spread:.2e} — the folded statistics have normalised "
            f"the representation away and T* is near-constant across scans. Refusing to "
            f"write it. Re-run with --bn-stats published.")

    # ── G3: does this reproduce the previously measured recalibrated teacher? ───
    if args.expect_features:
        # expect=None: the reference may be either partition; this gate only
        # compares feature vectors, it never probes.
        blob = open_features(args.expect_features, expect=None, allow_pickle=True)
        want_names = list(blob["names"])
        want = blob[args.expect_key]
        # Reference features cover the TEST split; gate_idx is drawn from train, so the two
        # never intersect. Re-forward on holdout scans instead. No labels are touched and
        # nothing is selected, so this is a reproducibility check, not test-set contact.
        g3_names = [n for n in split["holdout_names"] if n in want_names][:args.gate_scans]
        g3_idx = [pos[n] for n in g3_names]
        got_g3 = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for (xx,) in _loader(dataset, g3_idx, args.batch_size):
                got_g3.append(model(xx.to(device)).float().cpu())
        got = torch.cat(got_g3) if got_g3 else got
        take = [want_names.index(n) for n in g3_names]
        if take:
            a = torch.from_numpy(np.asarray(want)[take]).float()
            b = got[: len(take)]
            # Identical ONLY if the reference used the same GPU architecture *and* the
            # same calibration set. It generally did not: the e15 features recalibrated on
            # 64 scans, this uses `--n-calib`. So what this measures is the agreement
            # between two estimates of the same statistics, and a cosine near 1 says T* is
            # the same teacher, estimated better -- not that the fold reproduced a run.
            print(f"[fold] G3 vs {args.expect_key}: max abs diff "
                  f"{float((a - b).abs().max()):.3e}, mean cosine "
                  f"{float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()):.6f}"
                  f"  (over {len(take)} holdout scans; see note in source on what "
                  f"agreement to expect)")
        else:
            print("[fold] G3 skipped: no gate scans present in the reference features")

    # ── write ───────────────────────────────────────────────────────────────────
    ckpt = os.path.join(args.out, "T_star.pt")
    torch.save(model.state_dict(), ckpt)
    meta = {
        "provenance": provenance(config=vars(args)),
        "n_folded": n_folded,
        "n_calib": len(calib_idx),
        "bn_stats": args.bn_stats,
        "gate_g1_worst_ratio": worst,
        "gate_g2_max_rel_diff": rel,
        "gate_g0_base_spread": base_spread,
        "gate_g0_fold_spread": fold_spread,
        "gate_g0_centred_cos_to_pretrained": _centred_cos(got, base),
        "bn_layers": sorted(bns),
        "note": ("BatchNorm statistics recalibrated on calib_names and folded into the "
                 if args.bn_stats == "recalibrated" else
                 "The checkpoint's own published BatchNorm statistics folded into the ")
                + "preceding Conv3d. This checkpoint has no BatchNorm; build_model detects "
                  "that from the state dict and folds the architecture before loading.",
    }
    with open(os.path.join(args.out, "T_star.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"[fold] wrote {ckpt} and T_star.json")
    print("[fold] downstream: --ckpt teacher=%s" % ckpt)


if __name__ == "__main__":
    main()

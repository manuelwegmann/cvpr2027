# BatchNorm pilot (add-on)

**Question.** Merlin, and any BN backbone, should keep its *published* BatchNorm statistics
for full precision. How should BN be handled so that RSQR can train it? And how much of
the loss under quantization is just BN statistics that no longer fit?

This is a pilot, **not** part of METHOD.md or PROTOCOL.md. Nothing in `rsqr/` or
`rsqr_eval/` is changed or imports it. It reads the Merlin adapter and PTQ settings from
`addons/backbone_compare` and trains with `rsqr.fit` unchanged. Two patches apply in its own
processes only:
- Merlin's block-level gradient checkpointing is switched off. Its recompute ran outside
  the quantized context, so the gradients through every block were full-precision ones.
- `rsqr.fit._quant_ctx` is wrapped so that `privbn` knows which cell is active.

## Arms

Every arm starts as exactly the published network.

| arm | BatchNorm in training | batch |
|---|---|---|
| `frozen` | published statistics, eval mode, affine frozen (today's `rsqr.fit`) | 1 |
| `fixnorm` | as `frozen`; each BN-feeding conv row is reset to its published norm after every step | 1 |
| `privbn` | quantized passes normalise with the batch's own statistics (one cell per batch, gradients through them); FP passes use the published statistics | 8 |
| `folded` | published statistics folded into the convs (not run by default: same function as `frozen`, plus free biases) | 1 |

- **Same data for every arm.** Each sees the same 1,600 official-train scans once: 1,600
  steps at batch 1, or 200 at batch 8.
- **lr 3e-6.** METHOD A10's 3e-5 wrecked Merlin within 4 steps in the 2026-11-16 smoke runs:
  centred FP cosine fell to 0.65, with no runaway.
- **Settings shared with Pillar-0:**
  - grid w, a ∈ [4, 8];
  - loss 1 − cos;
  - Adam with per-step cosine;
  - bf16;
  - Merlin's stem conv held at 8 bit.
- **Early stopping is off.** `fit` still picks the centre of the best 3-round window. The
  batched arm validates on 200 val scans (one batch per cell): `es_200.json` continues the
  same seeded draw past the eval block.

## Evaluation

- **Scans:** 256 official-val scans, disjoint from training, early stopping and
  calibration.
- **PTQ:** every model is quantized with the backbone comparison's settings (MSE weight
  clip, p99 activation clip from a FP calibration on the same 64 val scans as `bbc.quant`).
- **Cells:** fp, w8a8, w4a4, w3a3, w2a4 (w3 and w2 lie outside the training grid).
- **Score:** cosine to the published model's FP features, raw and centred.
- **Two rows per model:**
  - `<model>`: its own BN statistics (published for every arm, including `privbn`).
  - `<model>+bn`: the BN statistics re-estimated **per cell, under that cell's
    quantization**, on the 64 calibration scans. Moments are pooled over all voxels of all
    scans, giving the population mean and variance rather than averaged per-scan
    normalisations. There are 3 passes, because each BN depends on the ones before it, and
    the report shows the convergence. FP keeps the published statistics. For `privbn`
    this row is how the arm is meant to be used at inference.
- **BN fit:** per BN, the output standardised by the published affine, z = (y − β)/γ.
  Statistics that fit give mean 0 and variance 1. This is reported per stage and per cell.
- **`memprobe`:** peak memory and step time of one w4a4 training step at batch 1, 2, 4, 8, 12
  and 16, without checkpointing.

Test is never touched.

## Reading the outcome (fixed before the runs)

1. **The eval-only run (`ARMS=""`).** If `published+bn` recovers most of the gap between
   `published` and fp at w4a4 / w2a4, stale BN statistics are the main lever. Private BN is
   then worth building into the method. If not, the damage is in the weights and
   activations, and BN handling alone won't save the low-bit cells.
2. **Training arms.** First check that none ran away (observer growth < 10×). The primary
   comparison is centred fidelity at w4a4 (and w8a8), `+bn` rows against plain rows, with
   fp fidelity ≥ 0.99. `privbn+bn` should beat `published+bn` if training adds anything
   beyond re-estimation. If `frozen`/`fixnorm` match `privbn`, private BN is not needed for
   training. Statistics re-estimated after training may still be.
3. **lr.** 3e-6 is the first value that did not break in 4 steps, not a tuned one. If
   `privbn` is flat over its 200 steps, rerun it at 3e-5 (`SUBDIR` keeps it apart).

## Run

From `rsqr_gefion/`. Every `submit.sh` line prints its `sbatch` commands unless given `--submit`.

```bash
# once, CPU (already done)
PYTHONPATH=addons/bn_pilot:addons/backbone_compare:addons/backbone_compare/.pylib:. \
  .venv/bin/python -m bn_pilot scans --out runs/bn_pilot
ARMS= SUBDIR=recal0 EVAL_TIME=02:00:00 bash addons/bn_pilot/submit.sh --submit   # step 1
MODE=memprobe ARMS="frozen privbn" SUBDIR=mem bash addons/bn_pilot/submit.sh --submit
SMOKE=1 SUBDIR=smoke2 bash addons/bn_pilot/submit.sh --submit
SUBDIR=main bash addons/bn_pilot/submit.sh --submit
```

Outputs go to `runs/bn_pilot/<SUBDIR>/`:
- `<arm>/`: `results.json`, `checkpoint_best.pt`, `weight_norms.jsonl`, `status.json`;
- `memprobe_<arm>.json`;
- `eval/`: features, BN statistics and provenance with the re-estimation convergence;
- `summary.md`.

Tests (CPU, ~17 min; the two memprobe tests take 10), from `addons/bn_pilot`:
`PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. ../../.venv/bin/python -m pytest test_bn_pilot.py -q -p no:cacheprovider`

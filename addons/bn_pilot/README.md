# Private BatchNorm pilot (add-on)

**Question.** Does giving every bit-width cell its own BatchNorm statistics make RSQR work
on Merlin, compared with today's single frozen set of published statistics? "Its own BN
statistics" means switchable BN as in SP-Nets (Guerra et al. 2020) and Any-Precision DNNs
(Yu et al. 2021).

This is a pilot, not part of METHOD.md or PROTOCOL.md. Nothing in `rsqr/` or `rsqr_eval/`
changes. The earlier version (frozen / fixnorm / folded arms, BN re-estimation) is in
`archive_v1/`.

## The two arms

They are identical except for BatchNorm.

**`shared`:** one set of BN statistics, the published one, frozen. This is what `rsqr.fit`
does today.

**`private`:** each of Merlin's 155 BNs gets one set of running statistics per cell (w, a)
of the training grid (25 sets), all initialised from the published statistics. This
follows SP-Nets on ImageNet: "replicate the BN parameters across all the S-BN switches and
fine-tune".
- *Quantized training pass:* the BN normalises with the statistics of the current batch
  (8 scans, one cell per batch). Gradients flow through them. The cell's running
  statistics are updated with the usual moving average (momentum 0.1, the BN's own).
- *Evaluation at a cell:* that cell's running statistics.
- *Full precision:* always the published statistics, so the teacher is the published model.
- *γ and β:* shared and frozen (SP-Nets' default is shared γ/β).
- *No re-estimation after training.*

## Shared by both arms

- `rsqr.fit` as is:
  - grid w, a ∈ [4, 8], one cell drawn per batch;
  - loss 1 − cos to the teacher;
  - Adam, per-step cosine;
  - bf16;
  - stem conv held at 8 bit.
- Batch 8 and 1,000 steps, i.e. 8,000 official-train scans drawn with a fixed seed. Each
  cell's private statistics get about 40 updates.
- lr 3e-6. 3e-5 broke Merlin within 4 steps on 2026-11-16. 3e-6 is not tuned.
- No early stopping and no checkpoint selection: the student evaluated is the final one
  (step 1,000), with its final observer ranges. Validation every 250 steps on 200
  official-val scans (one batch per cell) only logs the curves.

Two pilot-only patches apply in the pilot's processes:
- Merlin's in-block gradient checkpointing is off. Its recompute ran outside the quantized
  context, giving full-precision gradients.
- `rsqr.fit._quant_ctx` is wrapped so the BNs know which cell is running.

## Evaluation

- **Quantizer:** the one used in training. That is minmax weight clipping per output
  channel, plus the activation ranges of `fit`'s observers saved with the selected
  checkpoint. Like the two papers, this evaluates what was trained, with no separate PTQ
  calibration. The published baseline uses the same quantizer, its observers seeded on 32
  FP batches of 8 train scans, the way `fit` seeds a student.
- **Cells:** fp (published model only), w8a8, w6a6, w4a4. All lie inside the training grid.
- **Score:** linear-probe AUROC per condition, using the project's probe
  (`rsqr_eval.probing.nested_auc`: standardise, balanced logistic regression, C by inner
  3-fold CV, outer 5-fold CV).
- **Scans:** the official-val scans not used for early stopping (about 4,800).
- **Conditions:** admitted at ≥ 50 positives and ≥ 50 negatives.
- Test is not touched.

`summary.md` reports:
- **Training:** validation loss untrained → best → last, observer growth (does anything run
  away), and the students' centred FP cosine.
- **Private statistics:** how far they moved from the published ones, per cell and stage.
- **AUROC:** mean over conditions per model and cell, plus each arm's paired difference to
  the published model at the same cell (mean, and in how many conditions it is higher).

## Run

From `rsqr_gefion/`:

```bash
# once (CPU): the scan lists
PYTHONPATH=addons/bn_pilot:addons/backbone_compare:addons/backbone_compare/.pylib:. \
  .venv/bin/python -m bn_pilot scans --out runs/bn_pilot2
SMOKE=1 bash addons/bn_pilot/submit.sh --submit    # plumbing, ~15 min
bash addons/bn_pilot/submit.sh --submit            # the pilot
```

Outputs:
- `runs/bn_pilot2/{shared,private}/`: `results.json`, `checkpoint_best.pt`, `status.json`,
  `private_drift.json`;
- `runs/bn_pilot2/eval/`: features and `probe_results.csv`;
- `runs/bn_pilot2/summary.md`.

Logs go to `logs/bn_pilot2/`.

Tests (CPU, from `addons/bn_pilot`):
`PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. ../../.venv/bin/python -m pytest test_bn_pilot.py -q -p no:cacheprovider`

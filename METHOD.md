# RSQR: method

What the method is, how each part works, and what this repository can run with it. Choices
that change *what is measured* are written here before they go into code.

## Glossary

| Term | Meaning here |
|---|---|
| **Fake quantization** | A tensor is rounded onto a low-bit grid and immediately turned back into floats. Arithmetic stays in floating point, so it measures what quantization does to *accuracy*, not speed. Everything here is fake quantization. |
| **Cell, `w4a4`** | One bit-width configuration: 4-bit weights, 4-bit activations. `fp` = no quantization. |
| **Symmetric grid** | Levels at k·s for k = −qmax…qmax, qmax = 2^(b−1) − 1: 15 levels at 4 bits, 3 at 2 bits (ternary). Used for weights. |
| **Affine grid** | 2^b levels at lo + k·s with an integer zero-point. Used for activations. |
| **Per-tensor / per-channel** | One scale for the whole tensor, or one per output channel. |
| **Clipping** | Choosing the range of the grid; values outside saturate. **minmax**: the largest value. **mse**: the fraction α of the maximum with the smallest rounding-plus-clipping error. **pX**: a two-sided percentile (p99.9 cuts 0.05 % at each end). |
| **Calibration** | A full-precision pass over calibration scans that records a histogram of every quantized activation; ranges are read off the histograms. |
| **Observer** | A range estimate updated during training as an exponential moving average of each batch's percentiles. |
| **STE** | Straight-through estimator: back-propagation treats rounding as the identity; clipped values get zero gradient. |
| **GEMM** | A matrix multiply: Linear, convolution, QKᵀ and P·V in attention. |
| **PTQ / QAT** | Post-training quantization (no training) / quantization-aware training. RSQR is label-free QAT on a feature-matching loss. |
| **Private BN** | One set of BatchNorm running statistics per cell ("switchable BN"). |

## 1. The idea

A trained backbone (the **teacher**) is copied into a **student**. The student is fine-tuned
so that its features, computed under a randomly sampled (w, a) cell at every step, match
the teacher's full-precision features. The loss is feature matching (1 − cosine), so no
labels are needed. The result is one set of weights that holds up across a whole range of
bit widths, rather than a model tuned for one cell.

The question every experiment asks is how the student's frozen features compare with the
published teacher's, both quantized with the same post-training quantizer, at each cell:
absolute AUROC of linear probes per condition, and descriptive geometry of the features.
Results are reported as numbers; no experiment contains a decision rule.

## 2. The quantizer (`rsqr.ptq`)

- **Scope.** Every weight, and every tensor where it enters a GEMM: inputs and weights of
  every Linear / Conv2d / Conv3d, and q, k, v and the attention probabilities P inside
  `F.scaled_dot_product_attention`. Norm layers, nonlinearities, residual adds and pooling
  stay in full precision.
- **Coverage guard.** A GEMM that escapes quantization (a direct `F.linear`, a hand-written
  attention, `nn.MultiheadAttention`) is a hard error at the first quantized forward.
- **Weights.** Symmetric, per output channel, one restricted grid [−qmax, qmax].
- **Activations.** Affine, per tensor, integer zero-point. P uses the same linear grid with
  both ends calibrated or observed.
- **Rounding.** Half to even; STE masked outside the range.
- **Exemptions.** Layers whose input is the image itself (the stem conv) and Pillar-0's
  positional-embedding MLPs are held at 8 bits.
- **Ranges at evaluation.** Calibrated from the model's own full-precision activations on
  the calibration scans (2048-bin histograms), or taken from a student's trained observers.
- **Precision.** Training in bf16 autocast; every scored evaluation in fp32, TF32 off.

## 3. Training the student (`rsqr.fit`)

- **Copy, don't mutate.** Teacher = frozen copy; the teacher's features are computed once
  and cached (keyed by teacher, scans, seed and precision), so training runs no teacher
  forwards.
- **Cells.** One (w, a) drawn i.i.d. uniformly from the inclusive grid per optimizer step;
  validation cycles through every cell in a fixed order, so its loss is stable.
- **Loss and optimizer.** 1 − cos(student quantized, teacher FP); Adam; cosine learning rate
  to 0 over the run (per epoch, or per optimizer step in step mode). No weight decay, no
  gradient clipping.
- **Ranges in training.** EMA observers, one two-sided percentile range per layer, seeded on
  full-precision batches before the first step and updated during training. They are saved
  with the checkpoint.
- **Checkpoint.** Early stopping on a moving average of validation loss (the centre of the
  best window), or a fixed budget returning the final student. Validation runs on a
  held-out fraction of the training scans or on an explicit set.
- **Guards.** No active dropout or stochastic-depth layer (the student would match the
  teacher through a random function). The run is seeded; the bit draw is not.
- **BatchNorm.** By default every torch BatchNorm is frozen at the published statistics.

## 4. Private BatchNorm (`addons/privbn_lowbit`)

The main line of work. A BatchNorm backbone (Merlin) quantized to low bits needs different
normalisation statistics per cell; one frozen published set does not fit them all.

- **Private BN.** Each BatchNorm holds one set of running statistics per training cell,
  all starting from the published ones. In a quantized training pass the BN normalises
  with the batch's statistics and updates the sampled cell's set (momentum 0.1). At
  evaluation each cell uses its own set; full precision uses the published statistics.
  γ and β are shared and frozen.
- **Training quantizer.** Weights clipped by MSE, searched again at every step (minmax would
  round most of Merlin's 2-bit weights to 0). Activation ranges from observers, shared by
  all cells.
- **Models compared.** The published teacher; the sampled student (w 2–8 × a 4–8 for one
  pass over official train, or for 3 passes with `--setup main3`; w 2–8 × a 2–8 for 3 passes
  with `--setup a2`, or for 1 pass with `--setup a2_1pass`); a student trained at one fixed cell; and the teacher run through the
  student's training with the optimizer step removed (`--no-weight-updates`), so its
  private statistics and activation ranges form as the student's do while its weights
  stay published. The last is the baseline that separates what the weight updates add
  from what the statistics and ranges add.
- **Estimated statistics.** `bnstats` estimates a cell's private statistics after training
  the way training sets them (from the published statistics, momentum updates on training
  scans in training mode, no optimizer step), for cells a run did not train.
- **Pillar-0.** Its few BatchNorms (all in the stem) stay frozen at the published
  statistics; batch 1 with 8 accumulated micro-batches per optimizer step, one cell held
  per step.

## 5. Evaluating frozen features

- **PTQ baseline.** Every model gets its own best post-training quantizer: per (model, cell)
  the clipping policy whose quantized features best preserve that model's own
  full-precision features on selection scans, chosen label-free and test-free. Candidates:
  weight clip {minmax, mse} × activation clip {mse, p99.99, p99, p95, p90} (`rsqr_eval`), or
  the activation percentile {99, 99.9, 99.99} with an MSE weight clip (`privbn_lowbit`).
- **Feature grid.** Features of every model at fp and every evaluation cell, on the same
  scans, in one GPU type (low-bit features differ slightly across GPU architectures).
  Untrained "floor" nets of the same architecture give the fp level of a random encoder.
- **Linear probe.** Standardise, then class-balanced L2 logistic regression solved to its
  optimum (no learning-rate or epoch knobs). C is chosen by stratified 5-fold × 5-repeat
  cross-validation on official val, the probe is refit on all of val and scored once on
  official test. Folds are seeded per condition and shared by every (model, cell), so
  comparisons are paired. (`bbc.probe` uses nested cross-validation on one set instead.)
- **Conditions.** Admitted from label counts alone, before any feature exists: at least 50
  positives and 50 negatives on official val and on official test (21 conditions).
  Labels are report-derived; −1 ("not determinable") is masked, never negative.
- **Descriptive geometry** (`rsqr_eval`):
  - agreement with the teacher's FP features and the model's own FP features: centred
    cosine, linear CKA, variance kept, effective rank, feature spread;
  - spectrum: per principal component of the teacher's FP features (raw, on test),
    the student's variance and its correlation ρ with the teacher along it;
  - subspace: probes on the top-k teacher-FP principal components, fit on val, scored on
    test (projections use an unscaled probe, so k = D reproduces the unprojected probe);
  - marginals: distributions of individual feature dimensions, teacher against student;
  - decomposition: the training loss split along the teacher's principal components into
    mean offset, spectrum mismatch and PC misalignment, tracked through training
    (`rsqr_eval.decomp`, attached to `rsqr.fit` through its `_probe` hook).

## 6. Data and backbones

- **Merlin.** The scan universe is every volume with a report row and a label row (25,275
  scans), split by Merlin's official train / val / test column, which is patient-disjoint:
  train 15,175, val 5,018, test 5,082. Training uses official train; probes are fit on val
  and scored on test. Calibration and selection scans are kept out of training and test
  (`privbn_lowbit`: drawn from official val; `rsqr_eval.splits`: carved from official
  train).
- **Backbones.** Merlin (stanfordmimi/Merlin, CLIP image encoder, 2048-d pooled feature,
  its own preprocessing) and Pillar-0 (YalaLab/Pillar0-AbdomenCT at a pinned revision, the
  official rave preprocessing: 1.5 mm, 384³, 11 HU windows). `addons/backbone_compare` also
  covers nnFoundation-CNN and -ViT for the full-precision comparison.

## 7. Integrity guards

- Every derived split carries a `split_id` over its name lists; feature files carry
  `feature_set` and `split_id` stamps and checkpoints have their split beside them. A
  missing or mismatched stamp is an error, never a warning.
- No calibration or selection scan may be in the test set; sets are checked disjoint on
  every load.
- Files merged into one grid must agree on stamps, scans, labels and teacher cells (exact
  equality) and come from one GPU type.
- Provenance (weights sha256, settings, host, job) is written beside every output.

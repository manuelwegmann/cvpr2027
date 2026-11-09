# RSQR protocol v2 (pre-registration)

> **Complete, 2026-11-09; not binding until committed.** Every value is filled in. It
> becomes the pre-registration when the file is committed, **before the first experiment
> job**. The commit's hash and date are the proof of registration.
> Allowed before that commit, because none of it touches a label together with a feature:
> GPU smoke tests, `check_data`, `preproc_view`, and drawing the splits and counting labels
> (`python -m rsqr_eval.splits`), which is how the condition list in §4 is produced.

This protocol is derived from `METHOD.md` (the binding method sheet; its item IDs are given
in brackets, e.g. [D5]) and contains no choice that is not written there. It replaces
PROTOCOL v1 (the archive's, last rewritten 2026-10-15), whose numbers rest on a different
preprocessing, a log2 attention grid and a scan set chosen by download. Section 12 lists
what changed.

**What this protocol fixes, and what it does not.** It fixes in advance the data, the
conditions, the quantization grid, the estimators, and which quantities are the headline
ones (§8). It sets **no success criterion and no decision rule** [D5, D7]. The results are
reported as numbers, intervals and plots, and the authors comment on them. Fixing the
analysis beforehand means no quantity, cell or condition can be picked after the results
are known.

---

## 1. Question

**Primary.** Fine-tune a copy of a trained model so that it reproduces the model's own
full-precision (FP) features while its weights and activations are rounded to randomly drawn
bit-widths (RSQR). Does that copy lose less accuracy under 4-bit weights and 4-bit
activations (W4A4) than the original model does under the best label-free post-training
quantization (PTQ) a search can find? Is the quantized copy also better in absolute terms?
Backbone: Pillar-0, an abdominal-CT foundation model. Task: 30 silver-standard findings
from radiology reports, read off by linear probes on frozen features.

**Geometry (one headline quantity).** Does the quantized copy keep the teacher's
leading feature directions better than the quantized teacher does?

**Not in this study:** the QAT-initialization arm, i.e. supervised quantization-aware
fine-tuning for one finding, started from the RSQR copy versus from the teacher (METHOD E;
not run, decided 2026-11-09). If it is run later, it gets an amendment to this protocol,
committed before its first job.

**STL-10** (ResNet18, ViT-B/16) is an ablation and support for theory. It is not part of
this registration (§10).

## 2. Data

- **Scans [A2].** The 5,042 Merlin abdominal CT scans available on the Hendrix cluster:
  every downloaded volume that has a report row and a label row
  (`rsqr_eval/data/merlin_index.py`). This is a fifth of Merlin's ~25.5k scans. The full
  set did not fit the storage and compute available (§13). **Representativeness**
  (checked 2026-11-09, labels only): against the other 20,233 labelled scans, no condition's
  positive/negative balance differs (Fisher exact per condition, Holm-corrected over 30,
  0/30 at 0.05). Neither do the masking rates or the mix of Merlin's own train/val/test
  split (χ² p = 0.16). The per-condition table, with prevalence differences and 95%
  intervals, goes in the supplement. Merlin's own train/val/test column is not used:
  replicate splits are random.
- **Replicates [D5, C8].** 3 replicates, seeds 1, 2, 3. Each seed
  draws its own split purely at random over the sorted scan names; no draw is rejected
  [A5]. A replicate's seed also fixes torch's random state and the training-batch order. The
  bit-width draw is deliberately unseeded.
- **Split sizes [A3].** Per replicate: holdout 2,500, calib 256, dev 256, train = the rest
  (2,030; inside it a random 90/10 cut into 1,827 training and 203 validation scans for
  early stopping). The holdout is used only to
  score; calib only to set quantization ranges and BatchNorm statistics; dev only to choose
  the PTQ policy; train only to train. Every split, feature file, head and checkpoint carries
  the split's `split_id`, and a mismatch is fatal [H].
- **Preprocessing [A7].** Pillar-0's official pipeline (YalaLab rave, pinned commit): 1.5 mm
  spacing, SimpleITK axes with the slice axis flipped, z padded with −1024 HU, rave's 11 HU
  windows scaled to [0, 1], 384³ voxels, no further normalisation. STL-10 [A8]: resize
  96 → 224, ImageNet normalisation, no crop (§10).

## 3. Labels [A6]

Labels are 1 (present), 0 (absent) and −1 (not determinable from the report). −1 and blank
cells are masked: such a scan drops out of that condition only. They are not treated as
negatives. The labels are silver-standard (read from reports, not images). The `-1` label
audit (`audit_labels.py`) is re-run on the chosen universe before the first job. In the
archive, 49.1% of atelectasis `-1` rows contained affirmative findings.

## 4. Conditions [A5]

A condition is admitted if it has at least 50 positives **and** at least
50 negatives on **every** replicate's holdout, counted from labels only,
before any feature exists. The admitted list is written once to `conditions.json` and
every stage reads that file.

**Admitted: 16 of 30 conditions** (drawn 2026-11-09, `runs/pillar0_seeds/conditions.json`;
smallest count over the three replicate holdouts, seeds 1-3, 2,500 scans each):

| Condition | min. positives | min. negatives |
|---|---|---|
| osteopenia | 52 | 553 |
| prostatomegaly | 53 | 609 |
| renal hypodensities | 55 | 694 |
| splenomegaly | 55 | 1638 |
| submucosal edema | 60 | 62 |
| cardiomegaly | 62 | 130 |
| fracture | 66 | 98 |
| pancreatic atrophy | 72 | 1623 |
| gallstones | 74 | 97 |
| hiatal hernia | 148 | 939 |
| anasarca | 159 | 1007 |
| ascites | 180 | 78 |
| renal cyst | 262 | 724 |
| pleural effusion | 390 | 263 |
| surgically absent gallbladder | 400 | 1136 |
| atelectasis | 441 | 526 |

## 5. Models

### 5.1 Teacher T\* [C6]

The pretrained Pillar-0 image tower (HF `YalaLab/Pillar0-AbdomenCT`, pinned revision),
with its 8 stem BatchNorm layers folded into the preceding convolutions, so that training and
evaluation see one fixed function. The folded statistics are **re-estimated on the
replicate's 256 calib scans** (population mean and variance per channel), so T\* is
Pillar-0 adjusted to Merlin and differs slightly between replicates. Gates: G0 (fatal if between-scan spread drops below
20% of the pretrained model's), G1 (split-half noise; a warning only), G2 (fold exactness;
fatal). STL-10 teachers are the torchvision ImageNet weights with their published BatchNorm
statistics, frozen.

### 5.2 RSQR student [C1-C8]

- **What is trained:** a copy of T\*, all weights trainable. Loss = 1 − cosine(student
  features, teacher features), batch mean [C2]. Teacher features are computed once and
  cached under a key that includes precision [C7].
- **Bit-widths [C1, C1b]:** weight and activation bits each in {4, …, 8} (25 cells). Each
  training micro-batch draws one cell uniformly at random, independently of earlier draws.
  Validation cycles through all 25 cells in a fixed order.
- **Optimiser [C2, A10]:** Adam (0.9, 0.999, 1e-8), no weight decay, no gradient
  clipping. lr 3e-5 for Pillar-0 (carried over from the pilot, not re-tuned), batch 1. For
  STL-10, see §10.
- **Budget and schedule [A4, C2b]:** 20 epochs. Learning rate: cosine from 3e-5 to 0
  over the 20 epochs, stepped once per epoch; a run that stops early never reaches the
  lowest rates.
- **Early stopping [C5]:** on. The validation loss is averaged over a moving window of 3
  epochs, and the saved checkpoint is the middle epoch of the best window. Training stops
  after 5 epochs without a new best, so the earliest stop is epoch 8. The checkpoint
  carries that epoch's observer ranges.
- **Precision [B8]:** training in bf16. The validation loss stays in bf16, because it only
  selects the checkpoint and is never reported.
- **No stochastic layers [C4]:** training refuses to start if any dropout or
  stochastic-depth layer is active.
- **Training-time ranges [B11]:** EMA observers (momentum 0.99), seeded by an FP pass,
  updated on training batches only, frozen in validation, including the attention
  probabilities.

## 6. Quantization [B1-B11]

All quantization is simulated ("fake"): values are rounded onto a low-bit grid and
computed in floating point. It measures accuracy, not speed, and no speed is claimed [B10].

- **What is quantized [B1]:** every weight, and every tensor where it enters a matrix
  multiply, both operands: Linear and convolution inputs, q, k, v, and the attention
  probabilities P before P·V. LayerNorm, softmax, GELU, residual additions, biases and
  pooling stay in FP. The attention scores S = q·kᵀ are not re-quantized.
- **Coverage guard [B1b]:** during every quantized forward, any matrix multiply that does
  not pass through a quantized site is a hard error.
- **Weights [B2, B3]:** symmetric, one scale per output channel, levels −qmax…qmax
  (2^b − 1 levels). Clipping during training: min-max. At evaluation the PTQ search picks
  min-max or mse.
- **Activations [B4, B5]:** one range per tensor, asymmetric, with an integer zero-point.
  Every range is widened to contain 0. P is treated like any other activation: linear grid,
  range from calibration or an observer.
- **Exemptions [B6]:** held at max(cell bits, 8): the Pillar-0 stem convolution and its 36
  positional-embedding (`cpb_mlp`) Linears; STL-10 `conv1` (ResNet18) and `patch_embed.proj`
  (ViT). Attention sites and the last layer are never exempt.
- **Rounding [B7]:** half-to-even; the straight-through gradient is zero outside the range.
- **Calibration [B9]:** ranges from the FP model, over all calib scans, 2048-bin histograms.
- **Percentiles [C3]:** pX is two-sided everywhere: p99.9 clips 0.05% at each end.

## 7. Evaluation of frozen features

- **Cells [D3]:** fp, w8a8, w6a6, w4a4, w3a4, w3a3.
- **PTQ baseline [D1, D2]:** `ptq_best` only. Per model and cell, 30 candidates (2 weight
  clips × 15 activation clips) are scored on the dev scans by raw cosine to that model's own
  FP features. The best is kept. No labels and no holdout scans are used. Teacher and
  student each get their own search.
- **Extraction precision [B8]:** fp32 for every reported number. cuDNN TF32 convolutions
  stay at PyTorch's default (on).
- **Probe [D4]:** standardise, then class-balanced logistic regression. C grid 1e-7…1e4
  (12 values). 5 folds × 5 repeats, with folds shared across cells. **C nested inside each
  training fold (5 inner folds) is primary.** C swept on the averaged CV is descriptive.
  Metric: holdout AUROC per condition.
- **Floor [D6]:** three untrained networks of T\*'s architecture per replicate, extracted at
  fp in the grid's own job. Signal retained = 100 · (AUROC − floor) / (teacher-FP AUROC −
  floor), as a ratio of means over conditions.

## 8. Headline quantities (Pillar-0)

### 8.1 Per replicate [D5]

At **W4A4**, `ptq_best`, nested AUROC, averaged over the admitted conditions:

1. **DiD** = (teacher FP − teacher W4A4) − (student FP − student W4A4). Positive: the
   student loses less.
2. **Quantized gap** = student W4A4 − teacher W4A4. Positive: the quantized student is
   better in absolute terms.

Reported beside each, per replicate: a percentile bootstrap interval over conditions
(10,000 resamples, seed 7) and the number of conditions in which the student does better.

### 8.2 Across replicates [D5]

For each quantity: the 3 replicate values, their mean ± s.d. (ddof = 1) and the two-sided
95% t-interval (df = 2, t = 4.303). No verdict is drawn from them. Within-replicate
intervals are shown beside these and are never pooled with them.

### 8.3 Geometry [D7]

ρ@10 at W4A4 is the mean correlation with the teacher-FP coordinates over the teacher's top
10 principal components, in the raw (unstandardised) teacher-FP PCA basis. Reported:
student − teacher per replicate, mean ± s.d. and the 95% t-interval over the 3 replicates.
No verdict.

### 8.4 Secondary [D3b]

**w3a4**: both quantities of 8.1 with the same intervals.

### 8.5 Descriptive

- Absolute nested AUROC for every (model, cell), mean ± s.d. over replicates. Masking −1
  labels leaves an easier population, so absolute AUROC is optimistic. Gaps between models
  on the same scans are not affected.
- Swept-C tables; signal retained [D6]; ρ_k curves, PCA-truncated probes (100% reference =
  the same unstandardised probe on the unprojected features) and marginals [D7].
- Agreement statistics: centred cosine, CKA, spread, var_kept, effective rank [D8].

## 9. QAT-initialization arm [E]

Not run in this study (decided 2026-11-09). Its design stays in METHOD E. Running it
needs an amendment to this protocol first: which conditions, from label counts only [E1];
the budget [E3]; the validation set [E5]; and how it is reported [E8]. The amendment is
committed before the arm's first job.

## 10. STL-10 [F0-F2]

Not part of this registration. STL-10 (ResNet18, ViT-B/16) is an ablation and support for
theory, reported descriptively [F0, F2]. Its runs get an amendment to this protocol (its
budget, number of replicates and decomposition tracking), committed before its first job.

## 11. Integrity, environment and hardware [H, A9]

- `split_id` stamps everywhere with no unstamped path. `open_features` is the one feature
  loader. `extract` and `fold_bn` refuse to run without a GPU. Plus the coverage guard
  [B1b], the stochastic-layer assert [C4] and the QAT step-0 guard [E3].
- Every artifact records git sha and dirty flag, config hash, library versions, host and
  GPU.
- Environment: `.venv` built by `scripts/setup_env.sh` from the pinned `requirements.txt`
  (Python 3.12, torch 2.13.0 + CUDA 13.0 wheels).
- Hardware [A9]: KU's Hendrix cluster, with no card type required. Every job runs on
  any bf16-capable GPU (Ampere or newer). Student training runs on 48 GB or larger cards
  (A40, L40S or H100); its W4A4 step needs about 40 GiB. Low-bit features differ slightly
  between GPU architectures, so all models of one replicate's grid (teacher, student,
  floor nets) are extracted in one job, on one card. Every headline quantity compares models
  within a replicate. Different replicates may run on different card types, and each
  artifact records its card.

## 12. What changed from v1

- Official Pillar-0 preprocessing replaces the reconstruction [A7].
- Attention probabilities are quantized on a linear grid; log2 is gone [B5].
- Integer zero-point with ranges that contain 0 [B4]; weight grid ±qmax [B2].
- Coverage guard [B1b]; stochastic-layer assert [C4].
- Training cells drawn i.i.d. [C1b]; early stopping on [C5]; teacher cache keyed with
  precision [C7].
- Grid fp/w8a8/w6a6/w4a4/w3a4/w3a3; w3a4 replaces w2a4 as the secondary cell [D3, D3b].
- No decision rules: v1's verdict ("replicated iff the lower bound > 0") is gone. The
  headline quantities are named in advance and reported with intervals [D5]. ρ@10 is now
  one of them [D7]; it was post hoc in v1.
- The floor is part of every replicate's grid job [D6].
- 3 replicates instead of v1's 5 [D5]. The QAT arm, exploratory in v1, is not run [E].
- Conditions admitted by a pre-registered count rule on every replicate's holdout, not by a
  frozen list [A5].
- STL-10 is left to a later amendment [F].

## 13. Limitations (stated in the paper)

1. **Three replicates.** At df = 2 the 95% t multiplier is 4.30 (2.78 at five
   replicates), and the spread rests on three values, so the intervals across replicates
   are wide.
2. No fixed-bit QAT student: the study does not say whether random sampling beats training
   at one operating point. Nor is there a fine-tuning-only control (a student fine-tuned in
   FP), so "fine-tuned at all" is not separated from "fine-tuned under random bit-widths"
   [E9].
3. The training and evaluation quantizers differ by design: EMA observers, min-max weights
   and bf16 in training; a searched, calibrated policy in fp32 at evaluation [B3, B8, B11].
4. Pillar-0's positional embedding is effectively FP at evaluation (cached in eval mode)
   but 8-bit and trained during student training [B6].
5. The PTQ search scores raw cosine, which separates candidates less sharply when features
   share a large common direction [D2]. There is no AdaRound/BRECQ-style rounding
   optimisation in the baseline.
6. Silver-standard labels; masking selects an easier population [A6, D5].
7. lr 3e-5 was selected on a pilot holdout and not re-tuned [A10].
8. Calibration scans come from the training distribution (excluded from training, not
   independent of it).
9. bf16 validation loss for checkpoint selection; TF32 convolutions in fp32 passes [B8].
10. Simulated quantization only: no speed is measured [B10].
11. **A fifth of Merlin.** Storage and compute limited the study to the 5,042 scans on the
    cluster (~600 GB of ~3 TB). The full set at the same training schedule would cost ~10×
    the GPU time per student. The subset matches the full set's label balance (§2). But
    fewer conditions reach the admission threshold, and the intervals are wider than the
    full set would give.
12. **The same scans as the earlier (archive) study.** The pilot that chose lr 3e-5 used
    them. The ρ@10 test is therefore a test on new replicates, a new preprocessing and a new
    method, but not on new scans.
13. Mixed GPU types across replicates (each replicate's grid on one card) add a small
    source of variation to the replicate spread [A9].

## 14. Deviations

After the commit, any change to this protocol is recorded in Appendix A with the date, the
reason and whether any result had been seen. A change made after a result was seen is
reported as such in the paper.

## Appendix A. Document history

| Date | Change |
|---|---|
| 2026-11-09 | v2 drafted from METHOD.md (draft 2, as of 2026-11-05) for the runs on Hendrix; blanks left for the data talk and three decisions (C6, E8 rule, A9). |
| 2026-11-09 | Universe filled in: the 5,042 Hendrix scans (the user); representativeness check; limitations 12-13. |
| 2026-11-09 | Condition list filled in from the split draw: 16 admitted (§4). |
| 2026-11-09 | Defaults filled in: splits 2,500/256/256, 20 epochs per-epoch cosine, 50/50, Merlin split column unused. |
| 2026-11-09 | T\* folds re-estimated BatchNorm statistics (C6). |
| 2026-11-09 | Early stopping patience 5 (C5); STL-10 left to an amendment (F). |
| 2026-11-09 | No decision rules (D5, D7): headline quantities with intervals, commented by the authors; §8 rewritten. |
| 2026-11-09 | 3 replicates (D5); QAT arm not run (E); no GPU type required, one extract job per replicate's grid (A9); limitations renumbered (n = 3 added, QAT-only ones removed). |

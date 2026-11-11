# RSQR protocol v2 (pre-registration)

> **Redrafted 2026-11-10 for the full Merlin set on Gefion (METHOD A2), and 2026-11-11 for
> Merlin's official split; not binding until committed.** No value is open: the
> condition list (§4) was filled in from `python -m rsqr_eval.splits --official` on
> 2026-11-11. It becomes the pre-registration when the file is committed, **before the first experiment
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

- **Scans [A2].** The full Merlin Abdominal CT Dataset: **25,275 scans**, every volume
  that has a report row and a label row (`rsqr_eval/data/merlin_index.py`; 25,489 volumes
  downloaded, 25,494 report rows, 25,275 label rows; counted 2026-11-10 on Gefion). The
  four Merlin tables are byte-identical to the copies the earlier work used (sha256).
- **Partition [A2, A3]: Merlin's official train/val/test column** (`reports_final.xlsx`).
  Over the 25,275 scans: **train 15,175, val 5,018, test 5,082**; every scan has exactly
  one split value.
- **Patients.** Merlin releases no patient identifier (25,494 scans from 18,317
  patients). The official split is patient-disjoint by the arithmetic of the Merlin paper's
  Table 1 (patients per split sum to the dataset's total, 18,321); the paper's text does not
  say so outright (§13).
- **Roles [A3].**
  - **Test** (official test, 5,082): the only scored set, the same for every replicate.
  - **Val** (official val, 5,018): the linear probes are fit on it and their C is chosen
    there (§7). A fixed random **1,000** of it, drawn with the replicate seed, is the
    student's label-free early-stopping set (§5.2).
  - **Calib** (256) and **dev** (256): drawn with the replicate seed from official train.
    Calib only sets quantization ranges and T\*'s BatchNorm statistics; dev only chooses
    the PTQ policy. Neither is trained on.
  - **Train**: the rest of official train, **14,663** scans, used only to train.
  - No two sets overlap, except early-stop ⊂ val. Every split, feature file, head and
    checkpoint carries the split's `split_id`, and a mismatch is fatal [H].
- **Replicates [D5, C8].** 3 replicates, seeds 1, 2, 3. A replicate's seed draws its
  calib/dev scans and its early-stopping subset, and fixes torch's random state and the
  training-batch order. The bit-width draw is deliberately unseeded. Test and val are the
  same for every replicate.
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

A condition is admitted if it has at least 50 positives **and** at least 50 negatives,
`-1` masked, on official **val** (where its probe is fit) **and** on official **test**
(where it is scored), counted from labels only, before any feature exists. Both sets are
fixed, so the list does not depend on the replicate seeds. The admitted list is written
once to `conditions.json` and every stage reads that file.

**Admitted: 21 of 30 conditions** (`python -m rsqr_eval.splits --official --replicates 3
--out runs/pillar0_seeds`, run 2026-11-11 by the user; `runs/pillar0_seeds/conditions.json`,
sha256 `a2ecea0a5c44f8e7…`). Positives and negatives, `-1` masked, on official val (5,018
scans) and official test (5,082 scans):

| Condition | Val pos / neg | Test pos / neg |
|---|---|---|
| submucosal edema | 146 / 131 | 144 / 162 |
| renal hypodensities | 122 / 1,398 | 122 / 1,355 |
| aortic valve calcification | 61 / 54 | 72 / 69 |
| coronary calcification | 57 / 357 | 63 / 372 |
| pancreatic atrophy | 118 / 3,290 | 161 / 3,197 |
| renal cyst | 544 / 1,466 | 546 / 1,412 |
| osteopenia | 119 / 1,186 | 147 / 1,069 |
| surgically absent gallbladder | 805 / 2,279 | 843 / 2,186 |
| atelectasis | 902 / 1,056 | 903 / 990 |
| anasarca | 318 / 2,040 | 352 / 1,992 |
| hiatal hernia | 280 / 1,863 | 312 / 1,847 |
| prostatomegaly | 115 / 1,170 | 81 / 1,213 |
| cardiomegaly | 123 / 265 | 119 / 291 |
| splenomegaly | 109 / 3,298 | 141 / 3,225 |
| atherosclerosis | 778 / 63 | 879 / 55 |
| ascites | 366 / 157 | 365 / 183 |
| pleural effusion | 794 / 556 | 834 / 556 |
| gallstones | 148 / 223 | 148 / 248 |
| hydronephrosis | 72 / 2,003 | 112 / 2,079 |
| bowel obstruction | 64 / 1,381 | 72 / 1,345 |
| fracture | 175 / 195 | 177 / 196 |

**Not admitted (9)**, with the side and class below 50:

| Condition | Val pos / neg | Test pos / neg | Fails on |
|---|---|---|---|
| thrombosis | 80 / 23 | 77 / 32 | val negatives, test negatives |
| metastatic disease | 24 / 123 | 46 / 123 | val positives, test positives |
| abdominal aortic aneurysm | 16 / 62 | 17 / 79 | val positives, test positives |
| lymphadenopathy | 28 / 184 | 49 / 205 | val positives, test positives |
| biliary ductal dilation | 33 / 197 | 52 / 211 | val positives |
| hepatomegaly | 44 / 1,269 | 57 / 1,150 | val positives |
| hepatic steatosis | 250 / 32 | 272 / 27 | val negatives, test negatives |
| appendicitis | 32 / 60 | 43 / 52 | val positives, test positives |
| free air | 37 / 910 | 45 / 929 | val positives, test positives |

The 16-condition list drawn on 2026-11-09 belonged to the 5,042-scan universe and no longer
applies.

The `-1` label audit was re-run on the full set (2026-11-10, report text only): the lower
bound on affirmative findings hidden in `-1` is 49.1% for atelectasis (7,748 of 15,777
scans), as in the archive, and 1.5-7.9% for the other audited conditions.

## 5. Models

### 5.1 Teacher T\* [C6]

The pretrained Pillar-0 image tower (HF `YalaLab/Pillar0-AbdomenCT`, pinned revision
`d73d111`; weights byte-identical to the earlier work's, sha256). **It never saw Merlin in
training**, as far as the public record shows (checked 2026-11-10): the weights were
published once (commit `80f1e2d`) from the UCSF abdomen-CT run
(`..._multimodal_ucsf_abd_ct_r384_multiwindow_inpt_ep300__exp170`, epoch 22, per the
checkpoint's `config.json`); later commits change only the README. The Pillar-0 paper
(arXiv 2511.17803) pretrains it on UCSF exams only and uses Merlin's test split as an
external test set. Its Merlin-trained variants ("Stanford Only", "UCSF + Stanford") are
not this checkpoint. With its 8 stem BatchNorm layers folded into the preceding convolutions, so that training and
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
- **Budget and schedule [A4, C2b]:** **36,540 optimizer steps**, the Hendrix pilot's
  (20 epochs × 1,827 scans, batch 1), over the 14,663 training scans (~2.5 passes, the
  batch order reshuffled at each pass). Learning rate: cosine from 3e-5 to 0, stepped
  after every optimizer step over the 36,540 (the pilot stepped it once per epoch); a run
  that stops early never reaches the lowest rates.
- **Early stopping [C5]:** on, validated on the replicate's 1,000 early-stopping scans
  from official val (label-free) **every 3,654 optimizer steps** (10 rounds). The
  validation loss is averaged over a moving window of **3 rounds**, and the saved
  checkpoint is the middle round of the best window. Training stops after **3 rounds**
  without a new best, so the earliest stop is round 6. The checkpoint carries that round's
  observer ranges.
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
- **PTQ baseline [D1, D2]:** `ptq_best` only. Per model and cell, 10 candidates (2 weight
  clips: minmax, mse × 5 activation clips: mse, p99.99, p99, p95, p90) are scored on the
  dev scans by raw cosine to that model's own FP features. The best is kept. No labels and no holdout scans are used. Teacher and
  student each get their own search.
- **Extraction precision [B8]:** fp32 for every reported number. cuDNN TF32 convolutions
  stay at PyTorch's default (on).
- **Probe [D4]:** standardise, then class-balanced logistic regression. C grid 1e-7…1e4
  (12 values). **C is chosen by stratified 5-fold cross-validation inside official val,
  repeated 5 times (highest mean AUROC over the 25 held-out folds, no 1-SE rule); the
  probe is refit on all of val with that C and scored once on official test.** Folds are
  shared across cells. Metric: test AUROC per condition. Val and test are
  patient-disjoint, so no patient sits on both sides of a probe, and the test set chooses
  nothing. This is the only estimator: every AUROC in this protocol is a val-fit probe
  scored on test (no swept-C variant).
- **Floor [D6]:** one untrained network of T\*'s architecture per replicate (seed 0),
  extracted at fp with the teacher. Signal retained = 100 · (AUROC − floor) /
  (teacher-FP AUROC − floor), as a ratio of means over conditions.

## 8. Headline quantities (Pillar-0)

### 8.1 Per replicate [D5]

At **W4A4**, `ptq_best`, test AUROC of the val-fit probe (§7), averaged over the admitted
conditions:

1. **DiD** = (teacher FP − teacher W4A4) − (student FP − student W4A4). Positive: the
   student loses less.
2. **Quantized gap** = student W4A4 − teacher W4A4. Positive: the quantized student is
   better in absolute terms.

Reported beside each, per replicate: a percentile bootstrap interval over conditions
(10,000 resamples, seed 7) and the number of conditions in which the student does better.

### 8.2 Across replicates [D5]

For each quantity: the 3 replicate values, their mean ± s.d. (ddof = 1) and the two-sided
95% t-interval (df = 2, t = 4.303). No verdict is drawn from them. Within-replicate
intervals are shown beside these and are never pooled with them. Every replicate is scored
on the same test set, so this interval covers what a replicate varies (calib/dev, T\*,
the PTQ search, training), not the sampling of the test scans.

### 8.3 Geometry [D7]

ρ@10 at W4A4 is the mean correlation with the teacher-FP coordinates over the teacher's top
10 principal components, in the raw (unstandardised) teacher-FP PCA basis, computed on the
test scans (label-free). Reported:
student − teacher per replicate, mean ± s.d. and the 95% t-interval over the 3 replicates.
No verdict.

### 8.4 Secondary [D3b]

**w3a4**: both quantities of 8.1 with the same intervals.

### 8.5 Descriptive

- Absolute test AUROC for every (model, cell), mean ± s.d. over replicates. Masking −1
  labels leaves an easier population, so absolute AUROC is optimistic. Gaps between models
  on the same scans are not affected.
- Signal retained [D6]; ρ_k curves, PCA-truncated probes (fit on val and scored on test
  in the test teacher-FP basis; 100% reference = the same unstandardised probe on the
  unprojected features) and marginals [D7].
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
- Hardware [A9]: the Gefion cluster (DCAI), where every card is an NVIDIA H100 80 GB
  (HBM3). The W4A4 training step needs about 40 GiB. Low-bit features differ slightly
  between GPU architectures, so all models of one replicate's grid (teacher, student,
  floor nets) are extracted on one GPU type: teacher and floor nets in one job right after
  the fold (beside student training), the student in a second job after training, under
  the same split, then merged; the result equals one job's up to GPU kernel
  nondeterminism. `merge_features` and the analysis refuse feature files from
  different GPU types. On Gefion every card is the same type. Each artifact records its
  card.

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
- Merlin's official train/val/test split (patient-disjoint) replaces random scan-level
  splits [A2, A3]; one fixed test set for all replicates.
- Probes fit on official val (C by 5 × 5 CV there) and scored on official test, replacing
  5×5 nested CV inside the holdout; swept C dropped [D4, D7].
- Early stopping on 1,000 official-val scans instead of a 90/10 cut of the train pool,
  every 3,654 steps, window 3 / patience 3 rounds; the cosine stepped per optimizer step
  over the pilot's 36,540 steps [C5, C2b, A4].
- Conditions admitted by a pre-registered count rule on val and test, not by a frozen list
  [A5].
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
8. Calibration scans come from official train (excluded from student training, not
   independent of it).
9. bf16 validation loss for checkpoint selection; TF32 convolutions in fp32 passes [B8].
10. Simulated quantization only: no speed is measured [B10].
11. **Patient-disjointness is inferred, not stated.** Merlin has no patient identifier.
    The official split is patient-disjoint by the Merlin paper's Table 1 (patients per
    split sum to the total); its text says only that one patient's CTs are not in "a
    single split". Calib/dev/train are drawn by scan inside official train, so they share
    patients with each other, but not with val or test.
12. **lr 3e-5 comes from a pilot on 5,042 of these scans** (the earlier study), at that
    pilot's number of optimizer steps. This study keeps that step count (A4), but each
    scan is seen ~8× less often, because the training pool is ~8× larger. The earlier
    study's scans are a subset of this universe, and about a fifth of them are now in the
    official test set, so its results were seen on part of the data.
13. Pillar-0's own evaluation used Merlin's test split as an external test set (linear
    probes). The teacher was not trained on Merlin (§5.1). We score on the same test split.
14. **One test set.** Every replicate is scored on the same official test scans, so the
    across-replicate interval does not include test-sampling variation; the
    within-replicate condition bootstrap does not either.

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
| 2026-11-10 | Redrafted for the full Merlin set on Gefion (METHOD A2, the user): 25,275 scans (§2); the 5,042 universe, its representativeness check and the 16-condition list removed; split sizes, budget and condition list back to `[DATA TALK]` (A3, A4, A5); patient caveat; teacher provenance checked (§5.1); label audit re-run on the full set (§4); hardware = Gefion H100 (§11); limitations 11-13 replaced. |
| 2026-11-11 | Merlin's official split (METHOD A2/A3, the user and the supervisor): test = official test, val = official val (probes fit there; 1,000 for early stopping), calib/dev from official train; admission on val and test (21 counted); probe fit on val and scored on test (D4); per-step cosine over the pilot's step count (A4/C2b; exact values `[DECIDE]`); §2, §4, §5.2, §7, §8, §12, §13 updated (limitation 11 rewritten, 14 added). |
| 2026-11-11 | Budget and early stopping filled in (METHOD A4/C2b/C5, the user): 36,540 optimizer steps, per-step cosine, validation every 3,654 steps, window 3 / patience 3 rounds (§5.2, §12). |
| 2026-11-11 | Probe details filled in (METHOD D4/D7, the user): C by 5-fold × 5-repeat CV on val, refit on val, scored on test; swept C dropped; PCA-truncated probes the same; teacher-FP basis on test (§7, §8.3, §8.5, §12). |
| 2026-11-11 | §11: a replicate's grid is extracted in two jobs (teacher + floor nets after the fold, student after training) on one GPU type, enforced, instead of one job (METHOD A9, the user; wall time). |
| 2026-11-11 | §7: PTQ policy search 10 candidates instead of 30 (METHOD D2, the user). |
| 2026-11-11 | §7: one floor net per replicate instead of three (METHOD D6, the user). |
| 2026-11-11 | §4 filled in from the split draw (`splits --official`, seeds 1-3): 21 of 30 conditions admitted, counts on val and test, the 9 not admitted with their failing side; no value left open. |

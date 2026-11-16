# RSQR method sheet

**Draft 2, 2026-10-21; updated 2026-11-02 and 2026-11-11 (official split, A2/A3/A5/C5/D4).** All items are decided except A7 (Pillar-0
preprocessing, pending the user's supervisor), the items marked `OPEN (data talk)`, and
the implementation questions still open under "Open implementation questions" below
(2, 5, 11 in part, 12, 14; the other nine were decided 2026-11-02). Each is decided here
before the code it touches.
Draft 1 was 2026-10-20. This sheet is the single source for every choice that changes
*what is measured*. Code in this repo must not implement a choice that is not written here.
A change is made here first, dated, and then in code. PROTOCOL v2 is derived from this
sheet once it is agreed.

- **Archive:** `<archive>` at commit `86f5fb8`. Every `file:line` below refers
  to the archive at that commit. The archive is never modified.
- **Status legend:**
  - `AGREED`: decided by the user.
  - `PROPOSED`: Claude's recommendation, awaiting the user.
  - `OPEN`: needs a decision.
  - `OPEN (data talk)`: deferred to the separate conversation on data and budgets.
- **Code column:**
  - *keep*: port as is.
  - *fix*: port and change.
  - *build*: does not exist yet.
  - *remove*: not ported.
- **How to mark up:** edit the Status cell, and put comments inline as `> USER: …`.

---

## 0. Glossary

| Term | Meaning here |
|---|---|
| **Fake quantization** | A tensor is rounded onto a low-bit grid and immediately turned back into floats. Arithmetic stays in floating point, so it measures what quantization does to *accuracy*, not speed. Everything in this project is fake quantization. |
| **Weight / activation** | Weights are a layer's learned parameters. Activations are the tensors flowing between layers, which depend on the input. |
| **Cell, `w4a4`** | One bit-width configuration: 4-bit weights, 4-bit activations. `fp` = no quantization. |
| **Symmetric grid** | Levels at k·s for k = −qmax…qmax, with qmax = 2^(b−1) − 1. At 4 bits: −7…7, i.e. 15 levels; at 3 bits 7 levels; at 2 bits 3 levels (ternary). Used for weights. |
| **Asymmetric (affine) grid** | 2^b levels at lo + k·s, k = 0…2^b − 1, with s = (hi − lo)/(2^b − 1). The **zero-point** z = −lo/s is the integer code that stands for the value 0. Used for activations. |
| **Per-tensor / per-channel** | One scale for the whole tensor, or one scale per output channel (per row of the weight matrix). |
| **Clipping** | Choosing the range of the grid; values outside it saturate at the edge. A tighter clip gives a finer step for most values and a large error for the few outliers. |
| **minmax** | Clip = the largest value seen (weights: max \|w\| per row). Nothing saturates, but one outlier stretches the step. |
| **mse** | Try clip = α·max for many α (weights: 80 values in [0.21, 1]; activations: 64) and keep the α with the smallest squared rounding-plus-clipping error. |
| **percentile pX** | Activations only: clip at a percentile of the values seen in calibration. Here pX is **two-sided**: p99.9 cuts 0.05% at each end. |
| **Calibration** | One full-precision pass over the *calib* scans that records a histogram of every quantized activation. Ranges are read off the histograms. |
| **Observer** | A range estimate that is updated *during training*, as an exponential moving average (EMA) of each batch's percentiles, because the ranges drift as the weights change. |
| **Policy search** | The PTQ baseline's choice of clipping per (model, cell); see D2. |
| **STE** | Straight-through estimator. Rounding has zero gradient almost everywhere, so training pretends rounding is the identity when back-propagating. *Masked* means a value that was clipped gets zero gradient. |
| **GEMM** | A matrix multiply: a Linear layer, a convolution (computed as one), QKᵀ and P·V in attention. Nearly all FLOPs and all weights live in GEMMs; integer hardware speeds up exactly these. |
| **PTQ / QAT** | Post-training quantization: quantize a trained model without training it. Quantization-aware training: train under fake quantization. RSQR is label-free QAT on a feature-matching loss. The **QAT-init arm** is supervised QAT on a task, started from an RSQR student versus from the teacher. |
| **T\*** | The Pillar-0 teacher with its 8 BatchNorm layers recalibrated and folded into the preceding convolutions (C6). |
| **DiD** | Difference-in-differences: (teacher FP − teacher quantized) − (student FP − student quantized), per condition. Positive means the student loses less. |

---

## A. Scope and data

The method side only. Sizes, budgets and logistics are `OPEN (data talk)` by the user's
choice (2026-10-20).

| ID | Decision | Status | Code |
|---|---|---|---|
| A1 | Backbones: Pillar-0 (CT) and STL-10 ResNet18 + ViT-B/16 | `AGREED` | keep 3 adapters, remove the rest |
| A2 | Scan universe: **the full Merlin set on Gefion, 25,275 scans** (volume ∩ report ∩ label row); was the 5,042 Hendrix scans. **Partitioned by Merlin's official train/val/test column** (patient-disjoint) | `AGREED` 2026-11-10 (the user); supersedes 2026-11-09. Official split `AGREED` 2026-11-11 | built (scan index, unit C); fix (read the official column) |
| A3 | Split sizes (Pillar-0): **test = official test (5,082)**, fixed for every replicate; **val = official val (5,018)**: probes are fit on all of it, early stopping uses a fixed random 1,000 of it per replicate; **calib 256 / dev 256** drawn per replicate from official train and kept out of training; **train = the rest of official train (14,663)** | `AGREED` 2026-11-11 (the user); supersedes the 2026-11-09 random 2,500 / 256 / 256 / 2,030 | fix |
| A4 | Training budget (Pillar-0): **36,540 optimizer steps**, the Hendrix pilot's (20 epochs × 1,827 scans, batch 1); ~2.5 passes over the 14,663 train scans | `AGREED` 2026-11-09 (20 epochs); reopened 2026-11-10 by A2; **36,540 steps `AGREED` 2026-11-11** | fix (scheduler unit) |
| A5 | Condition admission: minimum positives and negatives from label counts only, **on official val and on official test** | `AGREED` 2026-10-21; threshold **50/50** `AGREED` 2026-11-09; val + test `AGREED` 2026-11-11 (21 conditions) | fix |
| A6 | Labels: silver-standard, `-1` masked | `AGREED` | keep |
| A7 | Pillar-0 preprocessing: reconstructed (archive) vs official (rave) | `AGREED` 2026-11-05: **official** (rave), from now on | built 2026-11-05 (unit F): `pillar0.py` runs the official pipeline; reconstruction removed |
| A8 | STL-10 preprocessing and teachers | `AGREED` keep 2026-10-21 | keep |
| A9 | GPU type: **any suitable card**; the models compared within a replicate are extracted on **one GPU type, enforced** (from 2026-11-11 they may come from more than one job: teacher and floor nets after the fold, the student after training) | `AGREED` 2026-11-09 (the user); **"one job" relaxed to "one GPU type, enforced" 2026-11-11** | fix (chain, merge, checks) |
| A10 | lr 3e-5 carried over from the pilot, not re-tuned | `AGREED` | — |

- **A1.** The STL-10 backbones are where the method has headroom (the archive's W4A4 DiD
  was +0.141 for ResNet18 and +0.406 for ViT, measured against the same strong PTQ).
  Pillar-0 is the medical backbone. Merlin, CT-CLIP and nnFoundation are dropped (G).
  STL-10's role is ablation and support for theory, reported descriptively (F0, F2); the
  pre-registered endpoints are Pillar-0's.
- **A2.** The archive's 5,042 scans are *the Merlin scans downloaded on that machine* that
  also have a report and a label row. No code filter produces that number:
  `rsqr_eval/models/ctclip.py:32-37` hardcodes the CT-CLIP data paths, and CT-CLIP's
  `prepare_samples` keeps a scan iff it has a report and a label row. The label CSV has
  25,275 rows. Merlin's own train/val/test split column in `reports_final.xlsx` was not used.
  Whether to use it was a data-talk question; **used from 2026-11-11** (entry below).
- **A4.** The coupling to note: lr 3e-5 was tuned for a given number of optimizer steps and
  a per-epoch cosine schedule (C2b). 20 epochs over a ~10× larger train pool means 10×
  more steps at that lr.
- **A5.** *Archive:* a condition is admitted if it has ≥ 50 positives and ≥ 50 negatives
  on the holdout, `-1` masked; the 15-condition list was frozen on the 5,042 universe
  (`rsqr_eval/labels.py:66-75`). *Decided 2026-10-21:* pre-register the rule, apply it on
  every replicate's holdout, and freeze the list from label counts alone, before any
  feature exists. **Rule form decided 2026-11-02 (question 9):** replicate splits are
  drawn purely at random (no draw is rejected); a condition is admitted only if it passes
  on every replicate's holdout; the admitted list is written once to a single file that
  every stage reads. The archive instead rejected a draw that starved a frozen condition
  (`splits.draw_replicates`). Re-run the `-1` label audit (`audit_labels.py`) on the full
  set: in the archive, 49.1% of atelectasis `-1` rows contained affirmative findings.
  - *Built 2026-11-04 (unit C):* `python -m rsqr_eval.splits` draws replicate seeds 1..N
    purely at random over the Merlin scan index (names sorted first, so the partition
    depends on the scan set and the seed only), counts every label column on each holdout,
    and writes `conditions.json` with the admitted list and the threshold used (default
    50/50, still OPEN). `analyze` and `probe_rank_grid` require it (`--conditions`); the
    archive's built-in 15 are retired. On the archive's 5,042 scans the rule admits exactly
    those 15. The archive's replicate splits are not regenerated by the new draw (it
    permuted in its universe file's order); they remain as files.
- **A2.** *Built 2026-11-04 (unit C):* own scan index (`rsqr_eval/data/merlin_index.py`):
  a volume is kept iff its name has a report row and a label row, CT-CLIP's rule; ids are
  normalised identically for the index and the labels. On Hendrix it gives the archive's
  5,042 scans, the same set as CT-CLIP's own code (checked by the unit-C review).
- **A2/A3/A5. Decided 2026-11-11 (the user, after the data talk with the supervisor):
  Merlin's official split.** Supersedes the random scan-level replicate splits of
  2026-11-02 (A5, question 9) for Pillar-0.
  - *Why.* Merlin releases no patient id. Random scan-level splits put one patient's scans
    on both sides of every boundary: student training vs holdout, and the probe's training
    folds vs its scoring folds. The official split is the only patient-disjoint partition
    available.
  - *Is it patient-disjoint?* Not stated outright. The Merlin paper (arXiv 2406.06512v2,
    §4.2 "Data Splits") says only "We ensure that multiple CTs from a single patient do not
    exist in a single split", which taken literally is false (train holds 15,331 CTs of
    11,010 patients). Its Table 1 (Appendix A.1) gives patients per split as 11,010 +
    3,644 + 3,667 = 18,321, exactly the dataset's total, which is possible only if no
    patient sits in two splits. So: patient-disjoint by that arithmetic, stated as such in
    the paper. The released table has 25,494 rows (15,314 / 5,055 / 5,125) against the
    paper's 25,528; removing scans cannot create overlap.
  - *Counted 2026-11-11 over the 25,275-scan universe:* every scan has exactly one split
    value (no id carries two); **train 15,175, val 5,018, test 5,082**.
  - *Roles.* **Test** (official test) is the only scored set, the same for every
    replicate. **Val** (official val) is where the probes are fit and their C is chosen
    (D4); a fixed random **1,000** of it, drawn with the replicate seed, is the student's
    label-free early-stopping set (C5). **Calib** (256) and **dev** (256) are drawn with the
    replicate seed from official train and excluded from student training, as before.
    **Train** is the rest of official train, 15,175 − 512 = 14,663 scans. No set overlaps
    another, except early-stop ⊂ val; asserted on every load (H).
  - *Admission (A5).* A condition is admitted if it has ≥ 50 positives and ≥ 50 negatives,
    `-1` masked, on official val **and** on official test: the probe needs positives to be
    fit on as well as to be scored on. Both sets are fixed, so the list does not depend on
    the replicate seeds. Counted 2026-11-11: 23 conditions pass on test, 21 on both
    (biliary ductal dilation, 33 val positives, and hepatomegaly, 44, drop out).
  - *What a replicate now varies:* the calib/dev draw (and with it T\*'s BatchNorm
    statistics and the PTQ search), the early-stopping subset, the training order and
    torch's RNG (C8), and the unseeded bit-width draw. **Not the test set**: the
    across-replicate interval (D5) covers training variation only, not the sampling of the
    test scans. Stated with it.
  - *What it replaces in the paper:* the scan-level-split limitation (patient overlap)
    becomes the inference above. Pillar-0's own paper used this same test split as an
    external test set (PROTOCOL §5.1); the teacher was not trained on Merlin.
- **A2. Decided 2026-11-10 (the user): the full Merlin set**, now on Gefion. Supersedes the
  2026-11-09 decision below (kept for the record). Counted 2026-11-10 with
  `merlin_index.build()`: 25,489 volumes on disk, 25,494 report rows, 25,275 label rows;
  the universe (all three) is **25,275 scans**. Merlin's split column is still unused.
  Consequences, each `OPEN` until decided here:
  - A3 split sizes and A4 budget: the 2,030-scan training pool becomes ~22k at a 2,500
    holdout. 20 epochs is then ~10x the pilot's optimizer steps at the pilot's lr 3e-5
    (A10, C2b), and ~400 A40-hours per student (estimate in the entry below).
  - A5: the condition list is re-derived from the new replicate draws.
  - The 5,042-vs-rest representativeness check no longer applies.
  - Patients: Merlin releases no patient id (25,494 scans, 18,317 patients), so splits stay
    scan-level and a patient can fall into several splits; more likely now than in a
    5,042-scan subset. Disclosed, unless a patient-disjoint route is decided. **Decided
    2026-11-11: the official split is that route** (entry above).
- **A2. Decided 2026-11-09 (the user):** while Gefion is inaccessible, the universe is the
  5,042 scans already on Hendrix, not the full ~25.5k set. Storage and compute are stated
  as a limitation in the paper. The full set needs ~3 TB of storage that is not available,
  and ~400 A40-hours per student at the archive's 20 epochs. This supersedes A1's "full
  Merlin set" (2026-10-20). A condition may drop out for lack of labelled scans (A5). The
  subset's positive/negative balance must not differ significantly from the full set's
  (the user's requirement).
  - **Check, run 2026-11-09 (label counts only, no features):** the 5,042 scans against the
    other 20,233 scans with a label row and a report row (25,275 in all). Per condition: a
    Fisher exact test on positives vs negatives (−1 excluded), Holm-corrected over all 30
    conditions at 0.05, and the prevalence difference with a Newcombe 95% interval. Masking
    rates (−1 share) got the same test.
  - **Result: no condition differs.** 0/30 differ after Holm correction. One condition
    passes raw p < 0.05: gallstones, prevalence 0.440 in the subset vs 0.379 in the rest,
    p = 0.03, Holm 0.90. About 1.5 such conditions are expected by chance in 30 tests. The 30
    p-values look uniform: Fisher's combined p = 0.68, KS p = 0.18. 0/30 conditions differ
    in masking rate. Merlin's own split mix is also the same: subset 60/20/19% train/val/test
    vs rest 60/20/20%, χ² p = 0.16. The largest |difference| is 0.086 (thrombosis, 96
    labelled scans in the subset). The intervals are wide only where few scans are
    labelled: up to ±0.12 on rare or heavily masked conditions, and ±0.02-0.03 on the
    common ones.
  - **Reading.** No significant difference is not proof of equality. A rare condition's
    interval would also contain a sizeable difference. The paper reports the per-condition
    table. 3 report ids appear twice in `reports_final.xlsx` (8 rows, same split); for the
    universe only presence matters.
- **A6.** *Built 2026-11-04 (unit B):* `labels.load` stores a blank or non-numeric cell as
  `-1` (masked like any missing label; as NaN it would have passed every probe's `!= -1`
  mask) and refuses any other value outside {-1, 0, 1}. The archive's label CSV holds only
  -1/0/1 and no blanks (checked by the unit-B review), so its numbers are unaffected.
- **A7. Pillar-0 preprocessing: the official pipeline is public now (found 2026-10-21).**
  **Decided 2026-11-05 (the user): every Pillar-0 result from now on uses the OFFICIAL
  preprocessing; the reconstruction is not used again.** The recipe is the one the archive
  built and checked after this item was written (`rsqr_eval/models/pillar0_rave.py` at the
  archive, uncommitted there on 2026-11-05, with `tests/test_pillar0_rave.py` and
  `rsqr_eval/preproc_view.py`): rave's own `CTProcessor` executed at the pinned commits, 1.5 mm,
  native SimpleITK axes + Z flip, Z padded with -1024 HU, the 10-bit HU round trip, rave's 11
  windows in [0, 1], and **no (x - 0.289)/0.198** (the released weights' stem BatchNorm
  statistics match un-normalised windows; normalised, the fold collapsed T*, archive job
  1022). That settles the spacing, axis and normalisation questions in the table below,
  which records the state of 2026-10-21. Archive evidence (r2 holdout, one replicate,
  teacher only): FP probe +0.017 AUROC with the official inputs, teacher W4A4 drop 0.007 vs
  0.014 (difference inconclusive). The archive's official T* passed G0 with
  recalibrate-and-fold (spread ratio 0.47).
  - **Built 2026-11-05 (unit F):** the port's one `pillar0` adapter runs that recipe over
    `data/merlin_index`; the reconstruction is removed (G). Verified: `preprocess` output is
    bitwise identical to the archive's `pillar0_rave.preprocess` on a real scan; the new
    `python -m rsqr_eval.preproc_view` (CPU) reproduces the archive's BatchNorm-fit numbers
    on its two scans (0.17-0.24 s.d. from the published statistics; 5-6 s.d. with the
    normalisation); 13 planted bugs in the recipe are caught by the tests. rave is installed
    from its pinned commit without its declared dependencies, the ones its CT path imports
    are pinned in `requirements.txt`; jobs set `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1`.
    One robustness fix over the archive: SimpleITK reports every failed read as
    `RuntimeError`, which the NFS retry (`_io.with_retry`, OSError only) never caught; the
    read now re-raises it as `OSError`. Still open with it: C6 / open question 12
    (`fold_bn --bn-stats published`); the archive's recalibrate-and-fold works on official
    inputs, so nothing blocks.
  The archive reconstructed it (`rsqr_eval/models/pillar0.py:151-235`) because
  `rad-vision-engine` was unpublished. It now exists as YalaLab's **rave**
  (https://github.com/YalaLab/rave; the old URL still 404s). Sources read:
  `vision_engine/utils/windowing_utils.py`, `configs/ct_abdomen.yaml`, `ct_processor.py`,
  and pillar-pretrain's `pillar0_merlin_abd_ct_384.yaml` and `trainer/merlin_abd_ct.py`.

  | | Reconstruction (archive) | Official (rave + pillar-pretrain) |
  |---|---|---|
  | Windows (level/width) in channel order | lung −600/1500, fat −100/250, soft_tissue 40/400, liver 60/150, mediastinum 50/350, angio 100/700, spine_soft 50/250, bone 400/1800, wide 0/2000, kidney 40/300, subdural 75/215 | lung −600/1500, mediastinum 50/400, abdomen 40/400, liver 80/150, bone 400/1800, brain 40/80, subdural 75/215, stroke 40/40, temporal_bone 600/2800, soft_tissue 50/350, min-max |
  | After windowing | [0, 1] only | (x − 0.289) / 0.198 |
  | Spacing | 1.5 mm | 1.25 mm in config; training cache dir named `_1.5mm` (unresolved) |
  | Axis order | nibabel RAS → array (x, y, z) | SimpleITK native → array (z, y, x), slice axis flipped (likely transposed vs ours, unverified on a scan) |
  | Padding | −1000 HU | volume min in-plane, −1024 HU along z; out-of-FOV after resampling = 0 HU |
  | Size | 384³ | 384³ |

  - The channel order matters most: the stem conv has a learned filter per input channel,
    so even correctly guessed windows went into the wrong filters.
  - The archive's FP probe still reached ~0.80 AUROC, but its features were probably out
    of distribution, which the archive's own comment warns can look like quantization
    headroom.
  - Unresolved even if adopted:
    - the spacing (1.25 vs 1.5 mm);
    - rave `main` vs the `release` branch the trainers check out;
    - the gated HF config;
    - the min-max channel uses the whole batch's min/max in their GPU path, which is
      batch-size dependent.
  - Recommended if adopted: pin a rave commit, resolve the spacing, and gate with one
    FP-only extraction comparing official vs reconstructed probe AUROC on the same scans.
  - **Status:** decided 2026-11-05, official (see the top of this item); the open points
    above were settled by the archive's 2026-11-03/04 work (1.5 mm, pinned commits, no
    normalisation; batch size 1, so the min-max channel is per volume).
- **A8.** STL-10 (`rsqr_eval/models/_vision.py:41-157`): resize 96 → 224, ImageNet
  normalisation, no crop.
  - Teachers are the torchvision ImageNet weights (ViT remapped onto timm).
  - The features are the pre-head embedding: ResNet18 512-d, ViT 768-d. Neither is
    l2-normalised.
- **A9.** Low-bit features are not bitwise reproducible across GPU architectures (~1e-4 at
  FP, amplified by low bits).
  - **Deferred 2026-10-21:** the user does not want this as a requirement for now. Gefion
    is expected to be all H100, which makes it moot.
  - Revisit if mixed GPU types turn up. The cheap safeguard is to extract each replicate's
    teacher and student in the same job, as in the archive.
  - **Decided 2026-11-09 (the user): no GPU type is required.** On Hendrix the cards are
    mixed: A40, L40S, H100, A100. Every job may run on any card that is bf16-capable
    (Ampere or newer) and large enough. Student training needs about 40 GiB (the folded
    W4A4 step peaked at 40.1 GiB, smoke job 9876). So it runs on 48 GB or larger cards,
    never on a 40 GB A100. Hendrix files the 40 and 80 GB A100s under one gres name, so
    training leaves out every A100 node.
  - **The one reason that stays, and how it is met.** Low-bit features differ slightly
    between GPU architectures, so two models compared against each other must be
    extracted on the same card. Every endpoint is a within-replicate comparison: teacher
    against student, or against the floor nets. So the rule is: **all models of one
    replicate's grid are extracted in one job.** The chains already do this (one extract
    job per replicate). `merge_features` refuses to merge grids extracted on different
    GPU types. Across replicates the card may differ. That adds a tiny, real source of
    variation to the replicate spread, which the across-replicate interval already
    covers. Each artifact records its GPU (provenance).
  - **Decided 2026-11-11 (the user): "one job" becomes "one GPU type, enforced".** Reason:
    wall time. Extraction is the long pole (~3-3.5 days per replicate on one H100, from the
    add-on's measured ~1.1 s per fp32 Pillar-0 forward, job 538837), and the teacher's and
    floor nets' share of it needs only T\*, which exists ~25 min after the fold. So a
    replicate's grid is extracted in two jobs: teacher + floor nets (calibration, policy
    search, test and val features) as soon as T\* exists, running beside student training,
    and the student after training, under the same `ptq_split.json`. The two are merged
    (`merge_features`, test and val separately), and the agreement statistics (D8), which
    compare every cell with the teacher's FP features, are recomputed on the merged grid.
    The reason for the old rule is met by a check instead of by construction: every
    feature file records its GPU (`extract_provenance.json`), and `merge_features` and
    `analyze`/`probe_rank_grid` (val vs test) refuse files from different GPU types. On
    Gefion every card is an H100 80 GB HBM3. Nothing that is measured changes: each model's
    calibration, policy search and features are computed exactly as before, per model
    (checked: per-model independence of E1/E2/E3 read in the code; one job vs two jobs +
    merge bitwise identical on CPU). On a GPU the guarantee is "identical up to GPU kernel
    nondeterminism": cuDNN may pick a different convolution algorithm depending on free
    memory, i.e. on how many models share the card, a difference within run-to-run
    tolerance. The merge also refuses parts whose non-floor models carry different configs.
  - Training and BatchNorm recalibration are not bitwise reproducible anyway (the bit
    draw is unseeded, C8), so their card does not matter beyond memory and bf16.

---

## B. The quantizer

| ID | Decision | Status | Code |
|---|---|---|---|
| B1 | What is quantized: every weight, and every tensor where it enters a GEMM | `AGREED` keep 2026-10-21 | keep |
| B1b | Coverage guard: any GEMM that escapes quantization is a hard error | `AGREED` | **build** |
| B2 | Weights: symmetric, per-output-channel, one restricted grid [−qmax, qmax] | `AGREED` 2026-10-21 | fix |
| B3 | Weight clipping: PTQ searches {minmax, mse}; training uses minmax | `AGREED` keep 2026-10-21 | keep |
| B4 | Activations: per-tensor asymmetric, **integer** zero-point | `AGREED` 2026-10-21 | fix |
| B5 | Attention probabilities P: linear grid, lo and hi both calibrated / observed | `AGREED` 2026-10-21 | **build** (training) |
| B6 | Exemptions held at ≥ 8 bits | `AGREED` | keep |
| B7 | Rounding half-to-even; STE masked outside the range | `AGREED` keep 2026-10-21 | keep |
| B8 | Precision: train bf16, every scored evaluation fp32 | `AGREED` 2026-10-21 | fix (QAT arm) |
| B9 | Calibration: ranges from the FP model, all calib scans, 2048 bins | `AGREED` keep 2026-10-21 | keep |
| B10 | Accelerability statement for the paper | `AGREED` 2026-10-21 | — |
| B11 | Training-time ranges: EMA observers, extended to P | `AGREED` | fix / build |

- **B1. Scope.** The rule: **every weight is quantized, and so is every tensor at the point
  where it enters a matrix multiply (both operands). Tensors that only enter non-matmul
  operations stay in floating point.** In one transformer block:

  ```
  x (residual stream, FP)
  ├─ LayerNorm(x) ............................... FP (not a GEMM)
  │    ├─ Linear q_proj: weight Q, input Q ──► q ─┐
  │    ├─ Linear k_proj: weight Q, input Q ──► k ─┤ q, k, v quantized at the attention site
  │    └─ Linear v_proj: weight Q, input Q ──► v ─┘
  │  S = q·kᵀ/√d   GEMM of two quantized operands; S itself is NOT re-quantized
  │  P = softmax(S) computed in FP, then P quantized (B5)
  │  O = P·v       GEMM of two quantized operands
  │    └─ Linear out_proj: weight Q, input (= O) Q
  x + out ....................................... residual add, FP
  MLP: fc1 (weight Q, input Q) → GELU in FP → fc2 (weight Q, input Q = GELU output)
  ```

  So "stays FP" means:
  - S, the softmax input;
  - LayerNorm, GELU/ReLU and softmax themselves;
  - the residual additions;
  - biases, which on integer hardware are added to the 32-bit accumulator anyway;
  - pooling and the final l2-normalisation.

  A layer's *output* is not quantized at that layer, but it is quantized as the *input* of
  the next GEMM.

  *Archive:* exactly this, for Linear/Conv2d/Conv3d plus every call of
  `F.scaled_dot_product_attention`, which is patched (`rsqr/ptq.py:51, :814-914, :1058`).
  Pillar-0 executes 135 of its 261 Linear/Conv3d modules; the rest are never called.

  *Not chosen:* integer-only inference (I-BERT style), which also quantizes S, the
  LayerNorm inputs and the residual stream, and replaces softmax/GELU/LayerNorm with
  integer approximations. It is a harsher regime and rarely used for W4A4 work. Named here
  so the scope reads as a decision, not an oversight.
- **B1b. Coverage guard.** Quantization works by swapping the `forward` method of each
  Linear/Conv module and swapping the one function `F.scaled_dot_product_attention`. Code
  that does the same math by another route runs in FP **silently**:
  - a direct `F.linear(x, self.weight)` call (PyTorch's own `nn.MultiheadAttention` does this);
  - a hand-written `q @ kᵀ → softmax → @ v`;
  - a different attention kernel.

  Both backbones contain such a fallback:
  - Pillar-0 (`multimodal_msa.py:68-82`, two copies) uses the patched function only when
    `mask is None` and an SDP backend flag is on; otherwise it takes a hand-written path.
  - timm's ViT uses it only if `use_fused_attn()` was true at build time;
    `TIMM_FUSED_ATTN=0` or export mode switches every block to the hand-written path.

  Neither is known to have fired in the archive, but nothing would have caught it.
  *Build:*
  - During every quantized forward, a dispatch-level recorder sees every matmul-type
    operation PyTorch executes (mm, addmm, bmm, matmul, convolution, attention) and raises
    if one did not come through a quantized site.
  - Plus build-time asserts: `fused_attn` is on in every timm attention module, and the
    Pillar-0 mask is always `None`.
  - A test plants a hand-written attention and an `F.linear` caller in the tiny test
    backbone and checks that the guard fires.

  **Built 2026-11-02 (step 4, unit 1b):** `rsqr.ptq._GemmGuard`, a `TorchDispatchMode`
  around each top-level module's forward whenever the activations are quantized. Any
  matmul-type aten op (mm/addmm/bmm/convolution/SDPA kernels and their in-place forms)
  executing outside a patched layer or patched attention call raises. Notes:
  - The planted routes live in `tests/test_coverage_guard.py` (direct `F.linear`,
    hand-written attention, functional conv, in-place `addmm_`), not in the tiny backbone,
    which the finetune tests need unchanged.
  - Not guarded, by design: passes whose activations are FP (fp, weight-only cells, the
    observer-seeding pass), and everything outside the forward (loss, backward).
  - Build-time asserts: `_vision.assert_fused_attention`, `pillar0.assert_sdpa_path` (at
    least one SDP backend flag on). Pillar-0 never passes a mask; one would send it down
    the hand-written path, which the guard refuses.
  - Verified on CPU: STL-10 ResNet18 and ViT-B/16 pass. Pillar-0 is clean by reading its
    code (every GEMM is a Linear, Conv3d or SDPA call); its runtime check is the first GPU
    run, since a forward needs a full 384³ volume.
  - Cost: a Python callback per aten op, ~13-24 µs on CPU; +43% on an STL-10 ViT-B/16 CPU
    forward. Unmeasured on GPU; see PORTING.md, step 4 leftovers.
- **B2. Weight grid.** Symmetric, one scale per output channel, scale = clip / qmax.
  *Archive:* the clamp is `[−qmax − 1, qmax]` (`rsqr/ptq.py:203-206`). Under mse clipping
  saturated negative weights reach −qmax − 1, so one weight gets one extra level on the
  negative side depending on the clipping policy. Under minmax an fp32 weight never
  reaches it, but a **bf16** weight can: x/scale rounds to −qmax − 0.5 and half-to-even
  then gives −qmax − 1 (7 of 19,200 elements at 8 bits in the unit-1a review, 2026-11-02). **Decided 2026-10-21:**
  clamp to `[−qmax, qmax]` always, so a b-bit weight always has 2^b − 1 levels (3-bit = 7,
  2-bit = ternary). A minimal fix.
- **B3.** During training, weights are re-quantized from their current values every step,
  minmax, per channel (`rsqr/fit.py:181-183`). The PTQ baseline may pick mse (D2).
- **B4. Zero-point.**
  - *Archive:* the activation grid is lo + k·s with lo a float (`rsqr/ptq.py:165-192`), so
    the zero-point is not an integer and the value 0 is generally *not* on the grid.
  - *Why it matters:* a real integer kernel stores z as an integer. In a convolution, the
    zero-padding is an exact 0 in our simulation but would be z in the kernel, so
    simulation and deployment compute slightly different things.
  - **Decided 2026-10-21:** round z to an integer and set lo = −z·s (the standard scheme, Jacob et
    al. 2018).
  - The accuracy effect is probably tiny; the point is that "W4A4" then means a grid a
    kernel could actually run.
  - **Decided 2026-11-02 (open question 4):** every activation range is widened to
    contain 0 before the grid is built (lo ← min(lo, 0), hi ← max(hi, 0)), for calibrated
    and observed ranges alike. So 0 is always a grid level and z always lies in
    [0, 2^b − 1]. This is the PyTorch / TFLite / gemmlowp convention; the cost is a few
    levels on a tensor that never comes near 0, which is rare after LayerNorm or GELU. The
    alternative, a z outside the integer range, keeps resolution but puts 0 off the grid
    again, which is what B4 exists to prevent.
- **B5. Attention probabilities.**
  - *Archive:* P was quantized on a log2 grid that nobody agreed to (found 2026-10-14). On
    replicate r1 the switch to linear barely moved anything: the teacher's W4A4 drop went
    0.0149 → 0.0125 and the student DiD +0.0151 → +0.0142 (`runs/pillar0_seeds/r1/grid*`).
  - *Agreed:* linear.
  - **Decided 2026-10-21:** P is treated like any other activation. Both ends of its range
    come from calibration at evaluation (the cell's activation policy, as in r1 `gridlin`)
    and from an observer during training (B11). lo is not pinned to 0; it ends up ≈ 0 in
    practice.
  - Since P ≥ 0, the B4 rule of 2026-11-02 (ranges widened to contain 0) makes P's lo
    exactly 0 in effect; only hi is a calibrated / observed quantity for P.
  - A fixed [0, 1] range is not an option: at 4 bits the step is 1/15 and nearly every
    attention probability over 13,824 tokens would round to 0.
  - *Build:* training has no P observer today.
    - **Corrected 2026-10-21:** the raise at `rsqr/ptq.py:828-833` fires only in
      validation/evaluation passes. Every *training* forward (`update_observers=True`, in
      `rsqr.fit` and in finetune phase 2) takes the observer-seeding branch
      (`ptq.py:818`), so the archive's opt-in linear mode silently used log2 P during
      training.
    - Likewise, a layer whose observer was not yet ready ran unquantized during training,
      without a warning.
    - Nothing reported changes, because training used log2 throughout, as known.
    - The build must separate the FP seeding pass from quantized training and refuse any
      site or layer that runs unquantized under a quantized spec (with B1b).
  - **Built 2026-11-02 (step 4, unit 1b):** log2 removed; calibration records P at every
    site; the FP seeding pass (`a_bits=None` with observers updating) creates and seeds the
    q/k/v/P observers, and only it creates them; a quantized pass observes each part before
    quantizing it (training) and reads observers ahead of calibration; any layer or part
    without a range raises, in training as in evaluation.
- **B6. Exemptions.**
  - Held at max(cell bits, 8): the Pillar-0 stem `visual.patch_embeds.abdomen_ct.conv_down.0`
    and its 36 `*cpb_mlp*` positional-embedding Linears; STL-10 `conv1` (ResNet) and
    `patch_embed.proj` (ViT).
  - Never exempted: attention sites and the last layer (there is no classifier to protect).
  - **Disclosed asymmetry:** Pillar-0 caches the `cpb_mlp` output in eval mode, so the
    positional embedding is effectively FP at evaluation, but 8-bit and trained during
    student training (disclosed in the archive's PROTOCOL v1 §6.1). **Agreed:** keep and disclose.
- **B7.** `torch.round` (half-to-even). Weights' STE is masked through the clamp,
  activations' through an explicit mask. Written down so it is a stated choice.
- **B8. Precision.**
  - *Archive:* RSQR training runs bf16 autocast; extraction runs fp32. The QAT arm also
    *scores* in bf16 by default, while its step-0 floor came from fp32 features, so the
    0.03 floor check compares across precisions.
  - **Decided 2026-10-21:** train in bf16; every number that is reported or gated is
    computed in fp32, including the QAT arm's step-0, validation and holdout passes.
  - **Decided 2026-11-02 (open question 7):** one exception and one inclusion for
    `rsqr.fit`. Its validation loss stays **bf16**: it only selects the checkpoint, is
    never reported, and is computed in the precision training runs in (disclosed). The
    decomposition probe runs in **fp32**, because its values become a figure. Still the
    user's call: `_fp_fidelity` (the per-epoch `val_fp_cos` in results.json, a training
    diagnostic) runs in bf16 on CUDA.
  - *Built 2026-11-04 (unit A):* every scored QAT pass (step 0, validation, holdout, fp
    eval, early-offset diagnostics) runs without autocast; training stays bf16.
  - *Decided 2026-11-04 (the user): keep PyTorch's default and disclose it.* Nothing sets
    `torch.backends.cudnn.allow_tf32`, and PyTorch's default is True, so on Ampere or newer
    GPUs convolutions in "fp32" passes run in TF32 (matmuls do not; their TF32 default is
    off). This touches Pillar-0's stem Conv3d and all of STL-10 ResNet18, in extraction and
    in QAT scoring alike, so step-0 comparisons stay consistent. Either disclose it, or
    turn TF32 off for every scored pass.
- **B9.** Every activation range comes from the *FP* model; there is no sequential
  calibration through already-quantized layers. All calib scans are used, with 2048-bin
  histograms.
- **B10. Accelerability (paper text).**
  - With B1 + B4 + static ranges, every GEMM has low-bit operands on both sides and every
    non-GEMM op runs in FP16. That is the standard deployable W8A8/W4A4 scheme
    (SmoothQuant, QuaRot), so the measured accuracy is that of a model that could be
    accelerated.
  - Hardware note (checked 2026-10-21): Hopper's `wgmma` instructions have no INT4 tensor
    cores, and INT4 is absent from the Hopper whitepaper (arXiv 2402.13499, 2206.02874).
    INT8 tensor cores on H100: cite NVIDIA's H100 datasheet before submission. W8A8 maps
    onto INT8; W4A4 needs Ampere INT4 or Blackwell FP4.
  - **Decided 2026-10-21:** the paper states this as worded, and says explicitly that all
    results are simulated (fake quantization) and no speed is measured.
- **B11. Observers.**
  - During training the ranges come from EMA observers: momentum 0.99, seeded by a 32-batch
    FP pass, updated on training batches only, frozen in validation (`rsqr/ptq.py:517-567`,
    `rsqr/fit.py:190-220`).
  - Kept (`AGREED` 2026-10-20) and extended to the P sites (B5).
  - Evaluation throws them away and recalibrates from scratch (D2), so they only need to be
    deployment-like.
  - Their tail definition is C3.

---

## C. RSQR student training

| ID | Decision | Status | Code |
|---|---|---|---|
| C1 | Bit grid w, a ∈ [4, 8], 25 cells, a fresh draw per micro-batch | `AGREED` | keep |
| C1b | Cells drawn **i.i.d. uniform** in training (validation keeps its fixed cycle) | `AGREED` 2026-10-21 | fix |
| C2 | Loss 1 − cos; Adam with defaults; no weight decay, no grad clipping | `AGREED` keep 2026-10-21 | keep |
| C2b | LR schedule: cosine to 0, **stepped per optimizer step**, over the 36,540 steps of A4 (Pillar-0) | `AGREED` keep 2026-10-21; per-epoch stepping `AGREED` 2026-11-09; **per-step over 36,540 `AGREED` 2026-11-11** | fix (scheduler unit) |
| C3 | One definition of a percentile clip: two-sided pX everywhere | `AGREED` 2026-10-21 | fix |
| C4 | No dropout or stochastic depth is active (asserted) | `AGREED` 2026-10-21 | build (assert) |
| C5 | Early stopping **on**; validated on **a fixed random 1,000 of official val** **every 3,654 optimizer steps** (10 rounds); checkpoint = centre of the best **3-round** window; **patience 3 rounds** (Pillar-0) | `AGREED` (on); window 3 / patience 5 epochs `AGREED` 2026-11-09; validation set `AGREED` 2026-11-11; **cadence 3,654 steps, window 3, patience 3 `AGREED` 2026-11-11** | fix |
| C6 | BatchNorm: Pillar-0 T\* recalibrated and folded; STL-10 published, frozen | `AGREED` keep 2026-10-21; G1 `AGREED`; **recalibrated confirmed with the official preprocessing 2026-11-09** | keep |
| C7 | Teacher-feature cache keyed, including precision | `AGREED` 2026-10-21 | fix |
| C8 | Seeding: the replicate seed drives split, torch and loader; bit draw unseeded | `AGREED` | keep |

- **C1b. Sampling.**
  - *Archive:* training draws cells **without replacement**: every one of the 25 cells
    exactly once per round of 25 micro-batches, then reshuffle (`rsqr/_quant.py:47-74`,
    `rsqr/fit.py:606-610`).
  - Validation is a *separate*, deterministic cycle through all cells (`rsqr/fit.py:310-336`),
    which is what makes the early-stopping signal stable.
  - The user understood without-replacement to be meant for validation only. The archive
    CLAUDE.md lists it as hardcoded, but an explicit agreement cannot be traced.
  - Both schemes have the same expected objective (each cell equally likely); only the
    variance differs.
  - **Decided 2026-10-21: i.i.d. uniform.** Each training micro-batch draws one of the 25
    cells uniformly at random, independent of earlier draws. Still unseeded (C8).
    *Built 2026-11-02 (step 4, unit 2).*
- **C2.** Loss = 1 − cos(student features, teacher features), averaged over the batch
  (`rsqr/fit.py:73-74`). Adam (β 0.9/0.999, ε 1e-8). lr 3e-5 for Pillar-0 (A10), 1e-4 for
  STL-10. Batch size 1 (Pillar-0, memory) and 16 (STL-10).
- **C2b.** `CosineAnnealingLR(T_max=epochs, eta_min=0)`, stepped **once per epoch**
  (`rsqr/fit.py:750-751, :823`). The LR is constant within an epoch and reaches 0 at the
  epoch cap, *even if early stopping ends training earlier*. Whether to step per optimizer
  step instead depends on the budget (A4).
  - **Agreed in principle 2026-11-11 (the user and the supervisor):** with the official
    split the train pool is 14,663 scans, ~8× the pilot's 1,827, so the pilot's budget is
    under 3 epochs. The cosine is stepped per optimizer step and spans the Hendrix pilot's
    number of optimizer steps, so lr 3e-5 (A10) runs the schedule it was tuned on. The
    exact step count (from the pilot's records), the validation cadence in steps and C5's
    window and patience in validation evaluations are decided in the scheduler unit,
    before any training job.
  - **Decided 2026-11-11 (the user), Pillar-0: 36,540 optimizer steps.** The pilot trained
    on 1,827 scans (the 90/10 cut of its 2,030-scan pool) at batch 1 without accumulation,
    for 20 epochs: 20 × 1,827 = 36,540 steps (`examples/pillar0_seed_l40s.sh` records the
    1,827 / 203 cut). `CosineAnnealingLR(T_max=36540, eta_min=0)` is stepped after every
    optimizer step. Over the 14,663 train scans that is ~2.49 passes; the train loader
    reshuffles (seeded, C8) at every pass, and training crosses pass boundaries without a
    break. *Difference from the pilot, stated:* the pilot's LR was a 20-step staircase
    (constant within an epoch); here it is the smooth cosine through the same start, end
    and number of steps. A run that stops early still never reaches the lowest rates.
  - The epoch-stepped path stays in `rsqr.fit` for STL-10 (its budget is open question 2)
    and for reproducing earlier runs; Pillar-0 runs use the step mode.
- **C3. Percentile semantics.**
  - *Archive:* the training observer clips **0.1% per tail** (`p_low=0.1, p_high=99.9`,
    `rsqr/ptq.py:530`).
  - The PTQ "p99.9" clips **0.05% per tail** (two-sided, `rsqr/ptq.py:336-350`).
  - The same label means two different clips.
  - **Decided 2026-10-21:** one definition, two-sided pX everywhere, with the observer default
    p99.9 = 0.05% per tail.
- **C4. Dropout / stochastic depth, verified by reading the code (2026-10-20).**
  - Pillar-0's config says `drop_path_rate: 0.3`, but it is passed to
    `AtlasStage(**atlas_args)`, which reads a parameter named `drop_path` (default 0.0) and
    swallows `drop_path_rate` into `**kwargs` (`multimodal_atlas.py:339-344`,
    `multimodal_msa.py:721-752`).
  - So every `DropPath` in the image tower is `Identity`; `drop` and `attn_drop` are 0.0.
  - ResNet18 has no dropout; timm's ViT defaults to 0.
  - So the student in `train()` mode computes the same function as in `eval()` apart from
    BatchNorm, which is frozen.
  - *Decided 2026-10-21:* assert this at model build (no active Dropout/DropPath module), so a config
    or library change cannot switch it on silently.
  - *Built 2026-11-02 (unit 2):* `rsqr.fit` refuses a student with an active torch dropout,
    timm `DropPath`, torchvision `StochasticDepth`, or a float `attn_drop` > 0 (Pillar-0's
    attention passes it to SDPA even in eval). Verified to find nothing on ResNet18,
    ViT-B/16 and Pillar-0. Only `fit` checks; extract/finetune/fold_bn do not (the adapter
    helper is a separate PORTING item).
- **C5. Early stopping.**
  - **Decided 2026-11-11 (the user), Pillar-0: the validation set is a fixed random 1,000
    of official val**, drawn once per replicate with the replicate seed and written into
    the split (A3). It replaces the label-free 90/10 cut inside the train pool, so every
    train scan is trained on. The loss is label-free, so validating on scans the probes are
    later fit on uses no label. 1,000 rather than all 5,018: one validation pass costs
    ~0.5-1.2 s per scan on an H100 (bf16 forward 0.33 s, loader ~0.5 s/scan at 16 workers;
    an fp32 extract ran at 1.16 s/scan), i.e. ~8-20 min instead of ~0.7-1.7 h, which
    matters once validation runs several times per epoch. The teacher cache covers the
    1,000 as well. *Fixed with the scheduler unit:* window and patience, now counted in
    epochs, have to be restated in validation evaluations, since a run is under 3 epochs.
  - **Decided 2026-11-11 (the user), Pillar-0: validation every 3,654 optimizer steps
    (10 rounds over A4's 36,540), window 3 rounds, patience 3 rounds.** A round is 3,654
    steps of training followed by one validation on the 1,000 early-stopping scans (all 25
    cells, fixed cycle, as before). The checkpoint is the middle round of the best 3-round
    moving average of the validation loss; training stops after 3 rounds with a full window
    and no new best, so the earliest stop is round 6 of 10 (step 21,924). Chosen over a
    1,827-step cadence (20 rounds, window 3 / patience 5) for cost: each round also reads
    out fp fidelity, so it is two passes over the 1,000 scans (~16-40 min), ~3-7 h over 10
    rounds instead of ~5-13 h over 20. The coarser grid means the selected checkpoint is
    one of 10 states, 3,654 steps apart.
  - **Decided 2026-11-09 (the user), Pillar-0 (superseded 2026-11-11 by the entry above):**
    window 3, **patience 5**. Training stops
    after 5 epochs with a full window and no new best, so the earliest stop is epoch 8 of
    20; the archive's 10 could not stop before epoch 13 and would almost never fire.
    `train.py`'s default is 5, and `examples/pillar0_seeds.sh` passes both values
    explicitly. The cosine schedule still runs to 0 at epoch 20 (C2b), so a run that stops
    early never reaches the lowest learning rates (disclosed).
  - *Agreed on* (2026-10-20); the archive's Pillar-0 replicates ran with it *off*
    (`rsqr_eval/train.py:79`, `--early-stopping` is opt-in).
  - Selection: the moving average of validation loss over 3 epochs; the saved checkpoint
    is the *middle* epoch of the best window (`rsqr/fit.py:840`); patience 10 windows.
  - With today's values the earliest possible stop is epoch 13, so under a 20-epoch cap it
    would almost never fire. The window and patience values belong with the budget (A4).
  - Validation cycles all 25 cells, so it needs ≥ 25 validation batches or the high-w cells
    are never validated.
  - Also: save the observers inside the checkpoint (today only `{epoch, student}` is saved),
    for provenance.
  - *Built 2026-11-02 (unit 2):* on by default in `rsqr.fit` and `train.py`
    (`--no-early-stopping` to disable); `val_window` / `patience` are parameters, archive
    defaults 3 / 10 until the budget sets them; `fit` refuses to start (before the teacher
    pass) when validation has fewer batches than bit-width cells; `checkpoint_best.pt`
    carries the selected epoch's observer ranges. STL-10 at the archive split sizes and
    batch 16 sits exactly at the limit (398 validation images = 25 batches for 25 cells);
    larger calib/dev sets (A3) or batch > 16 would be refused.
- **C6.** Pillar-0 has 8 BatchNorm layers, all in the patch-embedding stem.
  - **Decided 2026-11-13 (the user): recalibration is sequential.** A BatchNorm's input
    depends on the statistics of every BatchNorm before it. So the layers are estimated one
    at a time, in the order the forward calls them: layer 1 on the calib scans, its new
    statistics installed, then layer 2 measured with layer 1's new statistics in place, and
    so on. With all of them installed, every layer's input on the calib scans has exactly the
    statistics it holds. The old procedure measured all 8 in one pass with the *published*
    statistics upstream and then swapped them in together, so layers 2-8 were calibrated on
    inputs they never see after the fold. Every recalibrated T\* before this date (Pillar-0
    r1, job 539059; the archive's pilot, job 2511) was built the old way; its numbers (G0
    spread ratio 0.49, centred cosine 0.39, T\* FP AUROC) do not describe the corrected
    procedure. Same estimator otherwise (population moments over the calib set, now merged
    in float64). Cost: one pass over the calib scans per layer, each stopped at that layer.
  - **Decided 2026-11-09 (the user): recalibrate-and-fold stays, with the official
    preprocessing (A7).** This is the revisit asked for below. The choice follows the
    archive's official-preprocessing pilot, the only recipe run end to end on official
    inputs: fold job 2511 (recalibrated on 256 calib scans; G0 spread ratio 0.47, centred
    cosine 0.38 to the released model), a 5-epoch student (job 4490), extraction and
    analysis (4491-4492). No published-statistics teacher was run or compared, so no
    teacher was chosen on holdout results. Consequences, stated: T\* is Pillar-0 adjusted
    to Merlin, not the released model unchanged, and differs slightly per replicate (its
    calib draw). `fold_bn`'s default is already `recalibrated`; the chain is unchanged.
    `--bn-stats published` stays in the code, unused (open question 12 is now a tidy-up,
    not a blocker).
  - T\* re-estimates their statistics on the calib scans and folds them into the convs
    (`rsqr_eval/fold_bn.py`), so training and evaluation see one fixed function.
  - Gates: G0 (fatal if between-scan spread falls below 20% of the pretrained model's),
    G1 (split-half noise, prints MARGINAL but is not fatal), G2 (fold exactness, fatal).
  - STL-10 ResNet18 keeps its published BN statistics, frozen.
  - **Decided 2026-10-21:** G1 stays a warning (prints MARGINAL, does not stop the job).
  - **Decided 2026-10-21:** keep recalibrate-and-fold for now, and revisit together with A7.
    The published statistics describe the *official* input distribution, so if the official
    preprocessing is adopted, folding the published statistics may be right. In that case,
    compare recalibrated vs published in the same FP gate.
- **C7.** The teacher's features are computed once and cached (`rsqr/fit.py:151-161`). The
  cache key covers checkpoint, scan order and seed but not precision (bf16 on CUDA,
  `rsqr/fit.py:462-473`). Add precision to the key. The keyless-cache fallback goes (G).
  *Built 2026-11-02 (unit 2):* "bf16" under CUDA autocast, else "fp32"; recorded in
  results.json as `teacher_cache_precision`.
- **C8.** The replicate seed fixes the split, torch's global RNG and the training-batch
  order. *From 2026-11-11 (A3), Pillar-0:* "the split" means the calib/dev draw from
  official train and the 1,000-scan early-stopping subset of official val; test and val
  themselves are Merlin's and the same for every seed. The bit-width draw is deliberately *unseeded* (Python `random`), so a replicate
  varies the cell sequence as well. This is tested in the archive
  (`tests/test_seed_replication.py`).

---

## D. Evaluation of frozen features

| ID | Decision | Status | Code |
|---|---|---|---|
| D1 | PTQ scheme: `ptq_best` only | `AGREED` 2026-10-21 | fix (remove the others) |
| D2 | Policy search scored on **raw (uncentred)** cosine to own FP, as in the archive; **10 candidates**: 2 weight clips (minmax, mse) × 5 activation clips (mse, p99.99, p99, p95, p90) | `AGREED` 2026-10-21; candidate list cut from 30 to 10 `AGREED` 2026-11-11 (the user) | fix |
| D3 | Cell grid: fp, w8a8, w6a6, w4a4, **w3a4, w3a3** | `AGREED` 2026-10-21 | fix |
| D3b | Secondary endpoint cell: **w3a4** | `AGREED` 2026-10-21 | — |
| D4 | Probe: standardise + balanced logistic regression. **Pillar-0: C chosen by 5-fold × 5-repeat CV on official val, the probe refit on all of val, scored once on official test**; swept C dropped | `AGREED` keep 2026-10-21; **val-fit / test-scored and its details `AGREED` 2026-11-11** | fix (probe unit) |
| D5 | Two headline quantities at W4A4: DiD, and student − teacher quantized AUROC, reported as estimates with intervals, **no verdict**; absolute AUROC reported for every (model, cell) | `AGREED` 2026-10-21; verdict ("both required") **dropped** 2026-11-09; **n = 3 replicates** `AGREED` 2026-11-09 | fix |
| D6 | Random-init floor: **1 untrained net per replicate** (Pillar-0 only; was 3) | `AGREED` 2026-10-21; placement and STL-10 decided 2026-11-02; **1 net `AGREED` 2026-11-11** | fix (chain) |
| D7 | Geometry arms: one headline quantity (ρ@10 at W4A4, student − teacher), with its interval and **no verdict**, rest descriptive; raw teacher-FP PCA basis **(computed on official test, Pillar-0)** and ratio of means everywhere; PCA-truncated probes fit on val, scored on test | `AGREED` 2026-10-21; verdict dropped 2026-11-09; **test basis, val-fit PCA probes `AGREED` 2026-11-11** | fix (probe unit) |
| D8 | Agreement statistics, trimmed | `AGREED` 2026-10-21 | fix |

- **D1.** The archive extracts three schemes:
  - `ptq_best` (D2);
  - `ptq_naive`: per-tensor weights, minmax;
  - `dynamic_minmax`: per-batch ranges, the old strawman.

  Only `ptq_best` was used for results. Dropping the other two also removes the per-tensor
  weight option, the legacy quantizer and `rsqr.ptq`'s per-batch `a_policy="dynamic"` (G).
- **D2. Policy search.**
  - **Decided 2026-11-11 (the user): 10 candidates.** Weight clips: both kept (minmax,
    mse). Activation clips kept: **mse, p99.99, p99, p95, p90**; cut: minmax, p99.999,
    p99.9, p99.5, p98, p85, p80, p70, p60, p50. Reason: wall time; the search is 5 cells ×
    (candidates + 1 FP reference) × 256 dev scans per quantized model, 39,680 forwards at
    30 candidates (~12-14 h on an H100), 14,080 at 10 (~4.5 h). Applies to every backbone
    (one search space in `rsqr/ptq.py`); STL-10's amendment may revisit it.
    Consequences, stated:
    - The ladder is coarser at the headline cells: between p99.99 and p99 (0.005% and
      0.5% per tail) there is no rung. p99.9 was the w4a4 winner in the CT-CLIP era.
      mse, which picks α per tensor, is the only candidate between them.
    - The loosest percentile is p99.99. Min-max is no longer a candidate, but mse can
      reach it (α = 1 is min-max).
    - p90 is the tightest rung; at w3a3 (descriptive) the optimum may be tighter. The
      search prints an edge-of-grid warning when the winner sits on either end of the
      percentile ladder (`select_policy`), and the selected policies are recorded per cell.
  - *What it did until 2026-11-11:* for each model and each cell it tried 30 candidate
    quantizers: 2 weight clips (minmax, mse) × 15 activation clips (minmax, mse, p99.999,
    p99.99, p99.9, p99.5, p99, p98, p95, p90, p85, p80, p70, p60, p50)
    (`rsqr/ptq.py:1107-1209`).
  - Each candidate quantizes the model, runs the dev scans, and is scored by how close its
    features are to *the same model's* FP features. The closest wins.
  - It uses no labels and no holdout scans; teacher and student each get their own search.
  - *Why:* so the teacher gets the best PTQ an honest search finds. In the CT-CLIP era the
    weak baseline lost 0.088 AUROC at W4A4 against 0.003 for the searched one.
  - **Decided 2026-10-21: keep the raw (uncentred) cosine.** Known limitation: when all
    features share a large common direction (STL-10 ResNet's post-ReLU features, where the
    mean-offset term is 27% of the teacher's W4A4 loss), raw cosine is near 1 for every
    candidate and separates them less sharply. Stated as such in the paper.
- **D3. Cell grid** (the user's proposal, 2026-10-20).
  - fp · w8a8 · w6a6 · w4a4 · w3a4 · w3a3, replacing the archive's w2a4.
  - w3 and a3 sit just below the training range [4, 8], so they test extrapolation, less
    extremely than 2-bit.
  - A 3-bit weight has 7 levels, not ternary.
  - One cell more than before.
- **D3b.** Pre-registration needs exactly one secondary cell. **Decided 2026-10-21: w3a4.**
  It lowers only the weights, as W2A4 did, so the archive's reading carries over.
  *Built 2026-11-03 (step 4, unit 3a):* `extract`'s default grid is D3; `analyze
  --secondary-config w3a4` labels that cell `secondary` in the summary and endpoints.csv.
- **D4. Decided 2026-11-11 (the user and the supervisor), Pillar-0: fit on val, score on
  test.** For each (model, cell, condition), C is chosen by cross-validation inside
  official val, the probe is refit on all of val (`-1` masked) with that C, and it is scored
  once on official test. Val and test are patient-disjoint (A2), so no patient is on both
  sides of the probe, which 5×5 CV inside a scan-level holdout could not guarantee (Merlin
  has ~1.4 scans per patient). The test set no longer chooses anything, not even inside a
  fold. Unchanged: the estimator (standardise → balanced logistic regression), the C grid,
  the metric (AUROC per condition), and that every cell of a replicate uses the same folds.
  - **Details decided 2026-11-11 (the user):**
    - *Choosing C:* stratified 5-fold CV on val, repeated 5 times (25 fits per C value),
      folds shared across every cell of a replicate; C = the grid value with the highest
      mean AUROC over the 25 held-out folds; no 1-SE rule. The probe is then refit on all
      of val with that C and scored once on test. A per-repeat spread no longer exists
      (one fit, one score); the within-replicate interval is the condition bootstrap (D5).
    - *Swept C is dropped.* Its analogue would choose C by test AUROC, a selection on the
      test set. **From now on the only Pillar-0 estimator is the probe fit on val and
      evaluated on test**: headline quantities, absolute AUROC, signal retained (D6) and
      the PCA-truncated probes (D7) all use it.
    - *PCA-truncated probes (D7):* the same procedure for every k: C by the same 5 × 5 CV
      on val's projected features, refit on val, scored on test.
    - *The teacher-FP PCA basis is computed on test* (the user's choice; label-free, so
      no label of a test scan enters it), as before the split change: ρ@10 keeps its
      definition, and the PCA-truncated probes project val and test onto that same basis.
      Stated: the test set defines the basis it is measured in; no label is involved.
    - The val feature set is extracted in the replicate's grid job beside test, same models,
      cells and selected PTQ policies (`extract --feature-set val`, built with the split
      unit; chain in the probe unit).
  - STL-10 is untouched (its 8,000-image test split is its fixed holdout, F1); whether it
    follows is decided with its amendment (F).
- **D4 (2026-10-21 design, superseded for Pillar-0 by the entry above).**
  - `StandardScaler` → `LogisticRegression(class_weight="balanced")`, C grid 1e-7…1e4
    (12 values), 5 folds × 5 repeats with folds shared across cells
    (`rsqr_eval/probing.py`, `rsqr_eval/_analysis.py:428-429`).
  - **Nested C** (chosen inside each training fold) is primary; swept C (best on the
    averaged CV) is descriptive and reads ~0.015-0.019 higher.
  - No 1-SE rule.
  - The scaler is an invertible affine map, so it changes only the L2 prior. Measured
    effect < 0.01, no consistent sign.
- **D5. No verdicts (decided 2026-11-09, the user; supersedes the decision rule below).**
  The results are reported as numbers, intervals and plots, and the authors comment on
  them. Nothing is called "replicated" or "not replicated" by a rule fixed in advance.
  - What stays fixed in advance (PROTOCOL v2): the data, conditions, cells and estimators,
    and which quantities are the headline ones: DiD and the quantized gap at W4A4 (nested
    AUROC, mean over admitted conditions), and ρ@10 student − teacher at W4A4 (D7). A
    reader can see that no quantity or cell was picked after the results were known.
  - Reported for each headline quantity: the per-replicate values, mean ± s.d.
    (ddof = 1) and the two-sided 95% t-interval over replicates. Within each replicate:
    the condition-bootstrap interval and the conditions won. The sign-test and Wilcoxon
    p-values are no longer computed or printed.
  - The "both required" conjunction, the lower-bound calls and D7's one-sided reading
    below are history, kept for the record.
  - *From 2026-11-11 (A3):* every replicate is scored on the same official test set, so
    the across-replicate interval covers what a replicate varies (calib/dev, T\*'s
    BatchNorm statistics, the PTQ search, training order and bit draw), not the sampling
    of test scans. Stated with the interval. "Nested AUROC" in the headline quantities
    reads as the test AUROC of the val-fit probe (D4).
- **D5. Endpoints (decided 2026-10-21; Pillar-0 — STL-10 reports the same quantities
  descriptively, F2).** Two primary endpoints, both at W4A4, `ptq_best`, nested AUROC,
  averaged over the admitted conditions (A5), per replicate:
  1. **DiD** = (teacher FP − teacher W4A4) − (student FP − student W4A4): does the student
     *lose less*?
  2. **Quantized gap** = student W4A4 − teacher W4A4: is the quantized student *better* in
     absolute terms?

  Across replicates: mean ± s.d. (ddof = 1) and the 95% t-interval for each. How the two
  verdicts combine: **both required** (decided 2026-10-21). "Replicated" needs both
  t-interval lower bounds > 0. A conjunction needs no multiplicity correction. Each
  verdict is still reported separately.
  Within-replicate condition bootstrap, sign test and Wilcoxon are reported beside them.

  *Built 2026-11-03 (unit 3a), per replicate:* `analyze` prints both endpoints at every
  quantized cell, each labelled primary (w4a4) / secondary (w3a4) / descriptive, on nested
  and swept C, and writes them to `endpoints.csv` (mean, condition-bootstrap CI, n, wins,
  sign and Wilcoxon p) for the cross-replicate report. Nested AUROC is computed for every
  cell by default and its condition mean is in `summary_by_cell.csv`; the statistics are on
  by default (`--no-stats` to skip).

  *Built 2026-11-03 (unit 3d), across replicates:* `seeds_report` reads each replicate's
  `endpoints.csv` (nothing is recomputed), prints both endpoints per replicate with that
  replicate's bootstrap CI, wins, sign and Wilcoxon p (swept value beside, never in a
  verdict), then mean ± s.d., the 95% t-interval and a lower-bound call for each, and
  "both required": REPLICATED only if both lower bounds are > 0. Fewer than 5 replicates
  is printed as provisional (5 is a placeholder until the data talk fixes n). The
  secondary cell (w3a4) gets the same two endpoints and intervals with no decision rule:
  D3b names the cell but no rule for it.

  **Decided 2026-11-09 (the user): n = 3 Pillar-0 replicates for now** (seeds 1, 2, 3).
  The decision rule is unchanged, now on df = 2. The 95% t multiplier is 4.30, against
  2.78 at n = 5, so each interval is about 1.5× wider for the same spread. And the s.d.
  rests on three values. The rule has less power to call "replicated" than at n = 5;
  stated in the protocol. `seeds_report` treats 3 as the planned number, so fewer is
  printed as provisional. Adding replicates later (e.g. on Gefion) changes n after the
  registration. It is then a deviation, reported as such, with the n = 3 verdict kept.

  **Absolute AUROC** is reported for every (model, cell) pair (mean ± s.d. over
  replicates). Caveat, stated with it: masking the `-1` labels leaves an easier population,
  so absolute AUROC is optimistic. The gaps between models on the same scans do not suffer
  from that.
- **D6.** An untrained network is a stronger floor than chance, because a random deep net
  is a structured nonlinear function that a probe can use.
  - **Decided 2026-11-11 (the user): one floor net per replicate** (`random@T_star.pt#0`),
    not three. Reason: wall time; each floor net costs one fp forward per test and val scan
    (~3 h on an H100) in the teacher's extract part. More nets can be added later (another
    seed, extracted on the same GPU type under the same split and merged); if that happens
    after results are seen, it is a deviation (PROTOCOL §14). Stated: the floor is one
    random draw per replicate, so its spread across random initialisations is not
    measured within a replicate; across the 3 replicates it is three different draws on
    three T\* (seed 0 each time, on each replicate's folded architecture).
  - In the archive, the pilot's three random nets scored 0.657 against Pillar-0's ~0.80.
  - *Decided 2026-10-21:* `random@T_star.pt#{0,1,2}`, extracted at fp in the same job as
    each replicate's grid, and part of the standard chain rather than an add-on.
  - *Decided 2026-11-02 (question 10):* the floor nets live in the grid's own
    `features.npz` with a floor role, so no analysis treats them as students. Pillar-0
    only: STL-10 has no floor and no signal retained (F0).
  - *Built 2026-11-03 (unit 3a):* `extract --ckpt rand_sK=random@T_star.pt#K` nets get the
    fp cell only, no calibration or policy search, and are stamped `floor_models` (carried
    by merges); `analyze` excludes them from students and figures, marks every row's
    `role` in probe_results.csv, lists them in conditions.json and writes
    `signal_retained.csv` per replicate. `examples/pillar0_seeds_extract.sh` adds the
    three floor nets to every replicate's grid job. The geometry arms (3b) and
    `seeds_report` (3d) read them.
  - *Built 2026-11-03 (unit 3d):* `seeds_report` takes each replicate's floor nets from its
    conditions.json and its signal retained from its own `signal_retained.csv`. It refuses
    a replicate analysed without floor nets or without a conditions.json, and a set of
    replicates whose signal retained mixes the nested and the swept estimator. The pilot
    floor (`--random-probe`) and the separate `randinit/` layout (`--floor-dir`) are gone.
  - "Signal retained" = 100 · (AUROC − floor) / (teacher-FP AUROC − floor), as a ratio of
    means over conditions.
- **D7. Geometry arms** (ρ_k, PCA-truncated probes, marginals).
  - Two inconsistencies to fix:
    - `spectrum` builds the PCA basis on raw teacher-FP features, but `probe_rank_grid`
      standardises first, while its docstring claims they are the same basis.
    - `probe_rank_grid` computes retention as a *mean of per-condition ratios* with a 0.02
      margin filter, while the seed report uses a *ratio of means*.
  - **Decided 2026-10-21:** the unstandardised teacher-FP basis and the ratio of means
    everywhere.
  - **Decided 2026-11-02 (question 6):** the PCA-truncated probe's 100% reference is the
    same unstandardised probe (`probing.unscaled`) on the unprojected features. Projecting
    onto all components is a rotation, so the curve meets it exactly at k = D and the
    consistency check is exact. The headline D4 AUROC (standardised) is reported
    separately and unchanged.
  - *Built 2026-11-03 (step 4, unit 3b), Pillar-0:* `probe_rank_grid` projects every cell
    onto the raw teacher-FP basis (the one `spectrum` uses), anchors with the unscaled probe
    (k = D now within ~6e-5 of the anchor for every cell, checked grid-wide), and computes
    retention as a ratio of means against the replicate's floor nets from the
    `floor_models` stamp; without floor nets there is no retention (no chance fallback)
    and no margin filter. `spectrum` and `marginals` leave floor nets out; `marginals`'
    consistency cells are w8a8 / w4a4 / w3a4.
  - *Built 2026-11-03 (unit 3c), STL-10:* `probe_rank_cls` uses the same raw basis and
    unscaled anchor and reports top-1 accuracy against k only. On STL-10 the k = D identity
    holds up to solver convergence, not to ~6e-5: lbfgs at large C on unnormalised
    post-ReLU features leaves gaps of ~1e-3 at the chosen C (measured by the 3c reviewer
    on the archive's ResNet18 features; up to 0.01 on single C values), within the 0.01
    tolerance. Check `endpoint_gap_max` in the first real provenance file.
  - *Observed in the 3b review, not decided:* on l2-normed Pillar-0-like features the
    unscaled probe selects C 3-4 decades higher than the standardised one, so the
    C-grid endpoint pin rate may read nonzero at C = 1e4 (the top of D4's grid). Measured
    as a plateau (1e2-1e4 within 0.003 AUROC), so harmless there; whether to extend the
    grid upward for the unscaled probe is the user's call if real data pins.
  - **Decided 2026-11-11 (the user), Pillar-0:** the teacher-FP basis (ρ_k, PCA-truncated
    probes, marginals) is computed on official test, as before; the PCA-truncated probes
    are fit on val (C by 5 × 5 CV on val) and scored on test, like D4. The unscaled-anchor
    definition and the ratio-of-means retention are unchanged.
  - **Decided 2026-11-09:** ρ@10 at W4A4 (student − teacher) stays the one headline
    geometry quantity, reported with its interval and no verdict (see D5). The decision
    rule below and its one-sided reading (2026-11-04) are superseded.
  - **Decided 2026-10-21:** exactly one geometry endpoint is pre-registered (Pillar-0;
    for STL-10 it is descriptive, F2):
    - ρ@10 at W4A4, i.e. the mean correlation with the teacher-FP coordinates over the
      teacher's top 10 principal components;
    - student minus teacher, per replicate;
    - replicated iff the 95% t-interval over replicates excludes 0.
    - *Built 2026-11-03 (unit 3d), reading confirmed by the user 2026-11-04:* `seeds_report` reads
      this one-sided: REPLICATED only when the interval lies above 0 (student above
      teacher). An interval entirely below 0 also excludes 0; it is printed as "EXCLUDES 0
      WITH THE STUDENT BELOW THE TEACHER" and is not called replicated.

    The ρ_k curves, PCA-truncated probes and marginals are descriptive (mean ± s.d.).
    In the archive this finding was post hoc, so the new data makes it an out-of-sample test.
- **D8.** Keep `cos_centred`, CKA, `spread`, `var_kept` and `effective_rank`
  (participation ratio). Drop the two RankMe variants, which disagree with
  `effective_rank` by orders of magnitude depending on α and only invite confusion.
  *Decided 2026-11-02 (question 13):* also drop the raw `cos_teacher_fp` / `cos_own_fp`
  columns, which saturate near 1 when features share a mean direction and which nothing
  reads; the policy search (D2) keeps raw cosine internally.

---

## E. QAT-initialization arm (NOT RUN for now: decided 2026-11-09)

**Decided 2026-11-09 (the user): the QAT-initialization arm is not run for now.** It is
left out of PROTOCOL v2, and no QAT job is launched under it. The items below stay as the
agreed design. If the arm is taken up again, E1, E3's budget and E5 are decided first, and
the arm gets a protocol amendment, committed before its first job. The code (`finetune`,
`fit_head`, `analyze_ft`, `examples/pillar0_finetune_seeds.sh`) stays in the repo, unused.

| ID | Decision | Status | Code |
|---|---|---|---|
| E1 | Which conditions get the QAT arm | not run (2026-11-09); was `OPEN (data talk)`, from label counts | — |
| E2 | W4A4 only | `AGREED` | keep |
| E3 | Recipe carried over from v3 | `AGREED` keep 2026-10-21; budget: not run (2026-11-09) | keep |
| E4 | Head fitted on the train pool only, scaler folded | `AGREED` keep 2026-10-21 | keep |
| E5 | Validation set for model selection | not run (2026-11-09) | — |
| E6 | Holdout scored with the *best step's* observer ranges | `AGREED` 2026-10-21 | fix |
| E7 | Each arm gets its own best PTQ policy (disclosed) | `AGREED` keep 2026-10-21 | keep |
| E8 | Endpoint and its reading | `AGREED` keep 2026-10-21 | keep |
| E9 | Self-distillation control: **not run**, stated as a limitation | `AGREED` 2026-10-21 | — |

- **E1.** The archive's §11 rule, which selects on the *teacher* only:
  - Step 1: mean W4A4 `ptq_best` AUROC drop ≥ 0.02 over the replicates, and > 0 in at
    least 4 of 5.
  - Step 2: FP-finetune ceiling < 0.90.
  - Atelectasis is the control.
  - **Deferred (2026-10-21):** the user decides on Gefion, once the positive/negative
    counts per condition on the full set are known.
  - Constraint to keep it pre-registered: decide from label counts alone (the archive's
    2026-10-02 rule: "label counts only, never a known difference"), and write it into
    PROTOCOL v2 before any feature extraction. The §11 rule above selects on the
    teacher's PTQ results, which would not exist yet at that point.
- **E3.** Recipe:
  - Phase 1: head only, 1 epoch, lr 1e-3.
  - Phase 2: the full backbone at lr 1e-5 and the head at 1e-3, cosine over 15 epochs.
  - Batch 1 × accumulation 8; BCE with `pos_weight` = negatives/positives.
  - Validation 4× per epoch; selection on a 5-evaluation moving average of val AUROC;
    patience 10; at least 2 epochs.
  - Early stopping is mandatory (the user's standing decision).
  - Step-0 guard: the frozen head must reproduce its fp32 floor within 0.03.
- **E4.** The head is fitted on `train_names` only (fitting it on validation scans inflated
  selection in v1). C is swept by 5×5 CV inside the train pool. The scaler is folded into
  the Linear, with an exactness assert.
- **E5.** Today validation = calib ∪ dev (512 scans). Rare conditions had 8-13 validation
  positives, i.e. an AUROC standard error of ~0.08-0.10. The full set allows a larger
  validation set; the size goes to the data talk.
- **E6.** *Archive:* the selected checkpoint's weights are restored, but the holdout is
  scored with the observer ranges *at the end of training* (`rsqr_eval/finetune.py:700-705`).
  **Decided 2026-10-21:** save the ranges with the best checkpoint (and with the
  early-offset diagnostics) and score with them, so the reported number is the selected
  model's number. *Built 2026-11-04 (unit A):* the ranges are snapshotted with the selected
  and the early checkpoints and restored before scoring, and on resume.
- **E7.** Each initialization is quantized with its own selected PTQ policy, so where the
  policies differ, "only the init differs" is not literally true. The report already flags
  this; keep it and disclose.
  - **Decided 2026-11-04 (open question 5):** when the selected activation clip is `mse`,
    which no running observer can track, that arm's activation ranges are **frozen** at
    Stage 0's calibrated mse ranges for the whole QAT run (no observer updates). Step 0
    still reproduces Stage 0 exactly and the arm keeps the grid's policy, head and
    features. The arm is then static-range QAT while a percentile/minmax arm tracks its
    ranges (B11); that difference is recorded per arm and disclosed with E7.
- **E8.**
  - Per replicate × condition: student-init − teacher-init quantized holdout AUROC, paired
    stratified scan bootstrap (10,000 resamples).
  - Reported beside it: `frozen_gap` (the student advantage at step 0) and
    `qat_added = delta − frozen_gap`. The archive's effect was the step-0 gap carried
    through, not something QAT added.
  - Across replicates: mean ± s.d. and the t-interval.
  - The FP ceiling runs on r1 only.
  - Arms whose run lengths differ > 2× are flagged.
- **E9.** A student fine-tuned in FP only (`s_wonly_w8`) separates "was fine-tuned at all"
  from "was fine-tuned quantization-aware". It was never run. In the archive's CT-CLIP era,
  plain fine-tuning alone was worth +0.018 AUROC. **Decided 2026-10-21: left out.** The
  paper states the limitation: a QAT-init advantage cannot be attributed to
  quantization-aware training rather than to fine-tuning alone.

---

## F. STL-10's role

**Decided 2026-11-09 (the user): STL-10 is left out of PROTOCOL v2 for now.** Pillar-0 is
the time-critical part. STL-10 gets a protocol amendment (its budget, open question 2, and
its number of replicates) committed before its first job. The items below stay as the
agreed design.

| ID | Decision | Status | Code |
|---|---|---|---|
| F1 | STL-10 ResNet18 + ViT-B/16: 5 seed replicates, the full analysis set, plus decomposition tracking | `AGREED` 2026-10-21 | keep `decomp`; fix `analyze_cls` (Q3), `probe_rank_cls` (D7) |
| F2 | STL-10 reports the same quantities as Pillar-0 (D5, D7) in top-1 accuracy, **descriptively**: mean ± s.d. over replicates, no pre-registered verdict | `AGREED` 2026-10-21; made descriptive 2026-11-02 (F0) | fix |

- **F0. STL-10's role (the user, 2026-11-02).** STL-10 is used only as an ablation, or to
  underline theoretical results that would be too expensive to replicate on Pillar-0, such
  as the loss-decomposition tracking. Consequences decided the same day: no
  within-replicate interval (mean ± s.d. over replicates only, open question 1) and no
  random-init floor / signal retained (question 10). **F2 is descriptive** (confirmed by
  the user 2026-11-02): the STL-10 quantities are reported as mean ± s.d. over replicates
  with no pre-registered verdict, no t-interval rule and no "both required". The probes
  follow D4 exactly (question 3).

- The archive has, for STL-10:
  - the multiclass siblings `analyze_cls` / `probe_rank_cls` (top-1 accuracy instead of AUROC);
  - the decomposition-tracking check (`train.py --decomp`, `rsqr_eval/decomp.py`; one seed,
    ResNet18 and ViT).
- Everything was run with one seed only.
- **Decided 2026-10-21:** 5 seed replicates per backbone and the same analysis set as
  Pillar-0, in the multiclass form, plus the decomposition tracking.
  - The 8,000-image test split is the fixed holdout.
  - A replicate re-draws calib/dev/train from the 5,000 training images and the training seed.
  - This makes "the method works where there is headroom" a descriptive claim with error
    bars (F0).
- **F2 (agreed 2026-10-21, made descriptive 2026-11-02):** STL-10 reports the same
  quantities as Pillar-0, with top-1 accuracy of a multinomial probe in place of AUROC,
  all as mean ± s.d. over replicates with no pre-registered verdict:
  - DiD and student − teacher quantized accuracy at W4A4;
  - the same two at w3a4;
  - ρ@10 student − teacher at W4A4.
  - No within-replicate interval (question 1), no random-init floor or signal retained
    (question 10). The STL-10 PCA-truncated probes (`probe_rank_cls`) report top-1
    accuracy against k only, with no retention (not even above chance 1/K), decided by the
    user 2026-11-02.
  - The probe follows D4 exactly: 5 folds × 5 repeats, 5 inner folds, nested C primary,
    swept C descriptive (question 3). qit's gradient-trained head is removed (G).
  - *Archive, for comparison:* `analyze_cls` used 1 repeat and 3 inner folds for its
    logistic probe, and trained qit's head alongside it.
  - *Built 2026-11-03 (step 4, unit 3c):* `analyze_cls` runs the D4 probe (nested C
    `acc_nested` primary, swept `acc` descriptive) on CPU and writes `accuracy.csv` and
    `endpoints.csv` (DiD and gap at w4a4 and w3a4, both estimators, plain numbers);
    `seeds_report_cls` combines replicates as mean ± s.d. (ddof = 1) with n, and nothing
    else. Repeat 0 of the 5 × 5 folds is the archive's single partition, so the change
    from the archive is exactly 1 → 5 repeats and 3 → 5 inner folds. Cost, measured by the
    reviewer on real ResNet18 features: ~1,825 fits per cell, ~18 CPU-minutes per cell.
- The decomposition tracking stays descriptive: one figure per backbone, from replicate 1.
  Whether to run it on all replicates is a cost question for the data talk.
  - **Decided 2026-11-02 (open question 8):** its moments are measured on the 8,000-image
    holdout (`--decomp-probe holdout`), the images the extract grid scores, not on the
    ~400 validation rows. The PCA basis still comes from the train rows.

---

## G. Removed from the method

| Removed | Why |
|---|---|
| log2 attention-probability grid (`_quantize_probs_log2`, `_PROB_LOG_OCTAVES`) | Never agreed; replaced by linear (B5). |
| Reconstructed Pillar-0 preprocessing (`WINDOWS`, nibabel RAS arrays, [0, 1], -1000 HU padding) | A7, 2026-11-05: the official pipeline replaces it; the archive keeps it. |
| Chunked attention (`_ChunkedQuantAttn`, `RSQR_CHUNKED_ATTENTION`) | Only needed for the nnFoundation ViT, which is dropped; built around log2. |
| Legacy dynamic quantizer `rsqr/_quant.py` and its export as `rsqr.quantized_forward` | Per-tensor per-batch min-max, no attention quantization; the public export pointed users at the wrong quantizer. The package exports the `ptq` version instead. |
| `quantizer="dynamic"` in `rsqr.fit` | Same quantizer, kept only to reproduce old runs. |
| `dynamic_minmax` and `ptq_naive` extraction schemes | D1. |
| Per-tensor weight option (`w_granularity="per_tensor"`) | Used only by `ptq_naive`; BN folding is exact only per channel. |
| `a_policy="dynamic"` in `rsqr.ptq` (per-batch activation ranges, recomputed on every forward) | Approved by the user 2026-10-21 in group 1 of the keep/drop review ("per-tensor and per-batch modes are removed"); follows D1 and B10 (static ranges). Added 2026-10-21. |
| `extract --recalibrate-bn` | Merlin-only remedy. |
| *Not removed:* `fold_bn --bn-stats published` | **Kept pending the user's decision (C6/A7), 2026-10-21.** Folding the published statistics may be right if the official preprocessing is adopted (C6). |
| Keyless teacher cache (legacy seed-42 contract) | C7. |
| BatchNorm-live training (`rsqr.fit(freeze_bn=False)`, `train --no-freeze-bn`) | Merlin-only remedy; BN is frozen (STL-10) or folded (Pillar-0 T\*) in the new scope. Added 2026-10-21. |
| Weight-only training mode (`a_bits=None`, `train --a-bits fp`) | Served only the self-distillation control, which E9 leaves out. Added 2026-10-21. |
| `protocol8` condition subset (was the `--figure-conditions` default; removed in R8, the default is now `protocol15`) | Retired in the archive protocol; A5 replaces the frozen lists. |
| Frozen-basis transfer (`embed.py`, `embed_cls.py`) and t-SNE, PCA filter, probe diagnostics | Not in the paper's analysis set. |
| Merlin, CT-CLIP, nnFoundation CNN/ViT adapters and their probes/benchmarks | A1. |
| Automatic condition selection (`--conditions auto`, `select_conditions`, `--signal-threshold`, `--min-per-class`) | Selects on teacher FP AUROC on the test scans, which A5 (label counts only) forbids. Added 2026-11-02 (open question 11). |
| Random-init floor, signal retained, and PCA-probe retention (above chance) for STL-10 | Not STL-10 quantities under F0; `probe_rank_cls` reports accuracy against k only. Added 2026-11-02 (open question 10). |
| qit's gradient-trained probe head in `analyze_cls` | Existed only for comparison with qit's published STL-10 numbers, which F0 does not need; D4's logistic probe is the one convention. Added 2026-11-02 (open question 3). |

---

## H. Integrity guards carried over

These don't change what is measured; they make sure it is measured on the right data.

- `split_id` stamps on every split, feature file, head and checkpoint. A wrong stamp is
  fatal; there is no legacy-unstamped path in the new repo.
- `open_features` is the only loader. *Fix:* `seeds_report` and `merge_features` must go
  through it too (they call `np.load` directly).
- `extract` and `fold_bn` exit when no GPU is visible.
- The QAT step-0 floor guard (E3) and the budget-asymmetry warnings (E8).
- New: the coverage guard (B1b) and the dropout assert (C4).
- *Built 2026-11-04 (step 4, unit H):*
  - `open_features` (the one loader; `merge_features` and `seeds_report` now use it) and
    `assert_same_partition` refuse a file missing `feature_set` or `split_id`; an empty
    stamp counts as missing.
  - `load_ptq_split` refuses a split without `split_id`; `assert_checkpoint_split` refuses
    a checkpoint with no split file beside it.
  - `fit_head` requires the feature files' `split_id` to equal `--split`'s and stamps the
    head; `finetune` refuses a head without a stamp or of another split, and a `--ptq-dir`
    whose `ptq_split.json` is missing or different. `extract` reuses a calibration or a
    selected policy only beside the `ptq_split.json` it was made under.
  - `seeds_report` refuses a replicate without `features.npz`.
  - C8: the archive's default carve seed (`CALIB_SEED`) and train's seed 42 are gone; a
    base split is carved only with an explicit seed, which must equal the seed the base
    split records, and `train --seed` must equal the seed the split was carved with.
  - The legacy fallbacks in `decomp.load` (probe set) and `analyze_ft` (Stage-0 floor)
    are removed.
  - Kept on purpose: `finetune --init pretrained`. Pretrained weights were never trained
    on a split, so there is nothing to stamp; head, `--ptq-dir` and scan sets are still
    checked against `--split`.

---

## Open implementation questions

Raised while planning the trims; the full text is at the end of PORTING.md. Each one is
decided here, dated and logged, before the code it touches is changed.

1. ~~F2: the within-replicate statistic for STL-10.~~ Decided 2026-11-02: none; STL-10
   reports mean ± s.d. over replicates only (F2).
2. F1/F2: the STL-10 training budget (epochs, early-stopping values).
3. ~~F2 vs D4: the STL-10 probe design.~~ Decided 2026-11-02: STL-10 probes follow D4
   exactly (5 folds × 5 repeats, 5 inner folds, nested C primary, swept C descriptive);
   `analyze_cls`'s qit gradient head is removed (G).
4. ~~B4: what happens when a range excludes 0.~~ Decided 2026-11-02: ranges are widened to contain 0 (B4).
5. ~~E7 vs D2: QAT with an mse activation clip.~~ Decided 2026-11-04: frozen at Stage 0's
   calibrated mse ranges for the whole run (E7).
6. ~~D7: the anchor estimator.~~ Decided 2026-11-02: the same unstandardised probe on the
   unprojected features, so k = D reproduces it exactly (D7).
7. ~~B8 scope.~~ Decided 2026-11-02: `rsqr.fit` validation stays bf16, the decomp probe moves to fp32 (B8).
8. ~~F1: the decomposition probe set.~~ Decided 2026-11-02: the 8000-image STL-10 holdout (F1).
9. ~~A5: the rule form.~~ Decided 2026-11-02: splits drawn purely at random; a condition
   is admitted only if it passes on every replicate's holdout; the admitted list is written
   once to one file every stage reads (A5).
10. ~~D6: the floor's place and STL-10 BN.~~ Decided 2026-11-02: the floor nets are
    extracted at fp in the grid's own extract job, with a floor role; STL-10 gets no floor
    (signal retained is not an STL-10 quantity), so the BN question is moot (D6).
11. Removals not yet in G. BN-live training and the weight-only mode were decided
    2026-10-21 (now in G, unit R4). `--conditions auto` / `select_conditions` /
    `--signal-threshold` / `--min-per-class` decided 2026-11-02: removed (G). Still open:
    `fold_bn --ckpt`; and what fold_bn gate G3 (`--expect-features`) takes as input once
    `extract --recalibrate-bn` is gone.
12. C6 vs G: `fold_bn --bn-stats published`. G no longer removes it (2026-10-21); keep or
    remove is the user's decision with C6/A7.
13. ~~D8: the raw cosine columns.~~ Decided 2026-11-02: dropped from `agreement.csv`
    (D8); the policy search keeps raw cosine internally.
14. A7, if the official preprocessing is adopted: no code home yet for a rave-equivalent
    pipeline.

---

## Decision log

| Date | Item | Decision |
|---|---|---|
| 2026-10-20 | A1, A10 | Pillar-0 + STL-10 only; full Merlin set; lr 3e-5 carried over. |
| 2026-10-20 | E | QAT-init arm is in the paper, W4A4 only. |
| 2026-10-20 | B5, B11 | Linear attention probabilities; EMA observers kept and extended to P. |
| 2026-10-20 | B1b | Coverage guard: any GEMM escaping quantization is a hard error. |
| 2026-10-20 | C5 | Early stopping on for RSQR training. |
| 2026-10-20 | D3 | Cell grid proposed by the user: fp, w8a8, w6a6, w4a4, w3a4, w3a3. |
| 2026-10-21 | C1b | Training cells drawn i.i.d. uniform. |
| 2026-10-21 | C6 | Fold gate G1 stays a warning. |
| 2026-10-21 | D3b | Secondary endpoint cell: w3a4. |
| 2026-10-21 | E9 | Self-distillation control not run; stated as a limitation. |
| 2026-10-21 | D7 | One pre-registered geometry endpoint (ρ@10, W4A4, student − teacher); the rest descriptive. |
| 2026-10-21 | F1 | STL-10: 5 replicates per backbone, full analysis set, decomposition tracking. |
| 2026-10-21 | B2 | Weight grid clamped to [−qmax, qmax] under every clipping policy. |
| 2026-10-21 | B4 | Integer activation zero-point. |
| 2026-10-21 | C3 | pX is two-sided everywhere; observer default p99.9 = 0.05% per tail. |
| 2026-10-21 | D2 | Policy search keeps the raw cosine score. |
| 2026-10-21 | B5 | P range: lo and hi both calibrated / observed, not pinned to 0. |
| 2026-10-21 | D7 | Raw teacher-FP PCA basis and ratio of means in every geometry statistic. |
| 2026-10-21 | E1 | QAT conditions decided on Gefion from label counts, before any features. |
| 2026-10-21 | B8 | Every reported or gated evaluation in fp32, QAT arm included; training stays bf16. |
| 2026-10-21 | E6 | QAT holdout scored with the selected step's weights AND observer ranges. |
| 2026-10-21 | A5 | Admission rule type agreed; threshold and list in the data talk. |
| 2026-10-21 | A8 | STL-10 preprocessing and teachers kept. |
| 2026-10-21 | A9 | Single-GPU-type requirement deferred, not imposed. |
| 2026-10-21 | A7 | Official Pillar-0 preprocessing found (rave); adopt-or-not left to the user after supervisor talk. |
| 2026-10-21 | B1 | Quantization scope kept (every weight; every GEMM operand). |
| 2026-10-21 | B3 | Weight clipping kept (PTQ searches minmax/mse; training minmax). |
| 2026-10-21 | B7 | Half-to-even rounding, masked STE kept. |
| 2026-10-21 | B9 | FP-model calibration, 2048-bin histograms kept. |
| 2026-10-21 | B10 | Accelerability statement in the paper, as worded; no speed claimed. |
| 2026-10-21 | C2 | Loss, Adam, lr and batch sizes kept. |
| 2026-10-21 | C2b | Cosine-to-0 LR shape kept; stepping granularity in data talk. |
| 2026-10-21 | C4 | Build-time assert: no active Dropout/DropPath. |
| 2026-10-21 | C6 | BN recalibrate+fold kept for now; revisit published stats together with A7. |
| 2026-10-21 | C7 | Teacher-cache key includes precision; keyless fallback dropped. |
| 2026-10-21 | D1 | Only ptq_best extracted. |
| 2026-10-21 | D3 | Grid confirmed: fp, w8a8, w6a6, w4a4, w3a4, w3a3. |
| 2026-10-21 | D4 | Probe kept (nested C primary, swept descriptive). |
| 2026-10-21 | D6 | Per-replicate random-init floor (3 nets) in the standard chain. |
| 2026-10-21 | D8 | Agreement stats: centred cos, CKA, spread, var_kept, effective rank; RankMe dropped. |
| 2026-10-21 | E3 | QAT recipe (v3) kept; budget in data talk. |
| 2026-10-21 | E4 | Head on train pool only, C by CV, scaler folded. |
| 2026-10-21 | E7 | Each QAT arm keeps its own best PTQ policy, differences disclosed. |
| 2026-10-21 | D5 | Two primary endpoints (DiD; student − teacher W4A4 AUROC); absolute AUROC reported for every pair. |
| 2026-10-21 | E8 | QAT endpoint kept: paired bootstrap, frozen_gap/qat_added, t-interval, ceiling on r1, run-length flag. |
| 2026-10-21 | F2 | STL-10 endpoints mirror Pillar-0 in top-1 accuracy (both primaries, w3a4, rho@10, floor). (superseded 2026-11-02: descriptive, no floor) |
| 2026-10-21 | D5 | The two primary endpoints combine as 'both required'. |
| 2026-10-21 | B5 | Archive-behaviour note corrected: training silently used log2 P and unquantized not-ready layers; the build must refuse both. |
| 2026-10-21 | G | BN-live training and the weight-only training mode removed. |
| 2026-10-21 | G, C6 | G row split: `extract --recalibrate-bn` stays removed; `fold_bn --bn-stats published` kept pending the user's decision (C6/A7). |
| 2026-10-21 | G | `a_policy="dynamic"` (per-batch activation ranges in `rsqr.ptq`) removed; user-approved in keep/drop review group 1; follows D1, B10. |
| 2026-11-02 | B4 (Q4) | Every activation range is widened to contain 0; z always in [0, 2^b − 1]. For P this makes lo = 0. |
| 2026-11-02 | B8 (Q7) | `rsqr.fit` validation loss stays bf16 (selection only, disclosed); the decomposition probe runs fp32. |
| 2026-11-02 | F1 (Q8) | The decomposition tracking measures on the 8000-image STL-10 holdout (basis still from the train rows). |
| 2026-11-02 | F0 | STL-10's role: ablation, or support for theoretical results too expensive on Pillar-0 (e.g. the decomposition tracking). |
| 2026-11-02 | F2 (Q1) | No within-replicate interval for STL-10; mean ± s.d. over replicates only. |
| 2026-11-02 | D7 (Q6) | PCA-probe reference = the unstandardised probe on the unprojected features; k = D reproduces it exactly. |
| 2026-11-02 | A5 (Q9) | Splits drawn purely at random; admit a condition only if it passes on every replicate's holdout; one admitted-list file read by every stage. |
| 2026-11-02 | D6 (Q10) | Floor nets extracted at fp in the grid's own job with a floor role (Pillar-0); STL-10 gets no floor or signal retained. |
| 2026-11-02 | G (Q11) | `--conditions auto`, `select_conditions`, `--signal-threshold`, `--min-per-class` removed: they select on test-scan AUROC, which A5 forbids. |
| 2026-11-02 | D8 (Q13) | Raw `cos_teacher_fp` / `cos_own_fp` dropped from `agreement.csv`. |
| 2026-11-02 | F2 | STL-10 reporting is descriptive: mean ± s.d. over replicates, no pre-registered verdict (follows F0). |
| 2026-11-02 | F2 vs D4 (Q3) | STL-10 probes follow D4 exactly (5×5, 5 inner folds, nested C primary); qit's gradient head removed. |
| 2026-11-02 | F2, D7 | STL-10 PCA-truncated probes report accuracy against k only; no retention, not even above chance. |
| 2026-11-04 | D7 | "Excludes 0" read one-sided: replicated only when the interval lies above 0; an interval below 0 is printed with its direction, not called replicated. |
| 2026-11-04 | E7 (Q5) | QAT cell with an mse activation clip: activation ranges frozen at Stage 0's calibrated ranges for the whole run (no observer); disclosed per arm. |
| 2026-11-04 | B8 | cuDNN TF32 for convolutions (PyTorch's default on Ampere+) kept in every pass, extraction and scoring alike; disclosed in the paper's methods. |
| 2026-11-05 | A7 | **Official (rave) Pillar-0 preprocessing adopted** for every result from now on (the user); the archive's `pillar0_rave.py` recipe, no (x-0.289)/0.198. Port on Gefion before PROTOCOL v2. |
| 2026-11-05 | A7, G | Unit F: official preprocessing built into `pillar0.py` (bitwise = the archive's `pillar0_rave`), reconstruction removed, `preproc_view` ported; SimpleITK read errors made retryable. |
| 2026-11-09 | A2 | Universe = the 5,042 Hendrix scans while Gefion is inaccessible (the user); storage/compute a stated limitation. Representativeness check: 0/30 conditions differ in positive/negative balance from the rest of the full set (Fisher exact, Holm 0.05); masking rates and Merlin's split mix also do not differ. |
| 2026-11-09 | D5 | n = 3 Pillar-0 replicates for now (the user); rule unchanged at df = 2 (t = 4.30); `seeds_report`'s planned number = 3. |
| 2026-11-09 | E | QAT-initialization arm not run for now (the user); out of PROTOCOL v2; an amendment before any QAT job if it returns. |
| 2026-11-09 | A9 | No GPU type required (the user): any bf16-capable card with enough memory (training: 48 GB+, no A100 node); one replicate's grid is extracted in one job; `merge_features` refuses grids from different GPUs. |
| 2026-11-09 | D5, D7 | No verdicts (the user): headline quantities (DiD, gap, ρ@10 at W4A4) reported as estimates with 95% t-intervals and commented; "both required", the lower-bound calls and the ρ@10 rule are dropped; sign/Wilcoxon p-values no longer computed. PROTOCOL v2 fixes what is computed, not what counts as success. |
| 2026-11-09 | C5 | Pillar-0 early stopping: window 3, patience 5 (earliest stop epoch 8 of 20); `train.py` default 5. |
| 2026-11-09 | F | STL-10 out of PROTOCOL v2 for now (the user); an amendment before its first job. |
| 2026-11-09 | C6 | Pillar-0 T\* keeps recalibrate-and-fold under the official preprocessing (the user), as in the archive pilot (jobs 2511, 4490-4492). |
| 2026-11-09 | A3, A4, C2b, A5, A2 | Pillar-0 defaults (the user): holdout 2,500 / calib 256 / dev 256 / train 2,030; 20 epochs, cosine stepped per epoch (same training pool as the pilot, so lr 3e-5 keeps its step count); admission 50/50; Merlin's own split column not used. Coverage guard kept on (its cost, +7% A40 / +19% H100 per Pillar-0 forward, accepted). |
| 2026-11-10 | A2 | Universe = the full Merlin set on Gefion, 25,275 scans (the user); supersedes the 5,042 Hendrix scans. A3 split sizes and A4 budget reopened. |
| 2026-11-11 | A2, A3, A5, C8 | Merlin's official split (the user and the supervisor): patient-disjoint by the paper's Table 1 arithmetic. Test = official test (5,082), the same for every replicate; val = official val (5,018); calib 256 / dev 256 per replicate from official train, kept out of training; train = the rest (14,663). Admission 50/50 on val and on test: 21 conditions. Replicate seeds vary calib/dev, the early-stopping subset, training order and torch RNG, not the test set. |
| 2026-11-11 | C5 | Early stopping validates on a fixed random 1,000 of official val (replicate seed), replacing the 90/10 cut inside the train pool. Window/patience in steps go to the scheduler unit. |
| 2026-11-11 | A4, C2b | Agreed in principle: cosine stepped per optimizer step over the Hendrix pilot's step count (~2.5 epochs of the new pool). Exact count, validation cadence: scheduler unit, before any training job. |
| 2026-11-11 | D4 | Pillar-0 probes: C by CV on official val, refit on all of val, scored once on official test (replaces 5×5 CV inside the holdout). Inner-CV details, swept C, PCA probes and the ρ@10 basis set: probe unit. |
| 2026-11-11 | A4, C2b, C5 | Pillar-0 budget 36,540 optimizer steps (= the Hendrix pilot's 20 × 1,827, batch 1); cosine to 0 stepped per optimizer step over them; validation every 3,654 steps (10 rounds) on the 1,000 early-stopping scans; window 3 rounds, patience 3 rounds (earliest stop round 6). The user. |
| 2026-11-11 | D4, D7, D6 | Pillar-0 probe details (the user): C by stratified 5-fold × 5-repeat CV on val (mean AUROC, no 1-SE), refit on all of val, scored once on test; swept C dropped, the val-fit / test-scored probe is the only estimator (headline, absolute AUROC, signal retained, PCA probes); PCA-truncated probes the same per k; teacher-FP PCA basis computed on test (ρ@10 unchanged). |
| 2026-11-11 | A9 | "One job per replicate's grid" relaxed to "one GPU type, enforced" (the user): teacher + floor nets extracted after the fold, beside training; the student after training; merged per feature set with agreement recomputed; `merge_features` and the val/test check refuse mixed GPU types. For wall time; no measured quantity changes. |
| 2026-11-11 | D2 | PTQ policy search cut from 30 to 10 candidates (the user): weight clips minmax, mse; activation clips mse, p99.99, p99, p95, p90 (cut: minmax, p99.999, p99.9, p99.5, p98, p85-p50). Wall time: the search per quantized model ~4.5 h instead of ~13 h. |
| 2026-11-11 | D6 | One random-init floor net per replicate instead of three (the user); more can be added later (a deviation if after results). |
| 2026-11-13 | C6 | BatchNorm recalibration made sequential (the user): layers estimated one at a time in execution order, each with all upstream layers' new statistics installed. The one-pass collector measured layers 2-8 on inputs produced with the published statistics upstream. Recalibrated T\* from before this date (r1 job 539059, archive job 2511) are void for the recalibrated arm. |

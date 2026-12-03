# Backbone comparison (add-on)

Released CT encoders on the same Merlin scans, two parts:

- **FP comparison** (`bbc`, `submit.sh`): Pillar-0, Merlin, nnFoundation-CNN and
  nnFoundation-ViT, each with its published weights and as the same network with random
  weights. Frozen features feed a linear probe per condition; pretrained minus random shows
  what each model's pretraining adds over its architecture.
- **Post-training quantization** (`bbc.quant`, `submit_quant.sh`): published Pillar-0 and
  Merlin quantized as released (W4A4 by default, other widths with `--bits`), FP and
  quantized features probed the same way.

The `bbc` package is also what `addons/privbn_lowbit` builds its models, scan lists and PTQ
helpers from. Nothing in `rsqr/` or `rsqr_eval/` imports this add-on; it reads the
project's scan index, labels, Pillar-0 adapter, probe and random-init rule.

## FP comparison

**Scans.** Merlin's official test split only: 5,082 scans of the project's 25,275-scan
index (`bbc/scans.py`). Merlin's image encoder was trained on Merlin's train split, so any
other scan would be one it has seen. Pillar-0 was pretrained on UCSF data only;
nnFoundation's pretraining table (arXiv 2609.26924, Table 8) lists no Merlin or Stanford
source, and the authors hash-deduplicated it against their downstream sets.

**Conditions.** Admitted if the test scans hold at least 50 positives and 50 negatives,
from label counts only, before any feature exists: 23 of the 30. Labels of -1 are masked.

**Models.** Each model gets its own published preprocessing; nothing is harmonized.

| name | weights (pinned) | input the model sees | feature vector |
|---|---|---|---|
| `pillar0` | YalaLab/Pillar0-AbdomenCT @ d73d111 | the official rave pipeline (`rsqr_eval/models/pillar0.py`): 1.5 mm, 384³, 11 HU windows | 1152-d image embedding |
| `merlin` | stanfordmimi/Merlin @ 66dd075, CLIP checkpoint | Merlin's MONAI transforms: RAS, 1.5×1.5×3 mm, HU [-1000, 1000] → [0, 1], 224×224×160 | 2048-d average pool = `Merlin(ImageEmbedding=True)` |
| `nnfoundation_cnn` | MIC-DKFZ/nnFoundationCNN @ f443c09 | z-score, crop to the body + 4 %, resize to 192³ | 320-d average pool of the last encoder stage |
| `nnfoundation_vit` | MIC-DKFZ/nnFoundationViT @ c691f21 | same as the CNN | 1056-d mean of all patch tokens after the final norm |

**Random init.** One rule for every model (`rsqr_eval.extract.randomize`): every layer is
re-initialized with PyTorch's own initializer and BatchNorm statistics are reset; the few
free-standing tensors (the ViT's positional embeddings and layer-scale factors, 2.65 % of
its weights) are re-drawn at their own scale. The random twin sees the same preprocessed
scans in the same job, so its row differs from the pretrained row by the weights only.

**Precision.** float32, no autocast, TF32 off.

**Probe** (`rsqr_eval.probing.nested_auc`): L2 logistic regression with a scaler and
balanced class weights; C by inner 5-fold CV; AUROC on outer 5-fold CV, so C is never
chosen on the scans it is scored on. All 8 rows of a condition use the same folds (paired).
One outer-CV draw (`--repeats 1`) and one random seed.

**Outputs** (`runs/backbone_compare/`):
- `probe_results.csv`: every (model, init, condition) AUROC.
- `summary.csv`: mean and median AUROC over conditions.
- `gain.csv`: pretrained minus random per model, with a bootstrap 95 % interval over
  conditions and the number of conditions where pretrained is higher.
- `summary.md`: these tables.
- `features/<model>.npz` + `.json`: feature matrices and provenance (weights sha256,
  preprocessing, GPU, timings).
- `fp_random_auroc.{pdf,png}`: `python -m bbc.fp_figure --out runs/backbone_compare`.

### Implementation choices
1. **nnFoundation's crop.** The paper crops Merlin scans to the bounding box of all
   TotalSegmentator labels, expanded by 4 %, resized to 192³ (Sec. 4.6, "resize" mode).
   Here the box is the body: the largest connected region above -500 HU, expanded by 4 %
   in total, which avoids running TotalSegmentator on 5,082 scans. The paper's 1 mm
   resampling before cropping is skipped, since the crop is resized to 192³ anyway.
2. **nnFoundation's pooling.** The paper says "pooled encoder features, avg"; the
   last-stage average (CNN) and the token mean (ViT) are our reading.
3. **Feature sizes differ:** 320 / 1056 / 1152 / 2048. The probe's C search absorbs the
   difference in regularization.
4. **Merlin's encoder is vendored.** `bbc/models/_merlin_i3res.py` is merlin-vlm 0.0.7's
   I3ResNet (MIT licence included); the installed package would pull in transformers 4.x
   and the text tower. A test checks that the forward pass equals theirs bit for bit.
5. **timm.** nnFoundation's blocks ask for timm < 1.0.23; the project pins 1.0.28. The one
   class that broke (3-D rotary embeddings) is replaced by timm 1.0.22's version, checked
   bit-exact against real timm 1.0.22.

### Preprocessing checks
- **Pillar-0:** the project's official pipeline (`rsqr_eval/models/pillar0.py`).
- **Merlin:** the HF repo's `Merlin_Embeddings.zip` holds precomputed 2048-d embeddings per
  scan (read as raw tensor bytes, nothing unpickled). On 50 smoke scans, our pretrained
  features match them exactly (cosine 1.0000) for 7 scans, which requires encoder,
  preprocessing and pooling to be identical; the other 43 differ (cosine 0.78–0.91) with
  no better-matching scan and no difference in orientation, spacing or field of view.
  Preprocessing is bit-identical between MONAI 1.4.0 and 1.6.1 (1.3.x, Merlin's tested
  version, does not run on Python 3.12). Most likely the embeddings were computed from an
  earlier export of some volumes; not proven.
- **nnFoundation:** no reference outputs exist. Pretrained on native-spacing 192³ crops,
  z-scored per image; on Merlin the authors fed ROI crops resized to 192³, as done here
  with the substitutions in item 1.

### Notes on the data
- Merlin's numbers are in-distribution (same hospital, scanner mix and label pipeline as
  its training data); Pillar-0 and nnFoundation are out-of-distribution.
- Labels are report-derived (silver standard).
- Merlin releases no patient id, so one patient's scans can land in different CV folds.
  This is equally optimistic for every row and cancels in the paired gaps.

## Post-training quantization (`bbc/quant.py`)
The weights are used as published: nothing is fine-tuned, BatchNorm is not folded and its
statistics are not re-estimated. Only the post-training quantizer (`rsqr.ptq`) is added:

| | |
|---|---|
| weights | symmetric per output channel, MSE clip searched per bit width (2 bit = ternary) |
| activations | affine per tensor, clip at the 99th percentile of a calibration histogram |
| scope | every Linear / Conv input and weight, attention q, k, v and softmax probabilities; LayerNorm, BN and pooling stay FP |
| 8 bit | the stem conv (Merlin `i3.conv1`; Pillar-0's stem and positional-embedding MLPs) |

Scans: official val (5,018) and test (5,082); calibration on val scans drawn once with a
fixed seed (no labels read). Probe (`rsqr_eval.probing.val_fit_auc`): C by stratified
5-fold × 5-repeat CV on val, refit on all of val, scored once on test; folds seeded per
condition and shared by every precision. Outputs in `runs/backbone_compare/quant/`
(`scans.json`, `features/`, `probe_results.csv`, `summary.md`; the module docstring lists
them); figure: `python -m bbc.quant_figure --out runs/backbone_compare`.

## Running it
From the repo root. Each `submit*.sh` prints its sbatch commands; `--submit` queues them.

```bash
# 0. once: extra packages into addons/backbone_compare/.pylib (not .venv), and the weights
bash addons/backbone_compare/install.sh
bash addons/backbone_compare/fetch_weights.sh

# 1. the scan and condition lists (seconds, CPU, label counts only)
(cd addons/backbone_compare && PYTHONPATH=.:.pylib ../../.venv/bin/python -m bbc.scans \
   --out ../../runs/backbone_compare)

# 2. FP comparison: optional smoke (4 scans per model, into features_smoke/), then the run
#    (4 extract jobs, then 1 probe job after all four)
MAX_SCANS=4 EXTRACT_TIME=01:00:00 bash addons/backbone_compare/submit.sh --submit
bash addons/backbone_compare/submit.sh --submit

# 3. quantization: the val/test/calib lists, then extract per model and the probe
(cd addons/backbone_compare && PYTHONPATH=.:.pylib:../.. ../../.venv/bin/python \
   -m bbc.quant scans --out ../../runs/backbone_compare)
bash addons/backbone_compare/submit_quant.sh --submit   # knobs (BITS, SKIP_FP, ...) in its header
```

Resources are set in the submit scripts. Reading and preprocessing tops out at ~0.4–0.5 s
per scan with 16–24 workers, so Merlin and the CNN are feed-bound (1 GPU, ~40 min);
Pillar-0 and the ViT are bound by the fp32 forward (2 GPUs, pretrained and random in
parallel, ~1–3 h). Extraction resumes from `<model>.partial.npz` if a job dies; resubmit
the same command.

Tests (CPU, ~2 min):

```bash
cd addons/backbone_compare && PYTHONPATH=.:.pylib ../../.venv/bin/python -m pytest tests -q -p no:cacheprovider
```

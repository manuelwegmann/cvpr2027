# Backbone comparison (add-on)

Why Pillar-0? A one-run comparison of four released CT encoders on the same scans: Pillar-0,
Merlin, nnFoundation-CNN and nnFoundation-ViT. Each encoder is used twice: with its
published weights, and as the same network with random weights. Frozen features feed a
linear probe per condition. The gap between the pretrained and random rows shows how much
each model's pretraining actually adds over its architecture alone.

This is an add-on. It is **not** part of METHOD.md or PROTOCOL.md, nothing in `rsqr_eval/`
imports it, and it only *reads* from the project: the scan index, the labels, the
Pillar-0 adapter, the probe and the random-init rule.

## Design, in plain words

**Scans.** Merlin's official **test split** only: 5,082 scans of the project's 25,275-scan
index (`bbc/scans.py`). Merlin's image encoder was trained on Merlin's train split, so any
other scan would be one it had already seen. Neither of the other two saw Merlin at all:
- Pillar-0 was pretrained on UCSF data only (PROTOCOL 5.1).
- nnFoundation's pretraining table (arXiv 2609.26924, Table 8) lists no Merlin or Stanford
  source, and the authors hash-deduplicated it against their downstream sets.

**Conditions.** A condition is admitted if its test scans hold at least 50 positives and
at least 50 negatives. This is the project's A5 threshold, decided from label counts only,
before any feature exists. 23 of the 30 conditions pass. Labels of -1 are masked (A6).

**Models.** Each model gets its own published preprocessing; nothing is harmonized.

| name | weights (pinned) | input the model sees | feature vector |
|---|---|---|---|
| `pillar0` | YalaLab/Pillar0-AbdomenCT @ d73d111 | the project's official rave pipeline (METHOD A7): 1.5 mm, 384³, 11 HU windows | 1152-d image embedding |
| `merlin` | stanfordmimi/Merlin @ 66dd075, CLIP checkpoint | Merlin's MONAI transforms: RAS, 1.5×1.5×3 mm, HU [-1000, 1000] → [0, 1], 224×224×160 | 2048-d average pool = `Merlin(ImageEmbedding=True)` |
| `nnfoundation_cnn` | MIC-DKFZ/nnFoundationCNN @ f443c09 | z-score, crop to the body + 4 %, resize to 192³ | 320-d average pool of the last encoder stage |
| `nnfoundation_vit` | MIC-DKFZ/nnFoundationViT @ c691f21 | same as the CNN | 1056-d mean of all patch tokens after the final norm |

**Random init.** Every model's random twin is made by one rule, the project's floor-net
rule (METHOD D6, `rsqr_eval.extract.randomize`):
- every layer is re-initialized with PyTorch's own initializer, and BatchNorm statistics
  are reset;
- the few free-standing tensors are re-drawn at their own scale. These are the ViT's
  positional embeddings and layer-scale factors, 2.65 % of its weights.

The random twin sees exactly the same preprocessed scans, in the same job. Its row
therefore differs from the pretrained row by the weights only.

**Precision.** Everything runs in float32, with no autocast and TF32 switched off.

**Probe.** This is the project's own probe (METHOD D4, `rsqr_eval.probing.nested_auc`):
- L2 logistic regression with a scaler and balanced class weights;
- C is chosen by inner 5-fold cross-validation;
- the score is AUROC on outer 5-fold cross-validation, so C is never chosen on the scans it
  is scored on.

All 8 rows of a condition use the same folds, which makes the comparison paired. "One run"
here means one outer-CV draw (`--repeats 1`) and one random seed.

**Outputs** (`runs/backbone_compare/`):
- `probe_results.csv`: every (model, init, condition) AUROC.
- `summary.csv`: the mean and median AUROC over conditions.
- `gain.csv`: pretrained minus random per model, with a bootstrap 95 % interval over
  conditions and the number of conditions where pretrained wins.
- `summary.md`: these tables, ready to paste.
- `features/<model>.npz` + `.json`: the feature matrices and their provenance (weights
  sha256, preprocessing, GPU, timings).

## Choices you should know about (not dictated by the sources)

1. **nnFoundation's crop.** On Merlin, the paper crops to the bounding box of all
   TotalSegmentator labels, expands it by 4 % and resizes it to 192³ (Sec. 4.6, "resize"
   mode). Here the box is the body instead: the largest connected region above -500 HU,
   expanded by 4 % in total. This avoids running TotalSegmentator on 5,082 scans; on
   abdominal CT the two boxes are close. The paper resamples to 1 mm before cropping; this
   step is skipped, because the crop is resized to 192³ anyway.
2. **nnFoundation's pooling layer.** The paper says only "pooled encoder features, avg",
   so the last-stage average (CNN) and the token mean (ViT) are our reading of that.
3. **Feature sizes differ:** 320 / 1056 / 1152 / 2048. The probe's C search absorbs the
   difference in regularization. A reader may still ask, so the table should state the size.
4. **Merlin's encoder is vendored.** `bbc/models/_merlin_i3res.py` is merlin-vlm 0.0.7's
   own I3ResNet, MIT licence included. The installed package would pull in transformers
   4.x and the text tower. A test checks that our forward pass equals theirs bit for bit.
5. **timm.** nnFoundation's building blocks ask for timm < 1.0.23; the project pins 1.0.28.
   The one class that broke (3-D rotary embeddings) is replaced by timm 1.0.22's version.
   On 2026-11-11 this was checked bit-exact against real timm 1.0.22, on both the full
   24³ table and a small EVA forward pass.

## Preprocessing checks (2026-11-11)

- **Pillar-0.** The project's official pipeline, verified under METHOD A7 (see
  `rsqr_eval/models/pillar0.py`).
- **Merlin, checked against Merlin's own embeddings.** The HF repo's
  `Merlin_Embeddings.zip` holds precomputed 2048-d embeddings per scan; it was read as raw
  tensor bytes, nothing unpickled. On the 50 smoke scans, our pretrained features match
  them exactly (cosine 1.0000) for 7 scans. That can only happen if the encoder, the
  preprocessing and the pooling are all identical to theirs. The other 43 differ (cosine
  0.78–0.91). This is not a name mix-up: no other scan matches better. Nor do they differ in
  orientation (all LAS), spacing or field of view from the 7 exact ones. Our preprocessing
  is also bit-identical between MONAI 1.4.0 and 1.6.1. MONAI 1.3.x, Merlin's tested
  version, does not run on Python 3.12, so 1.3 itself is unverified. The most likely cause
  is that the embeddings were computed from an earlier export of some of the volumes (they
  date from 2025-07), but this is not proven.
- **nnFoundation.** No reference outputs exist. The model was pretrained on native-spacing
  192³ crops, z-scored per image. On Merlin, the authors fed it ROI crops resized to 192³,
  and that is what we do, with the two substitutions in "Choices" item 1.

## Caveats for the write-up

- Merlin's numbers are in-distribution (same hospital, scanner mix and label pipeline as
  its training data). Pillar-0 and nnFoundation are out-of-distribution here.
- Labels are silver-standard (report-derived), as everywhere in the project.
- Merlin releases no patient id, so one patient's scans can land in different CV folds.
  This is equally optimistic for every row and cancels in the paired gaps.

## Running it

From the repo root:

```bash
# 0. once: extra packages into addons/backbone_compare/.pylib (not .venv), and the weights
bash addons/backbone_compare/install.sh
bash addons/backbone_compare/fetch_weights.sh        # already done on Gefion 2026-11-11

# 1. fix the scan and condition lists (seconds, CPU, label counts only)
(cd addons/backbone_compare && PYTHONPATH=.:.pylib ../../.venv/bin/python -m bbc.scans \
   --out ../../runs/backbone_compare)

# 2. optional GPU smoke: 4 scans per model, into runs/backbone_compare/features_smoke/
MAX_SCANS=4 EXTRACT_TIME=01:00:00 bash addons/backbone_compare/submit.sh --submit

# 3. the run: 4 extract jobs (1 H100 each) + 1 probe job after all four succeed
bash addons/backbone_compare/submit.sh            # look at the commands first
bash addons/backbone_compare/submit.sh --submit
```

Expected cost per extract job. Resources are set in `submit.sh`, with the measurements
behind them noted there:
- Reading and preprocessing scans tops out at about 0.4–0.5 s per scan with 16–24 workers
  (Gefion loader bench, job 538572).
- Merlin and the CNN are limited by that feed: 1 GPU each, about 40 min.
- Pillar-0 and the ViT are limited by the fp32 forward pass: 2 GPUs each, with the
  pretrained and random networks running at the same time, about 1–3 h.

In total: 6 GPUs, 96 CPUs, and a 24 h limit per job. Extraction
resumes from `<model>.partial.npz` if a job dies; resubmit the same command.

Tests (CPU, ~2 min):

```bash
cd addons/backbone_compare && PYTHONPATH=.:.pylib ../../.venv/bin/python -m pytest tests -q -p no:cacheprovider
```

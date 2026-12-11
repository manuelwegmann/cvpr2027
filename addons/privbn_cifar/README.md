# Private BN on CIFAR-10: ImageNet ResNet-18 teacher, no-update mirror, RSQR student (add-on)

The Merlin main setup of `addons/privbn_lowbit` on a 2-D backbone (METHOD.md §4, §6;
agreed 2026-12-04). Three models, all evaluated at fp, W8A8, W4A4, W2A8 and W2A4 with the
same weight quantizer and the same linear probe. The code reports numbers only.

Files:
- `privbn_cifar.py`: every step (split, train, select, extract, probe, report).
- `submit_cifar.sh`: the run's 5 jobs (student and mirror: train, extract; then probe); prints the sbatch commands, `--submit` queues them.
- `test_privbn_cifar.py`: CPU tests (synthetic images; a full smoke pipeline at 32 px).

Training is the package's `rsqr.fit(bn="private", w_clip="mse", checkpoint="final")`, the
procedure `addons/privbn_lowbit` checks bitwise against its own path. From
`addons/privbn_lowbit` come the no-update mirror (`no_weight_updates`), the draw counter,
the bitwise weight check and the drift measure. Nothing in `rsqr/` or `rsqr_eval/` is
changed.

## Models
- **teacher:** torchvision's ImageNet ResNet-18 (`resnet18-f37072fd.pth`, sha256-checked),
  classifier replaced by the identity, so the feature is the 512-d average pool.
- **student:** a copy fine-tuned with `rsqr.fit`; each of its 20 BatchNorms holds one set of
  running statistics per grid cell, all starting from the published ones.
- **noupdate:** the same training with the optimizer's step removed. The job fails unless
  the weights are bitwise the teacher's (returned network and saved checkpoint).

## Training (as Merlin main, except the budget)
- Grid w 2–8 × a 4–8 (35 cells), one drawn uniformly per optimizer step, no FP cell.
- Loss 1 − cos to the teacher's FP features (cached, bf16). Adam, lr 1e-5, cosine stepped
  per optimizer step to 0 at the end, no warmup. Batch 8, bf16 autocast, seed 20261118,
  final student (no selection).
- **Budget:** `--epochs N`, one epoch = one seeded shuffle of the 45,000 training images
  = 5,625 steps; validation (logging only) once per epoch on the 280 es images (8 per cell).
- Weights symmetric per output channel, MSE clip searched at every step. Activations affine
  per tensor, EMA observers (two-sided p99.9, momentum 0.99) seeded on 256 FP training
  images, one range per layer shared by all cells. Stem `conv1` at 8 bit; BN, pooling in FP.
- Private BN: batch statistics in quantized training passes, the sampled cell's set updated
  with momentum 0.1; FP passes use the published statistics; γ, β shared and frozen.

## Data
| use | images |
|---|---|
| training | 45,000 CIFAR-10 training images (all but val) |
| val | 5,000 training images, 500 per class (`default_rng(20261118)`) |
| ├ calibration | 64 of val |
| ├ clip selection | 256 of val |
| └ es (validation during training) | 280 of val |
| probe fit | all of val |
| probe scoring | the 10,000 test images |

calib, select and es are consecutive slices of one seeded permutation of val. Images are
upsampled 32 → 224 (bilinear, `align_corners=False`, no antialias) and normalised with
ImageNet's mean and std; no augmentation. `split.json` is written once.

## Evaluation
- fp32, TF32 off. Weights: MSE clip per output channel per bit width; stem at 8 bit.
- **teacher** (not in `submit_cifar.sh`; the no-update mirror is the reference and its fp
  features are the teacher's; by hand with `select` and `extract --model teacher`):
  activation ranges calibrated as in Merlin main: histograms on the 64
  calibration images (one per batch) with the cell's quantized weights and FP activations,
  then the clip among p99 / p99.9 / p99.99 with the highest mean raw cosine to the
  teacher's FP features on the 256 selection images.
- **student, noupdate:** their training observers, frozen, the same for every cell
  (`rsqr.quantized`); each cell its private statistics, fp the published ones.
- **Probe:** standardise, multinomial L2 logistic regression (`rsqr_eval.probing.pipeline`,
  class-balanced: a no-op on the balanced val). C from `C_GRID` by mean accuracy over
  stratified 5-fold × 5-repeat CV on val (one fold set, seed 20261118, shared by every model
  and cell; a tie keeps the first C), refit on all of val, top-1 accuracy on test once.

## Steps
From `addons/privbn_cifar` with `PYTHONPATH=.:../privbn_lowbit:../..` and the repo's `.venv`:

```bash
python -m privbn_cifar split   --out <out>                                  # CPU, once
python -m privbn_cifar train   --out <out> --model student|noupdate --epochs N
python -m privbn_cifar select  --out <out>                                  # teacher
python -m privbn_cifar extract --out <out> --model teacher|student|noupdate
python -m privbn_cifar probe   --out <out>                                  # CPU
python -m privbn_cifar report  --out <out>
```

`--smoke` (every step but split): 40 steps per epoch, 8 calibration, 16 selection, 200 val
and 200 test images, 3-fold × 1 probe CV, into `<out>/smoke/`.

Outputs: `<out>/split.json`; `<out>/{student,noupdate}/train/` (`checkpoint_best.pt` with
its observers, `results.json`, `status.json` with `cell_draws` and `s_per_step`,
`private_drift.json`, `teacher_cache.pt`); `<out>/eval/` (`calib/teacher.<cell>.npz`,
`selection.teacher.json`, `features/<model>.{npz,json}`: val rows then test rows,
`probe_results.csv`, `summary.md`).

## Run
```bash
EPOCHS=20 bash addons/privbn_cifar/submit_cifar.sh            # dry run: prints the jobs
EPOCHS=20 bash addons/privbn_cifar/submit_cifar.sh --submit
```
Output `runs/privbn_cifar10_e$EPOCHS/`, logs `logs/privbn_cifar/`. `SMOKE=1` for a
plumbing run; the training time limit is `TRAIN_MIN_PER_EPOCH` (default 45) minutes per
epoch plus an hour until a smoke run has measured s/step.

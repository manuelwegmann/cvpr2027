# RSQR: Random Sampling Quantization Robustness (name is work in progress)

RSQR fine-tunes a copy of a trained network so that its features hold up when the network
is quantized to low bit widths. At every training step it draws a random weight and
activation bit width (a **cell**, e.g. `w4a4`), runs the copy fake-quantized at that cell,
and trains it to match the original network's full-precision features. The result is one
set of weights for a whole range of bit widths, rather than one model per bit width. No
labels are needed.

For networks with BatchNorm, each BatchNorm layer keeps one set of running statistics
per cell (**private BN**). At deployment you pick a cell, and the network runs with that
cell's statistics and with the activation ranges it learned in training. No calibration
data and no post-training range search are needed.

```python
import rsqr

steps = len(train_set) // 8                      # one pass at batch 8
student = rsqr.fit(model, train_set, val_dataset=val_set,
                   bn="private", w_clip="mse", checkpoint="final",
                   lr=1e-5, batch_size=8, max_steps=steps, val_every=-(-steps // 8),
                   output_dir="runs/my_student")

with rsqr.quantized(student, w_bits=4, a_bits=4):
    z = student(x)          # features under W4A4
```

---

## Installation

The package needs Python ≥ 3.12, `torch` and `numpy`.

```bash
git clone <this repository> && cd <repository>
pip install .                 # or: pip install -e .   (editable)
pip install ".[progress]"     # optional: tqdm progress bars
```

`torch` is only given a lower bound (`>=2.13`), so pip leaves an existing (e.g.
CUDA-specific) PyTorch alone. Install your torch build first, then RSQR.

---

## What your model and data must provide

RSQR knows nothing about your model or your data. It needs two things:

1. **A model with one tensor in and a `[B, D]` feature tensor out.** `model(x)` returns the
   representation you want to keep under quantization: not logits, not a dict, not a
   tuple. If your network ends in a classifier head, remove it
   (`model.fc = nn.Identity()`). If it takes several inputs or returns a spatial map, wrap
   it in a module whose `forward` takes one tensor and returns `[B, D]` (e.g. pooled or
   flattened).
2. **A standard PyTorch `Dataset`** whose `dataset[i][0]` is the model input. Anything
   after it (labels, metadata) is ignored. RSQR builds the `DataLoader`s itself; pass
   `collate_fn` if your inputs need custom batching.

The model must be in a deterministic state: active dropout or stochastic depth is refused
(the student would chase a random target). Build the model with those rates at 0.

---

## Usage

### Train a student

The settings below are the ones we use (see [Settings we used](#settings-we-used)):

```python
import rsqr

steps = len(train_set) // 8                      # one pass over the training data

student = rsqr.fit(
    model, train_set,
    val_dataset=val_set,       # held-out inputs; validation is logged, not used to select
    w_bits=(2, 8),             # weight bit widths, sampled uniformly (inclusive)
    a_bits=(4, 8),             # activation bit widths, sampled uniformly (inclusive)
    bn="private",              # one set of BN statistics per cell (no-op without BN)
    w_clip="mse",              # weight range: smallest quantization error, every step
    checkpoint="final",        # keep the student after the last step
    lr=1e-5, batch_size=8,
    max_steps=steps, val_every=-(-steps // 8),   # 8 validation rounds over the run
    exempt=("stem.conv",),     # layers held at 8 bits in every cell (the input layer)
    output_dir="runs/my_student",
)
```

`fit` returns the trained student in memory. Your `model` is not modified. With
`output_dir` it also writes `checkpoint_best.pt` (weights, private statistics, activation
ranges, quantizer settings) and `results.json` (loss curve, activation-range curve,
settings, provenance). The file is called `checkpoint_best.pt` for historical reasons;
with `checkpoint="final"` it holds the final student.

Validation needs **at least one batch per cell**: the 35 cells above at `batch_size=8` need
at least 280 validation inputs. `fit` refuses to start otherwise.

### Run it at a bit width

```python
student.eval()
with torch.no_grad():
    z_fp = student(x)                          # full precision, published BN statistics
    with rsqr.quantized(student, w_bits=2, a_bits=4):
        for x in loader:
            z = student(x)                     # W2A4: this cell's BN statistics and ranges
```

The weight range is searched once when the `with` block is entered, so put the whole loop
inside one block. Any cell of the training grid works. A cell outside it has no BN
statistics and raises (for a model without BatchNorm, any bit width runs).

### Load a saved student

```python
model = build_my_model()                      # the original network, as passed to fit
student = rsqr.load_student(model, "runs/my_student/checkpoint_best.pt")
with rsqr.quantized(student, w_bits=4, a_bits=4):
    z = student(x)
```

---

## What happens during training

1. **Copies.** The teacher is a frozen copy of your model, the student a trainable copy.
   With `bn="private"`, each BatchNorm of the student is replaced by a private BN.
2. **Teacher features, once.** The teacher's full-precision features of every training
   and validation input are computed once and cached. Training runs no teacher forwards.
3. **Activation ranges.** Each quantized layer gets an observer: an exponential moving
   average (momentum 0.99) of the two-sided 99.9th percentile of its input. Observers are
   seeded on 32 full-precision batches before the first step and keep updating during
   training. One range per layer serves every cell.
4. **Each step.** Draw one cell uniformly from the grid. Run the student fake-quantized at
   that cell and minimise `1 − cos(student features, teacher features)`. Optimizer: Adam,
   with the learning rate following a cosine from `lr` to 0 over `max_steps`. No weight
   decay, no gradient clipping. bf16 autocast on CUDA.
5. **Private BN.** In a quantized training pass, each BatchNorm normalises with the
   batch's statistics and updates the running statistics of the drawn cell (the layer's
   momentum, 0.1 by default). All cells start from the published statistics. Full-precision
   passes use the published statistics, unchanged. γ and β are shared and frozen.
6. **End.** With `checkpoint="final"` the student after the last step is returned, with
   the activation ranges its observers held at that point.

### The quantizer

- **What is quantized:** the weights and inputs of every `nn.Linear`, `nn.Conv2d` and
  `nn.Conv3d`. Inside `F.scaled_dot_product_attention`, q, k, v and the attention
  probabilities are quantized too. Normalisation layers, nonlinearities, residual adds and
  pooling stay in full precision.
- **Weights:** symmetric, per output channel, grid `[−(2^(b−1)−1), 2^(b−1)−1]` (2 bits =
  ternary). With `w_clip="mse"`, each channel's range is the one with the smallest squared
  quantization error. It is searched again at every step, without gradient through the
  range.
- **Activations:** affine (with zero-point), one range per layer, from the observers.
- **Rounding:** straight-through estimator; values outside the range get no gradient.
- **Exemptions:** layers matching `exempt` (fnmatch patterns on module names) run at
  `exempt_bits` (default 8) or more in every cell. We exempt the layer that sees the raw
  input.
- **Coverage guard:** a matrix multiply that does not pass through one of the quantized
  sites raises an error instead of silently running in full precision. That covers a direct
  `F.linear`/`F.conv*` call, `nn.Conv1d`, transposed convolutions, `nn.MultiheadAttention`
  and hand-written attention. Replace those with the supported modules, or use a
  library's `F.scaled_dot_product_attention` path.

This is **fake quantization**. Tensors are rounded to the low-bit grid and computed in
floating point. It measures what quantization does to the features, not speed or memory.

---

## Settings we used

Merlin (3-D CT, I3-ResNet, 155 BatchNorms) on its official training split:

| | |
|---|---|
| Cells | w ∈ {2..8} × a ∈ {4..8}, 35 cells, one drawn per step |
| BatchNorm | private, one set per cell |
| Weight clip | MSE, searched every step |
| Optimizer | Adam, lr 1e-5, per-step cosine to 0, no warmup |
| Batch | 8 |
| Budget | one pass over the training data (15,168 scans, 1,896 steps) |
| Validation | 280 held-out scans, every 237 steps, logged only |
| Kept | the final student |
| Exempt | the stem convolution, at 8 bits |
| Deployment | each cell's own BN statistics, the trained activation ranges |

For a model too large for a batch of 8, use `batch_size=1, accum_steps=8`. Note that
`fit` then draws a cell per micro-batch, not per optimizer step.

---

## Practical notes

- **Gradient checkpointing** that recomputes a block after the forward pass has returned
  (e.g. `torch.utils.checkpoint` inside a block) recomputes outside the quantized context,
  i.e. in full precision. Turn it off for training.
- **Memory and speed.** Per step: one student forward and backward. The MSE weight search
  adds about a second per step on an H100 for Merlin. Teacher features are cached, so the
  teacher costs one pass over the data in total. For large inputs, `num_workers`,
  `prefetch_factor` and `pin_memory` set loader throughput and host RAM; none of them
  changes results.
- **Teacher cache on disk.** `teacher_cache_path=` saves the cached teacher features and
  reuses them in a later run with the same teacher, inputs, seed and precision. Pass
  `teacher_cache_key=` with something that identifies the teacher and the input list. A
  cache whose key does not match is refused.
- **Reproducibility.** `seed` fixes the data split, data order and torch's RNG. The
  per-step cell draw uses Python's unseeded `random`, so two runs see different cell
  sequences.
- **Divergence guards.** Training stops with an error on a non-finite loss, or when the
  activation ranges grow more than 100× from their seeded values. The cosine loss cannot
  see such growth, because it ignores feature scale.
- **Frozen BN.** `bn="frozen"` keeps every BatchNorm at its published statistics. On
  Merlin that let activations grow without bound at low bit widths. Use `bn="private"` for
  BatchNorm networks.

---

## API

```python
rsqr.fit(model, dataset, *,
    w_bits=(2, 8), a_bits=(4, 8),          # inclusive bit-width ranges
    bn="frozen",                           # "private" | "frozen"
    w_clip="minmax",                       # "mse" | "minmax"
    checkpoint="best",                     # "final" | "best"
    lr=1e-4, batch_size=16, accum_steps=1,
    max_steps=None, val_every=None,        # fixed budget in optimizer steps (step mode)
    epochs=15, early_stopping=True,        # epoch mode, when max_steps is not given
    val_window=3, patience=10,             # checkpoint="best": moving-average selection
    n_train=-1, val_frac=0.1, val_dataset=None,
    exempt=(), exempt_bits=8,
    collate_fn=None, output_dir=None, device=None, seed=42,
    teacher_cache_path=None, teacher_cache_key=None,
    num_workers=4, prefetch_factor=2, pin_memory=True, loader_timeout=600.0,
) -> nn.Module

rsqr.quantized(student, w_bits, a_bits)     # context manager: run student at that cell
rsqr.load_student(model, path)              # rebuild a saved student on a copy of model
```

The defaults are the package's original settings and differ from the ones we use. Pass
`bn`, `w_clip`, `checkpoint`, `lr`, `batch_size` and the step budget as in
[Usage](#usage). Details:

- `val_dataset` validates on an explicit set and trains on all of `dataset`. Without it, a
  seeded `val_frac` of `dataset` is held out. Validation runs every cell in a fixed order,
  so its loss is comparable across rounds.
- `checkpoint="best"` returns the middle round of the best `val_window`-round moving
  average of validation loss. With `early_stopping` it stops after `patience` windows
  without improvement. `checkpoint="final"` disables both.
- `max_steps` and `val_every` go together: train `max_steps` optimizer steps in rounds of
  `val_every`, validating after each. Passes over the data run back to back, each a fresh
  seeded shuffle. Without them, `fit` runs in epochs with a per-epoch cosine.
- `device` defaults to CUDA, then Apple MPS, then CPU. bf16 autocast is used on CUDA only.

The lower-level quantizer is also exported. `rsqr.quantized_forward`, `rsqr.QuantSpec` and
`rsqr.calibrate` run any model under post-training quantization with ranges calibrated
from histograms. We use them for the post-training-quantization baselines. Their
docstrings describe the options.

---

## Limitations

- One tensor in, `[B, D]` features out (see above). Task losses are not supported:
  RSQR preserves a representation, it does not train for a downstream objective.
- Quantized layer types: Linear, Conv2d, Conv3d and SDPA attention. Others raise (see the
  coverage guard).
- Fake quantization only. No integer kernels, no speed-up.

---

## Repository layout

| Path | What |
|---|---|
| `rsqr/` | The package: `fit` (training), `private_bn`, `deploy` (`quantized`, `load_student`), `ptq` (fake quantization, calibration, observers, coverage guard). |
| `rsqr_eval/` | Evaluation harness for our experiments: CT data layer, splits, feature extraction, linear probes, descriptive analysis (`marginals`, `subspace`, `spectrum`, `decomp`). |
| `addons/privbn_lowbit/` | Our experiments: Merlin and Pillar-0 students against the published backbones, every run listed in its README. |
| `addons/privbn_cifar/` | The Merlin main setup on ImageNet ResNet-18 / CIFAR-10: teacher, no-update mirror and private-BN student. |
| `addons/backbone_compare/` | Released CT encoders at full precision and under post-training quantization; model builders used by `privbn_lowbit`. |
| `scripts/` | `setup_env.sh` (pinned environment), `gpu_smoke.py` (quantizer checks on a GPU). |
| `tests/` | CPU tests of `rsqr` and `rsqr_eval`. |

### Reproducing our experiments

```bash
bash scripts/setup_env.sh          # builds .venv from requirements.txt (Python 3.12), runs fast tests
python -m rsqr_eval.check_data     # verifies the input data (layout: data/README.md)
```

The experiments, their commands and outputs are in `addons/privbn_lowbit/README.md`. The
job scripts are written for a Slurm cluster (`rsqr_eval/_slurm.py` holds the profiles).

Tests (CPU):

```bash
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider
(cd addons/privbn_lowbit && PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
  ../../.venv/bin/python -m pytest -q -p no:cacheprovider)
(cd addons/privbn_cifar && PYTHONPATH=.:../privbn_lowbit:../.. \
  ../../.venv/bin/python -m pytest -q -p no:cacheprovider)
```

**Loss decomposition.** `rsqr_eval.decomp` splits the training loss along the teacher's
principal components (mean offset, spectrum mismatch, PC misalignment) at log-spaced steps
of a run. It attaches to `rsqr.fit` through the private `_probe` hook; see its module
docstring.

**Energy.** The `carbontracker` CLI in `.venv` wraps a command, measures the GPU through
NVML, models the CPU, and passes the exit code through:
`carbontracker --country DK --log-dir logs/carbon/<run>/<job> python -u -m privbn_lowbit train ...`,
then `carbontracker report logs/carbon/<run>`.

---

## License

MIT, see `LICENSE`.

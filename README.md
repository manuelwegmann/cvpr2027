# RSQR — Random Sampling Quantization Robustness

RSQR makes a trained PyTorch model **robust to low-bit quantization** by fine-tuning
a copy of it to reproduce the original model's feature representation under *randomly
sampled* weight/activation bit-widths. You hand it a model and a dataset; it hands
back a quantization-robust version of that model. No probes, no eval harness, no
per-architecture plumbing — one function call.

This is the packaged, standalone form of the QIT (Quantization-Invariant Training)
regime. It is intentionally minimal: a few hyperparameters, everything else hardcoded
to sensible defaults.

---

## Installation

Pure-Python package; the only hard dependencies are `torch` and `numpy`.

**From a local copy** (no internet needed — copy the `rsqr/` folder over, then):
```bash
pip install /path/to/rsqr        # or, from inside the folder: pip install .
pip install -e /path/to/rsqr     # editable, for development
```

**Optional extras:**
```bash
pip install "rsqr[progress]"   # tqdm progress bars
pip install "rsqr[eval]"       # the evaluation harness rsqr_eval (see below)
```

`torch` is only given a lower bound (`>=2.13`), so pip won't disturb an existing
(e.g. CUDA-specific, cluster-provided) PyTorch. On such machines, install your torch build
first, then RSQR.

**Reproducing the experiments.** The repository also holds the evaluation harness
(`rsqr_eval`) and the experiments (`addons/`; see "Repository layout" below). Their
environment is pinned: `bash scripts/setup_env.sh` builds `.venv` from `requirements.txt`
(Python 3.12) and runs the fast tests. The input data and its layout are described in
`data/README.md`; `python -m rsqr_eval.check_data` verifies it. `METHOD.md` describes the
method.

---

## The contract (read this first)

RSQR knows nothing about your model or your data. It only requires that you arrange
two things:

1. **A model that outputs a feature representation.**
   `model(x)` must return a `[B, D]` feature tensor (not logits, not a dict) — the
   representation you want to preserve under quantization. If your architecture ends
   in a classifier head, strip it (e.g. `model.fc = nn.Identity()`) before passing it in.

2. **A standard PyTorch `Dataset`.**
   `dataset[i]` returns a tuple whose **first element is the model input**
   (`dataset[i][0]` is fed to the model). Anything after that — labels, metadata — is
   ignored. RSQR builds the `DataLoader` itself.

If your model already trains on your dataset, you already satisfy both. That's the
whole point: RSQR never branches on model or dataset type, so it works with any of
them.

---

## Quickstart

```python
import rsqr

# your already-trained model, ending in a feature representation
model = build_my_model()          # model(x) -> [B, D]
dataset = MyDataset(...)          # dataset[i] -> (input_tensor, ...)

student = rsqr.fit(
    model,
    dataset,
    w_bits=(2, 8),                # sample weight bit-widths in this inclusive range
    a_bits=(4, 8),                # sample activation bit-widths in this inclusive range
    epochs=15,
)

# `student` now matches `model`'s features across the whole bit-width grid.
# Validation needs one batch per (w, a) cell: the 35 cells above at batch_size=16 and
# val_frac=0.1 need at least 5441 samples; `fit` refuses to start otherwise (see below).
# `model` itself is untouched.
```

That's the frictionless path. It writes nothing to disk and returns the robust model
in memory.

---

## API

```python
rsqr.fit(
    model,                # nn.Module; model(x) -> [B, D] feature tensor
    dataset,              # torch Dataset; dataset[i][0] is the model input
    *,
    w_bits=(2, 8),        # inclusive weight bit-width range to sample over
    a_bits=(4, 8),        # inclusive activation bit-width range to sample over
    epochs=15,
    lr=1e-4,
    batch_size=16,
    n_train=-1,           # cap on samples used for QIT (-1 = all)
    val_frac=0.1,         # fraction held out for the early-stopping signal
    collate_fn=None,      # optional; only for datasets needing custom batching
    output_dir=None,      # if set, save best checkpoint + loss curve here
    device=None,          # defaults to CUDA, then Apple-Silicon MPS, else CPU
    early_stopping=True,  # False runs the full `epochs` budget
    val_window=3,         # epochs in the moving average of val loss
    patience=10,          # windows without a new best before stopping
) -> nn.Module           # the trained student
```

### Exposed knobs (the "adjust very little")
`w_bits`, `a_bits`, `epochs`, `lr`, `batch_size`, `n_train`, `val_frac`, `output_dir`,
`early_stopping`, `val_window`, `patience`.

### Hardcoded (not exposed, by design)
| Choice | Value | Why fixed |
|---|---|---|
| Loss | cosine feature-matching (`1 - cos(z_student_q, z_teacher)`) | validated best across vision/CT |
| Bit sampling | i.i.d. uniform over the full `(w,a)` grid, one draw per micro-batch | same expected objective as any balanced scheme; the simplest to state |
| Optimizer | Adam | |
| LR schedule | cosine anneal to 0 over `epochs` | |
| Weight granularity | per output channel, symmetric, grid `[-qmax, qmax]` | |
| Mixed precision | on when CUDA is available (bf16) | |
| Checkpoint selection | middle epoch of the best `val_window`-epoch moving average of val loss | see below |

The experimental levers from the research scripts (`fp_loss_weight`, `reg_weight`,
`weight_only_epochs`, `weight_granularity`) are deliberately **not** in the surface —
they were toggles for investigation, not knobs you'd set casually.

---

## How it works

1. **Copy, don't mutate.** `teacher = frozen deepcopy(model)`, `student = deepcopy(model)`.
   Your original `model` object is never modified.
2. **Cache teacher features once.** RSQR takes the first `n_train` samples, iterates
   them in fixed order, and caches the teacher's `[N, D]` features in memory. No teacher
   forward passes happen during training.
3. **Train the student.** Each step samples a `(w_bits, a_bits)` pair, runs a
   fake-quantized forward pass (STE — straight-through estimator on weights and
   activations), and minimizes the cosine distance between the student's quantized
   features and the cached teacher features.
4. **Early-stop on a stable signal**, return the best student (see below).

Fake quantization is applied by temporarily patching the `forward` of every
`nn.Linear`, `nn.Conv2d`, and `nn.Conv3d` inside the student, and the function
`F.scaled_dot_product_attention` (q, k, v and the attention probabilities are quantized
too). Norm layers, nonlinearities and residual adds are left in full precision (standard
QAT practice). A matmul computed any other way — a direct `F.linear` call,
`nn.MultiheadAttention`, a hand-written attention — is refused with an error at the first
quantized forward rather than silently left in full precision.

---

## Train / val split (label-free)

QIT's loss is pure feature-matching, so the split needs **no labels** — it's just a
partition of input samples used to get a trustworthy stopping signal.

- After capping to `n_train`, RSQR does a **random 90/10 split with a fixed seed** into
  QIT-train / QIT-val. Pass `val_dataset=` instead to validate on an explicit set and
  train on every sampled item (e.g. a fixed subset of Merlin's official val).
- Teacher features are cached **once for the whole subset** (train + val), then indexed
  into — val costs no extra teacher forwards.
- **Train** samples bit-widths randomly each step (noisy, expected).
  **Val** deterministically cycles through *every* `(w,a)` config in fixed order, so the
  val loss is stable and reproducible rather than jittering on random bit draws. This is
  what makes early stopping reliable.
- The val set needs at least one batch per `(w,a)` config, or some configs would never
  be validated; `fit` refuses to start otherwise.
- Early stopping tracks a moving average of val loss over `val_window` epochs (default 3)
  and keeps the middle epoch of the best window; it halts after `patience` (default 10)
  windows without improvement. You get "stops itself when it's done" instead of guessing
  an epoch count.
- **Step mode** (`max_steps=`, `val_every=`): train a fixed number of optimizer steps in
  rounds of `val_every`, validating after each round, with the cosine LR stepped after
  every optimizer step over `max_steps`. Training crosses passes over the data without a
  break (each pass a seeded shuffle); `val_window` and `patience` then count rounds.
- `fit` refuses a model with an active dropout or stochastic-depth layer: the student
  would be matching the teacher through a random function.

---

## BatchNorm handling (automatic)

QIT interleaves full-precision and quantized forward passes, which corrupts BatchNorm
running statistics on CNNs. RSQR **auto-detects BatchNorm and freezes it during
training** (eval mode, no grad on scale/bias) so the stats are never corrupted and no
post-hoc recalibration is needed. Models that use LayerNorm (ViT, most transformers,
the CT encoders) have no BN, so this is a silent no-op for them. You don't configure
anything.

For low bit widths on a BatchNorm backbone, `addons/privbn_lowbit` replaces each BatchNorm
with a private one holding a set of statistics per bit-width cell (see its README and
`METHOD.md`, section 4).

---

## Output

- Always returns the trained `student` in memory.
- If `output_dir` is given, RSQR also writes the best checkpoint (`checkpoint_best.pt`)
  and a small `results.json` with the loss curve. The checkpoint also holds the
  observers' activation ranges of the selected epoch. If not, it writes nothing.

---

## Requirements & standalone-ness

RSQR is fully self-contained: it vendors its own copy of the fake-quantization core and
imports nothing from any surrounding project. Dependencies are just `torch` (and `numpy`
for the split RNG). Drop the `rsqr/` directory into any project, or `pip install -e` it.

---

## Non-goals / limitations

- **No evaluation pipeline in the package.** `rsqr` produces a robust model; measuring
  it (probes, accuracy, AUROC) is the separate harness `rsqr_eval`, which the package
  never imports. This keeps the tool a single-purpose button.
- **Single-input models.** The contract assumes `model(dataset[i][0])`. Multi-input
  models (e.g. transformers needing `input_ids` + `attention_mask`) are out of scope for
  now — supporting them would reintroduce a `forward_fn` adapter we intentionally cut.
- **Feature-matching only.** RSQR preserves a representation; it does not do end-to-end
  task-loss QAT. If you want task-supervised quantization, that's a different regime.
```

---

## Repository layout

| Path | What |
|---|---|
| `rsqr/` | The package: `fit` (training), `ptq` (fake quantization, calibration, observers, coverage guard). |
| `rsqr_eval/` | Evaluation harness: data layer (`data/`, `splits`, `labels`, `check_data`), the Pillar-0 adapter (`models/`), `extract` (PTQ policy search and the feature grid), `merge_features`, the probe (`probing`), descriptive analysis (`marginals`, `subspace`, `spectrum`, `decomp`), `verify_quant`, `preproc_view`, `_slurm` (cluster profiles). |
| `addons/privbn_lowbit/` | Private-BN students against the published teacher, Merlin and Pillar-0. The current experiments; its README lists every run. |
| `addons/backbone_compare/` | Released CT encoders at full precision and random init, and Pillar-0 / Merlin under PTQ. Also provides the model builders `privbn_lowbit` uses. |
| `scripts/` | `setup_env.sh` (builds `.venv`), `gpu_smoke.py` (quantizer checks on a real backbone on a GPU). |
| `tests/` | CPU tests of `rsqr` and `rsqr_eval`. |

Tests (CPU; the add-on tests need their `PYTHONPATH`, see their READMEs):

```bash
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider -rfEs
```

---

## Tracking the loss decomposition

`rsqr_eval.decomp` splits the training loss along the teacher's principal components
(mean offset, spectrum mismatch, PC misalignment) at log-spaced steps of a run. Attach it to
`rsqr.fit` through the `_probe` hook; it writes `<out>/decomp.npz`:

```python
from rsqr_eval import decomp
probe = decomp.Probe(f"{out}/decomp.npz", cells=("fp", "w8a8", "w4a4", "w2a4"), n_points=25)
student = rsqr.fit(model, dataset, ..., output_dir=out, _probe=probe)
```

Figures and a CSV afterwards: `python -m rsqr_eval.decomp --npz <out>/decomp.npz --out <out>/decomp`.
The module docstring explains the terms and their caveats.

---

## Measuring energy (carbontracker)

The `carbontracker` CLI in `.venv` wraps a command, measures the GPU through NVML and models
the CPU, and passes the command's exit code through, so `afterok` job chains are unchanged.
It watches the process from outside and changes no result.

```bash
.venv/bin/carbontracker check                       # what would be measured, and what not
carbontracker --country DK --log-dir logs/carbon/<run>/<job> python -u -m privbn_lowbit train ...
.venv/bin/carbontracker report logs/carbon/<run>    # sum the runs under a folder (--csv: one row per run)
```

In an `sbatch --wrap` body, put the prefix in front of the Python command. A toggle that
keeps it optional in a submit script:

```bash
CARBON=${CARBON:-1}                      # CARBON=0: run without it
CARBON_DIR=${CARBON_DIR:-$R/logs/carbon}
ct() {   # ct <run>/<job>  ->  the command prefix (empty with CARBON=0)
  [ "$CARBON" = 1 ] && printf 'carbontracker --country DK --log-dir %s/%s ' "$CARBON_DIR" "$1"
  return 0
}
# usage in a job body: "$(ct r1/train)python -u -m privbn_lowbit train --out $OUT ..."
```

`--country DK` uses Denmark's average grid intensity; `carbontracker --help` lists the
other location, power and output options.

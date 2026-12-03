# Private BN: published backbone vs RSQR student, down to W2A4 (add-on)

Compares a published backbone (the teacher) with an RSQR student that keeps one set of
BatchNorm statistics per bit-width cell ("private BN", as switchable BN in SP-Nets and
Any-Precision DNNs). Both are evaluated with the same quantizer, calibration and linear
probe at fp and at a set of (w, a) cells. Backbones: Merlin (private BN) and Pillar-0 (BN
frozen at the published statistics). The code reports numbers only.

Files:
- `privbn_lowbit.py`: every step (scans, train, bnstats, select, extract, probe, report).
- `private_bn.py`: the Merlin helpers, and `PrivateBN`, `add_private_bn`, `Cell` re-exported
  from the package (`rsqr.private_bn`). The package runs the same procedure without this
  add-on (`rsqr.fit(bn="private", w_clip="mse", checkpoint="final")`, `rsqr.quantized`);
  `test_package_*` check that it trains the bitwise-same student and gives the bitwise-same
  features as the add-on's path.
- `export_features.py`: writes features in the format `rsqr_eval`'s analysis stages read.
- `plot_noupdate.py`, `plot_obs_ranges.py`: figures from probe results.
- `submit*.sh`: one script per run (see Runs). Each prints its sbatch commands; `--submit`
  queues them.
- `test_privbn_lowbit.py`, `test_private_bn.py`, `test_export_features.py`: CPU tests.

Builds on `addons/backbone_compare` (`bbc`: model builders, scan lists, PTQ helpers).
Nothing in `rsqr/` or `rsqr_eval/` is changed; the add-on patches `rsqr.fit` in its own
processes only (see the module docstring).

## Models
- **Teacher:** the backbone as released. Merlin: stanfordmimi/Merlin @ 66dd075 (CLIP
  checkpoint), Merlin's own preprocessing, the 2048-d average pool as feature.
- **Student:** a copy of the teacher, fine-tuned with `rsqr.fit`. Merlin: each of its 155
  BatchNorms holds one set of running statistics per training cell, all starting from the
  published ones. Pillar-0: its 8 BatchNorms (all in the stem) stay frozen at the
  published statistics (at batch 1 the batch statistics would be one scan's).

## Training (`rsqr.fit`, with the add-on's patch)
- **Cells:** `--setup main`: w ∈ {2..8} × a ∈ {4..8}, 35 cells, one drawn uniformly per
  optimizer step, no FP cell. `--setup main3` (Merlin): the same grid for 3 passes over
  official train. `--setup a2` (Merlin): w ∈ {2..8} × a ∈ {2..8}, 49 cells, 3 passes;
  `--setup a2_1pass`: the same for 1 pass.
- **Loss:** 1 − cosine to the teacher's FP features (cached, bf16).
- **Optimizer:** Adam (torch defaults), lr 1e-5, per-step cosine to 0, no warmup. 8 scans
  per optimizer step, one pass over official train (1,896 steps; main3 and a2: 3 passes,
  5,688 steps, each pass a fresh seeded shuffle). No gradient clipping, bf16 autocast. The
  final step is the evaluated student (no early stopping). Seed 20261118.
- **Weights:** symmetric per output channel, restricted grid (2 bit = ternary), MSE clip
  searched again at every step without gradient through the clip (minmax would round
  most of Merlin's weights to 0 at 2 bits).
- **Activations:** affine per tensor, ranges from EMA observers (two-sided 99.9th
  percentile, momentum 0.99), one range per layer shared by all cells, seeded on 256 FP
  scans.
- **Stem** at 8 bit (Merlin `i3.conv1`; Pillar-0 the stem conv and the positional-embedding
  MLPs). BN and pooling run in FP.
- **Private BN:** in a quantized training pass, the BN normalises with the batch's
  statistics (with gradient) and updates the sampled cell's running statistics (momentum
  0.1). FP passes use the published statistics. γ and β are shared and frozen.
- Merlin's in-block gradient checkpointing is off (its recompute would run outside the
  quantized context, in FP).
- **Pillar-0:** batch 1 with 8 micro-batches accumulated per optimizer step (one scan is
  11 × 384³ fp32, 2.5 GB). One cell is held for all 8 micro-batches of a step; the MSE
  weight range is cached while the weights are unchanged (bitwise the same student).

Training variants (each in its own output folder, evaluated as that folder's `student`):
- `train --train-cell W A`: every step at one cell instead of sampling the grid. The other
  cells' private statistics stay at the published ones.
- `train --no-weight-updates`: the training run with the optimizer's step removed. Loss
  and gradients are computed and discarded; private statistics and activation ranges form
  as in training, on the teacher's weights. The job fails if any weight changed (checked
  bitwise on the returned network and the saved checkpoint).

## Scans and conditions (official split)
| use | scans |
|---|---|
| training | official train, 15,175 (15,168 used: 1,896 steps × 8) |
| validation during training (logs only) | `es`: 280 official-val scans, one batch per cell (a2, a2_1pass: 392) |
| calibration | the 64 official-val scans of `bbc.quant` |
| clip selection | `select`: 256 further official-val scans |
| probe fit | all official val, 5,018 |
| probe scoring | official test, 5,082 |

`es` and `select` are drawn from val minus calibration with `numpy default_rng(20261118)`.
Conditions are admitted with ≥ 50 positives and ≥ 50 negatives on val and on test (-1
masked): 21 conditions. `scans.json` and `conditions.json` are written once by the `scans`
step and never overwritten. Pillar-0, main3, a2 and a2_1pass runs use Merlin's lists (`scans
--same-as` checks they are identical; the a2 runs' `es` extends Merlin's).

## Evaluation (the same procedure for both models)
- fp32 throughout, no autocast, TF32 off.
- **Weights:** MSE clip per output channel, searched per bit width; stem at 8 bit.
- **Activation ranges**, two options (`extract --ranges`):
  - `calibrated` (default): histograms on the 64 calibration scans, recorded with the
    cell's quantized weights, FP activations and the cell's BN statistics; then the clip
    (two-sided 99, 99.9 or 99.99 percentile) with the highest mean cosine to the teacher's
    FP features on the 256 selection scans (`select`).
  - `observers` (student only): the checkpoint's training observers, frozen, the same for
    every cell. No calibration data and no `select`.
- **BN statistics:** each cell its own private set; fp the published statistics.
  `--bn-from DST=SRC` (student) evaluates cell DST with cell SRC's set, or with DST's own
  set estimated after training (`SRC = estimated`, from `bnstats`). Copied in memory; the
  checkpoint is not changed. The mapping and the estimate file's sha256 are recorded, and
  `extract` refuses a mapping that differs from `select`'s.
- **bnstats:** estimates a cell's private statistics after training the way training sets
  them: from the published statistics, 54 momentum-0.1 updates (training steps / grid
  cells) of 8 seeded training scans in training mode, with the training quantizer and the
  checkpoint's observers frozen, bf16, no optimizer step. Writes `train/bnstats.pt` and
  `.json` (per cell and stage, the distance to the trained and to the published
  statistics).
- **Probe:** standardise, balanced L2 logistic regression. C by stratified 5-fold ×
  5-repeat CV on val, refit on all of val, scored once on test. Folds are seeded per
  condition (`20261118 + 1000 × condition index`) and shared by every (model, cell).

## Steps
From `addons/privbn_lowbit`, with
`PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../..` and the repo's
`.venv`. `--backbone merlin|pillar0` and `--setup main|main3|a2|a2_1pass` must be the same
on every step of a run.

```bash
python -m privbn_lowbit scans   --out <out> [--same-as <other>/scans.json]   # CPU, once
python -m privbn_lowbit train   --out <out> [--train-cell W A] [--no-weight-updates]
python -m privbn_lowbit bnstats --out <out> [--cells w8a8 ...]
python -m privbn_lowbit select  --out <out> --model teacher|student [--bn-from DST=SRC ...]
python -m privbn_lowbit extract --out <out> --model teacher|student [--ranges observers] [--bn-from ...]
python -m privbn_lowbit probe   --out <out> [--compare LABEL=probe_results.csv ...]  # CPU
python -m privbn_lowbit report  --out <out>                                          # summary.md
```

`--eval-dir NAME` (select, extract, probe, report) writes the evaluation into `<out>/NAME/`
instead of `<out>/eval_qw/`. `--smoke` (every step but scans) runs a few steps and scans
into `<out>/smoke/`.

Outputs:
- `<out>/scans.json`, `<out>/conditions.json`.
- `<out>/train/`: `checkpoint_best.pt` (the final student, with its observers),
  `results.json`, `status.json` (with `cell_draws`: optimizer steps per grid cell, i.e.
  updates of each cell's private statistics; `report` lists them per evaluation cell with
  the share of the published statistics left, (1 − 0.1)^draws), `private_drift.json`, `teacher_cache.pt`, and
  `bnstats.{pt,json}` if estimated.
- `<out>/<eval-dir>/`: `calib/<model>.<cell>.npz`, `selection.<model>.json`,
  `features/<model>.npz` (val then test, one matrix per cell) with a `.json` provenance,
  `probe_results.csv` (one row per model, cell and condition) and `summary.md`.

## Runs
Each script checks that its inputs exist and refuses to overwrite outputs. Logs go to
`logs/privbn_lowbit/` (Pillar-0: `logs/lowbit_pillar0/`).

| script | what | output |
|---|---|---|
| `submit.sh` | Merlin teacher and sampled student: train, select and extract per model, probe. `EVAL_ONLY=1` reuses `train/`; `SMOKE=1` for plumbing | `runs/privbn_lowbit/eval_qw/` |
| `submit_pillar0.sh` | the same on Pillar-0 | `runs/lowbit_pillar0/eval_qw/` |
| `submit_a2.sh` | Merlin student over w 2-8 × a 2-8, 3 passes, evaluated with its training ranges at 8 cells; the teacher calibrated | `runs/privbn_lowbit_a2/eval_qw/` |
| `submit_a2_1pass.sh` | the same for 1 pass (main's budget) | `runs/privbn_lowbit_a2_1pass/eval_qw/` |
| `submit_a2_1pass_noupdate.sh` | the teacher run through the a2_1pass training without weight updates, evaluated with its training ranges (fp + 8 cells); `report --compare a2_1pass=...` in its folder sets the a2_1pass student against it | `runs/privbn_lowbit_a2_1pass_noupdate/eval_qw_obs_ranges/` |
| `submit_main3.sh` | the sampled student of `submit.sh` for 3 passes (the a2 budget), evaluated with its training ranges; the teacher's cache and evaluation copied from the main run | `runs/privbn_lowbit_main3/eval_qw/` |
| `submit_teacher_noupdate.sh` | the teacher run through training without weight updates, evaluated with its training ranges | `runs/privbn_lowbit_teacher_noupdate/eval_qw_obs_ranges/` |
| `submit_observer_ranges.sh` | the sampled and the fixed student evaluated with their training ranges | `runs/privbn_lowbit/eval_qw_obs_ranges/`, `runs/privbn_lowbit_fixed_w2a4/eval_qw_obs_ranges_estimated_bn/` |
| `submit_fixed.sh` | Merlin student trained at W2A4 on every step (`--train-cell 2 4`) | `runs/privbn_lowbit_fixed_w2a4/eval_qw/` |
| `submit_fixed_w2a8bn.sh` | the fixed student with W2A8 evaluated on W2A4's statistics (`--bn-from w2a8=w2a4`) | `runs/privbn_lowbit_fixed_w2a4/eval_qw_w2a8_from_w2a4/` |
| `submit_estimated_bn.sh` | `bnstats` on both students, then the fixed student evaluated with estimated statistics at its untrained cells | `runs/privbn_lowbit_fixed_w2a4/eval_qw_estimated_bn/` |

Before a new run folder: the `scans` step (`submit.sh`, `submit_pillar0.sh`, `submit_a2.sh`,
`submit_a2_1pass.sh`, `submit_main3.sh`; the commands for the last three are in their
headers), or copies of the main run's shared
inputs. The teacher's evaluation does not depend on the student, and the teacher cache's
key covers the teacher, scans, seed and precision but not the bit widths, so runs that
reuse the main run's teacher copy these files (as `submit_fixed.sh` expects):

```bash
S=runs/privbn_lowbit D=runs/<new run>
mkdir -p $D/train $D/eval_qw/calib $D/eval_qw/features
cp -p $S/scans.json $S/conditions.json $D/
cp -p $S/train/teacher_cache.pt $S/train/teacher_cache.pt.key $D/train/
cp -p $S/eval_qw/selection.teacher.json $D/eval_qw/
cp -p $S/eval_qw/calib/teacher.*.npz $D/eval_qw/calib/
cp -p $S/eval_qw/features/teacher.npz $S/eval_qw/features/teacher.json $D/eval_qw/features/
```

For an evaluation into another `--eval-dir`, copy the same teacher files from the source
evaluation folder into the new one (for `--ranges observers` runs, `selection.teacher.json`
and `features/teacher.{npz,json}` from `eval_qw_obs_ranges/`). Each script lists the files
it needs in its input check.

Resources: loading a Merlin scan is CPU-bound (~4.2 s single-threaded), so training gets 48
loader workers on 56 CPUs; the GPU part of a step is ~1.6 s with the MSE clip. Pillar-0
scans need ~73 s each for histograms and ~1.6 s per fp32 forward; the time limits in
`submit_pillar0.sh` are sized for that. `TRAIN_CPUS`, `TRAIN_WORKERS`, `TRAIN_MEM` override
the training resources.

## Analysis and figures
`export_features.py` writes features from several runs into one stamped `features.npz`
for `rsqr_eval.marginals` and `rsqr_eval.subspace` (`--rows test` or `val`; with
`--conditions` it also carries the admitted labels; the docstring has the full format).
From `rsqr_gefion/`, the no-update comparison:

```bash
M="--model teacher=runs/privbn_lowbit/eval_qw_obs_ranges/features/teacher.npz
   --model sampled=runs/privbn_lowbit/eval_qw_obs_ranges/features/student.npz
   --model noupdate=runs/privbn_lowbit_teacher_noupdate/eval_qw_obs_ranges/features/student.npz
   --scans runs/privbn_lowbit/scans.json"
# per-dimension marginals (test rows)
O=runs/privbn_lowbit_teacher_noupdate/marginals
PYTHONPATH=. .venv/bin/python addons/privbn_lowbit/export_features.py $M --rows test --out $O/features.npz
PYTHONPATH=. .venv/bin/python -m rsqr_eval.marginals --features $O/features.npz --out $O/report \
  --reference teacher:fp --models sampled noupdate --no-fp \
  --name "sampled=RSQR student" "noupdate=no-update teacher" --configs all --label Merlin --no-consistency
# label subspace (probe fit on val rows, scored on test rows)
O=runs/privbn_lowbit_teacher_noupdate/subspace
for r in test val; do
  PYTHONPATH=. .venv/bin/python addons/privbn_lowbit/export_features.py $M \
    --conditions runs/privbn_lowbit/conditions.json --rows $r --out $O/features_$r.npz
done
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m rsqr_eval.subspace \
  --features $O/features_test.npz --fit-features $O/features_val.npz \
  --conditions runs/privbn_lowbit/conditions.json --out $O/report \
  --reference teacher:fp --models sampled noupdate --seed 20261118 --n-jobs 8 \
  --name "sampled=RSQR student" "noupdate=no-update teacher" --label Merlin
```

Figures (`PYTHONPATH=addons/privbn_lowbit:addons/backbone_compare:addons/backbone_compare/.pylib:.`;
each docstring names its inputs and output):
- `plot_noupdate.py`: sampled student vs the teacher run without weight updates.
- `plot_obs_ranges.py`: published teacher vs the sampled and the fixed student, both with
  their training ranges.

## Tests
CPU, from `addons/privbn_lowbit` (the Pillar-0 and Merlin build tests need the checkpoints):

```bash
PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
  ../../.venv/bin/python -m pytest test_privbn_lowbit.py test_private_bn.py test_export_features.py -q -p no:cacheprovider
```

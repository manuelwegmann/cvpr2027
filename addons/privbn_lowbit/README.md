# Published Merlin vs an RSQR student with private BN, down to W2A4 (add-on)

**What we compare.** Published Merlin (the teacher) and an RSQR student with one set of
BatchNorm statistics per precision, at fp, W8A8, W4A4, W2A8 and W2A4. Calibration and
probing are the same for both. We report the numbers only, with no decision rules.

This is an add-on. It is not part of METHOD.md or PROTOCOL.md, and nothing in `rsqr/` or
`rsqr_eval/` changes. It builds on `addons/bn_pilot` (private BN) and
`addons/backbone_compare/bbc/quant.py` (PTQ and probe). The design was agreed on
2026-11-18.

## Models
- **Teacher:** Merlin as released (stanfordmimi/Merlin @ 66dd075, CLIP checkpoint), with
  Merlin's own preprocessing. Feature: the 2048-d average pool.
- **Student:** a copy of the teacher, fine-tuned with RSQR. Each of its 155 BatchNorms holds
  one set of running statistics per training cell (35 sets), all starting from the
  published ones.

## Scans (official split; counts in the project's index)
| use | scans |
|---|---|
| training | official train, 15,175. 1,896 steps × 8 = 15,168, each seen once |
| validation during training (logs only) | 280 official-val scans (`es`), one batch per cell |
| calibration | the 64 official-val scans of `bbc.quant` |
| clip selection | 256 official-val scans (`select`), apart from the two sets above |
| probe fit | all official val, 5,018 |
| probe scoring | official test, 5,082 |

**Conditions:** admitted with ≥ 50 positives and ≥ 50 negatives on val **and** on test,
with -1 masked. That gives 21 conditions. The backbone comparison's
biliary_ductal_dilation (33 val positives) and hepatomegaly (44) drop out.

## Training the student (`rsqr.fit`, with the add-on's patch)
- **Cells:** w ∈ {2..8} × a ∈ {4..8}, 35 cells, one drawn uniformly per batch. No FP cell.
- **Loss:** 1 − cosine to the teacher's FP features (cached, bf16).
- **Optimizer:** Adam (torch defaults), lr 1e-5, per-step cosine to 0, no warmup. Batch 8,
  1,896 steps, no gradient clipping. bf16 autocast.
- **Weights:** symmetric per output channel, restricted grid (2-bit = ternary). **The MSE
  clip is searched again at every step**, without gradient through the clip. This is the
  add-on's patch of `rsqr.fit._quant_ctx`; minmax would round 98 % of Merlin's weights to
  0 at 2 bits.
- **Activations:** affine per tensor, ranges from EMA observers at the 99.9th percentile,
  seeded on 32 FP batches (`rsqr.fit` as is).
- **Stem** `i3.conv1` at 8 bit. BN and pooling run in FP.
- **Private BN:** in a quantized training pass, the BN uses the batch statistics (with
  gradient) and updates that cell's running statistics (momentum 0.1). FP passes use the
  published statistics. γ and β are shared and frozen. **No re-estimation after
  training.**
- **Evaluated student:** the final step. No early stopping or checkpoint selection. One
  seed (20261118).
- Merlin's in-block gradient checkpointing is off, as in the pilot.

## Evaluation (one procedure for both models)
- fp32 throughout, no autocast, TF32 off.
- **Weights:** MSE clip per output channel, searched per bit width. Stem at 8 bit.
- **Activation histograms:** recorded on the 64 calibration scans in a pass with **that
  cell's quantized weights** (MSE clip, stem at 8 bit) and FP activations, using that
  cell's BN statistics. For the teacher these are the published statistics. A cell's
  private statistics belong to the student's quantized weights only, so the pass has to
  quantize them (see "History").
- **Activation clip:** the 99, 99.9 or 99.99 percentile (two-sided), picked per
  (model, cell) by the highest mean raw cosine to the teacher's FP features on the 256
  selection scans.
- **fp:** both models unquantized. The student uses the published statistics.
- **Probe (METHOD D4):** standardise, then balanced L2 logistic regression. C is chosen by
  stratified 5-fold × 5-repeat CV on val, then the probe is refit on all of val and scored
  once on test. Folds are seeded per condition and shared by every (model, cell).

## Outputs (`runs/privbn_lowbit/`)
- `scans.json`, `conditions.json`: fixed once, before anything runs.
- `train/`: `checkpoint_best.pt` (the final student), `results.json`, `status.json`,
  `private_drift.json`, `teacher_cache.pt`.

Evaluation, in `eval_qw/`:
- `calib/<model>.<cell>.npz`: histograms. `selection.<model>.json`: all clip cosines, the
  choice, and the chosen clip's upper activation range over layers (median, largest).
- `features/<model>.npz` (+ `.json` provenance, including each cell's feature spread over
  scans): val then test, one matrix per cell.
- `probe_results.csv`: one row per (model, cell, condition).
- `summary.md`: the training curve, private-statistics drift, clip table, mean test
  AUROC, student − teacher per cell (mean, and the number of conditions where the
  student is higher), and the per-condition table.

## Throughput
Loading a Merlin scan is CPU-bound: about 4.2 s single-threaded, 84 % of it decompressing
and reading the NIfTI (profiled 2026-11-18). The storage (WekaFS) is not the limit. The
pilot fed ~0.31 s/scan with 24 workers on 28 CPUs, so its 2.7 s steps waited on data. A
training step's GPU part is 0.65 s with minmax and 1.6 s with the MSE clip (bench job
541199, `bench_wclip.py`). Training therefore gets 48 workers on 56 CPUs, which should
make it GPU-bound at ~1.6 s/step. The smoke run measures this; check its s/it and the
job's MaxRSS. The teacher's branch (select, extract) runs beside training.

## History
**2026-11-18, first full run (jobs 541246–541251).** Histograms were recorded with FP
weights and the cell's BN statistics. For the student, FP weights with the W4/W2 cell
statistics are a network it never ran. Its activations grew with depth, reaching upper
ranges of ~10¹³ by layer4 at W2A4 (training ranges ~1–4). Every real activation then
quantized to 0, and the student's W4A4, W2A8 and W2A4 features were the same for every
scan (test AUROC exactly 0.500). Training was unaffected: its validation used the cell
statistics with the training ranges, val loss 0.0126. Those outputs stay in
`runs/privbn_lowbit/` (`calib/`, `selection.*.json`, `features/`, `probe_results.csv`,
`summary.md`) as a record. The evaluation was redone for both models into `eval_qw/`.

## Run
From `rsqr_gefion/`:

```bash
# 1. once (CPU, ~1 min): the scan and condition lists
(cd addons/privbn_lowbit && PYTHONPATH=.:../bn_pilot:../backbone_compare:../backbone_compare/.pylib:../.. \
   ../../.venv/bin/python -m privbn_lowbit scans --out ../../runs/privbn_lowbit)
# 2. smoke: plumbing and throughput, into runs/privbn_lowbit/smoke/ (~30 min)
SMOKE=1 bash addons/privbn_lowbit/submit.sh --submit
# 3. the run
bash addons/privbn_lowbit/submit.sh --submit
# evaluation only, from the existing train/ (both models' select, extract, probe)
EVAL_ONLY=1 bash addons/privbn_lowbit/submit.sh --submit
```

Without `--submit`, the script prints the sbatch commands. Logs go to `logs/privbn_lowbit/`.

Tests (CPU, ~4 min, from `addons/privbn_lowbit`; the Pillar-0 build test needs the checkpoint):
`PYTHONPATH=.:../bn_pilot:../backbone_compare:../backbone_compare/.pylib:../.. ../../.venv/bin/python -m pytest test_privbn_lowbit.py -q -p no:cacheprovider`

## Pillar-0 (agreed 2026-11-19)
The same experiment on published Pillar-0 (`--backbone pillar0`, outputs in
`runs/lowbit_pillar0/`, logs in `logs/lowbit_pillar0/`). Everything above holds except
the following.

- **Scans and conditions:** Merlin's, byte for byte (`scans --same-as`), so the same
  64 / 256 / 280 val scans, the same 21 conditions and the same test set.
- **Batch:** a batch of 8 Pillar-0 scans does not fit (one scan is 11 × 384³ fp32, 2.5 GB;
  a batch-1 W4A4 step already peaks at 40.1 GiB, job 9876). Batch 1, 8 micro-batches
  accumulated per optimizer step (loss divided by 8, so the gradient is the mean over 8
  scans). Hence the same 1,896 optimizer steps of 8 scans, lr 1e-5 with the per-step cosine
  over 1,896 steps, validation every 237 steps.
- **One cell per optimizer step**, as one batch of 8 had: `rsqr.fit` draws a cell per
  micro-batch, and the add-on holds each draw for the 8 micro-batches of a step.
- **Observers** seeded on 256 FP scans (Merlin: 32 batches of 8). They update after every
  scan rather than every 8; evaluation does not use them (it calibrates by percentile).
- **BatchNorm:** Pillar-0's 8 BatchNorms (all in the stem) stay unfolded and frozen at the
  published statistics, in the teacher and in the student (`rsqr.fit` freezes them). No
  private BN: at batch 1 the batch statistics would be one scan's.
- **8-bit layers:** `visual.patch_embeds.abdomen_ct.conv_down.0` (the stem conv) and the
  positional-embedding MLPs (`*cpb_mlp*`), as in the project and in `bbc.quant`.
- **MSE weight range per optimizer step:** the range is cached while a layer's weight
  tensor is unchanged (its version counter), so it is searched once per step instead of 8
  times. Same numbers; a test runs `fit` with and without the cache and gets bitwise the
  same student, and training raises if the weights do not change between steps.
- **Evaluation:** the same jobs as Merlin (select, extract per model; probe). fp32,
  batch 1, unchanged otherwise. Scans are streamed rather than held in memory (the 320
  calibration and selection scans would be 800 GB); same forwards on the same scans.

### Expected wall time (estimates; the smoke run measures the real numbers)
From Gefion measurements: training step 1.36 s (batch 1, W4A4, bf16, coverage guard;
job 538571), loader ~0.45 s/scan from 16 workers, fp32 forward ~1.6 s, histogram
calibration ~73 s per scan (`bbc.quant` job 539491).

| job | estimate | basis |
|---|---|---|
| train | ~10 h | teacher cache 15,455 scans × 0.45 s ≈ 2 h; 15,168 micro-batches × 1.4 s ≈ 6 h; MSE search 1,896 × ~1.5 s ≈ 0.8 h; 9 validations ≈ 0.7 h |
| select, per model | ~7.3 h | per cell: 64 × 73 s histograms ≈ 1.3 h + 256 × 3 clips × 1.6 s ≈ 0.35 h; 4 cells; teacher FP on 256 scans ≈ 0.1 h |
| extract, per model | ~22 h | 10,100 scans × 5 forwards (fp + 4 cells) × 1.6 s |
| probe | ~0.5 h | as Merlin |

End to end (student branch) ≈ 10 + 7.3 + 22 + 0.5 ≈ **40 h**; the teacher's branch
(≈ 29 h) runs beside it. GPU time ≈ 10 + 2 × 7.3 + 2 × 22 ≈ 69 GPU-hours, 3 GPUs at most.

### Run
```bash
# 1. once (CPU, ~1 min): Merlin's lists, checked identical
(cd addons/privbn_lowbit && PYTHONPATH=.:../bn_pilot:../backbone_compare:../backbone_compare/.pylib:../.. \
   ../../.venv/bin/python -m privbn_lowbit scans --backbone pillar0 \
   --out ../../runs/lowbit_pillar0 --same-as ../../runs/privbn_lowbit/scans.json)
# 2. smoke: memory, s/step, plumbing, into runs/lowbit_pillar0/smoke/ (~1.5-2 h)
SMOKE=1 bash addons/privbn_lowbit/submit_pillar0.sh --submit
# 3. the run
bash addons/privbn_lowbit/submit_pillar0.sh --submit
```

## Ablation: fixed W2A4 (agreed 2026-11-20)
The Merlin student trained at **W2A4 on every step** instead of a cell drawn uniformly from
the 35-cell grid (`train --train-cell 2 4`). Outputs in `runs/privbn_lowbit_fixed_w2a4/`,
logs in `logs/privbn_lowbit/pbl_fixed_w2a4_*`. Everything else is the run above: scans,
seed, lr 1e-5 with the per-step cosine, 1,896 steps of 8, MSE weight clip, private BN,
the final step, evaluation and probe.

What follows from the change:
- **Same batches.** The scan order comes from the seeded loader; only the cell per step
  differs from the main run.
- **Validation** (logs only): all 280 es scans run at W2A4 (fit validates batch i at
  configs[i % n], and there is one config). The curve is not comparable with the main
  run's, which averaged over the 35 cells.
- **Private BN.** The student has the same 35 sets, but only W2A4's moves. W8A8, W4A4 and
  W2A8 keep the published statistics, so in the evaluation those columns are the
  W2A4-trained weights with published BN. `private_drift.json` shows 0 for them.
- **Teacher: nothing is recomputed.** Its evaluation does not involve the student, so
  `selection.teacher.json`, `calib/teacher.*` and `features/teacher.*` are copies of
  `runs/privbn_lowbit/eval_qw/`. The probe refits the teacher's rows from the same
  features and folds. Training reuses `train/teacher_cache.pt`: its key covers the teacher,
  the scans, the seed and the precision, not the bit widths (recomputed 2026-11-20:
  `ab5d757d4678c805`, as stored). That skips the ~45 min teacher pass.

```bash
# 1. once: the shared inputs (done 2026-11-20, sha256-checked against the sources)
S=runs/privbn_lowbit D=runs/privbn_lowbit_fixed_w2a4
mkdir -p $D/train $D/eval_qw/calib $D/eval_qw/features
cp -p $S/scans.json $S/conditions.json $D/
cp -p $S/train/teacher_cache.pt $S/train/teacher_cache.pt.key $D/train/
cp -p $S/eval_qw/selection.teacher.json $D/eval_qw/
cp -p $S/eval_qw/calib/teacher.*.npz $D/eval_qw/calib/
cp -p $S/eval_qw/features/teacher.npz $S/eval_qw/features/teacher.json $D/eval_qw/features/
# 2. the run: train -> select_student -> extract_student -> probe
bash addons/privbn_lowbit/submit_fixed.sh --submit
```
Expected from the main run's jobs: train ~1.8 h (2.5 h minus the teacher pass), select
~0.5 h, extract ~1.1 h, probe ~0.4 h, so about 4 h end to end.

## Follow-up: W2A8 with W2A4's statistics (2026-11-20)
In the fixed-W2A4 run only W2A4's private statistics were trained, so its W2A8 column is
the W2A4 weights with the **published** BN statistics. That column came out at the
teacher's level (0.726 vs 0.717). At W2A8 the weights are the same 2-bit weights as at
W2A4; only the activation bits differ. This follow-up evaluates W2A8 with W2A4's
statistics instead, to separate the training from the BN statistics.

- `--bn-from w2a8=w2a4` on `select` and `extract`: after loading, every private BN's W2A8
  running mean/var is overwritten in memory with W2A4's (`bn_from`). The checkpoint is not
  changed. The student only; the mapping is stored in `selection.student.json` and
  `features/student.json`, and `extract` refuses a mapping that differs from the
  selection's.
- `--eval-dir` on `select`/`extract`/`probe`/`report`: outputs go to
  `runs/privbn_lowbit_fixed_w2a4/eval_qw_w2a8_from_w2a4/`; `eval_qw/` is not touched.
- The calibration and clip selection for W2A8 are redone, because the histograms depend on
  the BN statistics. With the mapping, W2A8's histograms are W2A4's (same weights, same
  statistics, FP activations); the clip is chosen at 8-bit activations.
- All four cells are rerun. fp, W8A8, W4A4 and W2A4 are unchanged in principle and serve
  as a reproducibility check against `eval_qw/`.
- The teacher's files are copies of `eval_qw/`'s (done 2026-11-20, sha256-checked):
```bash
S=runs/privbn_lowbit_fixed_w2a4/eval_qw D=runs/privbn_lowbit_fixed_w2a4/eval_qw_w2a8_from_w2a4
mkdir -p $D/calib $D/features
cp -p $S/selection.teacher.json $D/ && cp -p $S/calib/teacher.*.npz $D/calib/
cp -p $S/features/teacher.npz $S/features/teacher.json $D/features/
bash addons/privbn_lowbit/submit_fixed_w2a8bn.sh --submit   # select -> extract -> probe
```
Expected, from the fixed run's own jobs: select ~32 min, extract ~65 min, probe ~27 min.

## Follow-up: sampled student with published BN at W8A8/W4A4 (agreed 2026-11-23)
The fixed-W2A4 student's W8A8 and W4A4 columns use the published BN statistics (those
private sets were never trained). This evaluates the sampled student (the main run) at
W8A8 and W4A4 with the published statistics too, so that at those cells both students
hold the same BN numbers and only the weights differ. Per cell this gives sampled (own BN)
− sampled (published BN), and sampled (published) − fixed (published). "The same
statistics" are the same numbers, not necessarily an equal mismatch for both students'
weights.

- `--bn-from w8a8=published w4a4=published` (SRC `published` = the running statistics
  the FP pass uses). W2A8 and W2A4 keep the student's own statistics, so they and fp
  should reproduce `eval_qw/`.
- Outputs: `runs/privbn_lowbit/eval_qw_w8a8w4a4_published/`; teacher files copied from
  `runs/privbn_lowbit/eval_qw/` (done 2026-11-23, sha256-checked, same commands as above
  with `S=runs/privbn_lowbit/eval_qw D=runs/privbn_lowbit/eval_qw_w8a8w4a4_published`).
- `bash addons/privbn_lowbit/submit_sampled_pubbn.sh --submit` (select -> extract ->
  probe). Independent of the W2A8 follow-up; both can run at once.

## Follow-up: estimated private statistics (agreed 2026-11-23)
The fixed-W2A4 student with private BN statistics at W8A8, W4A4 and W2A8, set the way
training set the sampled student's, so its untrained cells are on an equal footing.
(This is post-training estimation, which was otherwise ruled out; the user asked for it
here, with the checks below.)

`bnstats` (new step), per cell:
- start from the published statistics (where every cell started in training);
- 54 forward passes of 8 training scans (training steps / grid cells: what a sampled cell
  got on average; 0.9^54 = 0.3% weight left on the start), the same seeded scans in the
  same order for every cell;
- rsqr.fit's training mode (`student.train()`, torch BNs frozen): the private BNs normalise
  with the batch's statistics and update the cell's running statistics with their own
  momentum (0.1), as in training. No optimizer step; the job checks that weights and
  observers are unchanged;
- the add-on's training quantizer (MSE weight clip, stem at 8 bit), activation ranges from
  the checkpoint's observers, frozen (shared by all cells, so updating them would make the
  cells depend on their order); bf16 autocast, torch's default precision flags, as in
  training.
Writes `train/bnstats.pt` and `train/bnstats.json` (scans, settings, and per cell and
stage the distance of the estimate to the cell's trained statistics, to W2A4's and to the
published ones). The checkpoint is not changed.

Checks, statistics only (no evaluation; the end-to-end check on the sampled student was
left out on 2026-11-23, to be run later if something looks off):
- (a) `bnstats` on the sampled student, all four cells: estimate vs its trained statistics.
- (b) the fixed student's W2A4: estimate vs its trained statistics.

Evaluation: `--bn-from w8a8=estimated w4a4=estimated w2a8=estimated` (W2A4 keeps its
trained statistics, fp the published ones), into
`runs/privbn_lowbit_fixed_w2a4/eval_qw_estimated_bn/`. The selection records the sha256 of
`bnstats.pt`, and `extract` refuses a different file. Teacher files copied from
`eval_qw/` (2026-11-23, sha256-checked).
```bash
bash addons/privbn_lowbit/submit_estimated_bn.sh --submit
```
Remaining differences from the sampled student: its weights co-adapted with each cell's
statistics during training (the fixed student's never saw the estimated ones), and its
statistics trail its final weights slightly (the fixed student's are estimated on them).

## Follow-up: the teacher with estimated private statistics (agreed 2026-11-24)
Published Merlin, weights unchanged, given a private BN set at every evaluation cell
(W8A8, W4A4, W2A8, W2A4), estimated exactly as for the fixed-W2A4 student above, then
evaluated at each cell with its own set (fp keeps the published statistics). It separates
what per-cell BN statistics alone recover from what needs trained weights.

Model `teacher_est`: the untrained student build (the teacher's weights, private BN, every
cell's set at the published statistics), with the estimates loaded in memory
(`--bn-from <every eval cell>=estimated`; anything less is refused).

`bnstats --model teacher_est`: the procedure above, except for the observers. The teacher
has none trained, so they are made as rsqr.fit makes them before training: one per
quantizable layer, seeded at full precision on the 256 training scans the students' runs
seeded on (`fit_seed_scans` repeats fit's subset, shuffle and first 32 batches of 8; a
test checks it against a real fit call), then frozen. That is the state the students
started training from. The seeded summary is logged beside the training run's round-0 one
(`--obs-ref runs/privbn_lowbit/train/results.json`; the same in both students' runs). Same
432 estimation scans, same order, as the students' estimates. Writes `bnstats/bnstats.pt`
and `.json` (distances to the published statistics only: there is no trained set).

Evaluation into `runs/privbn_lowbit_teacher_estbn/eval_qw/`: clip selection redone per
cell with the new statistics (target: the teacher's FP features), extract, probe with
`--models teacher teacher_est`. `scans.json`, `conditions.json` and the teacher's
`selection.teacher.json`, `calib/teacher.*.npz` and `features/teacher.{npz,json}` are copies
of `runs/privbn_lowbit/` (2026-11-24, sha256-checked). The report also gives:
- the largest |teacher_est − teacher| over the FP features (same weights, published BN);
- `--compare`: the sampled student (`runs/privbn_lowbit/eval_qw/`) and the fixed student
  with estimated BN (`runs/privbn_lowbit_fixed_w2a4/eval_qw_estimated_bn/`) from their
  probe_results.csv, with the paired difference to teacher_est per cell, and the largest
  difference between their teacher AUROCs and this run's (same features and folds).
```bash
bash addons/privbn_lowbit/submit_teacher_estimated_bn.sh            # dry run
bash addons/privbn_lowbit/submit_teacher_estimated_bn.sh --submit
```

## Follow-up: activation ranges from training (agreed 2026-11-25)
Both students evaluated with the activation ranges they trained with: each checkpoint's EMA
observers (rsqr.fit saves the final ones with the final student; two-sided p99.9, momentum
0.99), frozen and the same for every cell. A student then needs no calibration data at
deployment. The teacher stays calibrated as in `eval_qw/` (histograms + clip chosen on the
selection scans): the standard PTQ baseline.

Why (the audit of 2026-11-24/25, CPU, 32 es scans): `select` records its histograms in a pass
with FP activations and the cell's private statistics. Those statistics were set with clipped
activations (training mode, observer ranges), and in the unclipped pass the activations grow
with depth, so the clip candidates came out 2.6-3.6x wider than the training ranges in layer3
at W2A4 (~10x at the sampled student's W8A8). Centred cosine to the teacher's FP features,
calibrated ranges -> observer ranges: sampled W2A4 0.602 -> 0.728, fixed (estimated BN)
W2A4 0.638 -> 0.823; W8A8/W4A4 within +-0.02, W2A8 unchanged. Scaling every observer range
by 0.5 / 0.7 / 1.4 lowered the cosine in all six (student, cell) pairs tried.

- `extract --ranges observers` (the student only): every cell's activation ranges from the
  checkpoint's observers, frozen; no histograms and no clip selection, so `select` is not
  run. Weights (MSE clip per bit width, stem at 8 bit), BN statistics (`--bn-from` as
  before), fp32 and the probe are unchanged. `features/student.json` records the range
  source, the checkpoint's sha256 and the observer summary; `extract` refuses a folder that
  holds a calibrated selection for the same model.
- Sampled student (its own private statistics): `runs/privbn_lowbit/eval_qw_obs_ranges/`.
- Fixed student, as `eval_qw_estimated_bn/` (`--bn-from w8a8=estimated w4a4=estimated
  w2a8=estimated`, the same `train/bnstats.pt`; W2A4 its trained statistics):
  `runs/privbn_lowbit_fixed_w2a4/eval_qw_obs_ranges_estimated_bn/`.
- The fixed student's observers were trained at W2A4 only, so at its other cells they are
  W2A4's ranges; that is part of the fixed-cell design and is reported as is.
- Teacher files (`selection.teacher.json`, `features/teacher.{npz,json}`) are copies of
  `runs/privbn_lowbit/eval_qw/` (2026-11-25, sha256-checked); only its probe rows are refit.
- Checks: test `test_extract_with_observer_ranges`; on 4 real es scans per student (CPU),
  `extract --ranges observers` equals a forward through the training quantizer with the same
  observers and statistics, max difference 0 in every column.
- Not METHOD: METHOD B9/D2 calibrate every range on data; this add-on departs from that.
  Cost: 2 extracts (~1.1 GPU-h each, from the earlier extracts) and 2 CPU probes (~25 min).

```bash
bash addons/privbn_lowbit/submit_observer_ranges.sh            # dry run
bash addons/privbn_lowbit/submit_observer_ranges.sh --submit   # extract -> probe, per student
```

Results (jobs 543593-543596, 2026-11-25; mean test AUROC over 21 conditions, fp / W8A8 /
W4A4 / W2A8 / W2A4): sampled 0.874 / 0.885 / 0.882 / 0.873 / 0.865, fixed (estimated BN)
0.871 / 0.886 / 0.880 / 0.878 / 0.877. fp features bitwise equal to the earlier extracts;
teacher rows identical. Figure: `plot_obs_ranges.py` ->
`runs/privbn_lowbit/eval_qw_obs_ranges/obs_ranges_auroc.{png,pdf}`.

## Follow-up: the teacher run through training without weight updates (agreed 2026-11-25)
A teacher baseline that gets everything the sampled student's training gives except the
weight updates: `train --no-weight-updates` runs submit.sh's training exactly (same code,
scans in the same order, seed, 1,896 steps of 8, one sampled cell per step, BN in training
mode, observer updates, validation rounds, final checkpoint) with the optimizer's step
removed. Its private statistics (per cell, momentum 0.1) and activation ranges (EMA
observers, momentum 0.99, shared across cells) therefore form as the student's did, on the
teacher's weights. It is then evaluated as the students are now: `extract --ranges
observers` (the run's final observers, frozen) and the probe. "student" minus this model
measures what the weight updates add; this model minus the published teacher, what the
private statistics and ranges formed in training add.

Why (2026-11-25): teacher_est (`bnstats`, frozen seeded ranges) was evaluated with `select`'s
calibrated ranges, which do not match statistics measured on clipped activations: at W2A4
its upper ranges were inflated (median 6.15, max 71.6; AUROC 0.626). CPU check (32 es
scans, centred cosine to the teacher's FP features), teacher_est with calibrated -> seeded
ranges: W8A8 0.954 -> 0.967, W4A4 0.822 -> 0.797, W2A8 0.479 -> 0.476, W2A4 0.013 -> 0.425.
Seeded ranges are the students' starting point only (the first batch of 8 carries ~73% of
the EMA weight); the students' ranges adapted during training. This run closes that gap.

- How (`no_weight_updates`): for the duration of `rsqr.fit`, `torch.optim.Adam` is a
  subclass whose `step()` counts the call and writes nothing; `rsqr.fit.BitWidthSampler`
  counts its draws per cell. Loss and gradients are computed as in training and cleared by
  `zero_grad`; nothing in `rsqr/` changes. GPU cost as the training run (~2.5 h).
- The cell draw is Python's unseeded `random` (METHOD C8), as in every training run, so
  the draws are not the student's but the same distribution; `train/status.json` records
  the draws per cell (each draw = one update of that cell's statistics; ~54 per cell
  expected).
- Checks in the run: after `fit`, every parameter of the returned network and of
  `train/checkpoint_best.pt` must equal the teacher's bitwise, and the skipped steps must
  number 1,896; otherwise status.json records it and the train job fails, so extract and
  probe do not run. Per round, `results.json`'s centred FP cosine must read 1.0000 (the FP
  network is the teacher's). The extract's fp column should reproduce the teacher's.
- Test: `test_no_weight_updates_through_fit` (with the same `random` state, the scans,
  their order and the cells equal a normal run's; exactly the drawn cells' statistics and
  the observers move; weights bitwise unchanged); `test_report_names_a_run_without_weight_updates`.
- Folder `runs/privbn_lowbit_teacher_noupdate/`: `scans.json`, `conditions.json`,
  `train/teacher_cache.pt(.key)` copied from `runs/privbn_lowbit/`, and the published
  teacher's `eval_qw_obs_ranges/selection.teacher.json` and `features/teacher.{npz,json}`
  from `runs/privbn_lowbit/eval_qw_obs_ranges/` (2026-11-25, sha256-checked).
- This is a BN estimation (asked for by the user 2026-11-25). Not METHOD.

```bash
bash addons/privbn_lowbit/submit_teacher_noupdate.sh            # dry run
bash addons/privbn_lowbit/submit_teacher_noupdate.sh --submit   # train -> extract -> probe
```

# RSQR on Gefion: project instructions and handover

Auto-loaded by Claude Code in this directory. Written 2026-10-21 on the old cluster (KU
Hendrix), where this repo was started. Claude's memory from there does **not** come along;
the whole record is this file, `ROADMAP.md` (status, read first), `METHOD.md` (binding
method), `PORTING.md` + `PORTING_trims.md`, `PROVENANCE.md`, `data/README.md` and, later,
`PROTOCOL.md`.

## What this repo is

A pruned, portable rebuild of RSQR (Random Sampling Quantization Robustness): fine-tune a
copy of a trained model to reproduce its features under randomly sampled weight/activation
bit-widths, so it survives low-bit quantization.

- The **archive** is the old repo `<archive>` on Hendrix, commit `86f5fb8`. It
  is frozen and never modified. Every `file:line` reference in `METHOD.md` points there.
- Code is copied in from the archive and trimmed to what `METHOD.md` requires.
- Scope:
  - Pillar-0 (abdominal CT) on the full Merlin set;
  - STL-10 ResNet18 + ViT-B/16 (5 replicates each);
  - the QAT-initialization arm (in the paper).

## Working agreement (standing user instructions, not defaults)

1. **The user does all git. Claude runs no git command at all**, read-only `status`/`log`/
   `diff` included. When work is done, say so and list the files touched.
2. **The user launches every job. Claude never submits** (no `sbatch`, no `--submit`, no
   background launches of deliverables). Building a script is not launching it: write it,
   hand over the exact command, stop. Background diagnostics to answer a question are fine.
   - **On Hendrix, hand jobs over as a raw `sbatch --wrap=...`, never as `--submit`.**
     The `--submit` path imports numpy and friends on the login node first, which stalls
     for minutes on the NFS home mount. Mirror what `rsqr_eval/_slurm.py:submit` would
     build: resources from its `RESOURCES` table, `--job-name=rsqr_<stage>`, and the same
     `--wrap` body (venv activation, `cd` to the repo, the `OMP/OPENBLAS/MKL_NUM_THREADS=1`
     pins and `TORCH_DISABLE_NATIVE_JIT=1`). Resources come from the cluster profile:
     `python -m rsqr_eval._slurm flags <stage>` prints them (`RSQR_CLUSTER`, standard
     library only); the `examples/*.sh` chains already call it.
     **The venv is `<repo>/.venv`, built by `bash scripts/setup_env.sh`** (pinned
     `requirements.txt`, Python 3.12; it installs this repo's `rsqr` editable). Until the user
     has built it on Hendrix, a wrap body activates the archive's venv
     (`source <archive>/.venv/bin/activate`) and sets `PYTHONPATH=<repo>`: that venv has the
     archive's `rsqr` installed in editable mode, so without `PYTHONPATH` a job would run the
     archive's code.
3. **`METHOD.md` is binding.** No method choice (quantizer variant, scope, exemption,
   estimator, endpoint) may be implemented unless it is written there. Changes go into
   `METHOD.md` first, dated, with the user's agreement. The archive once quantized attention
   probabilities on a log2 grid that nobody had agreed to; that is why this rule exists.
4. **Explain in plain language.** The user wants every method item understandable without
   reading code.
5. **No Claude attribution** in commit messages or anywhere in the repo history.
6. Verify a job's state (`sacct`, filtering batch/extern steps) before reporting it.

## Where things stand

**`ROADMAP.md` is the living status file: what is done, running and left, kept current after
every unit. Read it first; the notes below are the background.**

**From 2026-11-10 the repo runs on Gefion with the full Merlin set (METHOD A2; ROADMAP
"On Gefion").** Jobs use `RSQR_CLUSTER=gefion` (partition `defq`, account `iu_0122`, H100
only); the Hendrix notes below are history. The test command is unchanged.

### Background (2026-10-21)

**Pillar-0 uses the OFFICIAL (rave) preprocessing from 2026-11-05 on (METHOD A7, the
user's decision). Built 2026-11-05 (unit F): `rsqr_eval/models/pillar0.py` runs rave's
pipeline, bitwise identical to the archive's verified `pillar0_rave` adapter; the
reconstruction is gone. Run `python -m rsqr_eval.preproc_view` (CPU) before a fold whenever
that preprocessing changes.**

`METHOD.md` draft 2 (updated 2026-11-02): every item is decided except two groups: the
data-talk items, and the implementation questions still open (METHOD.md "Open
implementation questions"; nine of the fourteen were decided 2026-11-02). STL-10's role is
ablation and support for theory, reported descriptively (METHOD F0, F2). The first two:

- **A7, Pillar-0 preprocessing: DECIDED 2026-11-05, official (rave), and built (unit F).**
  The official pipeline differs from the archive's reconstruction in windows, channel order,
  axis order and padding (METHOD A7). C6 (`fold_bn --bn-stats published`) is still open.
- **The data talk: held on Hendrix.** Gefion is inaccessible; on 2026-11-09 the user and
  the supervisor decided to run the experiments on Hendrix, from this repo, until further
  notice. The re-scoped facts and options are in `ROADMAP.md` "On Hendrix", item 3; the
  agenda below is the older background.

**Code (2026-10-21):** the keep/drop list (`PORTING.md`) was approved group by group with
the user. The verbatim snapshot (76 archive files, byte-identical, listed with sha256 in
`PROVENANCE.md`) was the first commit; R1 and R2 have since changed or deleted files.
`ROADMAP.md` has the current state. `.gitignore` gained the anchored data rule.

Next, one unit per commit (the user commits):
- step 3, removals;
- step 4, the METHOD changes;
- step 5, portability.

The per-file work list is `PORTING_trims.md`. Its line numbers are approximate; re-check
them against the file. The open implementation questions (full text at the end of
`PORTING.md`, status in `METHOD.md` "Open implementation questions") are decided in
METHOD.md before the code they touch. `fold_bn --bn-stats published` is kept until the user decides (see
C6/A7).

Testing. With the repo's own venv (`bash scripts/setup_env.sh`; `--full-tests` runs the
whole suite after building it):
```
cd <repo> && .venv/bin/python -m pytest tests/ -q -p no:cacheprovider -rfEs
```
Without it, on Hendrix, the archive's venv:
```
cd <repo> && PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 \
  <archive>/.venv/bin/python3 -m pytest tests/ -q -p no:cacheprovider -rfEs
```
Bare `python` on Hendrix is Python 3.6 and must not be used. The archive's
`.venv` also has the *archive's* `rsqr` installed in editable mode. `PYTHONPATH` is what
makes the copy here win, including in test subprocesses.
Snapshot baseline (2026-10-21, Hendrix CPU): **369 passed, 1 skipped, 0 failed**. The
**current** baseline after each unit is kept in `ROADMAP.md` ("Resume here"); after R2 it is
364 passed, 1 skipped. The unit procedure (copy the tree as the pre-unit baseline,
implement, three reviewers, fix, verify) is also in `ROADMAP.md`.

Then PROTOCOL v2 (`PROTOCOL.md`, drafted 2026-11-09), committed **before** the first
experiment job, so that pre-registration is provable.

**Data and model layout (agreed 2026-10-21): see `data/README.md`.**
- Every input lives under `data/`: the Merlin download as is, STL-10, the ImageNet weights,
  and the Pillar-0 checkpoint pinned to HF revision `d73d111b…`.
- `data/` can be moved with a symlink or `RSQR_DATA`.
- Code never writes there; outputs go to `runs/`.
- `data/checksums.sha256` was verified against the old cluster's files (23/23 OK).
- No trained model is ported. Every T\*, student and QAT checkpoint is rebuilt under the
  new method.
- The code still to build for this:
  - one path resolver (`rsqr_eval/data/paths.py`), with no absolute paths anywhere else;
  - an own Merlin scan index replacing CT-CLIP's dataset class, verified by reproducing the
    archive's 5,042 names;
  - `python -m rsqr_eval.check_data` (layout, counts, per-condition label counts);
  - Pillar-0's model code loaded from the checkpoint folder.

## Agenda for the data talk (facts from Hendrix)

**Data that has to move:**
- Merlin CT volumes, `*.nii.gz`. On Hendrix: `<CT-CLIP checkout>/data/merlin_data/`,
  5,097 `*.nii.gz` volumes (5,099 entries in the folder), **597 GB** of file data (~117 MB
  per scan; 647 GiB of disk use). The full set is ~25.5k scans per the Merlin README, i.e.
  **~3 TB**.
- Tables in `<CT-CLIP checkout>/data/`:
  - `zero_shot_findings_disease_cls.csv`: labels, 25,275 rows, 30 conditions, `-1` = not
    determinable, masked;
  - `reports_final.xlsx`: reports, plus Merlin's own train/val/test split column (unused
    so far);
  - `metadata.csv`.
- Pillar-0 checkpoint: archive `checkpoints/Pillar0-AbdomenCT/` (411 MB, from HF
  `YalaLab/Pillar0-AbdomenCT`, gated). The archive also needs its HF remote-code cache
  (`~/.cache/huggingface/modules/transformers_modules/Pillar0_hyphen_AbdomenCT/...`).
- STL-10: archive reads it from `<qit checkout>/data/stl10` (7.4 GB, torchvision
  format, `download=False`).

**Questions to settle** (METHOD items in brackets):
- Universe [A2]:
  - Which scans are "the full set": downloaded ∩ report ∩ label row.
  - Whether Merlin's official split matters.
  - The archive's scan index came from CT-CLIP's `scripts/data_inference_nii.py:
    CTReportDatasetinfer`, put on `sys.path` by `rsqr_eval/models/ctclip.py:build_dataset`
    (not the installed `ct_clip` package). The new repo needs its own index builder that
    reproduces that loader's filtering. The Hendrix `merlin_data/` also holds two
    non-volume folders (`teacher_cache/`, `teacher_features_all/`) that the index must
    ignore.
- Split sizes [A3]: archive holdout 2,500, calib 256, dev 256, train pool the rest (2,030
  of 5,042). STL-10: calib 512 + dev 512 of the 5,000 training images (train 3,976);
  test 8,000 fixed.
- Condition threshold and list [A5]: the rule type is agreed (minimum positives and
  negatives on every replicate holdout, label counts only); the archive used 50/50. The QAT
  conditions are chosen from counts (on Hendrix since 2026-11-09), before any features exist [E1].
- Training budget [A4, C2b, C5]:
  - Archive: Pillar-0 student = 20 epochs × 2,030 scans, batch 1, ~40 h on an A40,
    data-loading bound (~2.1 s per scan); the LR schedule steps per epoch.
  - With ~20k train scans, 20 epochs is ~10× that.
  - The lr 3e-5 is fixed from the pilot, so the step count / schedule question matters.
  - Early-stopping window and patience values belong here too.
- QAT budget and validation size [E3, E5]: archive validation = calib ∪ dev (512 scans);
  rare conditions had only 8-13 validation positives.
- Number of replicates [D5]: 5 in the archive.
- Preprocessing cache: a preprocessed Pillar-0 input is 384³ × 11 channels (2.49 GB in
  fp32), so caching on fast scratch vs preprocessing on the fly is a storage/speed trade-off.

**The venv:**
- Done on Hendrix (unit E, 2026-11-04): `requirements.txt` pins the versions the suite was
  run against (Python 3.12, torch 2.13.0, transformers 5.15.0, timm, numpy 2.4.3, …);
  `bash scripts/setup_env.sh [--python P] [--torch-index URL]` builds `.venv`. The torch
  wheel index defaults to CUDA 13.0; Hendrix A40s run it (smoke jobs 2026-11-05); the H100 node is checked by the smoke rerun.
- The archive's `env/requirements.lock` is not used (it lacks `timm` and pins CT-CLIP).
- Pillar-0 is built directly, not via `AutoModel`: its config targets transformers 4.53
  and breaks on 5.x.
- Request bf16-capable GPUs (H100 is fine).

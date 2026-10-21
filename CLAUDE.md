# RSQR on Gefion: project instructions and handover

Auto-loaded by Claude Code in this directory. Written 2026-10-21 on the old cluster (KU
Hendrix), where this repo was started. Claude's memory from there does **not** come along;
this file, `METHOD.md` and (later) `PROTOCOL.md` are the whole record.

## What this repo is

A pruned, portable rebuild of RSQR (Random Sampling Quantization Robustness): fine-tune a
copy of a trained model to reproduce its features under randomly sampled weight/activation
bit-widths, so it survives low-bit quantization.

- The **archive** is the old repo `/home/nlr950/Dir/rsqr` on Hendrix, commit `86f5fb8`. It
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

### Background (2026-10-21)

`METHOD.md` draft 2: every item is decided except two groups.

- **A7, Pillar-0 preprocessing: waiting on the user's supervisor.** The official pipeline
  (YalaLab/rave) became public and differs from the archive's reconstruction in windows,
  channel order, normalisation and probably axis order. The full comparison is in METHOD A7.
  C6 (BatchNorm recalibration) is tied to it.
- **The data talk: to be held on Gefion.** Agenda below.

**Code (2026-10-21):** the keep/drop list (`PORTING.md`) was approved group by group with
the user. The verbatim snapshot is in place: 76 archive files, byte-identical, listed with
sha256 in `PROVENANCE.md`. `.gitignore` gained the anchored data rule.

Next, one unit per commit (the user commits):
- step 3, removals;
- step 4, the METHOD changes;
- step 5, portability.

The per-file work list is `PORTING_trims.md`. Its line numbers are approximate; re-check
them against the file. Its 14 open questions (end of `PORTING.md`) are settled in METHOD.md
before the code they touch. `fold_bn --bn-stats published` is kept until the user decides
(see C6/A7).

Testing: run the suite from the repo root as
`PYTHONPATH=$PWD python -m pytest tests/ -p no:cacheprovider`. On Hendrix the archive's
`.venv` also has the *archive's* `rsqr` installed in editable mode. `PYTHONPATH` is what
makes the copy here win, including in test subprocesses.
Snapshot baseline (2026-10-21, Hendrix CPU): **369 passed, 1 skipped, 0 failed**. Every
later commit is compared against it.

Then PROTOCOL v2, committed **before** the first Gefion job, so that pre-registration is
provable.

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
- Merlin CT volumes, `*.nii.gz`. On Hendrix: `/home/nlr950/Dir/CT-CLIP/data/merlin_data/`,
  5,099 files, **647 GB** (~127 MB per scan). The full set is ~25.5k scans per the Merlin
  README, i.e. **~3.2 TB**.
- Tables in `/home/nlr950/Dir/CT-CLIP/data/`:
  - `zero_shot_findings_disease_cls.csv`: labels, 25,275 rows, 30 conditions, `-1` = not
    determinable, masked;
  - `reports_final.xlsx`: reports, plus Merlin's own train/val/test split column (unused
    so far);
  - `metadata.csv`.
- Pillar-0 checkpoint: archive `checkpoints/Pillar0-AbdomenCT/` (411 MB, from HF
  `YalaLab/Pillar0-AbdomenCT`, gated). The archive also needs its HF remote-code cache
  (`~/.cache/huggingface/modules/transformers_modules/Pillar0_hyphen_AbdomenCT/...`).
- STL-10: archive reads it from `/home/nlr950/Dir/qit/data/stl10` (7.4 GB, torchvision
  format, `download=False`).

**Questions to settle** (METHOD items in brackets):
- Universe [A2]:
  - Which scans are "the full set": downloaded ∩ report ∩ label row.
  - Whether Merlin's official split matters.
  - The archive's scan index came from CT-CLIP's dataset class (`ct_clip` package); the new
    repo needs its own index builder.
- Split sizes [A3]: archive holdout 2,500, calib 256, dev 256, train pool the rest (2,030
  of 5,042). STL-10 calib/dev 512 of the 5,000 training images, test 8,000 fixed.
- Condition threshold and list [A5]: the rule type is agreed (minimum positives and
  negatives on every replicate holdout, label counts only); the archive used 50/50. The QAT
  conditions are chosen from counts on Gefion, before any features exist [E1].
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
- The archive's `env/requirements.lock` (Python 3.12, torch 2.13.0, transformers 5.15.0,
  numpy 2.4.3, scikit-learn 1.8.0, scipy 1.17.1, nibabel 5.4.2) is **stale**: it lacks
  `timm`, which the STL-10 ViT and the Pillar-0 code need.
- It also pins editable CT-CLIP packages that the new repo should not need.
- Build a fresh environment from a curated requirements file.
- Pillar-0 is built directly, not via `AutoModel`: its config targets transformers 4.53
  and breaks on 5.x.
- Request bf16-capable GPUs (H100 is fine).

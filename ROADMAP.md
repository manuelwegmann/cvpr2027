# Roadmap: the RSQR rebuild, run on Gefion

The living status file: what is done, what is running, and what is left. It is updated after
every unit of work. **Last updated: 2026-11-11: data talk held; Pillar-0 uses Merlin's
official (patient-disjoint) split (METHOD A2/A3/A5/C5/D4). The split unit is built
(section "On Gefion", item 7), and so are the scheduler unit (36,540 steps, per-step cosine,
validation every 3,654) and the probe unit (fit on val, score on test). Next: `splits
--official` -> PROTOCOL §4 -> the user commits PROTOCOL v2 -> launch.** The "On Hendrix" section below is history.

Ground rules:
- All code changes are made here on Hendrix, with the archive (`<archive>`, frozen
  at `86f5fb8`) at hand for comparison.
- The user does all git and launches all jobs. On Hendrix a job is handed over as a raw
  `sbatch --wrap=...` (mirroring `rsqr_eval/_slurm.py`'s `RESOURCES`, venv activation and
  thread pins incl. `TORCH_DISABLE_NATIVE_JIT=1`), never as `--submit`: the login-node import
  stalls on NFS. The wrap activates the repo's own `.venv` (built by
  `scripts/setup_env.sh` on Hendrix 2026-11-09), as `_slurm.py` does; the archive venv
  with `PYTHONPATH=<repo>` is no longer needed.
- One unit per commit.

Where the details live:

| File | Holds |
|---|---|
| `METHOD.md` | every method decision (binding), the open implementation questions, a dated log |
| `PORTING.md` | the approved keep/drop list, step-3/4 progress, the 14 implementation questions in full (9 decided 2026-11-02) |
| `PORTING_trims.md` | the per-file change list for steps 3-5 (line numbers approximate) |
| `PROVENANCE.md` | the sha256 of every file copied from the archive |
| `data/README.md` | what to download on Gefion and how; `data/checksums.sha256` |
| `CLAUDE.md` | rules and handover for Claude sessions |

## Resume here

1. Read this file, then `CLAUDE.md`.
2. **Step 3 is complete.** Step 4: units 1a, 1b and 2 committed (unit 2 = `2098bd8`);
   units 3a-3d, H, A, B, C, D, E and F committed (E+F = `9d32715`).
   **All code work is done.** **From here on, follow "How a unit is done from 2026-11-04"** (units A-E, one
   combined reviewer, rigour on the method only). **Next: "On Hendrix" below** (the
   experiments run on Hendrix since 2026-11-09): GPU smoke rerun, the data talk, PROTOCOL v2
   committed, first runs. Q11's fold_bn parts stay open. Pending
   decisions: the guard's cost (PORTING.md,
   "Leftovers from 1b"); `rsqr.fit`'s package-default grid and `_fp_fidelity`'s precision
   ("Leftovers from unit 2"). The user commits after each unit.
3. **Current test baseline: 693 passed, 1 skipped, 0 failed** (Gefion login node, 2026-11-13, after sequential
   BatchNorm recalibration; 684 on 2026-11-11 after the
   split extraction and the PTQ search cut; 664 after the probe unit; 628 after the scheduler unit, 612 after the split unit). Before: 578 passed, 1 skipped, 0 failed (Gefion login node,
   2026-11-10, after the gefion profile, the `/bin/sh` job-prefix fix and the dataloader
   timeout; clean also under `-W error::RuntimeWarning`; the skip is the CUDA-only test, which the Gefion
   smoke job runs). Earlier: 556 after unit F; unit E's 551
   were the same in the repo and in a fresh venv built by `scripts/setup_env.sh`, and unit F's
   fresh build passed the fast tests, 157, rave included). The skips:
   `tests/test_finetune.py:772` (needs the pilot's Pillar-0 split, not ported; rewritten on
   a synthetic split in the step-4 QAT-arm unit) and `tests/test_fit.py` CUDA-only test.
4. **The test command** (bare `python` on Hendrix is Python 3.6 and must not be used):
   `cd <repo> && .venv/bin/python -m pytest tests/ -q -p no:cacheprovider -rfEs`
   (before the repo venv existed: `PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 <archive>/.venv/bin/python3 -m pytest ...`)
5. Still yours to decide whenever convenient: see "Undecided, the user's call" below.

## Done

- [x] **Method sheet:** `METHOD.md` draft 2 (2026-10-20/21; updated 2026-11-02). Everything
  is decided except A7, the data-talk items and open questions 2 (STL-10 budget, data talk), 5 (QAT with an mse activation clip, QAT unit), 11 in part (`fold_bn --ckpt`, gate G3), 12 (`--bn-stats published`, with A7) and 14 (A7).
- [x] **Data and model layout:** `data/README.md`; checksums verified 23/23 against Hendrix.
  No trained model is ported (2026-10-21).
- [x] **Handover** for the Gefion agent: `CLAUDE.md` (2026-10-21).
- [x] **Step 1, keep/drop list:** approved with the user group by group (7 groups). Also
  decided: BN-live training and the weight-only mode are removed, and so is the per-batch
  `a_policy="dynamic"` (group 1: "per-tensor and per-batch modes are removed") (2026-10-21).
- [x] **Step 2, verbatim snapshot:** 76 files copied byte-identical, `PROVENANCE.md`,
  `.gitignore` data rule. Baseline 369 passed / 1 skipped. *User's first commit.*
- [x] **R1, chunked attention removed:** 3/3 reviewers OK, tests = baseline. *Committed.*
- [x] **R2, legacy quantizer removed:** `_quant.py` deleted (the sampler moved into `fit.py`
  unchanged); the package now exports `ptq.quantized_forward`, `QuantSpec` and `calibrate`.
  3/3 reviewers OK. 364 passed / 1 skipped. *Committed.*
- [x] **Records reviewed and made resume-ready** (cold start, fact check, consistency):
  *committed 2026-10-22 (`27e8a13`).*
- [x] **R3, `ptq_naive`, per-tensor weights and `a_policy="dynamic"` removed:** 3/3
  reviewers OK. Fixes after review:
  - a new test pins per-output-channel weight scaling on both clipping paths; it passes on
    the real code and fails on a planted per-tensor bug, and the deleted per-tensor test
    had been its only guard;
  - a new test checks that `dynamic` stays rejected;
  - `extract --schemes` now rejects anything but `ptq_best` at start-up;
  - stale wording fixed.

  364 passed / 1 skipped (= 364 - 3 deleted + 3 new). *Committed.*
- [x] **R4, BatchNorm-live training and weight-only training removed:**
  - `fit(a_bits=None)` now refuses before any work, and `train --no-freeze-bn` and
    `--a-bits fp` are gone;
  - `analyze_wonly.py` is deleted;
  - BN behaves exactly as under the old default;
  - the gradient-accumulation tests keep a quantized 8/8 cell with pinned ranges and the
    original exactness, and now also check that both sides are really quantized (a fix
    after review, mutation-checked).

  3/3 reviewers OK. 359 passed / 1 skipped. *Committed.*
- [x] **R5, keyless teacher cache removed:**
  - a teacher cache without its `.key` file is now always refused, whatever the caller key
    or seed;
  - the test that asserted the old seed-42 fallback now asserts refusal; a reviewer put the
    exact old fallback back and the test caught it;
  - fixes after review: the key file is written before the cache appears, so a reader can
    never see a cache without its key, and the public docstring states the rule.

  3/3 reviewers OK. 359 passed / 1 skipped. *Committed.*
- [x] **R6, RankMe statistics removed:**
  - `rankme`, `rankme_centred` and `_shannon_rank` are gone from `extract.py` and the
    agreement table; one SVD per cell instead of two;
  - `effective_rank` is unchanged;
  - fixes after review: `effective_rank` was weakly tested, and the deleted RankMe test had
    held the only centring fixture. New tests now pin the exact participation-ratio
    formula (non-flat spectrum) and the centring, and check the table's value against the
    function; each catches its planted bug. The table now calls `effective_rank()`
    directly.

  3/3 reviewers OK. 359 passed / 1 skipped (= 359 - 3 deleted + 3 new). *Committed.*
- [x] **R7, evaluation-time BatchNorm recalibration removed:**
  - `extract --recalibrate-bn` (per-config BN statistics swapped in at extraction, never
    used by any archive run), the `ptq.bn_stats` swap helper, and the quantized path of
    `ptq.collect_bn_stats`;
  - kept: recalibrate-then-fold in `fold_bn` (how T\* is built), `--bn-stats published`
    (pending C6/A7), gate G3 and its stale help text (open question 11);
  - fixes after review: `collect_bn_stats` is now the only thing T\* rests on, and its
    main promise was untested (a per-batch-average estimator, a shifted mean, a 2D input,
    an ignored `n_batches` and a collection pass that overwrote the pretrained buffers all
    passed). 6 new tests pin the population moments at batch sizes 1/4/16, buffers and
    modes left alone, the 2D case and the cap; every planted bug is caught. Stale section
    header in `ptq.py` renamed.

  3/3 reviewers OK. 365 passed / 1 skipped (= 359 + 6 new, none deleted). *Committed.*
- [x] **R8, the `protocol8` condition list removed:**
  - `PROTOCOL_8` and its `CONDITION_SETS` entry are gone from `labels.py`;
    `--figure-conditions` now defaults to `protocol15`, so by default figure 1 and its
    "all 15" companion show the same conditions (whether to drop the duplicate goes with
    the A5 admitted-list file in the evaluation unit; Q9 did not settle it); the figure-1
    table is labelled "figure conditions";
  - a command still passing `protocol8` fails before any probing (`--conditions`: unknown
    condition; `--figure-conditions`: "disjoint");
  - fixes after review: help text, docstring wrap, `auc8`/`sd8` renamed, and a test that
    a retired `protocol8` exits before probing. The retargeted "no endpoint on the figure
    subset" guard was shown to fail on a planted mutant.

  3/3 reviewers OK. 367 passed / 1 skipped (= 365 + 2 new; the PROTOCOL_8 subset test was
  converted, none deleted). *Committed.*
- [x] **R9, the temporary `embed.py`, `embed_cls.py`, `probe_rank.py` deleted:**
  - with their `_slurm.py` entries and the now-dead `figures.transfer_panels`; docstrings
    that described them reworded (`probe_rank_grid`, `_probe_rank`, `probe_rank_cls`,
    `figures`, `marginals`, `examples/pillar0_seeds_report.sh`);
  - kept: `_probe_rank` (shared), `probe_rank_grid`, `probe_rank_cls`, `spectrum`;
  - tests: `test_frozen_transfer.py` keeps only its 3 `spectrum.summarize` (rho@10) tests;
    the `embed --controls` test is gone; `test_probe_rank.py` now tests only the shared
    helpers, with the estimator, fold-seed and planted-rank tests moved onto
    `probe_curve`/`sweep_grid` and the axis tests onto `twin_axes`; the grid's
    "teacher/fp = single-cell sweep" test is re-expressed against `probe_curve`;
  - fix after review: a planted "anchor on the teacher's largest k" denominator passed every
    grid test (the guard lived only in the deleted single-cell file), so a grid test now
    pins the anchor to the unprojected probe and catches it.

  3/3 reviewers OK. 351 passed / 1 skipped (= 367 - 17 deleted + 1 new). *Committed.*

## In progress

- Nothing is running (2026-11-09). Code work is complete and committed (`9d32715`). What
  is left is "On Hendrix" below: the GPU smoke rerun (the user launches it), the data talk,
  PROTOCOL v2, then the first runs. The Gefion profile (`_slurm.py` PROFILES["gefion"])
  stays blank; the Hendrix profile is the one in use.

## Next, on Hendrix (all before publishing)

### Step 3, remaining removals (one commit each)
- [x] R3: `ptq_naive`, per-tensor weights, the `dynamic` activation policy (done 2026-10-22)
- [x] R4: BN-live training and the weight-only mode, plus the temporary `analyze_wonly.py` (done 2026-10-27)
- [x] R5: keyless teacher cache (done 2026-10-27)
- [x] R6: RankMe statistics (done 2026-10-27)
- [x] R7: `extract --recalibrate-bn` and `ptq.bn_stats` (done 2026-10-27; `fold_bn --bn-stats published` stays)
- [x] R8: the `protocol8` condition list (done 2026-10-30)
- [x] R9: the temporary `embed.py`, `embed_cls.py`, `probe_rank.py`, with their tests trimmed (done 2026-10-30)
- Deferred on purpose:
  - [done in step 4 unit 1b] log2 attention probabilities are removed together with the linear-P training build;
  - `ctclip.py` is removed together with the own Merlin index (step 5).

### Settle the open questions (METHOD "Open implementation questions"; full text at the end of `PORTING.md`)
- Decided 2026-11-02 (all logged in METHOD):
  - Q4 (B4: ranges widened to contain 0), Q7 (B8: fit validation bf16, decomposition probe
    fp32), Q8 (F1: decomposition on the holdout);
  - F0 (STL-10 is ablation / theory support), F2 (STL-10 descriptive, mean ± s.d.);
  - Q1 (no within-replicate interval for STL-10), Q3 (STL-10 probes follow D4; qit head
    removed), Q6 (PCA-probe reference = unstandardised probe on the unprojected features),
    Q9 (splits unconditioned; admit a condition only if it passes on every holdout; one
    list file), Q10 (floor in the grid job, Pillar-0 only; no STL-10 floor), Q11 evaluation
    part (automatic condition selection removed), Q13 (raw cosine columns dropped).
- [ ] Still open: open questions 2 (STL-10 budget, data talk), 11 in part (`fold_bn --ckpt`, gate G3), 12 (`--bn-stats published`, with A7) and 14 (A7). Each is decided in `METHOD.md` before the code it touches.

### Step 4, the METHOD changes (one unit each, with tests)
- [x] Quantizer 1a: B2 weight grid, B4 integer zero-point (ranges contain 0), C3 percentile
  meaning (done 2026-11-02).
- [x] Quantizer 1b: B5/B11 linear P with training observers (+ log2 removal + refusing
  silently-unquantized sites), B1b coverage guard (done 2026-11-02).
- [x] Training (done 2026-11-02): C1b i.i.d. sampling, C5 early stopping on with parameters and observers in
  checkpoints, C7 precision in the cache key, C4 dropout/drop-path assert.
- [x] Evaluation (unblocked 2026-11-02; 3a Pillar-0 analysis, 3b geometry arms and 3c STL-10 done 2026-11-03): D5 second endpoint (quantized gap, "both
  required"; Pillar-0), D3 new grid, D6 floor in the grid's own extract job with a floor
  role (Pillar-0 only), D7 raw basis, ratio of means and the unstandardised PCA-probe
  reference (Q6), D8 raw cosine columns dropped (Q13), automatic condition selection
  removed (Q11); STL-10 (F2, descriptive): `analyze_cls` follows D4 (5×5, 5 inner folds,
  nested C) with qit's head removed (Q3), DiD / quantized gap at w4a4 and w3a4 and ρ@10
  written per replicate, `probe_rank_cls` reporting accuracy against k with no retention, and a cross-replicate STL-10 report as mean ± s.d. with no
  verdict, no within-replicate interval and no floor.
- [x] `seeds_report` (Pillar-0, unit 3d, 2026-11-04): the D7 pre-registered ρ@10 verdict (student - teacher at
  W4A4, 95% t-interval over replicates), the D5 quantized gap and the "both required"
  conjunctive verdict; the D6 floor read from the grid's own `probe_results.csv` (no
  `--random-probe` / `--floor-dir`).
- [x] H (done 2026-11-04): split stamps mandatory everywhere, no legacy unstamped path (`open_features`,
  `splits`, `assert_checkpoint_split`, `fit_head`, `finetune`; `merge_features` and
  `seeds_report` read through `open_features`).
- [x] QAT arm (unit A, 2026-11-04): B8 fp32 scoring, E6 best-step observer ranges; rewrite the skipped
  `tests/test_finetune.py:772` on a synthetic split.
- [x] The missing tests (unit B, 2026-11-04): labels masking, train.py end to end, extract.py end to end, the
  sampler, the adapter asserts.

### Step 5, portability
- [x] (unit C, 2026-11-04) Path resolver `rsqr_eval/data/paths.py` (`RSQR_DATA`); no absolute paths anywhere else.
- [x] (unit C, 2026-11-04) Own Merlin scan index, **verified here against the archive's 5,042 names** (needs the
  Hendrix data, see below); then delete `ctclip.py`.
- [x] (unit C, 2026-11-04) A5 admission step from label counts, writing one frozen condition-list file that every
  stage reads (rule form decided, Q9: splits unconditioned, admit a condition only if it
  passes on every replicate's holdout; `splits.draw_replicates`' reject-the-draw rule goes).
- [x] (unit C, 2026-11-04) `python -m rsqr_eval.check_data`.
- [x] (unit C, 2026-11-04) Pillar-0 model code loaded from `data/checkpoints/` (no `~/.cache`).
- [x] (unit D, 2026-11-04) STL-10 split CLI: a stamped `ptq_split.json` per replicate seed, written before training.
- [x] (unit D, 2026-11-04) Slurm cluster profile, with Gefion values left as placeholders; clean out the entries
  for dropped tools.
- [x] (unit D, 2026-11-04) Run chains updated, plus a new STL-10 chain.

**Hendrix `data/` for step-5 testing.** The own Merlin index and `check_data` are verified
here by pointing `RSQR_DATA` (or `data/` symlinks) at a symlink farm in the agreed layout:

| Link | Target |
|---|---|
| `data/merlin/merlin_data` | `<CT-CLIP checkout>/data/merlin_data` |
| `data/merlin/{reports_final.xlsx,zero_shot_findings_disease_cls.csv,metadata.csv,five_years_disease_task.csv}` | `<CT-CLIP checkout>/data/<same name>` |
| `data/stl10/stl10_binary` | `<qit checkout>/data/stl10/stl10_binary` |
| `data/checkpoints/Pillar0-AbdomenCT` | `<archive>/checkpoints/Pillar0-AbdomenCT` |
| `data/torch_home/hub/checkpoints` | `~/.cache/torch/hub/checkpoints` |

CT-CLIP's `merlin_data` also holds two folders that are not volumes (`teacher_cache/`,
`teacher_features_all/`); the index must ignore them.

### Environment (the user's request: an easy venv on Gefion)
- [x] (unit E) A pinned `requirements.txt` (Python 3.12, torch 2.13, transformers 5.15, timm, openpyxl, …).
- [x] (unit E) `scripts/setup_env.sh`: creates `.venv`, installs, checks imports, runs the fast tests.
  The Python interpreter and the torch wheel index are options.
- [x] (unit E) `pyproject.toml`: ship `rsqr_eval` (with `rsqr_eval.models` and `rsqr_eval.data`), not
  only `rsqr`, and declare its dependencies (today: `packages = ["rsqr"]`, torch + numpy).
- [x] (unit E) Tested here: build a fresh environment with it and run the full suite in it.

### Before publishing
- [ ] One short GPU smoke test on Hendrix (the user launches it): coverage guard and
  drop-path assert on the real Pillar-0 and ViT.
  Script: `scripts/gpu_smoke.py` (unit E, 2026-11-05; logic checked on CPU with the two
  STL-10 backbones via its hidden `--cpu-check`). It also times the guard (the open cost
  decision). Data on Hendrix: `data/` holds symlinks to the CT-CLIP, qit, archive and
  torch-cache copies (git-ignored), so `check_data` passes there.
  **Results (2026-11-05, A40, logs in `logs/smoke/`):** ViT all PASS (job 5633). Pillar-0
  (jobs 5633/6220/6244/6250): c4, calib (231 ranges, 96 attention), W4A4 eval under the
  guard in fp32 and bf16 (cosine to FP 0.83), and the planted-matmul negative control all
  PASS; guard cost +7% per Pillar-0 forward, +64% on the small ViT forward (0.05 s).
  Two script faults fixed on the way (student copied before any forward, because of the
  B6 `cpb_mlp` eval memo; eval model freed before training).
  **OPEN: the Pillar-0 quantized TRAINING step OOMs on an A40** (43.8 GiB of 44.4, clean
  GPU, `expandable_segments` on), where the archive's training ran on A40s. Saved-for-backward
  memory on the ViT is the same archive vs port (CPU, within 1.5%, fp32 and bf16), so the
  suspect is a forward-time temporary or something Pillar-0-specific (linear-P observers,
  unit 1b, first). Diagnostic `logs/smoke/memstep.py` (git-ignored) runs the same step with
  the archive's and the port's `rsqr` on one GPU: job `rsqr_memstep`, submitted 2026-11-05;
  Result, job 6256: the ARCHIVE's quantizer OOMs at the same point (forward, 43.92 vs 43.88
  GiB), so the port did not regress. Likely cause: both scripts used the UNFOLDED published
  model, whose 8 stem BatchNorms save fp32 full-resolution inputs for backward; the
  archive's replicates trained the folded T* (`n_bn 0`) on A40s. `gpu_smoke.py` now folds
  Pillar-0's BatchNorms first (T*'s architecture). **Not yet rerun; the fold has never run on a GPU.**
  Rerun on Hendrix (Gefion inaccessible, 2026-11-09): the commands are under "On Hendrix",
  item 2.
- [x] (unit E) Replace the PROTOCOL v1 section references in code, docstrings and `METHOD.md` (e.g.
  "PROTOCOL §6.1") by METHOD item IDs.
- [x] (unit E) `.gitignore` policy for `.claude/` (a session's `settings.local.json`), `runs/` and
  `logs/`.
- [x] (unit E) `pyproject.toml`: the new repo URL, and the version (the user's call: 0.1.0, no URL).
- [x] (unit E; the user's call: kept, Hendrix paths scrubbed) The record files (`CLAUDE.md`, `METHOD.md`, `PORTING*.md`, `PROVENANCE.md`,
  `ROADMAP.md`): keep as is, scrub the Hendrix paths, or move out of the repo. The user
  decides; until then they are exempt from the final check below.
- [x] (unit E) Final check: no `<home>` paths, no data or scan IDs, no credentials; the suite
  green in the fresh environment; README rewritten; `CLAUDE.md` updated.
- [ ] The user pushes to a **private** GitHub repo.

## How a unit is done from 2026-11-04 (the user's call: same rigour on the method, less cost)

**This replaces the three-reviewer procedure below for all remaining work.** The user reads
every number in the reports, so verdict wording, captions and figures get no review effort;
the method gets the same rigour as before.

Remaining units (one commit each):
- **A** QAT arm: B8 fp32 scoring, E6 best-step observer ranges, split stamps on finetune's
  outputs, finetune `--seed` without a default, the skipped pilot-split test rewritten on
  a synthetic split. Needs open question 5 decided first.
- **B** The missing tests: `-1` label masking, `train.py` and `extract.py` end to end, the
  i.i.d. sampler, the adapter asserts.
- **C** Data layer: path resolver (`RSQR_DATA`), own Merlin scan index verified against
  the archive's 5,042 names, `check_data`, Pillar-0 weights from `data/checkpoints/`, the
  A5 admission step writing one frozen condition list.
- **D** STL-10 split CLI, run chains (Pillar-0 updated, STL-10 new), Slurm cluster profile.
- **E** Environment (`requirements.txt`, `setup_env.sh`, `pyproject.toml`, fresh-venv
  suite run) and the publishing cleanup (PROTOCOL refs -> METHOD IDs, `.gitignore`, path
  scrub, records decision). The GPU smoke test is the user's to launch.

Procedure per unit:
1. Baseline copy in the scratchpad, as before. Any method choice goes into METHOD.md first
   and is the user's to make.
2. Implement; targeted tests while working.
3. **Units A-D: ONE combined reviewer** (method correctness against METHOD, before/after
   equivalence of unchanged paths by running both trees, test integrity), with planted
   bugs **only in method logic** (quantizer, training, splits, estimators, endpoints),
   about 10 per unit. No planted bugs in figures, captions or verdict text.
   **Unit E: no reviewer agent**: tests plus a self-diff.
4. Fix, then the full suite once at the end (a second time only if a fix lands after it).
5. Records: one line per unit in ROADMAP (status + log), a METHOD note only when a method
   choice is made or interpreted. PORTING.md / PORTING_trims.md per-bullet tags are no
   longer maintained.
6. Handover in chat: what changed, decisions needed, test count, commit message.
   Still: no git, no job submission, the archive is read-only.

## How a unit is done (steps 3 and 4; superseded 2026-11-04 by the section above)

So far this ran as a Claude workflow. The script lived in Claude's session folder on Hendrix,
not in the repo, so a new session rebuilds it from this description. Use independent
subagents (one implementer, three reviewers) if available; otherwise do each review as a
separate pass.

0. **Baseline copy.** Before implementing, copy the current tree (`rsqr/`, `rsqr_eval/`,
   `tests/`, `examples/` and the top-level `.py`/`.sh`/`.toml`/`.md` files; not `.git/`,
   `data/` or any `__pycache__/`) to a scratch folder. That copy is the pre-unit baseline.
   **Where a unit spec below and `PORTING_trims.md` disagree, the unit spec wins:** it is
   newer and was checked against the current code.
1. **Implement.** One agent changes only what the unit spec says. It edits only this repo
   (the archive is read-only), runs no git, and does not touch the record files (`CLAUDE.md`,
   `METHOD.md`, `PORTING*.md`, `PROVENANCE.md`, `ROADMAP.md`, `data/`). It then runs the full
   suite with the test command under "Resume here". It takes 8-9 min, up to ~25 min on a
   slow NFS day.
2. **Review.** Three independent reviewers:
   - **completeness:** grep the repo for anything referring to the removed code;
   - **collateral:** `diff -u` each changed file against the baseline copy, and check that
     every hunk belongs to the unit and that kept paths keep their behaviour (the diff
     against the archive copy is a secondary check);
   - **test integrity:** only tests of the removed feature were deleted, tests of kept
     behaviour that merely *used* the removed feature are converted rather than deleted,
     nothing was weakened.
3. **Fix** any confirmed issue (at most two rounds), then rerun the suite.
4. **Verify by hand.** List the files that differ from the baseline copy and grep for
   leftovers. Then record the unit in `PORTING.md` -> "Step 3 progress" and here, and give
   the user a commit summary.

**Done** = 0 failed, the same skips (two since unit 2), passed = the previous baseline minus the deleted
tests (every change in the count explained), 3/3 reviews OK, the records updated, and the
commit summary handed over.

### Step-3 unit specs (drafts; re-verify against the code before running)

- **R3: `ptq_naive`, per-tensor weights, `a_policy="dynamic"`.**
  - Remove the `ptq_naive` scheme: `extract.py` (`DEFAULT_SCHEMES`, the `ptq_naive` branch
    and `naive_spec`, the only per-tensor user), `_analysis.py` (`--schemes` default) and
    the `marginals.pick_cell` docstring. **Keep the `--schemes` flag**, with `ptq_best` as
    its only value. `examples/pillar0_seeds_extract.sh` (`SCHEMES` knob) and
    `examples/pillar0_finetune_seeds.sh` (`--schemes ptq_best`) already pass only
    `ptq_best`: no change needed; just confirm.
  - Remove `QuantSpec.w_granularity`: the field and its check, the `per_tensor` branches in
    `weight_absmax`/`quantize_weight`, the `per_channel` flag of `_mse_clip_absmax`
    (`ptq.py` ~220/229; always per channel), the `w_granularity` parameters of
    `candidate_specs` and the policy search, the `fit.py` argument and `verify_quant.py`'s
    print. Reword the "safe only while w_granularity stays per_channel" comments in
    `ptq.py` (BN folding) and `pillar0.py`.
  - Remove `a_policy="dynamic"`: `QuantSpec` (comment and check), the forward (the range
    selection and the `dynamic` branch), the error hint "or use a_policy='dynamic'"; reword the
    module docstring's opening paragraph, which argues from the dynamic quantizer.
    (`ActHistogram.range_for` has no dynamic branch.)
  - Reword the history comments that name removed things: `extract.py` ~260
    (`dynamic_minmax`, R2 leftover), `ptq.py` ~1006 ("the dynamic-minmax baseline before
    it"), `tests/test_ptq.py` ~225 (docstring names `ptq_naive`), `tests/test_analysis.py`
    ~270-271 ("per-tensor weights under a dynamic min-max quantizer").
  - Tests:
    - `test_ptq`: delete `test_per_channel_beats_per_tensor` and
      `test_dynamic_policy_needs_no_calibration`. In `test_bad_specs_are_rejected` (~500),
      drop the `{"w_granularity": "per_group"}` case (the field no longer exists, so it would
      raise `TypeError`, not `ValueError`); this lowers the passed count by one. Drop the
      `per_channel=True` arguments in the `_mse_clip_absmax` calls (~388/390). Rewrite
      `test_observers_only_update_when_asked` with `a_policy="percentile"`: the
      `update_observers=False` half needs a calibration (`calibrate(m, ...)`, otherwise the
      forward raises "no calibrated activation range") and asserts the observers stay not
      ready; the `update_observers=True` half can stay calibration-free.
    - `test_marginals`: keep `pick_cell`'s multi-scheme logic; the two pick_cell fixtures use
      neutral names (`("scheme_a", "ptq_best")`, `("scheme_a", "scheme_b")`).
    - `test_analysis`: the dead cell becomes `teacher`/`w3a4`/`ptq_best` (no collision: the
      live `ptq_best` cell is `w8a8`); select it by config, not by scheme.
    - `test_seeds_report` and `test_probe_rank_grid` (`ptq_naive` rows and arguments), and
      `test_finetune` (spec dicts at ~456/459 carry `w_granularity`).
- **R4: BN-live and weight-only.**
  - `rsqr.fit(freeze_bn=False)` with `_bn_batch_stats`, and `train --no-freeze-bn`
    (`train.py:72`, passed at :194).
  - The `a_bits=None` training path (`BitWidthSampler(a_bits_range=None)`) and
    `train --a-bits fp` (including its `--decomp-cells` check). `QuantSpec(a_bits=None)`
    stays for the fp cell.
  - Delete the temporary `rsqr_eval/analyze_wonly.py`, its `_slurm.py` `RESOURCES` entry,
    and the mentions in the `_analysis.py` and `analyze.py` docstrings.
  - `tests/test_analysis.py`: delete or trim the three tests that use `analyze_wonly`
    (`test_each_entry_point_covers_its_own_grid`,
    `test_an_unknown_config_aborts_instead_of_being_dropped` (subprocess),
    `test_weight_only_run_produces_all_three_figures`); convert the merge tests that use the
    weight-only `WONLY` fixture to a quantized grid (they test kept merge behaviour).
  - `tests/test_fit.py`: delete the BN-live tests; rewrite the gradient-accumulation tests
    (they use a weight-only `(8, None)` cell and pass `freeze_bn=False`) so they still check
    exact batch equivalence.
  - `fold_bn.py:~152`: the `--ckpt` help text mentions a `--no-freeze-bn` run (`fold_bn
    --ckpt` itself is open question 11; only the mention is in R4).
- **R5: keyless teacher cache.**
  - In `fit.py`, `_check_teacher_cache_key`'s `legacy_ok` path (seed-42 contract): a cache
    without a `.key` sidecar is always refused.
  - Fix `tests/test_seed_replication.py:~360` ("legacy contract still honoured").
  - *Adding precision to the key is C7 in step 4, not R5.*
- **R6: RankMe.**
  - `rankme`, `rankme_centred` (and their columns in `extract.py`'s agreement table).
    Readers: `extract.py`'s console column list (~667) only.
  - `tests/test_spectral.py`: delete the RankMe-only tests
    (`test_rankme_exceeds_participation_ratio_on_a_decaying_spectrum`,
    `test_centring_is_what_separates_rankme_from_rankme_centred`,
    `test_matches_published_rankme_formula`); trim, not delete, the mixed ones
    (`test_both_measures_give_k_on_a_flat_spectrum`, `test_collapse_reads_as_one`,
    `test_all_measures_are_scale_invariant`), which also cover `effective_rank`.
- **R7: `extract --recalibrate-bn`.**
  - The flag and its code in `extract.py`, `ptq.bn_stats`, and the spec/calibration path of
    `ptq.collect_bn_stats`. `fold_bn` keeps the FP path.
  - **Keep `fold_bn --bn-stats published`** until the user decides (C6/A7);
    `tests/test_bn_fold_published.py` stays (it uses only the FP `collect_bn_stats`).
  - `fold_bn.py:~161`: `--expect-features` (gate G3) is documented as "features.npz from a
    --recalibrate-bn run". What G3 takes as input is open question 11; leave G3 as it is
    until METHOD decides it.
  - `mem_probe.py` only mentions `collect_bn_stats` in its docstring (~7); it does not use
    `bn_stats`.
- **R8: `protocol8`.**
  - Remove `PROTOCOL_8` and its `CONDITION_SETS` entry in `labels.py`, and the
    `--figure-conditions protocol8` default in `_analysis.py` (it becomes `protocol15`).
  - Update `test_analysis.py`.
  - `PROTOCOL_15` stays until the A5 count rule replaces it (step 4/5).
- **R9: the temporary files `embed.py`, `embed_cls.py`, `probe_rank.py`.**
  - `tests/test_frozen_transfer.py`: keep only its last 3 tests (the only tests of the ρ@10
    helper `spectrum.summarize`), moved off `embed_cls`.
  - `tests/test_randinit.py`: delete the `embed --controls` test.
  - `tests/test_probe_rank.py` and `tests/test_probe_rank_grid.py`: import the shared
    helpers from `_probe_rank` instead of `probe_rank`; delete tests of the single-cell
    stage itself. The equivalence test
    `test_teacher_fp_cell_reproduces_the_single_cell_stage` (`test_probe_rank_grid.py`
    ~60-72) is re-expressed against `_probe_rank.probe_curve`, not deleted.
  - Remove the `embed`, `embed_cls` and `probe_rank` entries in `_slurm.py`'s `RESOURCES`.
  - Then delete the three files.

## Undecided, the user's call

- **A7: DECIDED 2026-11-05, official.** (Was: official (rave) vs reconstructed Pillar-0 preprocessing. Waiting on the user's
  supervisor. C6 (BatchNorm statistics) is tied to it.)
- **`fold_bn --bn-stats published`:** keep until A7 is decided, or remove now. Kept for now
  (C6/A7).
- **The open implementation questions still open:** open questions 2 (STL-10 budget, data talk), 5 (QAT with an mse activation clip, QAT unit), 11 in part (`fold_bn --ckpt`, gate G3), 12 (`--bn-stats published`, with A7) and 14 (A7).
- **From step 4 so far:** the coverage guard's cost (decide after the GPU smoke test;
  PORTING.md "Leftovers from 1b"); `rsqr.fit`'s package-default grid and `_fp_fidelity`'s
  precision (PORTING.md "Leftovers from unit 2").
- **The record files at publish time** (`CLAUDE.md`, `METHOD.md`, `PORTING*.md`,
  `PROVENANCE.md`, `ROADMAP.md`): keep as is, scrub the Hendrix paths, or move out.

## On Gefion (from 2026-11-10; the full Merlin set)

Gefion: partition `defq`, DGX nodes of 8 x H100 80 GB HBM3, 216 usable CPUs and ~2 TB RAM
each, no wall-time limit (default 8 h, so always pass `--time`). Account `iu_0122`: at most
8 GPUs on 1 node at a time. Jobs: `RSQR_CLUSTER=gefion`; hand-over stays a raw
`sbatch --wrap`, launched by the user.

1. [x] **venv** (`.venv`, torch 2.13.0+cu130). Suite on the login node 2026-11-10: 565
   passed, 1 skipped (the CUDA-only test).
2. [x] **Merlin** (AzCopy 2026-11-10: 25,494 / 25,494 transfers, 0 failed; md5 checked by
   AzCopy). `check_data --only merlin`: 25,489 volumes, **25,275 in the index**. The four
   tables match `data/checksums.sha256` (= the Hendrix copies).
3. [x] **Pillar-0 checkpoint**: pinned revision `d73d111` downloaded, all 11 files pass
   `sha256sum -c` (= the archive's). **Provenance (2026-11-10):** weights published once
   (`80f1e2d`, from the UCSF abdomen-CT run `..._ucsf_abd_ct_r384_multiwindow_inpt_ep300__
   exp170`, epoch 22, per `config.json`); later commits README only; `d73d111` = `main`.
   The paper (arXiv 2511.17803) pretrains on UCSF only and uses Merlin's test split as an
   external test set. So the teacher has not seen Merlin in training (PROTOCOL §5.1).
   STL-10 and the ImageNet weights are not downloaded (STL-10 is out of PROTOCOL v2).
4. [x] **Label audit on the full set** (A5): atelectasis `-1` hides >= 49.1% affirmative
   findings (as in the archive); others 1.5-7.9% (PROTOCOL §4).
5. [x] **Slurm**: `PROFILES["gefion"]` = defq / iu_0122 / `gpu:1`, nothing excluded (test).
   `examples/pillar0_seeds.sh` gained `EPOCHS` (default 20) and `N_TRAIN` (default: whole
   train pool; else `train --max-samples N`, a random subset since the train list is in the
   split's random order); dry-run test on the gefion profile.
6. [ ] **GPU smoke on Gefion** (the user launches; commands in the 2026-11-10 handover):
   `scripts/gpu_smoke.py --model pillar0` + the CUDA-only test on one H100, and
   `logs/smoke/loader_bench.py` (git-ignored diagnostic; CPU job) for dataloader
   throughput vs workers and host RAM. Read: driver line, all PASS, `train w4a4 step`
   time, and the bench's steady s/scan per worker count. Together they give a student's
   wall time = epochs x (train + 2 x val scans) x max(GPU step, CPU feed).
7. [x] **Data talk, held 2026-11-11 (the user and the supervisor); METHOD and PROTOCOL
   updated the same day.** Decided: Merlin's official train/val/test split (patient-
   disjoint by the Merlin paper's Table 1 arithmetic); test = official test (5,082, fixed
   for every replicate); val = official val (5,018): probes fit on all of it, early stopping
   on a seeded 1,000 of it; calib/dev 256/256 from official train, not trained on; train =
   the rest (14,663); admission 50/50 on val and test (21 conditions); cosine per optimizer
   step over the Hendrix pilot's step count (details open); probes: C by CV on val, refit
   on val, scored once on test (details open).
   - [x] **Split unit** (2026-11-11): `splits --official` (base split with `val_names` and
     `earlystop_names`, admission on val + test), `merlin_index.official_split`,
     `split_fingerprint` covers val only when present (old splits keep their ids),
     disjointness for val, `rsqr.fit(val_dataset=)` and `train` validating on the split's
     early-stopping scans, `extract --feature-set val`; `tests/test_official_split.py`.
     Draw checked in a scratch dir on the real tables: train 15,175 / val 5,018 / test
     5,082, 21 admitted, r1-r3 split ids e8e7a89f8b1d / 029d90b99d2c / 1ae6c27f3607
     (calib/dev carved with seeds 1-3).
   - [x] **Scheduler unit** (2026-11-11; METHOD A4, C2b, C5, the user): 36,540 optimizer
     steps (the pilot's 20 × 1,827, batch 1); cosine stepped after every optimizer step;
     validation every 3,654 steps (10 rounds), window 3 / patience 3 rounds. `rsqr.fit`
     step mode (`max_steps`, `val_every`; a fresh loader per round over a seeded
     pass-by-pass order, so a round's workers exit before validation), `train
     --max-steps/--val-every`, `examples/pillar0_seeds.sh` MAX_STEPS/VAL_EVERY and
     `--patience 3`; `tests/test_step_schedule.py`. Epoch mode unchanged.
   - [x] **Probe unit** (2026-11-11; METHOD D4/D7, the user): C by stratified 5-fold ×
     5-repeat CV on val, refit on all of val, scored once on test; swept C and the
     nested-in-holdout estimator dropped (one estimator, `val_fit`); PCA-truncated probes the
     same per k; teacher-FP basis on test (ρ@10 unchanged). `probing.val_fit_auc`;
     `analyze` and `probe_rank_grid` take `--fit-features` (val) and refuse a val file of
     another split, cells, floor nets, labels, GPU type, or sharing a scan with test;
     `seeds_report` reads `val_fit` only and refuses older outputs (endpoints, signal
     retained, summary_by_cell, PCA probes); the extract job runs test then val on one card,
     reusing calibration and policies (`--skip-selection`); STL-10 and QAT code unchanged.
     (Extract wall time: superseded by the split-extraction unit below.)
   - [x] **Split extraction** (2026-11-11; METHOD A9 "one job" -> "one GPU type, enforced",
     the user): per replicate fold -> {train, teacher part (T* + 3 floor nets: E1, E2, test,
     val)}; train -> student part; both -> CPU merge (`merge_features` directory mode into
     `grid`/`grid_val`, agreement recomputed, provenance with the common GPU; refuses mixed
     GPU types, splits, policies, calibrations, config sets) -> analyze. Shared chain code in
     `examples/lib/pillar0_extract.sh`; `pillar0_seeds.sh` queues the whole replicate.
     One job vs two jobs + merge bitwise identical on CPU (tiny backbone).
   - [x] **PTQ search cut** (2026-11-11; METHOD D2, the user): 10 candidates (weights minmax,
     mse × activations mse, p99.99, p99, p95, p90) instead of 30. Wall time per replicate
     on one H100 (estimates from the add-on's measured 1.1-1.3 s per fp32 forward): teacher
     part ~26-31 h with one floor net (default 64 h) beside training (~20-25 h); student part
     ~23-27 h (default 56 h) after it; end to end ~2 days plus CPU analysis.
   - [x] **One floor net** (2026-11-11; METHOD D6, the user): `FLOOR_SEEDS` (default `0`) in
     the chain lib; more seeds can be extracted later and merged.
   The pre-talk background, kept for the record:
   - A3 holdout. Admitted conditions at 50/50 over seeds 1-3 (the real `splits` draw, run
     2026-11-10 in a scratch dir, labels only): 2,500 -> 13; 3,750 -> 17; 5,000 -> 19;
     7,500 -> 25; 10,000 -> 28 (thrombosis and AAA never pass).
   - A4 budget. Launchable without new code: (a) the whole train pool at E epochs
     (`EPOCHS=E`; at 20 epochs ~11x the pilot's steps, one job of several days, **no
     resume**); (b) a fixed random training subset (`N_TRAIN=2030` reproduces the pilot's
     step count, lr and schedule exactly; ~1 day). Anything stepped by optimizer steps
     rather than epochs (C2b/C5 in steps) or resume (C8) needs code first.
   - Patient overlap across splits (no patient id): disclose (PROTOCOL §13.11) or decide
     another route.
   - The Hendrix runs on the 5,042 set (job 1447, the L40S copy of r1) are superseded by
     A2: cancel or record their status.
8. [ ] **Launch.** Done 2026-11-11: `splits --official --replicates 3 --out
   runs/pillar0_seeds` (the user; 21 admitted, r1-r3 seeds 1-3, 1,000 early-stop scans
   each); PROTOCOL §4 filled from it; `preproc_view` skipped (the user's call; it checked
   the preprocessing, which is unchanged since unit F). Left: **the user commits PROTOCOL
   v2** (the pre-registration) -> `RSQR_CLUSTER=gefion bash examples/pillar0_seeds.sh
   --submit` (fold, train, both extract parts, merge, analyze) ->
   `examples/pillar0_seeds_report.sh`.
9. [ ] **Add-on, outside METHOD/PROTOCOL: backbone comparison** (2026-11-11, the user's
   request): Pillar-0 vs Merlin vs nnFoundation CNN/ViT, pretrained and random init (D6
   rule), fp32 frozen features + D4 nested probes, Merlin's official test split (5,082
   scans, 23 conditions at 50/50). Code, choices and run commands:
   `addons/backbone_compare/README.md`. Built and tested on CPU (10 tests; real-scan
   forward of all four, pretrained + random, finite). Weights downloaded and verified
   (`addons/backbone_compare/checkpoints.sha256`). Left: the user runs install/step 1,
   the GPU smoke, then `submit.sh --submit`.

## On Hendrix (the experiments; decided 2026-11-09; superseded 2026-11-10)

Gefion is inaccessible. The user and the supervisor decided on 2026-11-09 to run the
experiments on Hendrix, from this repo, until further notice. This section replaces the
former "On Gefion" list; if Gefion comes back, its items (downloads per `data/README.md`,
the `gefion` Slurm profile) return with it. Job hand-over stays as in the ground rules: a
raw `sbatch --wrap`, launched by the user.

1. [ ] **venv.** `bash scripts/setup_env.sh` (default CUDA 13.0 wheels). Driver check: the
   2026-11-05 smoke jobs ran `torch 2.13.0+cu130` on Hendrix A40s (hendrixgpu03fl), so the
   A40 driver takes the cu130 wheel. The H100 node (hendrixgpu16fl) has not run this wheel
   yet; the smoke jobs below print `nvidia-smi`'s driver version first.
2. [ ] **GPU smoke rerun** (the user launches it; ~5 min each). From the repo root:
   ```
   X=hendrixgpu05fl,hendrixgpu06fl,hendrixgpu09fl,hendrixgpu10fl,hendrixgpu11fl,hendrixgpu12fl,hendrixgpu13fl,hendrixgpu17fl,hendrixgpu18fl,hendrixgpu19fl,hendrixgpu20fl,hendrixgpu22fl
   W="source $PWD/.venv/bin/activate && cd $PWD && (nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true) && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u scripts/gpu_smoke.py"
   S="--job-name=rsqr_gpu_smoke --output=logs/smoke/rsqr_gpu_smoke-%j.out --error=logs/smoke/rsqr_gpu_smoke-%j.out --mem=128G --cpus-per-task=6 --time=01:00:00 --exclude=$X"
   sbatch $S --gres=gpu:a40:1  --wrap="$W --model pillar0"        # does the folded T* step fit an A40?
   sbatch $S --gres=gpu:h100:1 --wrap="$W --model pillar0"        # peak without the 44.4 GiB ceiling + H100 driver
   sbatch $S --gres=gpu:a40:1  --wrap="$W --model stl10_vit_b16"  # ViT in the new venv
   ```
   **Result, job 9876 (H100 PCIe 80 GB, driver 610.57.04, cu130 works): all checks PASS**
   with the fold: c4, calib (231 ranges, 96 attention), W4A4 eval fp32/bf16 (cosine to FP
   0.76/0.77), guard negative control, train. **Folded W4A4 train-step peak 40.1 GiB** (FP
   step 27.0), under the A40's 44.4 GiB. Guard cost +19% per Pillar-0 forward on the H100
   (0.47 → 0.55 s). The A40 Pillar-0 job (9875) and the A40 ViT job (9877) were still
   queued on 2026-11-09.
   What to read: the line `folded 8 BatchNorm layers`, then `train w4a4 step peak`. The
   archive's folded replicates peaked at 42.11 GB (39.2 GiB) on A40s; an A40 has 44.4 GiB.
   If the A40 run still OOMs, training goes to the H100 node (4 cards, one node) and the
   `gres_large` profile value changes; that is a capacity question for the data talk.
3. [ ] **The data talk, re-scoped to Hendrix.** **Universe decided 2026-11-09 (the user):
   option A, the 5,042 scans, with storage and compute as a paper limitation. The required
   check passed: the label balance matches the full set (METHOD A2; 0/30 conditions differ,
   Fisher + Holm).** **Also decided 2026-11-09: D5 n = 3; the QAT arm (E) is not run;
   A9 no GPU type required** (METHOD log). Still open: A3, A4/C2b/C5, A5 threshold, Merlin's
   split column, open question 2 (STL-10 budget; whether STL-10 also drops to 3 replicates).
   The rest of this item is the background that decision was made on. Settles every `OPEN (data talk)` item in
   `METHOD.md`: universe (A2), split sizes (A3), budget (A4, C2b stepping, C5 window and
   patience), condition threshold (A5), replicates (D5), QAT conditions, budget and
   validation size (E1, E3, E5), STL-10 budget (open question 2). Facts (2026-11-09):
   - **Data here:** 5,097 Merlin volumes, 597 GB, under the CT-CLIP checkout in home;
     `check_data` passes (5,042 in the index, 55 without a report or label row). Home has
     136 GB free of 1 TB. The full set is ~25.5k scans, ~3 TB. No project storage yet:
     `/maps/projects/ml` (the ML section's project) has per-person folders but none for this
     user, and no write access; it has to be requested.
   - **GPUs (sinfo 2026-11-09), partition `gpu`, 2-day job limit:** A40 48 GB: 9 usable
     cards on one node (hendrixgpu03fl; hendrixgpu22fl's 4 are excluded as flaky). H100:
     4 cards on one node (hendrixgpu16fl). L40S 48 GB: 16 cards (hendrixgpu23-26), never
     used by this project. A100s are never requested for `large`/`pinned` (40 and 80 GB
     cards share one gres name).
   - **Training cost:** the archive's students took 40:05-40:15 on an A40 for 20 epochs ×
     2,030 scans (data-loading bound). `rsqr.fit` has **no resume**: one student has to
     finish inside one 48-hour job.
   - **Conditions admitted at A5's 50/50 rule** (label counts only; 5 random holdouts,
     scratch simulation, not the `splits` draw): 5,042 set with a 2,500 holdout: 13-15
     (osteopenia, prostatomegaly and renal_hypodensities sit at 45-49 positives in the worst
     draw; the `splits` seeds 1-5 admit the archive's 15, METHOD A5). Full set: 12 at a
     2,500 holdout, ~19 at 5,000, ~28 at 10,000. Extraction cost grows with the holdout.
   - **The options:**

     | | A. the 5,042 set (here now) | B. full set, 20 epochs | C. full set, the archive's step count |
     |---|---|---|---|
     | Storage | none new | ~3 TB project storage, ~2.4 TB AzCopy download | as B |
     | Student | ~40 A40-h, fits one job | ~400 A40-h: ~9 chained jobs | ~40 A40-h (~2 passes over ~20k scans) |
     | 5 students | ~200 A40-h | ~2,000 A40-h on 9 cards | ~200 A40-h |
     | New code | none | resume (model, Adam, schedule, observers, early-stop window, loader position; C8) | validation every N steps (C2b/C5 in steps) |
     | lr 3e-5 (A10) | same step count as tuned | 10× the steps it was tuned for (A4) | same step count |
     | METHOD changes | A1/A2 (not the full set); D7's "out-of-sample" wording; E1 disclosure | A4/C2b/C5 values | A4, C2b, C5 restated in steps |

     Consequences of A to disclose: these are the scans the archive was run on. The lr
     was chosen on a pilot holdout from them (v1 limitation 8). D7's ρ@10 test becomes a
     new-replicate test on the same scans, not new data. E1's "label counts only, never a
     known difference" holds only formally, since the archive's QAT results on these scans
     are known.
4. [x] **Data check on Hendrix:** `check_data` passed 2026-11-09 (`data/` = symlinks to
   the CT-CLIP, qit, archive and torch-cache copies).
5. [ ] **Official preprocessing check** (METHOD A7): run
   `python -m rsqr_eval.preproc_view --split <a ptq_split.json> --n 2 --out <dir>` (CPU) in
   the new venv before the first fold. Each scan should read ~0.2 s.d. "official" and ~5-6
   s.d. "official+norm". Unit F checked it on Hendrix with the archive's venv.
6. [x] **Slurm (unit G, 2026-11-09; METHOD A9).** No card type is pinned. `large`
   (train, finetune, mem_probe) = `gpu:1` without the A100 nodes: an A40, L40S or H100, 29
   cards instead of 9. `any` (fold_bn, extract) = `gpu:1`. Every GPU stage leaves out the
   pre-Ampere nodes and hendrixgpu22fl. `merge_features` refuses grids extracted on
   different GPUs. Replicate defaults are 3 in the Pillar-0 chains, `splits` and
   `seeds_report`.
7. [ ] **Decision before PROTOCOL v2 can be committed** (besides the data talk): C6 (T\*
   by recalibrate-and-fold or by the published statistics). METHOD C6 asked for this to be
   revisited once A7 was decided, and A7 is decided. Open questions 11 and 12 go with it.
   (E8 is moot: the QAT arm is not run.) Also still the user's: the coverage guard's cost
   (+7% A40, +19% H100 per Pillar-0 forward).
8. [ ] **PROTOCOL v2.** Draft written 2026-11-09 (`PROTOCOL.md`); every value still open is
   marked `[DATA TALK]` or `[DECIDE]`. Fill them in, then the user **commits it before the
   first experiment job**. The smoke tests and CPU data checks are not experiment jobs.
9. [ ] First runs (the user launches them).

## Log

| Date | What |
|---|---|
| 2026-10-20 | Port decided; `METHOD.md` draft 1 |
| 2026-10-21 | `METHOD.md` draft 2; official Pillar-0 preprocessing found (A7); data layout and checksums; keep/drop list approved; snapshot committed; R1 committed; R2 committed; this roadmap created |
| 2026-10-21 | Record files reviewed (cold start, fact check, consistency) and fixed; unit procedure gains a baseline copy (step 0) and a "done" rule; R3-R9 specs re-verified against the code. Not yet committed. |
| 2026-10-22 | Records committed (`27e8a13`); R3 done (3/3 reviewers; added a per-channel weight test and a start-up `--schemes` check); awaiting commit |
| 2026-10-27 | R3 committed; R4 done (3/3 reviewers; quantization-engaged check added to the accumulation test); awaiting commit |
| 2026-10-27 | R4 committed; R5 done (3/3 reviewers; key now written before the cache; docstring); awaiting commit |
| 2026-10-27 | R3 (`d8018c6`), R4 (`93b1cb2`), R5 (`afcec22`) confirmed in git log; R6 done (3/3 reviewers; effective_rank now pinned by formula, centring and table-value tests); awaiting commit |
| 2026-10-27 | R6 committed; R7 done (3/3 reviewers; `collect_bn_stats` now pinned by 6 tests); awaiting commit |
| 2026-10-30 | R7 committed; R8 done (3/3 reviewers; retired-name exit test added); awaiting commit |
| 2026-10-30 | R8 committed; R9 done (3/3 reviewers; grid retention-anchor test added); step 3 complete; awaiting commit |
| 2026-10-30 | R9 committed; flaky-test fix done (3/3 reviewers; cause was a 4th-decimal tie plus pandas 3 `read_csv` 1-ULP drift, not only the seed; `did_per_condition` sign test added); awaiting commit |
| 2026-11-02 | Q4, Q7, Q8 decided (METHOD log). Step 4 unit 1a done (3/3 reviewers; `ActHistogram.mse` pre-clamp bug found by two reviewers and fixed; four pinning gaps closed); awaiting commit |
| 2026-11-02 | Unit 1a handed over (commit not visible to Claude). Unit 1b done (3/3 reviewers; lazy attention observers in quantized passes, in-place GEMMs, nested guards fixed; 13 surviving mutants closed); guard cost flagged for the user; awaiting commit |
| 2026-11-02 | Unit 1b committed. Unit 2 done (3/3 reviewers; validation check moved before the teacher pass; 10 surviving mutants closed); package-default grid and `_fp_fidelity` precision flagged for the user; awaiting commit |
| 2026-11-02 | Unit-3 questions settled with the user: F0 (STL-10 is ablation / theory support), F2 (STL-10 descriptive), Q1, Q3, Q6, Q9, Q10, Q11 (evaluation part), Q13 (METHOD log). Records aligned and cross-checked by a consistency reviewer. |
| 2026-11-03 | Unit 3a (Pillar-0 analysis) done after an overnight pause (3/3 reviewers, interrupted reviews re-run; role/teacher-floor fixes; 6 more surviving mutants closed); awaiting commit |
| 2026-11-03 | Unit 3b (geometry arms) done (3/3 reviewers; raw basis + unscaled anchor exact on every cell; floor-net retention; edge cases and a pre-existing figure crash fixed; 34 mutants, every reachable one caught); C-grid pin-rate observation recorded for the user; awaiting commit |
| 2026-11-03 | Unit 3c (STL-10) done (3/3 reviewers; analyze_cls on D4 with qit's head removed, endpoints.csv, probe_rank_cls raw basis / accuracy only, new seeds_report_cls; duplicate-replicate and stale --figures-only holes fixed; 86 mutants, every reachable one caught); awaiting commit |
| 2026-11-04 | Unit 3d (seeds_report) done after an overnight pause (3/3 reviewers; real producers -> report cross-checked exactly; missing-conditions.json and unknown-student holes fixed; 38 mutants, every reachable one caught); D7 one-sided reading confirmed by the user 11-04; awaiting commit |
| 2026-11-04 | Unit H (split stamps mandatory) done (3/3 reviewers, two resumed after a usage limit; stamped inputs unchanged bit for bit; copied-policy, missing-features and seed-consistency holes closed; 58 mutants, every reachable one caught); awaiting commit |
| 2026-11-04 | Unit A (QAT arm) done under the slim procedure: B8 fp32 scoring, E6 selected-step ranges, Q5 frozen mse ranges, finetune outputs stamped, --seed required, pilot-split test rewritten; 1 combined reviewer, no method bugs, 16 mutants all caught after 3 added tests; 515 passed, 1 skipped |
| 2026-11-04 | Unit B (missing tests) done: tests/test_pipeline_e2e.py (labels A6, train and extract end to end on the tiny backbone), extract --allow-cpu, labels blank -> -1 and out-of-range refused; sampler and adapter asserts were already covered; 1 combined reviewer: code correct, tests strengthened until all 26 + 1 mutants caught; 520 passed, 1 skipped |
| 2026-11-04 | Unit C (data layer) done: paths resolver, own Merlin index (5,042 = archive, same as CT-CLIP's code), Pillar-0 code/weights from data/checkpoints (state_dict identical to the archive's), check_data, splits writes conditions.json (admits the archive's 15 on its data), --conditions required, protocol15 retired, ctclip.py deleted; split draw made order-independent; 1 combined reviewer, 22 + 7 mutants all caught after fixes; 531 passed, 1 skipped |
| 2026-11-04 | Unit D done: _slurm STAGES + PROFILES (hendrix values; gefion blanks refuse), `python -m rsqr_eval._slurm flags`, extract pinned to one GPU type; Pillar-0 scripts on the profile (job bodies unchanged); stl10_splits; examples/stl10_seeds.sh; fit marks results.json `completed`; 1 combined reviewer, no number-changing bug, 15 + 8 mutants all caught after fixes; 551 passed, 1 skipped |
| 2026-11-05 | Unit E done (no reviewer, per the slim procedure): pinned `requirements.txt`, `scripts/setup_env.sh`, `pyproject.toml` 0.1.0 shipping `rsqr_eval`, PROTOCOL v1 refs -> METHOD IDs, `.gitignore`, paths and a scan id scrubbed, README and `CLAUDE.md`; 551 passed / 1 skipped in the repo and in a fresh venv. Two suites at once thrash an 8-core node unless each is pinned to 4 threads. Awaiting commit. |
| 2026-11-05 | Unit F done: official (rave) preprocessing in `pillar0.py`, bitwise equal to the archive's `pillar0_rave` on a real scan; reconstruction removed; `preproc_view` ported (reproduces the archive's BatchNorm-fit numbers); SimpleITK read errors made retryable; rave pinned in the environment; 13/13 planted bugs caught; one reviewer (no bugs; installed-commit test, ITK pins in a chained body, Pillow pin, non-skippable retry test fixed). 556 passed / 1 skipped. Awaiting commit. |
| 2026-11-09 | Gefion inaccessible: the experiments move to Hendrix (the user and the supervisor). "On Gefion" becomes "On Hendrix"; venv built; smoke rerun commands handed over (A40 + H100 Pillar-0, A40 ViT); data talk re-scoped with Hendrix facts (storage, GPUs, no resume, admission counts, options A/B/C); PROTOCOL v2 drafted with `[DATA TALK]`/`[DECIDE]` blanks. |
| 2026-11-09 | Universe decided (the user): the 5,042 Hendrix scans; storage/compute a paper limitation. Representativeness check vs the other 20,233 labelled scans passed (0/30 conditions differ in positive/negative balance, Fisher + Holm; masking and Merlin split mix too). Recorded in METHOD A2 and PROTOCOL §2/§13. |
| 2026-11-09 | H100 smoke (job 9876) all PASS with the fold: train-step peak 40.1 GiB. Decided (the user): D5 n = 3, QAT arm not run, A9 no GPU type (METHOD log, PROTOCOL). Unit G: Slurm profile unpinned (train on any 48 GB+ bf16 card, no A100 node; extract on any), `merge_features` GPU guard + test, replicate defaults 3 (Pillar-0 chains, `splits`, `seeds_report`), tests updated. |
| 2026-11-09 | No verdicts (the user; METHOD D5/D7): `seeds_report` prints headline quantities with 95% t-intervals and no REPLICATED/lower-bound calls; sign/Wilcoxon p-values dropped from `analyze`/`endpoints.csv`/`seeds_report`; PROTOCOL §8 is "headline quantities", fixed in advance, no success criterion. Tests rewritten (no verdict words or p-values anywhere in the report). |
| 2026-11-09 | Pillar-0 only for now (the user): C5 patience 5 (window 3; `train.py` default, chain explicit, e2e test); STL-10 out of PROTOCOL v2 (amendment later). Left before the commit: confirm A3/A4/A5/A2 defaults, C6, then splits -> conditions -> preproc_view -> commit. |
| 2026-11-09 | Defaults recorded (the user): A3 2,500/256/256, A4 20 epochs, C2b per-epoch cosine, A5 50/50, Merlin split column unused, guard on; C6 recalibrate-and-fold kept (as in pilot jobs 2511/4490-4492). PROTOCOL v2: only the condition list left. Granularity check on the real Pillar-0 (T* architecture, CPU, scratch script): in the training path (`_quant_ctx`) and the evaluation path (`quantized_forward`, minmax and mse), every one of 261 quantizable layers (158,464 output channels; 73 exempt at 8 bits) hands its GEMM a weight quantized with its own per-output-channel scale. Activations are per-tensor by design (B4). |
| 2026-11-09 | A40 smoke: Pillar-0 (9875) and ViT (9877) all PASS; Pillar-0 folded train-step peak 40.1 GiB on the A40 (fits 44.4), forward 1.2 s (guard +8%). Loader profile (CPU, 3 scans, one thread): read 1.2-2.3 s, resample 1.1-1.6 s, HU round trip + z fit 3.4-5.0 s, 11 windows 5.8-7.7 s, 2.49 GB hand-over ~1.5-2 s: ~14-17 s per scan per worker, i.e. ~3.5-4 s/scan with 4 workers, = the pilot's steady 3.4 s/step. Pilot 4490 (A40): teacher pass 3.2 h, epoch 1 2.7 h, epochs 2-5 ~1.75 h -> 20 epochs ~44 h. `gpu_smoke.py` now times the W4A4 training step (input on the GPU). |
| 2026-11-09 | Splits drawn by the user (seeds 1-3, holdout 2,500): 16 conditions admitted; PROTOCOL §4 filled, PROTOCOL v2 complete (awaiting commit). `preproc_view` on r1 holdout scans: 0.14-0.21 s.d. official, 5.3-6.4 normalised (as expected). Dataloader workers: `rsqr.fit(num_workers=)` (default 4, recorded in results.json, not in the config hash), `train --workers` (default 4); `examples/pillar0_seeds.sh` WORKERS=12 with WORKERS+2 CPUs and max(128, 8*WORKERS+64) GB; tests for the pass-through, the refusal of a negative count and the chain's sizing. H100 estimate for one student at 12 workers ~20 h (16-28 h); at 4 workers ~44 h on any card. Step-timing smoke jobs 138-140 queued. |
| 2026-11-10 | r1 train job 408 (H100, 12 workers, 160 GB) killed by the host-RAM limit (`OUT_OF_MEMORY`, 57 oom-kill events) at the first validation after epoch 1, 1 h 55 min in; teacher cache written and kept, output moved aside to `s_rand_lr3e-5.oom408`. Cause: up to 2 queued 2.49 GB volumes per worker plus a pinned copy of each, with all 12 workers building at once in validation; the 8 GB/worker rule was never tested at 12. Resubmit 1447 (320G) waits for the one H100 node (full until ~11-11 evening). Added: `rsqr.fit(prefetch_factor=, pin_memory=)` and `train --prefetch-factor/--no-pin-memory` (throughput and RAM only, recorded in results.json, not in the config hash; tests); `examples/pillar0_seed_l40s.sh`: a self-contained copy of one replicate in `runs/pillar0_seeds_l40s/r<N>` (inputs copied from `runs/pillar0_seeds`, teacher cache recomputed; L40S, 6 workers, prefetch 1, no pinning, 96G; jobs `rsqr_*_r<N>_l40s`: train, then extract and analyze afterok), so it runs in parallel with the H100 job 1447 for the same replicate. **Open (the user): which of the two r1 runs is the replicate of record, decided before either result is seen.** Suite: 565 passed, 1 skipped (full run 564 + the replaced chain test, rerun alone). |
| 2026-11-10 | On Gefion (A2 = full Merlin set, the user). Verified: Merlin download complete (25,275 in the index, tables = Hendrix sha256), Pillar-0 `d73d111` downloaded and sha256-identical, provenance = UCSF-only training (no Merlin). Label audit re-run on the full set. `_slurm` gefion profile filled (defq / iu_0122 / gpu:1); `pillar0_seeds.sh` `EPOCHS` / `N_TRAIN` knobs; 2 tests (gefion profile, gefion chain dry run). Admission per holdout size counted (2,500 -> 13 ... 10,000 -> 28). PROTOCOL v2 redrafted for the full set with `[DATA TALK]` blanks (A3, A4, §4). `logs/smoke/loader_bench.py` written (git-ignored). GPU smoke on Gefion handed over. |
| 2026-11-10 | Gefion smoke jobs 538568/538569 died at once: `source: not found`. `sbatch --wrap` runs `/bin/sh`, which is dash on Gefion (bash on Hendrix). Every job prefix used `source`: all six `examples/*.sh` chains and `_slurm.submit`, so the training chain would have died too. Now POSIX `. .venv/bin/activate`. Tests: each script's job prefix, the Pillar-0 chain's captured `--wrap` bodies (fake sbatch) and the `--submit` body are run under dash; each fails with `source` planted back. Smoke resubmission script `logs/smoke/submit_gefion_smoke.sh` (git-ignored). 575 passed, 1 skipped. |
| 2026-11-10 | **Gefion smoke, job 538571 (dgx150, H100 80GB HBM3, driver 580.126.09, cu130 works): all checks PASS**; CUDA-only test passes. W4A4 train step 1.36 s (input on GPU), peak 40.1 GiB (= Hendrix); bf16 W4A4 forward 0.325 s, guard +15%; W4A4 cosine to FP 0.70 on this smoke's 2 calibration scans (not comparable with Hendrix's 0.76: different first scans of a different index). Loader bench 538572 (prefetch 1, no pin): 16 workers 0.51 s/scan (67 GB RSS), 32 -> 0.45 s (118 GB), 48 -> 0.43 s (163 GB): a plateau near 2.3 scans/s, so training is GPU-bound from ~16 workers. Estimated student wall time (1.5 s per train scan, 2 x 0.45 s per val scan per epoch): pilot-size pool (2,030) ~16 h for 20 epochs; whole pool at holdout 2,500 / 7,500 / 10,000 ~7.4 / 5.8 / 4.9 days for 20 epochs. `pillar0_seeds_extract.sh` gained `EXTRACT_TIME`. |
| 2026-11-10 | Test warnings reviewed (2,511 per suite run): numpy "Degrees of freedom <= 0" came from `_analysis.paired_sd_lines` taking an sd over 1 repeat in 8 tests that run `--repeats 1` (real runs use 5); now guarded like `sd_pivot` (prints n/a; report text only). The rest: fork-in-a-threaded-process (DataLoader workers; see the handover), pin_memory without a GPU (CPU tests only), pydicom/timm deprecations (third-party, versions pinned). |
| 2026-11-10 | Dataloader timeout (the user's call, after the fork() warning): `rsqr.fit.LOADER_TIMEOUT` = 600 s on every loader with workers (fit's teacher-cache, train and val loaders; `extract`; `fold_bn`), so a hung worker raises instead of holding a job until `--time` (Gefion has no wall-time limit). Slowest legitimate batch ~1 min (I/O retry backoff ~30 s + preprocessing; first batch at 48 workers 32.5 s). `fit(loader_timeout=)`, `train --loader-timeout` (0 = wait forever); recorded in results.json, not in the config hash; no result changes. Tests: pass-through to all three fit loaders and results.json, a stalled worker fails fit in ~2 s, negative/NaN refused, train/extract/fold_bn carry it; 3 planted bugs all caught. 578 passed, 1 skipped. |
| 2026-11-11 | **Data talk (the user and the supervisor): Merlin's official split.** METHOD A2/A3/A4/A5/C2b/C5/C8/D4/D5 and PROTOCOL §2/§4/§5.2/§7/§8/§12/§13 updated (scheduler and probe details left `[DECIDE]`). Split unit: `splits --official`, `merlin_index.official_split`, val/early-stop in the split (fingerprinted only when present), `rsqr.fit(val_dataset=)`, `train` on the early-stopping scans (refuses an official split without them), `extract --feature-set val`; `tests/test_official_split.py` (34). 1 combined reviewer: no method bug; the no-val path is identical to the baseline (split ids, cache key, config hash, loss curve, checkpoint bitwise); 22 mutants, 17 caught, the 5 survivors closed with 5 tests, plus 1 for the new refusal. Fixes: train refuses val without early-stop scans; fit docstring on its cache key; help texts. Suite: 612 passed, 1 skipped, 0 failed. |
| 2026-11-11 | **Scheduler unit** (METHOD A4/C2b/C5, the user): 36,540 optimizer steps (the pilot's 20 × 1,827), cosine stepped per optimizer step, validation every 3,654 steps (10 rounds), window 3 / patience 3 rounds; PROTOCOL §5.2/§12 filled. `rsqr.fit` step mode (`max_steps`, `val_every`, `_PassOrder`, `_train_steps`; one loader per round so its workers exit before validation), `train --max-steps/--val-every`, chain MAX_STEPS/VAL_EVERY/--patience 3; step mode records `epochs` as unset. `tests/test_step_schedule.py` (16), `tests/test_chains.py` updated. 1 combined reviewer: no method bug (LR checked after every step in 5 setups, max error 2e-19); epoch mode identical to the baseline in 5 setups (curves, checkpoint sha, cache key, config hash); 14 mutants, 9 caught, the 5 survivors (incl. per-micro-batch scheduler, missing 1/accum, accum ignored) closed by 5 tests. 628 passed, 1 skipped. |
| 2026-11-11 | **Probe unit** (METHOD D4/D7, the user): C by 5-fold × 5-repeat CV on val, refit on val, scored once on test; swept and nested-in-holdout estimators dropped; PCA probes the same; basis on test. Implemented by one agent from a written spec (`probing.val_fit_auc`, `analyze`/`probe_rank_grid --fit-features`, `seeds_report` on `val_fit` only, extract chain test + val in one job, L40S chain too); dead helpers removed (`repeat_auc`, `sd_pivot`, `paired_sd_lines`, `nested_configs`). 1 combined reviewer: no method bug; STL-10/QAT outputs hash-identical to the baseline (56 files); 26 mutants, 24 caught, the 2 survivors (L40S chain) closed by a test. Hardening after review: val/test GPU-type check, `val_fit` stamp in the PCA-probe CSVs (refused by `seeds_report` and `--figures-only` when missing). 664 passed, 1 skipped. |
| 2026-11-11 | **Split extraction** (METHOD A9 relaxed to one GPU type, enforced; the user) and **PTQ search cut to 10 candidates** (METHOD D2; the user). Extraction split implemented by one agent from a spec (merge directory mode, agreement recompute, chain lib, both chains); reviewed by one agent: no method bug, single-job outputs byte-identical to the baseline, 26 mutants, 23 caught, 1 equivalent, 2 survivors closed by 2 tests; plus a refusal of parts with different config sets (review gap) and METHOD/PROTOCOL wording "identical up to GPU kernel nondeterminism". Candidate cut: `rsqr/ptq.py` default list, edge warnings kept, a test pins the list, one test offers min-max explicitly. Suite: 684 passed, 1 skipped. |
| 2026-11-11 | D6: one floor net per replicate (the user). Chain lib `FLOOR_SEEDS` (default 0), teacher part 7 cells (~26-31 h, default 64 h); METHOD/PROTOCOL §7; chain test checks the default and the knob. Suite: 684 passed, 1 skipped. |
| 2026-11-11 | Training loader host RAM (no result changes): `pillar0_seeds.sh` defaults WORKERS=16, PREFETCH=1, PIN=0 (passes `--prefetch-factor 1 --no-pin-memory`; ~80 GB in use vs a 192 GB request), after job 408's host-RAM kill and the Gefion loader bench 538572. Chain test pins the defaults and the knobs. |
| 2026-11-11 | Splits drawn by the user (`splits --official`, seeds 1-3): 21 conditions, as counted before; PROTOCOL §4 filled (admitted table with val/test counts, the 9 not admitted and why); no placeholder left in PROTOCOL. `preproc_view` skipped (the user). Next: PROTOCOL commit, then launch. |
| 2026-11-11 | **Energy and emissions** (the user's request; no result changes): every Python command of every Pillar-0 job (fold, train, both extract parts, merge, analyze, and the report chain's arms and seeds_report) runs under the carbontracker CLI (`examples/lib/carbon.sh`: `ct()`, `CARBON=1` default, `CARBON_DIR=logs/carbon`), one folder per replicate and job; `carbontracker report logs/carbon/r1` sums a replicate. GPU measured through NVML, CPU modelled, grid intensity DK country average (143 gCO2eq/kWh); exit codes pass through (job 539024; checked again on a nested new folder). Not in requirements.txt: the venv has a dev build (3.0.0.dev0) installed by hand. First launch: r1 only (`REPLICATES=1`, the user). Tests: a stub carbontracker in the dash runs; every job command wrapped, CARBON=0 drops it. 687 passed, 1 skipped. |
| 2026-11-13 | **Sequential BatchNorm recalibration** (the user; METHOD C6 2026-11-13). `rsqr.ptq.collect_bn_stats` measured all BatchNorms in one pass with the published statistics upstream, then `fold_bn` swapped all in together, so layers 2-8 were calibrated on inputs they never see after the fold. Now: execution order from one full forward (`bn_call_order`, refuses shared or uncalled BatchNorms), then one pass per layer with every upstream layer's new statistics installed, each pass stopped at the layer measured; buffers and modes restored on return; per-batch moments merged in float64 (the old float32 E[x^2]-E[x]^2 lost a 1e-2 spread under a 1e3 mean). `fold_bn` unchanged in flow. **r1's T\* (job 539059) and everything downstream of it are void for the recalibrated arm.** Fold cost ~8x the reads (2 x 8 x 256 for Pillar-0, ~3 h at 4 workers; limit stays 6 h). Tests: reference rebuilt the slow obvious way; new tests: fixed point once installed, fixture really separates one-pass from sequential, execution order differing from registration order, early stop, a model's `except Exception` cannot swallow the stop, shared BatchNorm refused, large-mean variance. Mutations caught: the old one-pass collector (9 tests fail), no install between layers (7), registration order (2). 693 passed, 1 skipped. |

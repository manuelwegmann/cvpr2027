# Roadmap: moving RSQR to Gefion

The living status file: what is done, what is running, and what is left before and after the
move. It is updated after every unit of work. **Last updated: 2026-10-21 (evening): R2 done, awaiting the user's commit.**

Ground rules:
- All code changes are made here on Hendrix, with the archive (`/home/nlr950/Dir/rsqr`, frozen
  at `86f5fb8`) at hand for comparison.
- The user does all git and launches all jobs.
- One unit per commit.

Where the details live:

| File | Holds |
|---|---|
| `METHOD.md` | every method decision (binding), with a dated log |
| `PORTING.md` | the approved keep/drop list, step-3 progress, the 14 open questions |
| `PORTING_trims.md` | the per-file change list for steps 3-5 (line numbers approximate) |
| `PROVENANCE.md` | the sha256 of every file copied from the archive |
| `data/README.md` | what to download on Gefion and how; `data/checksums.sha256` |
| `CLAUDE.md` | rules and handover for Claude sessions |

## Done

- [x] **Method sheet:** `METHOD.md` draft 2. Everything is decided except A7 and the
  data-talk items (2026-10-20/21).
- [x] **Data and model layout:** `data/README.md`; checksums verified 23/23 against Hendrix.
  No trained model is ported (2026-10-21).
- [x] **Handover** for the Gefion agent: `CLAUDE.md` (2026-10-21).
- [x] **Step 1, keep/drop list:** approved with the user group by group (7 groups). Also
  decided: BN-live training and the weight-only mode are removed (2026-10-21).
- [x] **Step 2, verbatim snapshot:** 76 files copied byte-identical, `PROVENANCE.md`,
  `.gitignore` data rule. Baseline 369 passed / 1 skipped. *User's first commit.*
- [x] **R1, chunked attention removed:** 3/3 reviewers OK, tests = baseline. *Committed.*
- [x] **R2, legacy quantizer removed:** `_quant.py` deleted (the sampler moved into `fit.py`
  unchanged); the package now exports `ptq.quantized_forward`, `QuantSpec` and `calibrate`.
  3/3 reviewers OK. 364 passed / 1 skipped. *Awaiting commit.*

## In progress

- (nothing running) R2 is done and awaits the user's commit.

## Next, on Hendrix (all before publishing)

### Step 3, remaining removals (one commit each)
- [ ] R3: `ptq_naive`, per-tensor weights, the `dynamic` activation policy
- [ ] R4: BN-live training and the weight-only mode, plus the temporary `analyze_wonly.py`
- [ ] R5: keyless teacher cache
- [ ] R6: RankMe statistics
- [ ] R7: `extract --recalibrate-bn` and `ptq.bn_stats`
- [ ] R8: the `protocol8` condition list
- [ ] R9: the temporary `embed.py`, `embed_cls.py`, `probe_rank.py`, with their tests trimmed
- Deferred on purpose:
  - log2 attention probabilities are removed together with the linear-P training build (step 4);
  - `ctclip.py` is removed together with the own Merlin index (step 5).

### Settle the 14 open questions (end of `PORTING.md`)
- [ ] Decide each in `METHOD.md` before the code it touches. Some depend on data size
  (e.g. the STL-10 epoch budget) and stay open for the Gefion data talk.

### Step 4, the METHOD changes (one unit each, with tests)
- [ ] Quantizer: B2 weight grid, B4 integer zero-point, C3 percentile meaning, B5/B11 linear P
  with training observers (+ log2 removal + refusing silently-unquantized sites), B1b
  coverage guard.
- [ ] Training: C1b i.i.d. sampling, C5 early stopping on with parameters and observers in
  checkpoints, C7 precision in the cache key, C4 dropout/drop-path assert.
- [ ] Evaluation: D5 second endpoint (quantized gap, "both required"), D3 new grid, D6
  floor in the chain, D7 raw basis and ratio of means, F2 STL-10 endpoints and a
  cross-replicate STL-10 report.
- [ ] QAT arm: B8 fp32 scoring, E6 best-step observer ranges, split stamps.
- [ ] The missing tests: labels masking, train.py end to end, extract.py end to end, the
  sampler, the adapter asserts.

### Step 5, portability
- [ ] Path resolver `rsqr_eval/data/paths.py` (`RSQR_DATA`); no absolute paths anywhere else.
- [ ] Own Merlin scan index, **verified here against the archive's 5,042 names** (needs the
  Hendrix data); then delete `ctclip.py`.
- [ ] `python -m rsqr_eval.check_data`.
- [ ] Pillar-0 model code loaded from `data/checkpoints/` (no `~/.cache`).
- [ ] Slurm cluster profile, with Gefion values left as placeholders; clean out the entries
  for dropped tools.
- [ ] Run chains updated, plus a new STL-10 chain.

### Environment (the user's request: an easy venv on Gefion)
- [ ] A pinned `requirements.txt` (Python 3.12, torch 2.13, transformers 5.15, timm, openpyxl, …).
- [ ] `scripts/setup_env.sh`: creates `.venv`, installs, checks imports, runs the fast tests.
  The Python interpreter and the torch wheel index are options.
- [ ] Tested here: build a fresh environment with it and run the full suite in it.

### Before publishing
- [ ] One short GPU smoke test on Hendrix (the user launches it): coverage guard and
  drop-path assert on the real Pillar-0 and ViT.
- [ ] Final check: no `/home/nlr950` paths, no data or scan IDs, no credentials; the suite
  green in the fresh environment; README rewritten; `CLAUDE.md` updated.
- [ ] The user pushes to a **private** GitHub repo.

## Undecided, the user's call

- **A7:** official (rave) vs reconstructed Pillar-0 preprocessing. Waiting on the user's
  supervisor. C6 (BatchNorm statistics) is tied to it.
- **`fold_bn --bn-stats published`:** keep until A7 is decided, or remove now. Kept for now.

## On Gefion

- [ ] Data and venv talk with the agent there. It settles every `OPEN (data talk)` item in
  `METHOD.md`: universe, split sizes, budgets, early-stopping values, condition threshold,
  QAT conditions and validation size, number of replicates.
- [ ] `bash scripts/setup_env.sh`; downloads per `data/README.md`; `sha256sum -c`; `check_data`.
- [ ] Fill in the Slurm profile.
- [ ] Write PROTOCOL v2 and **commit it before the first job**.
- [ ] First runs (the user launches them).

## Log

| Date | What |
|---|---|
| 2026-10-20 | Port decided; `METHOD.md` draft 1 |
| 2026-10-21 | `METHOD.md` draft 2; official Pillar-0 preprocessing found (A7); data layout and checksums; keep/drop list approved; snapshot committed; R1 committed; R2 done; this roadmap created |

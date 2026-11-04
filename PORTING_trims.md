# Per-file change list (steps 3 and 4)

Work list derived from the classifier agents (`Trims`) plus the skeptic reviews (`Reviewer: missing`, `Reviewer: wrong`). **Line numbers are the agents' and may be off by a few lines (one reviewer found an 8-9 line drift in `rsqr/_quant.py`); re-verify each against the file at trim time.** Items that depend on an open question in PORTING.md wait for that decision.

**Status (2026-10-21; note 2026-11-02).** R1 (chunked attention) and R2 (legacy quantizer) are committed. Bullets they completed are tagged **[DONE R1]** / **[DONE R2]**, and since then **[DONE 1a]**, **[DONE 1b]**, **[DONE U2]** for step-4 units and **[Qn decided …]** / **[SUPERSEDED …]** for decided questions. R3-R9 completions are recorded in PORTING.md "Step 3 progress", not tagged bullet by bullet here; treat an untagged bullet as unverified and re-check it against the code. checked against the current code; a bullet only partly done says which half. **Line numbers refer to the step-2 verbatim snapshot. R1/R2 have shifted them in `rsqr/ptq.py`, `rsqr/fit.py`, `rsqr_eval/extract.py` and `rsqr_eval/train.py`** (and `rsqr/_quant.py` no longer exists). **ON HOLD until the user decides (C6/A7)** marks the `fold_bn --bn-stats published` bullets: METHOD G no longer removes that option. **(Qn)** names the open implementation question a bullet waits for (METHOD.md "Open implementation questions"; full text at the end of PORTING.md). Where a bullet says a PROTOCOL v1 § reference goes "-> PROTOCOL v2", read it as: the reference becomes a METHOD item ID in the pre-publish cleanup (ROADMAP "Before publishing").

## `.gitignore`  (keep-trim)

- ADD, in the first commit: `data/*`, `!data/README.md`, `!data/checksums.sha256`. The existing `checkpoints/` pattern already matches data/checkpoints/, but data/merlin, stl10 and torch_home are not covered
- ADD `.claude/settings.local.json` (machine-local permissions). Decide whether .claude/ is ignored entirely
- ADD logs/ policy (`*.out` already ignored) and decide whether runs/ is ignored. The archive tracked small derived artifacts (results.json, split.json, CSV) under runs/
- Remove the `.scratch/` and `.backup_consolidation/` lines (those dirs are not ported; harmless if kept)
- Update comments: 'Slurm writes job logs into the repo root' and 'downloaded model weights' at checkpoints/ now live under data/

## `.scratch/ (directory)`  (drop)

- *Depends on dropped:* rsqr_eval/models/merlin.py
- *Depends on dropped:* rsqr_eval/models/pillar0.py private helpers _to_windows/_resample_and_fit

## `README.md`  (keep-trim)

- Quickstart, the `rsqr.__init__` usage and the API block: remove `rsqr.quantized_forward(model, w, a)` as the legacy dynamic quantizer (G). The export becomes the rsqr.ptq version, whose signature is quantized_forward(modules, base_spec: QuantSpec, calibration=..., observers=...), so the evaluation example has to be rewritten
- API signature: add accum_steps, seed, early_stopping, freeze_bn, teacher_cache_path/key, exempt, exempt_bits (not freeze_bn once R4 removes it, METHOD G). Drop the `quantizer` argument: the code lost it in R2, the README text still shows it (G). Update the defaults the paper uses (w_bits (4,8), C1)
- 'Hardcoded' table: 'Weight granularity: per-tensor' -> per-output-channel symmetric on [-qmax, qmax] (B2). 'Bit sampling: without-replacement' -> i.i.d. uniform in training, fixed cycle in validation (C1b)
- 'How it works' section: 'patching forward of every Linear/Conv2d/Conv3d' is incomplete. Add the scaled_dot_product_attention sites (B1) and the coverage guard (B1b)
- Add EMA observers for activation ranges in training (B11) and the keyed teacher cache, with precision in the key (C7)
- Installation: `pip install git+https://github.com/manuelwegmann/rsqr.git` -> the new repo URL. The `rsqr[examples]` extra refers to examples/resnet18_stl10.py, which is dropped
- Non-goals: 'Feature-matching only / no task-loss QAT' must say that the harness (rsqr_eval/finetune.py) does task-loss QAT while the package does not
- Add a section on the harness (rsqr_eval stages and chains) and point to data/README.md and METHOD.md
- **Reviewer, missing:** Non-goals 'No evaluation pipeline' contradicts the repo, which ships the rsqr_eval harness. Reword it: the package has no eval pipeline, the harness does. (A1, E)
- **Reviewer, missing:** The BatchNorm section says the CT encoders have no BN, so freezing is a no-op. That is wrong for Pillar-0: 8 BN layers are recalibrated and folded into T* (C6). Also, step 2 of 'How it works' says the teacher features are cached in memory, but the harness uses a keyed on-disk cache (C7). (C6, C7)
- **Reviewer, wrong:** "API signature: ... Update the defaults the paper uses (w_bits (4,8), C1)". METHOD C1 fixes the paper's training grid, not the package default. rsqr.fit still defaults to w_bits=(2,8) (rsqr/fit.py:515), and the harness passes [4,8] explicitly (train.py:56). The README must document the defaults the code actually has. Changing rsqr.fit's default would be a code change METHOD does not ask for. Show the paper values as an example call instead.
- *Depends on dropped:* rsqr/_quant.py (legacy quantized_forward export, G) is what the quickstart documents. The file and the export were removed in R2; the README text is still to be rewritten
- *Depends on dropped:* examples/resnet18_stl10.py (dropped) is referenced via the `rsqr[examples]` extra

## `examples/geometry_arm.sh`  (drop)

- *Depends on dropped:* rsqr_eval/embed.py
- *Depends on dropped:* rsqr_eval/embed_cls.py

## `examples/merlin_night_extract.sh`  (drop)

- *Depends on dropped:* examples/snapshot_ckpt.py
- *Depends on dropped:* rsqr_eval/models/merlin.py

## `examples/merlin_rerun.sh`  (drop)

- *Depends on dropped:* rsqr_eval/models/merlin.py
- *Depends on dropped:* fold_bn --bn-stats published. That option is now kept, ON HOLD until the user decides (C6/A7); the script is dropped anyway (merlin.py)

## `examples/merlin_rerun_bnlive.sh`  (drop)

- *Depends on dropped:* rsqr_eval/models/merlin.py
- *Depends on dropped:* rsqr_eval/models/merlin_l2.py

## `examples/pillar0_finetune.sh`  (drop)

- *Depends on dropped:* runs/pillar0_paper pilot artifacts (not ported)

## `examples/pillar0_finetune_seeds.sh`  (keep-trim)

- CONDS default (atelectasis/surgically_absent_gallbladder/renal_cyst, the archive's 5042-scan counts) -> no default or required. E1: chosen on Gefion from label counts before any features. Remove the comment block with archive counts
- Remove the STAGE2=0 header example (PROTOCOL §11 step 2, splenomegaly/cardiomegaly/renal_hypodensities): E1 no longer selects on the ceiling. Keep or remove the STAGE2 knob
- Hendrix specifics: the NO_BF16 node list, EXCLUDE_NODES=hendrixgpu22fl, FT_GPU=a40 and the comment about a100 40/80 GB gres, and X_RES with hardcoded `gpu:a40` (ignores FT_GPU) -> Gefion gres/partition/account. Also --mem/--cpus/--time sizes, logs/paper path, .venv path
- SEED and gate.json are read with system `python3`, not the venv python, so this may fail or behave differently on Gefion. Use the venv interpreter as pillar0_seeds.sh does
- `--schemes ptq_best` on the stage-0 extract: remove when extract's scheme choice goes (D1)
- PHASE2_EPOCHS=15/PATIENCE/WINDOW/MIN_EPOCHS: keep the v3 values (E3); the budget is OPEN (data talk)
- Validation set: today implicitly calib∪dev via --split. E5 is OPEN, so a larger val set may need a new flag here
- GATE path and 'pilot gate passed, assumed to transfer' comments: keep the ceiling-on-r1 behaviour (E8). Reword the comments without the pilot/v3 job history and the 'kill_invalid_depend' Hendrix assumption (check Gefion's slurm config for afterany/kill_invalid_depend)
- Header comments referencing PROTOCOL §2/§3/§11, runs/pillar0_ft/v3, job ids 6237/6238/6248 -> PROTOCOL v2 sections
- Stage-0a comment justifying the reuse by 'every grid ran on an A40': it becomes the H100 equivalent. A9 is deferred, so state the same-GPU-type assumption instead

## `examples/pillar0_grid2_merge.sh`  (drop)

- *Depends on dropped:* rsqr_eval/backfill_agreement.py
- *Depends on dropped:* runs/pillar0_paper/* (not ported)

## `examples/pillar0_seeds.sh`  (keep-trim)

- Step-0 comment `python -m rsqr_eval.splits --universe runs/pillar0_paper/ptq_split.json --n-holdout 2500`: the pilot universe is not ported. It becomes the new full-Merlin universe file (A2, build), and n-holdout is OPEN (A3). The A5 admission/condition freeze from label counts belongs in this step too
- fold_bn `--n-calib 256 --n-dev 256`: split sizes are OPEN (A3)
- **[DONE R2]** train `--quantizer observer`: drop the flag once quantizer='dynamic' is removed (G)
- **[DONE U2: on by default in train.py, so no flag is needed]** Add `--early-stopping` to the train command (C5 AGREED on). The archive's train.py makes it opt-in and this chain never passed it. Also add window/patience values once A4 is settled
- `--epochs 20 --lr 3e-5 --batch-size 1`: lr stays (A10). Epochs and LR stepping are OPEN (A4, C2b). TRAIN_TIME=48h will not cover ~10x the scans, see notes on resume
- Hendrix specifics: the NO_BF16 exclude list, TRAIN_GPU/FOLD_GPU=a40 with the a100 40/80 GB comment, the r1/job 8454/hendrixgpu04fl story, logs/paper, `--mem=128G --cpus-per-task=6` -> Gefion partition/account/H100 gres
- Header: PROTOCOL.md §2 reference, the 'seed-0 pilot' wording, and a layout comment with the archive's 2500/2542/256/256/2030 sizes -> v2 and the new sizes
- Student dir name s_rand_lr3e-5 (cosmetic; ft chain and report default to it, so rename consistently or keep)
- **Reviewer, missing:** The step-0 splits command relies on --conditions protocol15 (splits.py:409) for its 50/50 acceptance check. It must take the A5 threshold and list from label counts on the new universe. The existing trim says the freeze 'belongs in this step', but does not name the flag or the downstream wiring into analyze, probe_rank_grid and seeds_report. (A5; rule form and list file: Q9, decided 2026-11-02: splits unconditioned, admit per holdout, one list file)
- *Depends on dropped:* runs/pillar0_paper/ptq_split.json pilot universe (not ported), named in the step-0 command

## `examples/pillar0_seeds_extract.sh`  (keep-trim)

- **[DONE 3a]** CONFIGS default fp,w8a8,w6a6,w4a4,w2a4 -> fp,w8a8,w6a6,w4a4,w3a4,w3a3 (D3)
- **[DONE 3a]** analyze `--nested-configs fp,w4a4,w2a4` -> fp,w4a4,w3a4 (D3b secondary cell, D5)
- **[DONE 3a]** SCHEMES knob and `--schemes $SCHEMES`: remove (D1, ptq_best only). Since R2 the knob can no longer name dynamic_minmax; the rest waits for R3
- **[DONE 3a]** **[Q10 decided 2026-11-02: same job]** Fold the random-init floor in (D6, from the dropped pillar0_seeds_floor.sh): `--ckpt rand_s{0,1,2}=random@$RD/T_star.pt#{i}` at fp in the same job as the grid, with the floor analyze (`--teacher rand_s0 --nested-configs fp`). [Q10 design: the floor nets go into the grid's own features.npz with a floor role and --floor-dir goes, so the $RD/randinit alternative below is superseded] extract has one --configs for all ckpts, so either run a second fp-only extract into $RD/randinit inside the same --wrap (keeps seeds_report's --floor-dir layout), or build per-ckpt configs. probe_rank_grid --floor-models needs the floor cells in the grid's features.npz, which means merge_features
- Header comment '(the random-init floor is examples/pillar0_seeds_floor.sh, a separate fp-only job)' and 'PROTOCOL.md §8.1 ... w2a4 / 15 primary conditions' -> v2
- Hendrix specifics: X_GPU=a40, NO_BF16 exclude list, 40 h with the '_slurm.py 24 h' comment, `--cpus-per-task=32` CPU job, logs/paper -> Gefion
- The A9 comment on one GPU type: keep as a safeguard but reword (A9 deferred, not a requirement)
- **Reviewer, missing:** [protocol8 half done in R8] analyze is run without --conditions or --figure-conditions, so it gets protocol15 / protocol8 (_analysis.py:447, 474-482). METHOD G names protocol8 as still a default of --figure-conditions. Wire in the frozen A5 list, and the same for the folded-in floor analyze. (A5, G)
- **[DONE 1b: --attn-probs removed, linear is the only path]** **Reviewer, missing:** extract is run without --attn-probs, so every archive grid used the log2 default (extract.py:351). The script needs no change only if extract's own trim makes linear the sole path. If the flag survives, pass --attn-probs linear. The same applies to the stage-0a fit extract in pillar0_finetune_seeds.sh, which reuses the grid's calibration; extract.py:470 refuses linear on a calibration without ::p histograms. (B5, G)
- *Depends on dropped:* examples/pillar0_seeds_floor.sh (its floor jobs must move in here)

## `examples/pillar0_seeds_report.sh`  (keep-trim)

- **[DONE 3b]** CONFIGS default fp,w8a8,w6a6,w4a4,w2a4 -> D3 grid (fp,w8a8,w6a6,w4a4,w3a4,w3a3)
- **[DONE 3d]** RANDOM_PROBE default `runs/pillar0_paper/grid_all/report/randinit_probe.csv` (the pilot's floor, not ported, made by a one-off script that was never in the repo) and the `--random-probe` pass-through: remove. D6 makes the per-replicate floor mandatory
- **[DONE 3b]** probe_rank_grid: add `--floor-models rand_s0,rand_s1,rand_s2` once the floor nets are merged into grid/features.npz (D6), so retention stops using the 0.5 chance floor
- **[DONE 3b]** Comments: 'probe_rank_grid dominates: 2 models x 5 configs = 10 cells, against the pilot's 18' -> size for 6 configs (+ floor). 'PROTOCOL §8.3' -> v2
- `--plot-models $STUDENT` is fine. Keep `--label Pillar-0`
- Resources (--mem=48G --cpus-per-task=32 --time=12:00:00) and logs/paper -> Gefion CPU partition/account
- **[DONE 3d]** **Reviewer, missing:** The seeds_report call never passes --secondary-config. seeds_report.py:603 defaults it to w2a4, and that cell is not in the D3 grid. Pass --secondary-config w3a4, or change the default. seeds_report.py:447 also hardcodes annotate=("w4a4","w2a4"). (D3b)
- **Reviewer, missing:** probe_rank_grid is run without --conditions, so it falls back to 'protocol15' (probe_rank_grid.py:378), the archive's frozen 15 on the 5,042 universe. Pass the A5 list frozen in step 0, or replace the default. (A5, G (protocol8/frozen lists))
- **[DONE 3d]** *Depends on dropped:* runs/pillar0_paper/grid_all/report/randinit_probe.csv (pilot artifact, not ported)
- **[SUPERSEDED by Q10, 2026-11-02: the floor comes from the grid's own report; --floor-dir goes]** *Depends on dropped:* seeds_report --floor-dir randinit expects files written by examples/pillar0_seeds_floor.sh (dropped), so the extract chain must now produce rN/randinit/report/probe_results.csv

## `examples/resnet18_stl10.py`  (drop)

- *Depends on dropped:* rsqr/_quant.py quantized_forward (legacy export, G)

## `examples/run_slurm_resnet18.sbatch`  (drop)

- *Depends on dropped:* examples/resnet18_stl10.py

## `examples/submit_pillar0_a40.sh`  (drop)

- *Depends on dropped:* rsqr_eval/mem_probe.py
- *Depends on dropped:* runs/pillar0_paper/* (not ported)

## `examples/submit_pillar0_grid2.sh`  (drop)

- *Depends on dropped:* runs/rsqr_ctclip_w4-8a4-8_n2500/split.json (gone even in the archive)

## `examples/submit_pillar0_weekend.sh`  (drop)

- *Depends on dropped:* runs/rsqr_ctclip_w4-8a4-8_n2500/split.json

## `examples/submit_stl10_lowbit.sh`  (drop)

- *Depends on dropped:* runs/stl10/resnet18_stock/* and runs/stl10/vit_b16/* artifacts (not ported)

## `pyproject.toml`  (keep-trim)

- [tool.setuptools] packages=["rsqr"] -> also rsqr_eval, rsqr_eval.models and the planned rsqr_eval.data (paths.py), or use packages.find. Today only an editable/cwd `python -m` run sees rsqr_eval
- dependencies: add the harness deps (scipy, scikit-learn, pandas, matplotlib, threadpoolctl, joblib, tqdm, nibabel, timm, torchvision, safetensors, transformers for Pillar-0's AutoConfig path, openpyxl for reports_final.xlsx), as an extra such as `eval` or via the new curated requirements file
- requires-python ">=3.8" -> the version actually tested (archive venv is 3.12)
- [project.urls]: the 'TODO: update to the real repo URL' homepage/repository point at github.com/manuelwegmann/rsqr. Set them to the new GitHub repo
- optional-dependencies 'examples' = torchvision: remove, since the demo is dropped and torchvision becomes a core harness dep
- description / version 0.1.0: the user decides whether to bump them for the rebuilt method (rsqr/__init__.__version__ must match)
- **Reviewer, wrong:** "[tool.setuptools] packages=["rsqr"] -> also rsqr_eval, rsqr_eval.models and the planned rsqr_eval.data (paths.py)". This is not wrong, but it carries a caveat. A non-editable install puts rsqr_eval in site-packages, so a resolver that finds <repo>/data and runs/ relative to the package file would break unless RSQR_DATA is set. Either require `pip install -e .`, or have the resolver use the cwd/RSQR_DATA rather than __file__. Every chain already runs `cd $R && python -m`.

## `rsqr/__init__.py`  (keep-trim)

- **[DONE R2]** Line 16 `from ._quant import quantized_forward` -> export `rsqr.ptq.quantized_forward` instead (G: 'The package exports the ptq version instead'). Consider also exporting `QuantSpec` and `calibrate`, because the ptq version cannot be called without a spec, and raises on any live layer that has no calibrated/observed range.
- **[DONE R2]** Docstring lines 1-14: the example `rsqr.fit(..., w_bits=(2, 8), ...)` and `quantized_forward([student], w_bits=2, a_bits=4)` show the old signature and a W2A4 cell. Rewrite for the QuantSpec signature, w,a in [4,8] (C1) and a grid cell (D3).
- **[DONE R2]** *Depends on dropped:* rsqr/_quant.py (quantized_forward). Resolved by the trim above; see the _quant.py verdict for why it is copied verbatim rather than dropped.

## `rsqr/_quant.py`  (keep-trim; deleted in R2)

- **[DONE R2]** Delete `_FakeQuantize` and `fake_quantize` (lines 15-32): the per-tensor per-batch min-max quantizer (G, D1).
- **[DONE R2]** Delete `quantized_forward` (lines 72-127): the legacy dynamic quantizer and the old public export (G).
- **[DONE U2]** **Pending, step 4 (C1b):** R2 moved the sampler into `rsqr/fit.py` UNCHANGED, so this rewrite now applies there. Rewrite `BitWidthSampler.sample()` (lines 57-61) from without-replacement pool+shuffle to an i.i.d. uniform draw, e.g. `random.choice(self._all)` with Python's unseeded `random` (C1b; C8 keeps it unseeded). Keep the `configs` property, because validation's fixed cycle uses it. Update the class docstring.
- **[DONE R2]** Move BitWidthSampler into rsqr/fit.py (its only user; tests/test_seed_replication.py only greps for `random.seed(`), then delete rsqr/_quant.py. Alternative: rename the file to rsqr/_sampler.py. Either way, fix the imports in fit.py and __init__.py in the same commit. (Done as the move, sampler unchanged; the i.i.d. rewrite is the bullet above.)
- Decided 2026-10-21 (METHOD G: weight-only training mode removed; unit R4): the `a_bits_range=None` weight-only grid (lines 47-54) exists only for the s_wonly control, which E9 leaves out. It goes together with fit's a_bits=None path. Since R2 it lives in `rsqr/fit.py`'s `BitWidthSampler`.

## `rsqr/fit.py`  (keep-trim)

- **[i.i.d. DONE U2]** Line 28 `from ._quant import BitWidthSampler`: the sampler moves into this file **[DONE R2, moved unchanged]** and is rewritten i.i.d. (C1b, pending, step 4). Update the docstrings that describe the without-replacement cycle aligning with the accum window: `_train_epoch` lines 233-235, and the `seed` docstring is fine as is (C8).
- **[DONE R2]** Line 29 `from ._quant import quantized_forward as _legacy_quantized_forward`: remove (G).
- **[DONE R2]** `quantizer` parameter (line 526), its validation (627-628), docstring (563-566), the `if quantizer == "observer"` gate (735) and the 'quantizer' fields in meta/provenance (766, 775) and the print (724): remove (G, 'quantizer="dynamic" in rsqr.fit'). Observers are then always attached.
- `_quant_ctx` lines 174-175: delete the `observers is None` legacy branch (G) **[DONE R2]**. Lines 181-183 ([done in R3]; C3 done in 1a): drop `w_granularity="per_channel"` once QuantSpec loses the field (G per-tensor), and the observer percentile semantics change with C3.
- **[DONE R5/U2]** Teacher cache, C7 and G: `_check_teacher_cache_key` lines 494-502 and the `legacy_ok=` call (692-693) lose the keyless 'legacy seed-42 contract' path, so a cache without a .key sidecar is always refused. `_teacher_cache_key` (462-473) adds precision (bf16 when use_amp, else fp32; the cache is computed under autocast at 156-158). Consider requiring `teacher_cache_key` whenever `teacher_cache_path` is given.
- **[DONE U2]** Early stopping (C5): `_VAL_WINDOW`/`_PATIENCE` (lines 35-36) are hardcoded; the values are OPEN (data talk), so they should become fit() parameters that the harness sets. Default `early_stopping=True` stays (C5 on).
- **[DONE U2]** `_write_artifacts` (440-449) saves only `{epoch, student}`; C5 says to save the observers in the checkpoint too. Because the selected epoch is the centre of the window, `state_buffer` (757, 830-831) must also buffer an observer snapshot per epoch, so that the saved ranges belong to the centred epoch and not the last one. The final-student fallback (911-918) needs the same.
- `freeze_bn` parameter (528), its long Merlin docstring (573-592), the BN-live warning (658-661) and `_bn_batch_stats` (278-306, used at 203, 320, 395): BN-live training was a Merlin-only remedy (examples/merlin_rerun_bnlive.sh). C6 says STL-10 BN is published and frozen and Pillar-0 T* has no BN, so this path is unused in the new scope. Decided 2026-10-21: METHOD G now lists BN-live training; unit R4.
- Weight-only path (`a_bits=None`: 516, 543-544, 179-180, 740, 752, 763): used only by the s_wonly control (E9, not run). Decided 2026-10-21: METHOD G now lists the weight-only training mode; unit R4.
- Defaults `w_bits=(2, 8)`, `epochs=15`, `lr=1e-4` (515-518) do not match C1/C2 (w in [4,8]). The harness passes explicit values, so this is cosmetic, but the default should read (4, 8).
- Docstring/comment references to Merlin, `quantizer="dynamic"` and the legacy path (lines 168-172, 563-566, 736-738): clean up along with the code above. The `quantizer="dynamic"` and legacy-path text went in R2 **[DONE R2]**; the Merlin text is pending.
- **[DONE U2 per Q7: validation bf16, probe fp32; `_fp_fidelity` left bf16, flagged]** (Q7) B8 (needs a decision, see notes): `_validate_epoch` (327-330), `_fp_fidelity` (353-357) and `_probe_context.forward` (402-404) all run under bf16 autocast. B8's text says every reported or gated number is fp32. The val loss gates checkpoint selection, and the decomp probe numbers are reported in figures, yet B8's Code column says 'fix (QAT arm)' only.
- **Reviewer, missing:** (freeze_bn removal decided, METHOD G, unit R4.) If freeze_bn is removed: the observer drift-abort message (lines 867-871) tells the user that `freeze_bn=True is the likely cause`, and the _freeze_bn docstring (77-84) and drift comment (39-43) cite QIT/Merlin. Rewrite these together with the freeze_bn trim. (A1, C6)
- **Reviewer, wrong:** "Optional: remove the weight-only path (`a_bits=None`: 516, 543-544, 179-180, 740, 752, 763), and in _quant.py the `a_bits_range=None` grid". The accumulation tests in tests/test_fit.py (_FixedSampler default cfg=(8, None), lines 140-148, used by _accum_step at 167 and by test_accum_steps_divides... at 207) deliberately run a weight-only cell, so that the forward is batch-independent and the accumulated update equals a real batch exactly. Removing _quant_ctx's a_bits=None handling (179-180) breaks the check that guards accum_steps. The trim is only safe if those tests are rewritten in the same commit, and the trim list does not say so. (Still applies to R4: R2 changed these tests to pass `observers=attach_observers(model)` instead of `observers=None`, but they still use the (8, None) cell and pass `freeze_bn=False`.) QuantSpec(a_bits=None) itself must stay, because the fp cell and the finetune tests (test_finetune.py:191, :433) use it.
- **[DONE R2]** *Depends on dropped:* rsqr/_quant.py: BitWidthSampler (line 28) and the legacy quantized_forward (line 29). Resolved by the trims; _quant.py is copied verbatim first.

## `rsqr/ptq.py`  (keep-trim)

- QuantSpec (lines 77, 79, 83-88): remove the `w_granularity` field and the 'per_tensor' option (G per-tensor, D1), and remove `a_policy="dynamic"` (METHOD G row added 2026-10-21, user-approved in keep/drop group 1; follows D1, B10). `tag`/`parse_bits` stay; w3a4 and w3a3 already parse (D3).
- **[DONE 1a]** `_fake_quant_symmetric` line 205: clamp `(-qmax - 1, qmax)` -> `(-qmax, qmax)` (B2). `_mse_clip_absmax` uses it, so the MSE weight search follows automatically.
- **[DONE 1a]** `_fake_quant_affine` / `_FakeQuantAffineSTE` (149-192): integer zero-point, z = round(-lo/s), lo' = -z*s, with s=(hi-lo)/(2^b-1) (B4). The STE 'inside' mask must then use the adjusted [lo', hi']. `ActHistogram.mse` (352-372) scores candidates through this function, so it inherits the change. (1a review: it did NOT inherit it automatically, because it pre-clamped the scored values to [lo, hi]; the clamp was removed.) Ranges excluding 0 are widened to contain it (Q4, decided 2026-11-02). See notes for the lo>0 case B4 does not specify (Q4).
- `_mse_clip_absmax` (220-229), `weight_absmax` (249-255) and `quantize_weight` (268-272): delete the `per_channel` flag and the per-tensor reshape branches (G).
- **[DONE 1a]** `EMAPercentileObserver.__init__` (530) and `attach_observers` (1328-1333): defaults `p_low=0.1, p_high=99.9` clip 0.1% per tail. Change them to a single two-sided percentile, default 99.9 = 0.05% per tail, matching `ActHistogram.percentile` (C3). rsqr_eval/finetune.py `observer_tails` (lines 136-150) then becomes trivial; flag it to the finetune group.
- **[DONE 1b]** log2 P grid: delete `_PROB_LOG_OCTAVES` (622), `_QuantProbsLog2STE` (625-659), `_quantize_probs_log2` (662-679) and the log2 `_attn_math` (682-692) (G, B5).
- **[DONE R1]** Chunked attention: delete `_ATTN_CHUNK_ELEMS` (702), `_attn_rows` (705-709), `_ChunkedQuantAttn` (712-760), `_wants_chunked_attention` (763-766), `_attn_chunked` (769-777), and the `attn_impl` selection at 826 (G).
- **[DONE 1b]** Process-wide P switch: delete `_PROB_QUANTIZERS`/`_PROB_QUANTIZER`/`set_attention_prob_quantizer`/`attention_prob_quantizer` (780-800). Linear P becomes the only behaviour (B5). extract.py's `set_attention_prob_quantizer(args.attn_probs)` and `--attn-probs` must go too; flag it to the extract group.
- **[DONE 1b]** `_quantized_attention` (814-914): `_attn_math_linear` (803-811) becomes the only path. The `linear_probs and observers is not None` NotImplementedError (831-833) is replaced by P observers (B5/B11: a `site::p` observer created lazily like q/k/v at 857-862). The seeding branch (878-888 returns `_SDPA_REAL` when seeding) must compute softmax explicitly, so P is observed during the 32-batch FP seeding. Optional per C4: refuse `dropout_p > 0` as the chunked path did.
- **[DONE 1b]** `_calibrate_attention` (917-953): record `site::p` histograms always, not gated on `_PROB_QUANTIZER == "linear"` (925, 931-938). Update the docstring at 921-922, which says P is not recorded.
- `quantized_forward` (956-1079): delete the `a_policy == "dynamic"` branches (1002, 1035-1037) and the 'or use a_policy="dynamic"' hint in the error at 1054-1057 (G). Docstring 967-971 too.
- `candidate_specs` (1127-1141) and `select_policy` (1148, 1170): remove the `w_granularity` parameter (G). DEFAULT_A_POLICIES/DEFAULT_W_POLICIES stay (D2: 2 x 15).
- `reference_features` (1118-1124): dead code, with no caller anywhere in the archive. Remove it (no METHOD item; housekeeping).
- `collect_bn_stats` (1222-1298): remove the `spec`/`calibration` quantized-recalibration path (1222-1224, 1274-1286). Only `extract --recalibrate-bn` (G) and bn_recal_probe.py (dropped, not copied) used it; mem_probe only mentions `collect_bn_stats` in its docstring; fold_bn calls it FP-only.
- `bn_stats` context manager (1301-1325): remove. Its only users are `extract --recalibrate-bn` (G) and bn_recal_probe.py (dropped, not copied). Corrected 2026-10-21, as the critic verdict below says: mem_probe.py only mentions `collect_bn_stats` in its docstring, and tests/test_bn_fold_published.py uses `collect_bn_stats` and fold_bn's `bn_stats` metadata field, not this context manager.
- `fold_batchnorm` docstring (1414-1417): drop the `--bn-stats published` reference. **ON HOLD until the user decides (C6/A7)**: G no longer removes that option. KEEP the `stats=None` code path: the pillar0 and STL-10 adapters call `fold_batchnorm(model)` to make a fresh model structurally match a folded checkpoint before `load_state_dict`.
- Module docstring (3-9) and comments at 47-50 and 588-592: they describe `_quant.py` and the log2 P grid. The `_quant.py` mention in 3-9 was reworded in R2 **[DONE R2]**; the log2 comments are pending. Rewrite for linear P and the absence of the legacy quantizer.
- **[DONE 1b]** **Reviewer, missing:** In _quantized_attention, `seeding = observers is not None and update_observers` (line 820) is True on EVERY training step, not only the 32-batch FP seeding pass. As a result `linear_probs` (827, `... and not seeding`) is False throughout training, so training steps fall to `attn_impl` = log2 `_attn_math`. The n_ready<3 fallback (884) is also permissive on every training step. When P observers are added and linear becomes the only path, gate on spec.a_bits (FP seeding pass = a_bits None) instead of `seeding`, and make the 878-888 fallback raise whenever a_bits is set. Otherwise training can keep a non-linear or silent-FP attention path. (B5, B11, B1b)
- **[DONE 1a/1b]** **Reviewer, missing:** Line 861 creates new attention-site observers by copying `proto.p_low, proto.p_high`. This must move to the single two-sided-percentile observer API together with EMAPercentileObserver.__init__ and attach_observers, and the new `site::p` observers must use the same constructor. (C3, B11)

## `rsqr_eval/_analysis.py`  (keep-trim)

- **[DONE H]** open_features: make a missing `feature_set` (and `split_id`) stamp fatal instead of a warning; remove `_UNSTAMPED_WARNED` (H: no legacy-unstamped path).
- **[DONE H]** assert_same_partition: a missing stamp is currently skipped (`if value is None: continue`); make it fatal (H).
- **[DONE 3a]** add_common_args: `--schemes` default 'ptq_best,ptq_naive,dynamic_minmax' -> ptq_best only (D1); `--scheme` can become fixed.
- [Q9 decided 2026-11-02; the protocol8 half done in R8; the figure-1 duplicate goes with the A5 list file in the evaluation unit] `--conditions` default 'protocol15' and `--figure-conditions` default 'protocol8': replace both with the A5 admitted-condition list from label counts (G: protocol8; A5). Drop the second Figure 1 over the descriptive subset in write_report, the 'figure_conditions' plumbing and `_SD_NOTE` references to it, or set it equal to the full list.
- **[DONE 3a]** **[Q11 decided 2026-11-02: remove]** Remove `--conditions auto`, `select_conditions` and `--signal-threshold`. They select on teacher FP AUROC on the test scans, which A5 ('label counts only') forbids.
- **[DONE 3a]** `--nested-configs` default 'fp,w4a4,w2a4' -> include w3a4 (D3b). Better, compute nested AUROC for every config: D4 makes nested primary and D5 reports absolute AUROC for every (model, cell). Also make `--stats` the default, since the endpoint statistics are pre-registered (D5).
- **[DONE 3a]** stats_section: add the second primary endpoint, quantized gap = student q - teacher q per condition, with the condition bootstrap, sign test and Wilcoxon beside DiD (D5). Write both endpoints at w4a4 and w3a4 to a machine-readable CSV for seeds_report.
- **[DONE 3a]** **[Q10 decided 2026-11-02: floor role in the grid file]** D6: model roles. The students list (`m != teacher`) and did_table/stats_section/paired_sd_lines would treat rand_s* floor nets as students once they live in the same features file. Exclude them, and compute signal retained = 100*(AUROC-floor)/(teacher FP - floor) as a ratio of means.
- load_features docstring and multi-file merge rationale cite weight-only (analyze_wonly) jobs; trim the comments.
- stats_section docstring: 'CT-CLIP-derived descriptive subset' wording.
- **[DONE 3a]** **[Q11 decided 2026-11-02: remove]** **Reviewer, missing:** `--min-per-class` (default 50) is read only by select_conditions (lines 369-372). Remove it together with --conditions auto and --signal-threshold, or have it drive the A5 rule; otherwise it is a dead flag that looks like it applies the admission threshold. (A5)
- *Depends on dropped:* labels.PROTOCOL_15/PROTOCOL_8 frozen lists (to be replaced by the A5 mechanism)

## `rsqr_eval/_io.py`  (keep-trim)

- Docstring: replace the Hendrix-specific history (Isilon /home/nlr950, node names, dates) with a one-line generic rationale for network filesystems. Keep RSQR_IO_ATTEMPTS/RSQR_IO_DELAY.

## `rsqr_eval/_probe_rank.py`  (keep-trim)

- **[DONE 3c]** Remove standardize() (lines 85-96): under D7's raw basis nothing kept calls it. Today only probe_rank.py and tests use it.
- **[DONE 3b]** **[Q6 decided 2026-11-02: the anchor becomes probing.unscaled on the unprojected features, so k=D is exact]** Rework the endpoint identity: probe_curve's anchor (lines 125-127) is probing.pipeline on the unprojected features, while the PCA rows use probing.unscaled. The k=D == anchor identity (endpoint_gap, ENDPOINT_TOL, the docstring at lines 9-25, diagnostics_note's tolerance warning) holds only when the basis is built on standardised features. Under the D7 raw basis it fails even for teacher/fp, and the warning will fire. This needs a choice: anchor with probing.unscaled on raw X (exact rotation identity, but then the anchor is no longer the published D4 probe), or keep the pipeline anchor and drop the tolerance check. See notes: this needs a METHOD.md decision (Q6).
- **[DONE 3b]** Module docstring lines 3-7 describe probe_rank as an entry point; update it.
- *Depends on dropped:* Docstring only: probe_rank (no import).

## `rsqr_eval/_slurm.py`  (keep-trim)

- Move cluster specifics into a cluster profile (e.g. hendrix vs gefion, chosen by env var or config file): the NO_BF16 Hendrix node list, `gres` types (gpu:a40, gpu:a100, gpu:h100), mem/time values, and the `exclude` keys. Gefion will also need account/partition fields (A9: all-H100 expected).
- Drop RESOURCES entries for stages that are not ported: analyze_wonly, attn_probe, mem_probe, profile_step, smoke_scope, embed, embed_cls, tsne, pca_filter, plus probe_rank and plot_ft/plot_ft_seeds if the other groups drop them.
- **[DONE 3c]** **[Q3 decided 2026-11-02: head removed, so CPU-only]** 'analyze_cls' requests a GPU only because of the qit gradient head. Make it CPU-only if that head is trimmed.
- Make `TORCH_DISABLE_NATIVE_JIT=1` (a workaround for Hendrix's empty /usr/include/python3.12) and the OMP/BLAS thread pins profile settings. Keep the BLAS pins: they matter for the probe parallelism and the agreement SVDs regardless of cluster.
- Log dir `logs/paper/` is hardcoded for every stage (a wart the archive notes). Use per-stage dirs or the profile.
- VENV defaults to <repo>/.venv; keep the default but let the profile override it.

## `rsqr_eval/analyze.py`  (keep-trim)

- **[DONE 3a]** CONFIG_ORDER: add 'w3a3' (D3; currently absent, and _analysis.run exits on a config missing from CONFIG_ORDER). Drop configs not in the grid (w4a8, w2a8, w8a4, w2a4, w4a3, w4a2, w2a2), or keep them as harmless ordering entries.
- **[DONE 3a]** **[Q11 decided 2026-11-02: drop]** Drop the re-export of `select_conditions` if `--conditions auto` is removed from _analysis (A5). tests/test_integration / test_analysis use it.
- Docstring: remove references to analyze_wonly (dropped), the 8-condition protocol8 figure (G) and the CT-CLIP w4a8/w8a4 anecdote; replace PROTOCOL.md §4 with PROTOCOL v2.

## `rsqr_eval/analyze_cls.py`  (keep-trim)

- **[DONE 3c]** The config `order` list ['fp','w8a8','w6a6','w4a6','w4a4','w4a2','w2a4','w2a2'] is used to index pivots (`[order]`), so w3a4 and w3a3 cells are SILENTLY DROPPED from every table. Replace it with the D3 grid and fail on unknown configs, as _analysis.run does.
- **[DONE 3c]** **[Q3 decided 2026-11-02: remove; the logistic probe follows D4 exactly (5x5, 5 inner folds, nested C primary, swept C descriptive)]** remove the qit-protocol gradient head (`_head`, `_fit_predict`, `_cell_accuracy`, and the flags --seeds/--val-frac/--epochs/--lr/--batch-size/--patience/--tol/--hidden/--no-logreg). It is not in METHOD (F2 names only the multinomial probe of D4), and CLAUDE.md rule 3 forbids estimators that METHOD does not name. This also lets the stage run on CPU (_slurm 'analyze_cls' currently requests a GPU for this head).
- **[DONE 3c]** **[revised 2026-11-02, F2 descriptive, Q1: no within-replicate statistic]** F2/D5: add the quantized gap (student - teacher quantized top-1) beside DiD, at w4a4 and w3a4 (no primary/secondary for STL-10). Write them to a CSV that the cross-seed report can read; plain numbers, no interval.
- **[DONE 3c]** D4 parity: Pillar-0 uses 5 folds x 5 repeats with 5 inner folds; this stage uses 1 repeat (`folds_for(..., 1, ...)`) and `--inner-folds 3`. F2 says 'mirror'; **Q3 decided 2026-11-02: match D4 exactly (5x5, 5 inner folds).**
- **[Q10 decided 2026-11-02: no STL-10 floor, so no floor nets and no signal retained here]** D6: `cells = sorted(feat_*)` takes every model, so floor nets (rand_s*) would be scored as students in the DiD loop. Needs a model-role filter, plus signal-retained output (D6; Q10).
- **[DONE 3c]** Docstring: drop CIFAR-10 and the qit comparison rationale.

## `rsqr_eval/analyze_ft.py`  (keep-trim)

- The arm is in the paper and pre-registered (METHOD E header). Remove the 'EXPLORATORY, not in PROTOCOL.md' label from the module docstring and the printed table header.
- **[DONE H]** H/no legacy: `load_run` falls back to `blob['floor']` (Stage-0 file) when `auc_frozen` is absent ('runs from before that measurement existed'). Require `auc_frozen`.
- Docstring example `--runs runs/pillar0_ft/qat_w2a4_*` (E2: W4A4 only).
- Arm naming: `'teacher' if 'T_star' in init` relies on the T* filename. Keep it, but it depends on fold_bn keeping that filename.

## `rsqr_eval/analyze_wonly.py`  (temp)


## `rsqr_eval/attn_validate.py`  (drop)

- *Depends on dropped:* rsqr_eval/models/nnfoundation_vit.py

## `rsqr_eval/audit_labels.py`  (keep-trim)

- data/README.md and the new CLAUDE.md say no absolute paths: `--ctclip-repo /home/nlr950/Dir/CT-CLIP` and the derived `.../data/reports_final.xlsx` and `.../data/zero_shot_findings_disease_cls.csv` defaults must come from the new path resolver (`rsqr_eval/data/paths.py` -> data/merlin/...). Remove `--ctclip-repo`.
- A5: `KEYWORDS` covers only the archive's 15 conditions, and the audit silently skips any other column. The full set has 30 label columns, and the admitted list comes from the data talk. Add surface forms for every condition that can be admitted, or warn loudly about any audited condition without a keyword.
- Docstring: the run line `python rsqr_eval/audit_labels.py --out runs/paper/...` should use `python -m rsqr_eval.audit_labels`, and the 'data/README.md in the CT-CLIP checkout' wording should change.
- Optional: report the audit per replicate holdout as well as globally, since A5 admission is per replicate holdout. Needs the user's say-so (rule 3), because it changes what is reported.

## `rsqr_eval/decomp.py`  (keep-trim)

- **[DONE 3c]** DEFAULT_CELLS = ('fp','w8a8','w6a6','w4a6','w4a4','w2a4') (line 65) becomes the D3 grid ('fp','w8a8','w6a6','w4a4','w3a4','w3a3'). The comment says it 'lines up cell-for-cell with runs/stl10/resnet18_stock/grid': reword it (see notes, it measures under the training quantizer, not ptq_best).
- **[DONE H]** **[DEFERRED to the H unit (no legacy files), 3c]** load() legacy fallback 'Files written before the holdout option' (lines 227-228): remove, since no archive npz is ported.
- parse_cell's weight-only 'w4afp' form (lines 71-78) is unused by the new grid. Harmless, optional to drop.
- Docstring paths/numbers tied to archive runs (398 val rows, runs/stl10/...): update when rerun.
- **[DONE U2 per Q7: the probe runs in fp32]** **Reviewer, missing:** B8: every reported number is computed in fp32. decomp's measurements come from rsqr.fit._probe_context.make_forward, which runs under bf16 autocast whenever use_amp is on (rsqr/fit.py:376-410). The targets are the bf16 teacher cache (cache[ctx.probe_pos]), or on the holdout path the bf16 untrained-student forward. The decomposition figure is a reported F1 result, so either the probe forward and its teacher targets move to fp32 (a change in rsqr/fit.py _probe_context, which decomp depends on), or METHOD.md must state that B8 exempts this descriptive figure. (B8; Q7)
- *Depends on dropped:* None by import. Runtime dependency on the private rsqr.fit._probe hook / _probe_context / ctx.stage (keep in rsqr/fit.py).

## `rsqr_eval/embed.py`  (temp)


## `rsqr_eval/embed_cls.py`  (temp)

- *Depends on dropped:* imports rsqr_eval.embed (dropped too)

## `rsqr_eval/extract.py`  (keep-trim)

- **[DONE R2]** Remove `from rsqr._quant import quantized_forward as legacy_quantized_forward` and the `dynamic_minmax` branch in the E3 loop (G, D1). Leftover: the history comment at extract.py:~260 still names `dynamic_minmax` (PORTING.md "Step 3 progress").
- Remove `naive_spec` and the `ptq_naive` branch of `spec_for` (D1; G: per-tensor weight option).
- DEFAULT_SCHEMES -> 'ptq_best' (R2 removed `dynamic_minmax` from it; it now reads 'ptq_best,ptq_naive', R3 finishes it). Either drop `--schemes` or keep it fixed to ptq_best (D1). Keep the `feat_<m>__<cfg>__ptq_best` key format and the `schemes` array, because every analysis module parses the 4-part cell string.
- **[DONE 3a]** DEFAULT_CONFIGS -> 'fp,w8a8,w6a6,w4a4,w3a4,w3a3' (D3).
- Remove `--recalibrate-bn`: the whole 'BN recalibration (evaluation time only)' block, the `bnstats` dict, the `bn_stats(...)` context wrappers in E3, the bn_stats.npz write, and the imports `bn_modules, bn_stats, collect_bn_stats` (G).
- Remove `--attn-probs` (log2|linear, default log2). Always use linear: drop `set_attention_prob_quantizer`, keep the check that calibration carries '::p' ranges as an unconditional assert, and drop the `attn_probs` payload stamp (B5, G).
- agreement_table: drop `_shannon_rank`, `rankme`, `rankme_centred` and their columns, and remove 'rankme_centred' from the printed `show` list (D8). Keep `effective_rank`, `_spread`, `cos_centred_*`, `cka_*`, `var_kept_*`.
- **[DONE 3a]** **[Q13 decided 2026-11-02: drop them]** D8's keep-list omits the raw `cos_teacher_fp` / `cos_own_fp` columns. Decide whether they go too (strict reading of D8) or stay as context.
- **[DONE 3a]** **[Q10 decided 2026-11-02: yes, same job, floor role; Pillar-0 only]** D6: the floor nets ('rand_sK=random@T_star.pt#K') must be extractable at fp in the same job as the grid without E2 policy search over every cell. Today every --ckpt model gets every config, and E2 runs select_policy per (model, config). Needs a per-model config restriction (new code).
- B1b: replace or extend the printed 'quantization scope' parameter count with the coverage guard (hard error if any GEMM escapes quantization). The guard itself belongs in rsqr.ptq.
- **[not done in H, optional: base splits now need an explicit seed matching their own]** Optional: accept only a derived (stamped) ptq_split.json and drop `--n-calib/--n-dev/--split-seed`. Their defaults (64/128) disagree with fold_bn's (256/256), and the archive notes 'the derived file cannot be wrong' (A3, H).
- `--labels` default `labels_mod.DEFAULT_LABELS` is an absolute CT-CLIP path; route it through the new data path resolver (data/README).
- Trim docstring/comments that cite CT-CLIP / Merlin / dynamic_minmax incidents (agreement_table NaN comment, the 'l2-normed CLIP latents' note, docstring example `--model ctclip`).
- **Reviewer, wrong:** "Always use linear: drop set_attention_prob_quantizer, keep the check that calibration carries '::p' ranges as an unconditional assert". ResNet18 has no attention, so its Calibration never holds a '::p' key (ptq.py records them only in the SDPA spy). An unconditional assert would break STL-10 ResNet18 extraction, which A1/F1 keep. The check must apply only to models with attention sites.
- **[DONE R2]** *Depends on dropped:* rsqr/_quant.py (legacy dynamic quantizer, G): imported at module scope as legacy_quantized_forward; the import fails if the file is not copied, so the trim must land in the same commit as the copy, or rsqr/_quant.py must be copied temporarily
- *Depends on dropped:* rsqr.ptq.set_attention_prob_quantizer / log2 path (G, B5)
- *Depends on dropped:* rsqr.ptq.bn_stats context manager (only consumer is --recalibrate-bn, G)
- *Depends on dropped:* rsqr.fit._pbar (kept module; must survive the fit.py trims)
- *Depends on dropped:* rsqr._provenance (must be kept)
- *Depends on dropped:* tests/test_spectral.py imports extract.rankme/rankme_centred; tests/test_bn_fold_published.py imports extract._spread (that test is about --bn-stats published, now ON HOLD until the user decides, C6/A7)

## `rsqr_eval/figures.py`  (keep-trim)

- Remove `scatter_panels`, `scatter_panels_classes`, `class_style` and `CLASS_MID/CLASS_DEEP/CLASS_MARKER` (only used by tsne.py, dropped by G).
- Remove `transfer_panels` (only used by embed.py/embed_cls.py, dropped by G).
- **[DONE 3a]** CONFIG_ORDER: add 'w3a3' (D3; absent today, so it would be appended in the wrong place). Drop the weight-only 'w*afp' entries and the off-grid cells if desired.
- **[DONE 3b]** The CONFIG_ORDER comment mentions embed.py/spectrum.py local copies; update it once spectrum uses this one.

## `rsqr_eval/finetune.py`  (keep-trim)

- B8: `evaluate()` calls `_forward(..., use_amp)`, so step 0 (val + holdout), every validation pass, the final quantized holdout, the FP re-evaluation and `score_early()` all run under bf16 autocast. Force fp32 in `evaluate()` (pass use_amp=False to `_forward` there) and keep bf16 only in `run_phase` training micro-batches. The step-0 floor check then compares fp32 against the fp32 Stage-0 features.
- E6: the best checkpoint snapshot `best['state']` (run_phase, ~l.864) holds only model + head weights, and the holdout is scored with the END-of-training observer ranges (l.700-705). Snapshot `{k: (o.lo, o.hi)}` into best['state'] and into each `history` entry used by `early_from_history`. Restore the best ranges before the final holdout and FP passes, and each early checkpoint's own ranges in `score_early` (whose docstring says END-of-training). Save them in checkpoint_best.pt / checkpoint_early*.pt. Make TRAIN_STATE['observers'] the best step's ranges so the resume branch (l.683-689) restores those and not the end ones.
- B5 + B11: under the archive's linear P mode `_quantized_attention` raises when `observers is not None` (rsqr/ptq.py:828-833), so finetune can only run once the P observers are built in ptq. finetune never calls `set_attention_prob_quantizer`, so every archive QAT run (v2, v3, seeds) quantized P on the log2 grid. After the B5 build, check that `seeded_observers()` seeds the `sdpa#..::p` keys from the calibration histograms and that phase 2 updates them.
- **[DONE 1a]** C3: `observer_tails()` converts a two-sided PTQ pX into the observer's one-sided (p_low, p_high) because `EMAPercentileObserver` takes one-sided tails. When C3 changes the observer to two-sided pX semantics, rewrite or delete `observer_tails` in the same commit, or the clip is converted twice.
- D2/E7 interplay: `observer_tails()` exits on `a_policy == 'mse'`. The D2 search can select mse activation clips (346 selected cells across the archive's grids), so a QAT cell whose selected policy is mse cannot run. See notes; this needs a METHOD decision, not a silent fix (Q5).
- E5 (OPEN, data talk): validation is hardcoded as calib ∪ dev in `resolve(...)` (l.491). Make it configurable once E5 is decided.
- **[head stamp DONE H; `--init pretrained` KEPT: pretrained weights carry no split, and head / --ptq-dir / scan sets are still checked]** H: `head_meta()` returns split_id '' for unstamped heads, and the check `if head_split and want_split and ...` skips when either is empty. Require both. Remove `--init pretrained`, which bypasses `assert_checkpoint_split`; its own help says it is 'not a valid arm of this comparison'.
- E3 (early stopping mandatory): `--patience 0` disables early stopping and the help text advertises it. Remove it or keep it only if the user says so. The archive kept the flag at the user's call, so ask before removing it.
- Docstring: Stage 2 is described as `--w-bits 2 --a-bits 4`, plus the W2A4 v1 history (E2 is W4A4 only), the qit references and the '835 train scans / 105 steps' comment. Text only.
- The `hasattr(backbone, 'build_labels')` branch only serves STL-10/CIFAR backbones. The QAT arm is Pillar-0 only (E), so it is harmless; keep it or remove it.
- **[DONE H]** **Reviewer, missing:** H: --ptq-dir (ptq_selected.json + calibration/) is never checked against --split. extract writes $OUT/ptq_split.json beside them, so finetune should refuse a ptq-dir whose ptq_split.json split_id differs from --split. Also, assert_checkpoint_split (splits.py:315-333, called at finetune l.466) only WARNS when no split file sits beside the init checkpoint. H says there is no legacy-unstamped path, so that warning must become fatal (the change is in splits.py, but finetune is the caller that depends on it). (H)
- **Reviewer, missing:** Text: docstring l.33-39 (the 40GB-card / GPU-architecture rationale), l.75 'PROTOCOL.md §3' (PROTOCOL v2 will renumber), and the l.587-588 '835 train scans' comment. Text only, but they are archive-specific claims. (A9)
- **Reviewer, wrong:** "The `hasattr(backbone, 'build_labels')` branch only serves STL-10/CIFAR backbones ... keep it or remove it.". tests/_fixtures/tiny_backbone.py (a kept fixture) defines build_labels, and all finetune end-to-end tests go through this branch. Removing it breaks them.
- **[moot: --init pretrained kept, H]** **Reviewer, wrong:** "Remove `--init pretrained`, which bypasses assert_checkpoint_split". Defensible under H, but incomplete as listed: every finetune test uses '--init pretrained' with the tiny backbone, which has no checkpoint or split file. The trim must include building a stamped tiny checkpoint plus a ptq_split.json fixture, or the kept test suite breaks.

## `rsqr_eval/fit_head.py`  (keep-trim)

- **[DONE H]** H (no legacy-unstamped path): `head_split_id` falls back to `load_ptq_split(args.split).get('split_id')` when the holdout features.npz has no `split_id`, and otherwise writes `split_id=''`. Make a missing stamp on either feature file fatal and always write a non-empty split_id into head_*.npz.
- Docstring/help: example paths `runs/pillar0_paper/...`, `runs/pillar0_ft/stage0_fit`, the '2500-scan holdout / 2030-scan train pool' sizes (A3 is OPEN, data talk) and the 'W2A4' example (E2 is W4A4 only). Text only.
- After D1 the cell keys carry only `ptq_best` (plus `fp`); `cell_config()`/`cell_model()` split on '__' and keep working, but `--cells` defaults to every cell in both files. With D6 the holdout grid also holds `rand_s{0,1,2}` cells; they drop out of the intersection because the fit-partition extract lacks them. No code change needed, but worth a test.
- **[DONE H]** **Reviewer, missing:** H: compare the --split file's split_id with the feature files' split_id. Today args.split is used only for train_names (l.163) and as a fallback stamp (l.137-138); a --split from another replicate is caught only indirectly, if its train_names happen to overlap this holdout (l.167-169). Make a mismatch, or a missing stamp on the split, fatal. (H)

## `rsqr_eval/fold_bn.py`  (keep-trim)

- **ON HOLD until the user decides (C6/A7); Q12.** METHOD G no longer removes it (2026-10-21). Was: remove `--bn-stats` (recalibrated|published) and every `published` branch: the `recalibrate` flag, `stats=None` fallback, note text, and the G0 failure message's 'Re-run with --bn-stats published' advice (G). See notes for the tension with C6/A7.
- (Q11, still open) Remove `--ckpt` (fold a trained student after a --no-freeze-bn run; Merlin-only, forces published stats).
- (Q11, still open: what G3 takes as input once `extract --recalibrate-bn` is gone) Remove G3 (`--expect-features`, `--expect-key`). It compares against a features.npz from a `--recalibrate-bn` run, which no longer exists (G), and it runs under bf16 autocast, which breaks B8's fp32 rule for gated numbers. Removing it also removes the only `_analysis.open_features` import here.
- Keep G1 as a non-fatal MARGINAL print (C6 decided 2026-10-21; already non-fatal).
- Replace the ad-hoc `--submit`/`--sbatch` handling (its own argparse plus `_slurm.submit`) with `_slurm.add_argument/handle` like every other stage, or with whatever the cluster-profile rewrite provides.
- Docstring: delete the Merlin narrative (BN amplification, 155 layers, merlin example command); keep the G0/G1/G2 rationale.
- `--model` loads `rsqr_eval.models.<name>` via importlib (computed name) and needs `backbone.fold_batchnorm`. Restrict it to pillar0, or document that only Pillar-0 has BN to fold (STL-10 ResNet keeps published BN, C6).
- **[DONE H]** **Reviewer, missing:** `--split-seed` defaults to CALIB_SEED, with help text 'the default reproduces every run before seed replication existed'. fold_bn is the stage that derives each replicate's calib/dev from the base split. examples/pillar0_seeds.sh:115 has to remember to pass --split-seed $SEED. Make it required or read it from split.json's 'seed'. (C8, H)
- **Reviewer, missing:** G2 is not fully fatal. The code prints 'FAIL — check the conv/BN pairing' when 1-cos >= 1e-6 (line 295) but raises only when max rel diff >= 1e-2 (line 296), so a printed G2 FAIL still writes T_star.pt. METHOD C6 says G2 is fatal: make the printed FAIL criterion the one that raises, or have the user agree a single threshold. (C6)
- *Depends on dropped:* rsqr_eval._analysis.open_features (G3 only; disappears with G3)
- *Depends on dropped:* rsqr.ptq.collect_bn_stats and bn_modules: must SURVIVE the ptq.py trims even though extract's --recalibrate-bn (their other caller) is removed
- *Depends on dropped:* rsqr_eval.models.<name> via importlib (not in the AST graph); needs models/pillar0.py `fold_batchnorm`
- *Depends on dropped:* tests/test_bn_fold_published.py exercises the published path (now kept, ON HOLD until the user decides, C6/A7)

## `rsqr_eval/ft_seeds_report.py`  (keep-trim)

- Module docstring, the `EXPLORATORY` constant and the summary.txt header say 'EXPLORATORY ... not pre-registered'. METHOD E makes the arm pre-registered, so reword these and state the replication rule as the pre-registered verdict.
- Pilot and archive-specific text: `runs/pillar0_ft/v3`, the r4 99.5 vs 99.9 example, 'user's call 2026-10-02'.
- **[DEFERRED to the QAT-arm unit, H]** H: the split-provenance check is a path-substring test (`f'/{rep}/' not in split`). Replace it with a split_id comparison (finetune results.json should then record split_id). Optional hardening.

## `rsqr_eval/labels.py`  (keep-trim)

- DEFAULT_LABELS = $CTCLIP_DIR or '/home/nlr950/Dir/CT-CLIP'/data/zero_shot_findings_disease_cls.csv. Replace with the data path resolver -> data/merlin/zero_shot_findings_disease_cls.csv (data/README: no absolute paths).
- Remove the frozen PROTOCOL_15 / PROTOCOL_8 lists and CONDITION_SETS (G: protocol8; A5: the admitted list comes from label counts on every replicate holdout under PROTOCOL v2). `resolve_conditions` should resolve a named list file written by the admission step instead.
- `load()` id-column probe ['VolumeName','study id','StudyInstanceUID']: 'VolumeName' is the CT-CLIP convention. Pin it to Merlin's actual column once the own index exists.
- Docstring: 'Merlin labels, shared by every backbone' plus the audit_labels reference (audit_labels.py's fate is decided in another group; A5 says to re-run the audit).
- *Depends on dropped:* external CT-CLIP data directory (/home/nlr950/Dir/CT-CLIP) via DEFAULT_LABELS

## `rsqr_eval/marginals.py`  (keep-trim)

- **[DONE 3b]** CONSISTENCY_PREF = ['w8a8','w4a4','w2a4'] (line 112): w2a4 is no longer in the grid (D3). Use w3a4 (D3b) or w3a3.
- pick_cell's multi-scheme disambiguation (lines 147-169, 'ptq_naive' in the docstring) exists for files with several schemes. Under D1 it can be simplified to a ptq_best assertion. Optional. R3 did not take this trim (still optional); it decides what the R2-converted `ptq_naive`/`ptq_other` fixtures in tests/test_marginals.py become.
- **[DONE 3b]** Docstring references to embed.py and tsne.py (lines 4-5) and archive student names: update them.
- *Depends on dropped:* Docstring only: embed.py, tsne.py (no import).

## `rsqr_eval/mem_probe.py`  (keep-trim)

- Docstring example `--model nnfoundation_vit` (A1) and the CT-CLIP throughput anecdote. Text only.
- ~~The quantized measurement goes through the attention path. Under linear P with observers the archive raises (ptq.py:828-833), so `--quantized` only works after the B5 P-observer build.~~ **Wrong, see the reviewer below:** the measured pass uses `update_observers=True`, so it takes the `seeding` branch and P silently goes through the log2 `_attn_math` (mem_probe also never sets linear mode). [1b landed: the measured pass with a_bits set now quantizes P on the linear grid; with --a-bits -1 it is the seeding pass] Re-check once B5 lands, for that reason.
- Observer seeding uses 2 random-input passes ('exactly as _init_observers' is no longer true, since fit seeds with 32 batches, B11). Harmless for memory; fix the comment.
- The `--submit/--sbatch` path calls `_slurm.submit('mem_probe')`, whose RESOURCES entry asks for `gpu:a100`. Retarget it to Gefion's H100 gres together with the _slurm port, or drop `--submit` in favour of the raw-sbatch convention.
- The fixed 'fits 40G' column is irrelevant on H100 80 GB; optional.
- **Reviewer, wrong:** "Under linear P with observers the archive raises (ptq.py:828-833), so `--quantized` only works after the B5 P-observer build.". Factually wrong. mem_probe uses update_observers=True, which ptq treats as `seeding`, so linear_probs is False and no raise occurs. P silently goes through the log2 _attn_math path. The re-check after B5 is still needed, but for a different reason.

## `rsqr_eval/merge_features.py`  (keep-trim)

- **[DONE H]** Load inputs through `_analysis.open_features` instead of `np.load(p, allow_pickle=True)` (H).
- **[DONE H]** STAMPS (`feature_set`, `split_id`) must be present on every input, and a missing one is fatal. Remove the 'files written before stamping' tolerance and the 'merged file will not carry one either' warning (H).
- Docstring example paths (runs/pillar0_paper/randinit) and the grid_all history comment.

## `rsqr_eval/models/__init__.py`  (keep-trim)

- Module docstring item 1: drop the Merlin wrapper example (A1/G)
- Module docstring item 3: drop the CT-CLIP VQ-codebook example; replace with the C4/B1b build-time asserts as the example of a health check that belongs in build_model
- load() docstring: example names `ctclip`, `merlin` -> `pillar0`, `stl10_resnet18`
- Docstring cites `rsqr_eval.data.sample_names`, which does not exist in the archive (stale); either remove or point at the new rsqr_eval/data/ package once it exists
- Comment about ../qit and the CT-CLIP checkout shadowing `models/` is Hendrix-specific history; shorten
- **Reviewer, missing:** Cosmetic: docstring item 1 says `quantized_forward` patches every Linear/Conv2d/Conv3d. That omits the patched F.scaled_dot_product_attention, which is part of the agreed scope. It also names the export that G re-points from the legacy `rsqr/_quant.py` to the ptq version. Reword it when the C-CLIP/Merlin examples are cut. (B1, G)

## `rsqr_eval/models/_vision.py`  (keep-trim)

- DATA_DIR = "/home/nlr950/Dir/qit/data" (line 37) -> path resolver rsqr_eval/data/paths.py, root data/stl10 (expects data/stl10/stl10_binary, matching data/README layout)
- Remove the "cifar10" entry of _DATASETS (lines 58-65) and CIFAR-10 mentions in the module docstring ('four concrete adapters', 32x32) (A1/G)
- build_backbone / _timm_vit_with_torchvision_weights: torchvision `weights=...IMAGENET1K_V1` silently downloads into ~/.cache/torch if absent; make it load from data/torch_home/hub/checkpoints via the resolver (torch.hub.set_dir or TORCH_HOME set before construction) and fail rather than download on a compute node (data/README sec. 3)
- B1b: after timm.create_model, assert `fused_attn` is True on every timm Attention module (TIMM_FUSED_ATTN=0 / export mode would route all 12 blocks to the hand-written q@k^T path that bypasses the patched SDPA)
- C4: assert no active dropout/stochastic depth in the built ViT/ResNet (pos_drop, attn_drop, proj_drop, DropPath all p=0); likely via a shared helper
- Docstring paragraphs comparing to qit's published +0.406 and qit's transform can be condensed (cosmetic)

## `rsqr_eval/models/ctclip.py`  (temp)


## `rsqr_eval/models/pillar0.py`  (keep-trim)

- Line 51: remove module-level `from rsqr_eval.models import ctclip as _ctclip`; build_dataset() (line 239) and sample_name() (line 243) must use the new own Merlin scan index under data/merlin instead of CT-CLIP's CTReportDatasetinfer (A2, data/README)
- Lines 42-43: REPO default `/home/nlr950/Dir/rsqr/checkpoints/Pillar0-AbdomenCT` + PILLAR0_DIR env -> resolver path data/checkpoints/Pillar0-AbdomenCT (no absolute paths)
- _remote_modules (lines 54-72): drop the ~/.cache/huggingface/modules glob, the sys.path insert and the AutoConfig(trust_remote_code=True) network fallback; import YalaLab's modeling_clip_mmatlas / config_clip_mmatlas from the checkpoint folder itself (needs an importlib package spec with a synthetic package name, because the folder name has a hyphen and the files use relative imports)
- build_model: add C4 asserts (every DropPath is Identity/p=0, every nn.Dropout p=0, AND the plain float attributes `attn_drop` (MultiModalAttention) and `attn_drop_p` (stage) == 0, which are not modules)
- build_model / forward: B1b guard that the attention mask is always None and an SDP backend flag is on (multimodal_msa.py:68-82 and :91-105 otherwise take the hand-written q@k^T path); mask is a call argument, so this is a runtime check (pre-hook or the dispatch guard), not purely build-time
- Module docstring: stale claims -- 'Attention is built from ordinary Linear layers rather than a fused flash kernel' (it calls F.scaled_dot_product_attention), '252 Linear + 9 Conv3d' (METHOD B1: 135 of 261 execute), 'Same shape of problem as CT-CLIP', CTCLIPImageTower comparison
- Preprocessing comment block (lines 131-150): 'rad-vision-engine is not published' is now false (rave is public, METHOD A7) and it references a `validate_preprocessing()` that does not exist; rewrite to point at METHOD A7. WINDOWS / TARGET_SPACING / _to_windows / _resample_and_fit stay byte-identical until A7 is decided
- _Pillar0Dataset docstring/comment: 'CTReportDatasetinfer, used only for paths/names' -> new index; the `samples` property contract (`samples[i][0]` = path) must be kept or replaced consistently with sample_name and tests/test_io_retry.py's fake _Index
- BN-folding comment (lines 261-266) 'safe only as long as w_granularity stays per_channel': per-tensor option is removed (G), so reword
- _conv_bn_pairs re-export has no caller outside models/ (grep); may be dropped
- **Reviewer, missing:** Cosmetic: the HIGH_PRECISION comment block (line 288) cites the archive's `PROTOCOL.md §6.1`, which does not exist in the new repo until PROTOCOL v2. Point it at METHOD B6, which records the cpb_mlp asymmetry that §6.1 described. The same block's 'job 696' provenance is Hendrix history. (B6)
- *Depends on dropped:* rsqr_eval/models/ctclip.py (module-level import line 51; build_dataset -> _ctclip.build_dataset(); sample_name -> _ctclip.sample_name)
- *Depends on dropped:* CT-CLIP repo /home/nlr950/Dir/CT-CLIP/scripts/data_inference_nii.py (CTReportDatasetinfer, reached through ctclip.build_dataset) and the CT-CLIP data paths for volumes/reports/labels/metadata
- *Depends on dropped:* ~/.cache/huggingface/modules/transformers_modules/Pillar0_hyphen_AbdomenCT/* (remote-code cache, outside repo) and transformers AutoConfig trust_remote_code network fallback
- *Depends on dropped:* rsqr_eval/_io.py with_retry (lines 224, 232) -- kept or dropped is another group's call; if _io is dropped, this import must be removed
- *Depends on dropped:* rsqr.ptq.fold_batchnorm with stats=None: build_model(checkpoint) calls fold_batchnorm(model) with the published buffers purely to make the module structure match a folded state dict before load_state_dict overwrites it. If the user removes `fold_bn --bn-stats published` (ON HOLD, C6/A7), it must therefore be done in the fold_bn CLI only, NOT by deleting the stats=None path from rsqr.ptq.fold_batchnorm, or T*/student/random@T_star loading breaks

## `rsqr_eval/models/stl10_resnet18.py`  (keep-trim)

- fold_batchnorm(): replace `from rsqr_eval.models.pillar0 import fold_batchnorm` with `from rsqr.ptq import fold_batchnorm` (removes the STL-10 -> Pillar-0 -> CT-CLIP import chain)
- HIGH_PRECISION_LAYERS: dead `if ARCH == "resnet18" else` branch in a file whose ARCH is fixed (cosmetic)
- Docstring 'four adapters stay interchangeable' -> two (CIFAR-10 dropped, A1)
- C4 assert call (no active dropout) if the shared helper is invoked per adapter rather than inside _vision.build_backbone
- *Depends on dropped:* rsqr_eval/models/pillar0.py is kept, but importing it pulls rsqr_eval/models/ctclip.py (dropped) at module scope until pillar0's trim lands -- so in the verbatim-copy commit, ctclip.py must either be absent and this path never exercised, or the import rewired

## `rsqr_eval/models/stl10_vit_b16.py`  (keep-trim)

- fold_batchnorm(): import from rsqr.ptq instead of rsqr_eval.models.pillar0 (or drop the function; ViT has no BN)
- HIGH_PRECISION_LAYERS: dead resnet18 branch (cosmetic)
- Docstring 'four adapters' -> two
- B1b/C4 asserts (fused_attn on, no active dropout/DropPath) if done per adapter rather than in _vision
- **Reviewer, wrong:** "fold_batchnorm(): ... (or drop the function; ViT has no BN)". This is not wrong, only incomplete. If the option to drop the function is taken, build_model (line 88 of the archive file) still calls the global `fold_batchnorm(m)` inside the BN-detection branch. That branch can never fire on a ViT, but the call is left as an undefined name (lint F821), and `fold_bn --model stl10_vit_b16` would fail with AttributeError instead of a clear 'no BatchNorm' message. The safer choice is the first option: import from rsqr.ptq.
- *Depends on dropped:* Same as stl10_resnet18.py: function-level import of pillar0, which imports ctclip.py (dropped) at module scope

## `rsqr_eval/pca_filter.py`  (drop)

- *Depends on dropped:* imports rsqr_eval.embed (dropped)

## `rsqr_eval/plot_ft.py`  (keep-trim)

- A1: `BACKBONE_NAME` lists merlin, merlin_l2 and ctclip; reduce it to pillar0.
- Docstring example paths `runs/pillar0_ft/v3`. Text only.
- After E6, the filled 'selected checkpoint' point is the best step's own number; the legend wording can stay.

## `rsqr_eval/plot_ft_seeds.py`  (keep-trim)

- 'exploratory' appears in the docstring, both figure titles and the `head` string. The arm is pre-registered (E).
- E1: `CONDITION_LABEL` hardcodes the archive's three conditions. Unknown names fall back to the raw name, so it still works; update it once the QAT conditions are chosen on Gefion.
- `_slurm.handle(args, 'plot_ft_seeds')` has no entry in `_slurm.RESOURCES` (only plot_ft has one), so `--submit` would fail. Add an entry or drop the flag.

## `rsqr_eval/probe_rank.py`  (temp)


## `rsqr_eval/probe_rank_cls.py`  (keep-trim)

- **[DONE 3c]** D7 basis: sweep() lines 120-122 and 132 divide by teacher-FP s.d. Drop that to use the raw teacher-FP basis. Fix the provenance 'basis ... standardized' (line 297), the caption (line 332) and docstring lines 29-34.
- **[SUPERSEDED 2026-11-02: no STL-10 floor (Q10, F0) and no retention at all: probe_rank_cls reports accuracy against k only (user, 2026-11-02)]** D6/F2 floor: summarize() (lines 148-163) measures retention above chance 1/K only. F2 says the random-init floor applies to STL-10 too. Add --floor-models (fp cells of the per-replicate random nets, forced into select_cells as probe_rank_grid does) and compute retention as (acc - floor)/(teacher-FP acc - floor). Chance remains only the axis lower bound.
- **[DONE 3c]** --plot-models default 's_w48a48,s_w28a48' (line 237) names archive students and exits non-zero on any new replicate after the CSVs are written (the same bug the archive fixed in probe_rank_grid). Default it to 'all'.
- **[DONE 3c]** D3/D3b: --configs default 'fp,w4a4,w2a4' (line 241) becomes the D3 grid, or fp,w4a4,w3a4.
- **[KEPT in 3c, like probe_rank_grid's in 3b: a guard, not a choice; analyze_cls refuses any other scheme. Remove with the remaining-trims pass]** D1: --scheme flag is redundant (only ptq_best).
- **[DONE 3c]** Docstring mentions CIFAR-10 (line 1) and the archive run paths (lines 3-5): CIFAR-10 is dropped (A1).
- **[DONE 3c]** sys.path.insert hack (line 51): remove it.
- *Depends on dropped:* Docstring mentions only: probe_rank (sibling), CIFAR-10. tests/test_probe_rank_cls.py imports _probe_rank.standardize (lines 18, 166-168), which goes away.

## `rsqr_eval/probe_rank_grid.py`  (keep-trim)

- **[DONE 3b]** D7 basis: sweep_grid lines 121-124 and 142 divide by teacher-FP per-dimension s.d. before reference_basis/project. Drop the `sd` scaling so the basis is spectrum's raw teacher-FP PCA. Also fix the provenance 'basis': '.../fp standardized' (line 438), the caption text 'the standardized ... basis' (line 492) and the module docstring lines 12-17 and 38-49, which state the old scaling logic.
- **[DONE 3b]** D7 retention: summarize() (lines 218-238) averages per-condition ratios and drops conditions via usable_conditions/MIN_MARGIN=0.02 (lines 194-215). Replace it with a ratio of means: (mean_c AUC_k - mean_c floor) / (mean_c teacher-FP anchor - mean_c floor). Remove MIN_MARGIN, usable_conditions and the 'EXCLUDED from retention' note in main (lines 449-458). claim() then reads the new column.
- **[DONE 3b]** D6: the chance-floor default (floor_series returns 0.5 when no --floor-models; floor_note's CHANCE branch, lines 460-461). The floor must be the replicate's own random-init nets, so make --floor-models required, or default it to the floor models the chain extracts, and remove the 0.5 path.
- **[DONE 3b]** D3/D3b: --configs default 'fp,w4a4,w2a4' (line 373) becomes the D3 grid, or at least fp,w4a4,w3a4.
- A5: --conditions default 'protocol15' (line 378) is a frozen list. Take the condition set from the A5 rule output (e.g. the replicate's report/conditions.json), not from a hardcoded preset.
- D1: --scheme flag (default ptq_best) is redundant once only ptq_best exists. Keep it as an assertion or remove it.
- **[DONE 3b]** Docstring references to embed.py (line 23), probe_rank (lines 7-10, 51-52, 96) and pilot student names (s_lr3e-5, s_acc25_lr1e-4, lines 41, 54, 363-366): rewrite them.
- **[DONE 3b]** sys.path.insert hack (line 75): remove (package is run with -m).
- *Depends on dropped:* Docstring and help text only (no import): probe_rank, embed.py. tests/test_probe_rank_grid.py imports probe_rank (cross-check at ~lines 60-72) and _probe_rank.standardize (lines 19, 121-142), so it needs a matching trim.

## `rsqr_eval/profile_step.py`  (drop)

- *Depends on dropped:* rsqr/ptq.py: _ChunkedQuantAttn, _attn_rows, _quantize_probs_log2, _wants_chunked_attention (removed per G)
- *Depends on dropped:* rsqr_eval/models/nnfoundation_vit.py (default --model)

## `rsqr_eval/seeds_report.py`  (keep-trim)

- **[DONE H]** **[DEFERRED to the H unit, 3d]** H: check() (line 134) and densities() (line 532) call np.load on features.npz directly. Route both through _analysis.open_features. The missing split_id case (lines 137-139) must be fatal, not a WARNING (H: no legacy-unstamped path).
- **[DONE 3d]** D5: add the second primary endpoint, the quantized gap (student W4A4 - teacher W4A4, nested AUROC, mean over the admitted conditions), per replicate with mean ± s.d. and a 95% t-interval. Add the conjunctive verdict: 'replicated' only if both lower bounds are > 0. verdict_lines/endpoint_rows compute DiD only. Also report absolute AUROC for every (model, cell); the nested arm partly covers this.
- **[DONE 3d]** D7: add the pre-registered geometry verdict. rho_teacher_at_10 at w4a4, student minus teacher per replicate, with a t-interval that must exclude 0. Today rho@10 appears only as mean ± s.d. labelled EXPLORATORY (lines 453-456, 706).
- **[DONE 3d]** D3b: --secondary-config default 'w2a4' (line 603) becomes w3a4. Same for annotate=('w4a4','w2a4') (line 447).
- **[DONE 3d]** D6: remove the provisional --random-probe / --random-label fallback (pilot floor; lines 282-296, 609-615, 661-675) and the chance-floor fig_retention_k branch (lines 513-520). The per-replicate floor is mandatory. Also, METHOD D6 extracts the 3 random nets in the SAME job as each replicate's grid, so replicate_floors (lines 252-279), which reads a separate <rN>/randinit/report/probe_results.csv, should read the floor models from the grid's own report/probe_results.csv.
- **[DONE 3d]** D3: densities.cfgs_of (line 557) keeps only configs listed in figures.CONFIG_ORDER, so w3a3 (absent from that list) is SILENTLY DROPPED from the density figures. Fix figures.CONFIG_ORDER, or append unlisted configs as elsewhere.
- **[DONE 3d]** A5: '15 primary conditions' is hardcoded in captions and section titles (lines 438, 443-446, 696, 702). Take the count from conditions.json.
- Docstring/PROTOCOL § references (§7, §8.1-8.3, pillar0_seeds_floor.sh, pilot) to be renumbered for PROTOCOL v2.
- **[DONE 3d]** **Reviewer, missing:** D5 says the within-replicate condition bootstrap, sign test and Wilcoxon are reported beside both primary endpoints. endpoint_rows/verdict_lines (lines 206-228, 342-370) compute only the bootstrap CI and a win count. Add stats.sign_test and stats.wilcoxon p-values per replicate, for the DiD and for the new quantized-gap endpoint. analyze's per-replicate did_line covers the DiD only, never the gap. (D5)
- **[DONE 3d]** **Reviewer, missing:** Remove the --floor-dir argument (lines 605-608) and the docstring section on <rN>/randinit and examples/pillar0_seeds_floor.sh (lines 38-43). Under D6 the floor nets live in the same grid, so that directory layout no longer exists. (D6)
- **[DONE 3d]** *Depends on dropped:* Lines 609-615 reference the pilot's randinit_probe.csv, an artifact made by a one-off script not in the repo (archive CLAUDE.md). The new repo removes this fallback.

## `rsqr_eval/spectrum.py`  (keep-trim)

- **[DONE 3b]** CONFIG_ORDER (lines 66-72) is a stale local copy: it lacks w3a3 (D3) and lists the retired w*afp/w2a*/w4a2/w2a2 cells. Replace it with figures.CONFIG_ORDER after w3a3 is added there. draw() appends unlisted configs, so w3a3 would be misplaced, not lost.
- **[DONE 3b]** --seed argparse flag (line 346) is never used: remove it.
- **[DONE 3b]** compute() never filters on scheme, so with several schemes in one file a cell could be silently mixed. Under D1 only ptq_best exists, so assert scheme in {fp, ptq_best} (or drop the scheme field from Cell).
- **[DONE 3b]** Docstring lines 25-33 describe the vs-own-FP baseline; keep it, but state that rho_teacher_at_10 at w4a4 (student minus teacher) is the pre-registered D7 endpoint, and drop the EXPLORATORY framing for that one number only.

## `rsqr_eval/splits.py`  (keep-trim)

- **[DONE H]** load_ptq_split: a file without `split_id` is accepted as legacy. Make it fatal (H).
- **[DONE H]** assert_checkpoint_split: unknown (no training_split.json or ptq_split.json beside the checkpoint) only warns. Make it fatal (H).
- **[Q9 decided 2026-11-02: no draw is rejected; admit a condition only if it passes on every holdout; one list file]** CLI `--conditions protocol15` gate and MIN_POS/MIN_NEG=50 constants: replace with the A5 rule (threshold OPEN, data talk). Note that the archive rule REJECTS a whole draw when a frozen condition starves, while A5 reads as 'admit the conditions that pass on every replicate holdout'. PROTOCOL v2 must say which of the two applies.
- CLI `--universe` reads names out of an existing split file ('the base split.json ... was deleted with the CT-CLIP run directories'). Feed it the new Merlin universe file from the own index (A2).
- make_ptq_split / resolve_split defaults n_calib=64, n_dev=128 disagree with fold_bn (256/256). Make them explicit (A3, data talk).
- Docstring/CLI example paths (runs/pillar0_paper) and the 'CT backbones' wording.
- **[DONE H]** **Reviewer, missing:** CALIB_SEED = 20260813 is the default seed of make_ptq_split, resolve_split and (through the callers) resolve_and_persist. It is a legacy constant: the docstring says it 'reproduces every run before seed replication'. Make the calib/dev carve seed required, or take it from the base split's own 'seed' field, so a replicate cannot silently be carved with the wrong seed. tests/test_seed_replication.py:142 references splits.CALIB_SEED. (C8, H (no legacy path))

## `rsqr_eval/train.py`  (keep-trim)

- **[DONE R2]** Remove `--quantizer` (choices observer|dynamic) and the `quantizer=args.quantizer` pass-through, so the observer quantizer is the only path (G: quantizer="dynamic").
- (METHOD G, unit R4) Remove `--no-freeze-bn` / `freeze_bn=args.freeze_bn`. The help text says it is 'Required on Merlin'. C6 fixes BN as frozen or folded and A1 drops Merlin.
- **[DONE U2]** Flip `--early-stopping` from opt-in (default off, line 79) to on by default, e.g. `--no-early-stopping` as an escape hatch (C5). Window and patience values follow A4/C5 (data talk).
- **[DONE U2, in rsqr.fit]** Add precision (bf16 vs fp32 teacher pass) to `teacher_cache_key`, or have rsqr.fit add it (C7). The key today hashes checkpoint, model name and ordered names; rsqr.fit adds seed and order. Precision is in neither.
- `--lr` default 1e-5 matches no agreed value (C2: 3e-5 for Pillar-0, 1e-4 for STL-10). Make it required or set it per backbone.
- **[DONE H]** `--seed` default 42 ('reproduces every run made before seeds were exposed'): make the replicate seed required (C8). This is a legacy-compat default.
- `--a-bits fp` (weight-only student, `a_bits=None`) only served the s_wonly controls, and E9 does not run them. Remove it: METHOD G lists the weight-only training mode since 2026-10-21 (unit R4).
- **[DONE 3c]** `--decomp-cells` help names the old grid (w4a6, w2a4). The real default lives in decomp.DEFAULT_CELLS and should become the D3 grid (fp,w8a8,w6a6,w4a4,w3a4,w3a3).
- Optional: make `--ckpt` required for Pillar-0 (T*, C6). Without it the pretrained backbone becomes the teacher, which the help text itself calls the defect T* removes.
- Docstring example uses `--model ctclip` and runs/paper; update it (A1).
- **[DONE U2, in rsqr.fit]** **Reviewer, missing:** C4: assert at build time that no Dropout or DropPath module is active. train.py is where the student model is built (backbone.build_model) before rsqr.fit. This could instead go in rsqr.fit or the adapters, but neither the trims nor new_code_needed mention it, although METHOD H lists 'the dropout assert (C4)' as a new guard. (C4, H)
- **[DONE R2]** *Depends on dropped:* rsqr.fit(quantizer='dynamic') reaches rsqr/_quant.py, the legacy quantizer dropped by G, through the `--quantizer dynamic` choice; removing the flag removes the dependency
- *Depends on dropped:* rsqr_eval/models/__init__.py registry (`models.available()/load`) still advertises ctclip/merlin in its docstring; the adapters themselves are dropped (A1)

## `rsqr_eval/tsne.py`  (drop)

- *Depends on dropped:* imports rsqr_eval.embed (dropped)

## `rsqr_eval/verify_quant.py`  (keep-trim)

- B2: the weight level bound `lv <= 2 ** want_w` becomes `<= 2 ** want_w - 1` after the [-qmax, qmax] clamp.
- B4: add a check that 0 lies on the activation grid (integer zero-point). Optional.
- B5: `n_attn = len(sdpa# keys) // 3` assumes 3 tensors per site; with the linear P site key `::p` it is 4.
- G: the `spec.w_granularity` print goes away with the per-tensor option.
- It monkeypatches the private `ptq.quantize_weight` and `ptq._fake_quant_affine`. If the B2/B4 rewrites rename these, update the spies (a spy that never fires reports every layer as unexecuted rather than failing loudly).
- **Reviewer, missing:** The _fake_quant_affine spy is installed before quantized_forward is entered, and ActHistogram.mse (ptq.py:367) calls _fake_quant_affine 64 times per site inside range_for (ptq.py:869, :894, :1006). For a cell whose selected a_policy is mse (D2), the 'quantization calls this forward' count and the level statistics therefore include histogram-search probes on bin centres. Count only calls made on live activations, e.g. by setting a flag inside the patched forwards. (D2)

## `tests/test_analysis.py`  (keep-trim)

- Drop `analyze_wonly` from the import on line 19 (`from rsqr_eval import _analysis, analyze, analyze_wonly`) [D3 grid, scope]
- Drop `PROTOCOL_8` from the import on line 20 [G protocol8]
- Delete test_descriptive_list_is_a_subset_of_the_primary_list (PROTOCOL_8 vs PROTOCOL_15) [G protocol8, A5]
- test_named_sets_resolve_and_overrides_still_parse: remove the `protocol8` assert. Also remove the `protocol15` assert if labels.py drops the frozen 15-condition list [G, A5: list re-frozen from counts on the full set]
- Delete test_each_entry_point_covers_its_own_grid (analyze_wonly.CONFIG_ORDER; also asserts w2a4 in analyze.CONFIG_ORDER) [D3]. If it is re-added, assert {fp,w8a8,w6a6,w4a4,w3a4,w3a3} == analyze.CONFIG_ORDER
- test_an_unknown_config_aborts_instead_of_being_dropped: re-point the subprocess at `rsqr_eval.analyze` (with an off-grid config such as w4afp) instead of `rsqr_eval.analyze_wonly`; keep the guard
- Delete test_weight_only_run_produces_all_three_figures (it drives _analysis.run with analyze_wonly.CONFIG_ORDER, endpoint w2afp). _stats_run still covers _analysis.run end to end [D3]
- WONLY constant: replace with a D3 grid subset; it feeds only the merge tests
- _stats_run grid ['fp','w8a8','w4a4','w2a4'] -> D3 grid incl. w3a4/w3a3. test_nested_auc_covers_the_protocol_endpoint_configs_by_default: expected nested configs fp,w4a4,w2a4 -> fp,w4a4,w3a4, and the summary strings for the w3a4 secondary [D3, D3b]
- test_nested_dids_are_computed_from_the_nested_column: 'at w2a4' -> 'at w3a4' [D3b]
- Add the D5 quantized-gap endpoint (student W4A4 - teacher W4A4) to the summary asserts once _analysis prints it [D5]; the both-required verdict is cross-replicate and is asserted in seeds_report's tests, not here
- _payload_with_one_dead_cell + test_agreement_table_survives_a_non_finite_cell + test_agreement_table_is_unchanged_when_every_cell_is_finite: rename scheme `dynamic_minmax` -> `ptq_best` in the keys and the `df.scheme ==` filters (pure fixture label) [D1]. **Partly done in R2:** renamed to `ptq_naive`, not `ptq_best`, because the fixture already holds a live `w8a8__ptq_best` cell that the `df.scheme ==` / `!=` filters would then also match. R3 removes `ptq_naive` and must re-convert it again
- **[DONE H]** _write_features fixture: add `feature_set='holdout'` and `split_id` stamps, because load_features goes through open_features, and an unstamped file becomes fatal [H]
- *Depends on dropped:* rsqr_eval.analyze_wonly (module import, line 19)
- *Depends on dropped:* rsqr_eval.labels.PROTOCOL_8 (G protocol8)
- **[DONE R2]** *Depends on dropped:* transitively rsqr._quant via rsqr_eval.extract (function-level import of agreement_table) until extract.py is trimmed

## `tests/test_attn_probs_linear.py`  (keep-trim)

- Delete the autouse fixture _restore_mode (it calls ptq.set_attention_prob_quantizer('log2')) [G log2]
- Delete test_default_is_log2_and_unchanged [G log2, B5]
- Delete test_bad_mode_rejected if set_attention_prob_quantizer is removed. Linear becomes the only mode [B5]
- test_linear_routes_p_through_the_affine_quantizer: remove the set_attention_prob_quantizer('linear') call and the `_quantize_probs_log2` spy/assert [G]. Keep the P-range assert, but B5 says lo is observed/calibrated rather than pinned, so keep `0.0 <= h.lo`
- test_linear_refuses_training_and_chunked_paths: rewrite. The training half must now ASSERT that observers are attached and updated at the P site (B5 build, B11). Delete the RSQR_CHUNKED_ATTENTION half [G chunked] **[DONE R1 for the chunked half; the test is now test_linear_refuses_training_path]**
- test_linear_without_p_calibration_raises: calibration will always record `::p`, so build the missing-range case by deleting the `::p` hist rather than by a 'log2-mode calibration'
- **[DONE 1b: rewritten with lo 0, 0.05, -0.1; P's lo is 0 in effect under Q4, and the general integer zero-point is pinned on non-P activations in test_ptq (1a)]** test_linear_attention_matches_a_hand_computation: lo=0.0, so it survives B4. Add a nonzero-lo case to pin the integer zero-point [B4]
- Update the module docstring (log2 default)
- **Reviewer, missing:** test_linear_routes_p_through_the_affine_quantizer finds the P call by matching `s[1] == approx(plo)` against the float range from h.range_for(spec). Under B4 (integer zero-point, lo = -z*s), the lo that reaches the quantizer may be the snapped value rather than plo, depending on where the snapping is implemented, and then p_calls is empty. Re-key the match (on the ::p site, or on snapped lo) when B4 lands. (B4, B5)
- *Depends on dropped:* rsqr.ptq log2/chunked API to be removed: set_attention_prob_quantizer/attention_prob_quantizer mode switch, _quantize_probs_log2, RSQR_CHUNKED_ATTENTION attribute (G). The RSQR_CHUNKED_ATTENTION part is **[DONE R1]**

## `tests/test_bn_fold_published.py`  (keep-trim)

- **ON HOLD until the user decides (C6/A7).** Delete test_fold_bn_stage_runs_end_to_end_with_published_stats (`--bn-stats published`) [was G]. C6 may revisit published statistics together with A7, so note it for possible return
- **[split now written stamped, H; the bn_stats part stays ON HOLD]** test_fold_bn_stage_still_runs_the_recalibrated_default: drop `assert meta['bn_stats'] == 'recalibrated'` if the bn_stats field goes with the flag (ON HOLD with the flag, C6/A7). The ptq_split.json it writes is unstamped: write it with splits.write_ptq_split so it carries split_id [H, no legacy-unstamped path]
- Docstrings: reword 'published stats' (Merlin) wording. test_fold_published_is_exact tests generic fold algebra (stats=None = the module's own buffers) and stays
- Optional: rename the file to test_bn_fold.py, since it no longer tests the published-stats remedy
- *Depends on dropped:* fold_bn `--bn-stats published` branch (now kept, ON HOLD until the user decides, C6/A7)
- **[DONE R2]** *Depends on dropped:* transitively rsqr._quant via rsqr_eval.extract (_spread import) until extract.py is trimmed

## `tests/test_chunked_attention.py`  (drop)

- *Depends on dropped:* rsqr_eval.models.nnfoundation_vit
- *Depends on dropped:* rsqr.ptq chunked-attention path (_ChunkedQuantAttn, RSQR_CHUNKED_ATTENTION)

## `tests/test_decomp.py`  (keep)

- **[DONE R2]** *Depends on dropped:* transitively rsqr._quant via rsqr.fit (BitWidthSampler, legacy forward) until fit.py is trimmed

## `tests/test_finetune.py`  (keep-trim)

- **[DONE H]** _write_split and _tiny_split write unstamped split JSON. Write them via splits.write_ptq_split so they carry split_id, because the legacy unstamped path goes [H]
- test_resume_scores_without_retraining_and_reproduces_the_run: its premise (rescore uses END-of-training observer ranges) reverses. Rescore must use the selected step's saved ranges [E6]
- Delete or rewrite test_feature_set_fit_is_exactly_the_complement_of_the_holdout. It reads archive `runs/pillar0_paper/ptq_split.json` and hardcodes 2030+256+256+2500, so in the new repo it always skips (the one skip in the current baseline). Decided 2026-10-21: rewrite it on a synthetic split in the step-4 QAT-arm unit; sizes are A3, still open
- test_observer_tails_reproduce_the_two_sided_percentile: keep. Update its docstring/asserts once the observer default itself becomes two-sided p99.9 (0.05% per tail); if observer_tails moves into rsqr.ptq, re-point the import [C3]
- Optional: switch the w2a4 fixtures (test_step0_*, test_finetune_end_to_end_quantized, resume, early_offsets, cell_key parsing, analyze_ft planted runs) to w4a4/w3a4. The grid drops w2a4 (D3) and the arm is W4A4-only (E2), but the code path is bit-agnostic, so this is cosmetic
- **Reviewer, missing:** test_analyze_ft_recovers_a_planted_difference (line 249) asserts `"EXPLORATORY" in capsys.readouterr().out`, and analyze_ft.py:105 prints '(EXPLORATORY, not in ...)'. The METHOD E header says the arm is in the paper and therefore pre-registered. This assert has to change together with analyze_ft's label, the same trim the classification already lists for test_ft_seeds_report. (E (header), E8)
- **Reviewer, missing:** test_finetune_end_to_end_quantized pins `assert set(ck) == {"step", "student", "head"}` on checkpoint_best.pt. E6 saves the observer ranges with the best checkpoint and with the early-offset checkpoints. If they are stored in the checkpoint, this exact-set assert breaks. Update it to require the ranges, and check checkpoint_early*.pt the same way in test_early_checkpoint_is_the_weights_k_evaluations_before. (E6)
- **Reviewer, missing:** test_selected_spec_reads_the_cell_policy_and_checks_bits writes spec dicts with `"w_granularity": "per_channel"`. This is conditional, like the test_ptq trim: if QuantSpec loses the w_granularity field together with per-tensor, then finetune.selected_spec -> QuantSpec(**spec) gets an unexpected kwarg, so remove the key from the fixture. (G per-tensor, D1)
- *Depends on dropped:* archive artifact runs/pillar0_paper/ptq_split.json (test_feature_set_fit_is_exactly_the_complement_of_the_holdout)
- **[DONE R2]** *Depends on dropped:* transitively rsqr._quant via rsqr_eval.extract (extract imported in test_extract_declares_the_feature_set_choices) until extract.py is trimmed

## `tests/test_fit.py`  (keep-trim)

- **[DONE R2]** test_fit_runs_on_both_quantizer_paths: drop the 'dynamic' parametrization. Drop the `quantizer` kwarg entirely if fit loses it [G quantizer='dynamic']
- **[DONE R2]** Delete test_bad_quantizer_is_rejected_before_any_work if the `quantizer` kwarg is removed [G]
- **[DONE R2]** Delete test_dynamic_path_records_no_observer_curve [G]
- **[DONE R2]** test_observer_curve_is_recorded_for_auditing_range_drift: drop `quantizer='observer'` if the kwarg is removed
- **[DONE R2]** _accum_step and test_accum_steps_divides_the_optimizer_steps_per_epoch call _train_epoch(observers=None), which routes through _legacy_quantized_forward (rsqr/_quant.py). Pass an observers dict (attach_observers or {}) instead, and keep the tests [G legacy quantizer]
- test_early_stopping_disabled_runs_the_full_budget: docstring says paper runs use a fixed budget; C5 now has early stopping ON, so fix the wording (the test itself stays)
- No longer conditional: METHOD G removes BN-live training (2026-10-21), unit R4. Was: CONDITIONAL on fit.py dropping freeze_bn=False (BN-live, Merlin-only, not in METHOD C6): delete test_running_stats_move_only_when_batchnorm_is_live, test_a_model_without_batchnorm_is_unaffected_by_the_knob, test_validation_does_not_leak_into_the_running_buffers and test_nothing_before_training_moves_the_batchnorm_buffers; drop the False case from test_batchnorm_mode_during_training_follows_the_knob and test_validation_is_told_the_batchnorm_state; change test_guards_do_not_fire_on_a_healthy_run to the default freeze_bn. Keep test_batchnorm_is_frozen_by_default and test_frozen_batchnorm_validation_is_unchanged
- Add C5 checkpoint-contains-observers and C7 precision-in-key asserts (see new_code_needed)
- **Reviewer, missing:** The conditional freeze_bn removal also reaches _accum_step (line 167) and test_accum_steps_divides_the_optimizer_steps_per_epoch (line 207). Both call `_train_epoch(..., freeze_bn=False, observers=None, ...)` positionally by keyword, so they break if the _train_epoch signature loses freeze_bn. Add them to the conditional list alongside the observers=None change. (C6 (BN-live knob), G) Still applies to R4: the observers=None half was done in R2, `freeze_bn=False` is still passed.
- **[DONE R2]** *Depends on dropped:* rsqr._quant via rsqr.fit (BitWidthSampler import and _legacy_quantized_forward used when observers=None)
- **[DONE R2]** *Depends on dropped:* fit(quantizer='dynamic') path (G)

## `tests/test_frozen_transfer.py`  (keep-trim)

- Drop `embed_cls` from the import on line 25 [G frozen-basis transfer]
- Delete _classes, REPARAM, test_rescaled_frozen_head_is_immune_to_reparameterization, test_frozen_head_collapses_on_a_rotation_but_refit_would_not, test_transfer_never_lets_a_cell_see_its_own_labels, test_pooled_predictions_equal_the_fold_mean [G embed_cls]
- Keep _summary_for and the three spectrum.summarize tests. Rewrite the module docstring, and preferably move them to a new tests/test_spectrum.py [D7]
- Drop the now-unused `probing` import
- *Depends on dropped:* rsqr_eval.embed_cls (and transitively rsqr_eval.embed)

## `tests/test_ft_seeds_report.py`  (keep-trim)

- test_aggregates_match_planted_values: the `'EXPLORATORY' in text` assert changes once ft_seeds_report labels the arm as pre-registered (METHOD E header: in the paper, so pre-registered)
- **[DEFERRED to the QAT-arm unit, H]** Optional: `split` in the results.json fixture is a bare path string; if ft_seeds_report moves to split_id stamps (H), add one

## `tests/test_integration.py`  (keep-trim)

- **[DONE 3a]** **[Q11 decided 2026-11-02: dropped, so this applies]** CONDITIONAL on _analysis dropping select_conditions/--conditions auto/--signal-threshold (recommended, A5): delete test_condition_selection_keeps_only_signal_bearing_conditions, drop `select_conditions` from the import on line 18, and drop `signal_threshold` from _args
- Add a quantized-gap (student W4A4 - teacher W4A4) recovery assert beside the DiD one [D5]

## `tests/test_io_retry.py`  (keep-trim)

- test_pillar0_getitem_survives_a_flaky_read: adapt the `_Index` stub to the new own Merlin scan index (replacing CT-CLIP's dataset class), and rename the monkeypatched _resample_and_fit/_to_windows if A7 (official rave preprocessing) is adopted
- *Depends on dropped:* rsqr_eval.models.ctclip, transitively: rsqr_eval/models/pillar0.py:51 imports it at module scope, so this test fails to import until pillar0.py gets the new index
- **Real scan ID (added 2026-10-21):** line ~21 uses a real Merlin study ID as a file name with a label row. Replace it with a synthetic name (e.g. `'SCAN0001.nii.gz'`) before publishing; the data-use agreement forbids redistributing dataset identifiers. Do it with the step-5 index unit at the latest.

## `tests/test_marginals.py`  (keep-trim)

- test_pick_cell_prefers_ptq_best_when_several_schemes_exist and test_pick_cell_refuses_an_ambiguous_choice: delete if pick_cell loses multi-scheme handling under D1; otherwise rewrite the fixture schemes as neutral names (not ptq_naive/dynamic_minmax) [D1]. **Partly done in R2:** the fixture now uses `ptq_naive`/`ptq_other`; R3 removes `ptq_naive`, so it needs re-converting, and the choice depends on whether R3 takes the optional pick_cell trim (marginals.py above)
- **[DONE 3b]** test_consistency_configs_prefer_the_standard_three_when_present: update the expected ['w8a8','w4a4','w2a4'] to marginals.CONSISTENCY_PREF under the D3 grid (e.g. w8a8,w4a4,w3a4/w3a3) [D3]
- test_full_precision_is_solid_and_quantized_is_dashed: w2a4/w4afp configs are only labels, so this is optional
- **[DONE H]** _features fixture: add `feature_set='holdout'` + `split_id` stamps, because marginals.main reads through open_features and an unstamped file becomes fatal [H]

## `tests/test_merlin_l2.py`  (drop)

- *Depends on dropped:* rsqr_eval.models.merlin
- *Depends on dropped:* rsqr_eval.models.merlin_l2
- *Depends on dropped:* rsqr_eval.models.ctclip (via merlin)

## `tests/test_pca_filter.py`  (drop)

- *Depends on dropped:* rsqr_eval.pca_filter
- *Depends on dropped:* rsqr_eval.embed

## `tests/test_probe_rank.py`  (keep-trim)

- If probe_rank.py is dropped: delete the stage tests (test_endpoint_gap_is_small_through_the_module, test_projections_are_unscaled_and_the_anchor_is_not, test_fold_seeds_match_the_analyze_stage_scheme, test_sweep_recovers_the_planted_rank, test_retention_anchors_on_the_raw_probe_not_the_largest_k, test_retention_is_measured_above_chance, test_anchor_auc_reads_the_raw_rows_only, test_claim_states_the_numbers_so_the_finding_is_not_the_picture, and the figure tests under the `drawn` fixture), and re-point the helper tests (test_pin_rate_sums_both_ends, test_parse_ks_expands_full_and_rejects_out_of_range, test_cumulative_variance_is_a_normalised_running_sum) at `rsqr_eval._probe_rank`. Keep test_full_rank_projection_matches_unrotated_probe and test_whitening_the_tail_is_what_breaks_the_endpoint (probing.unscaled), possibly moved to test_probe_rank_grid
- **[DONE 3b]** Delete or invert test_summary_averages_ratios_not_a_ratio_of_means. D7 makes the ratio of means the rule everywhere
- **[DONE 3b]** test_projections_are_unscaled_and_the_anchor_is_not and test_fold_seeds_match_the_analyze_stage_scheme build the basis on standardize(X). D7 makes the basis the raw (unstandardised) teacher-FP features, so rewrite to the raw basis if kept
- **[DONE 3c]** test_standardize_survives_a_dead_dimension: delete if standardize leaves _probe_rank under D7
- *Depends on dropped:* rsqr_eval.probe_rank (if not ported; likely, since it is outside the agreed pipeline)

## `tests/test_probe_rank_cls.py`  (keep-trim)

- **[DONE 3c]** test_a_cell_is_projected_through_the_teachers_map: rewrite for the raw (unstandardised) teacher-FP basis, i.e. the reference_basis of T itself, not T/sd [D7]
- **[DONE 3c]** Drop the `standardize` import if _probe_rank loses it [D7]
- **[SUPERSEDED 2026-11-02: no STL-10 floor (Q10)]** Retention: D6/F2 replace chance (1/K) with a random-init floor for STL-10. Add floor-model tests mirroring test_probe_rank_grid's floor tests; keep a chance fallback only if probe_rank_cls keeps one [D6, F2]

## `tests/test_probe_rank_grid.py`  (keep-trim)

- Drop `probe_rank` from the import on line 18. Delete test_teacher_fp_cell_reproduces_the_single_cell_stage if probe_rank.py is not ported
- **[DONE 3b]** Delete test_the_anchor_and_the_projection_are_different_estimators_off_the_reference: its premise is the teacher-sd scaling vs own standardization, which D7's raw basis removes
- **[DONE 3b]** test_a_cell_is_projected_through_the_teachers_map_not_its_own: rewrite with the raw teacher-FP basis (no /sd, no standardize) [D7]
- **[DONE 3b]** Delete or invert test_summarize_averages_ratios_not_a_ratio_of_means: ratio of means everywhere [D7]
- **[DONE 3b]** The margin-filter tests test_a_condition_the_control_beats_is_excluded_not_averaged_in, test_usable_conditions_reports_what_it_dropped, test_excluded_conditions_still_count_in_absolute_auroc and test_chance_floor_drops_nothing_on_real_shaped_margins: delete or rewrite. D7 drops the per-condition 0.02 margin filter in favour of a ratio of means, under which a sign-inverted single condition is no longer divided by
- (Pillar-0's probe_rank_grid; Q10 2026-11-02 makes the per-replicate floor standard there, so this goes unless the evaluation unit keeps a chance fallback) test_floor_defaults_to_chance_and_reproduces_the_old_number: D6 makes the per-replicate floor standard, so keep only if a chance fallback survives
- test_select_cells_honours_the_scheme_but_not_for_fp: replace the 'ptq_naive' scheme string with a neutral non-matching name [D1]
- **[DONE 3b]** test_the_reference_cell_meets_its_own_anchor_at_full_rank / endpoint-tolerance tests: re-check them under the raw basis. The identity is k=D projection vs the standardized anchor probe, so tolerances may change
- _gap_frame uses config 'w2a4': it is only a label, so this is optional [D3]
- *Depends on dropped:* rsqr_eval.probe_rank (module-level import; only used by test_teacher_fp_cell_reproduces_the_single_cell_stage)

## `tests/test_profile_step.py`  (drop)

- *Depends on dropped:* rsqr_eval.profile_step
- *Depends on dropped:* rsqr.ptq._attn_rows/_quantize_probs_log2 and RSQR_CHUNKED_ATTENTION (G)

## `tests/test_ptq.py`  (keep-trim)

- **[DONE R2]** Delete lines 14-15, the `rsqr._quant` imports (legacy_fake_quantize, legacy_quantized_forward) [G]
- **[DONE R2]** Delete test_legacy_quant_path_is_untouched and test_legacy_context_manager_still_runs [G legacy quantizer]
- Delete test_per_channel_beats_per_tensor [G per-tensor option, D1]
- Delete test_dynamic_policy_needs_no_calibration. a_policy='dynamic' exists only for the dynamic_minmax scheme [D1, G: `a_policy="dynamic"` row added 2026-10-21; R3]
- test_observers_only_update_when_asked: ~~rewrite with a_policy='percentile' and calibration=None (observer-only ranges), not a_policy='dynamic'~~ **Wrong as written, see the reviewer below:** use a_policy='percentile', pass a calibration (`calibrate(m, _loader())`) to the update_observers=False half and assert the observers stay not-ready; the update_observers=True half can stay calibration-free
- test_bad_specs_are_rejected: drop the {'w_granularity': 'per_group'} case if the w_granularity field is removed with per-tensor; otherwise keep
- Update the module docstring (legacy dynamic path, per-tensor). The legacy-path sentence went in R2 **[DONE R2]**; per-tensor is pending (R3)
- Add B2/B4/C3 tests (see new_code_needed)
- **Reviewer, wrong:** "test_observers_only_update_when_asked: rewrite with a_policy='percentile' and calibration=None (observer-only ranges), not a_policy='dynamic'". This breaks the first half of the test. With a_policy='percentile', no calibration, unready observers and update_observers=False, quantized_forward reaches the RuntimeError at rsqr/ptq.py:1054-1057 ('ran with no calibrated activation range'). The old test ran only because 'dynamic' was the fallback. The rewrite must pass a calibration (calibrate(m, _loader())) to the update_observers=False half and assert that the observers stay not-ready. The update_observers=True half can stay calibration-free.
- **[DONE R2]** *Depends on dropped:* rsqr._quant (module import, lines 14-15)
- *Depends on dropped:* QuantSpec(w_granularity='per_tensor') and a_policy='dynamic' options (G, D1)

## `tests/test_randinit.py`  (keep-trim)

- Drop `embed` from the import on line 20 [G]
- Delete _labelled_features and test_controls_land_where_their_construction_says_they_must (embed --controls) [G frozen-basis transfer]
- **[DONE H]** _features fixture: add `feature_set` + `split_id` stamps. Once merge_features reads through open_features, unstamped inputs are fatal [H]
- Optional: the 'w2a4' cell in test_merge_unions_cells_and_preserves_values is only a label [D3]
- *Depends on dropped:* rsqr_eval.embed
- **[DONE R2]** *Depends on dropped:* transitively rsqr._quant via rsqr_eval.extract until extract.py is trimmed

## `tests/test_seed_replication.py`  (keep-trim)

- **[DONE H]** test_a_legacy_checkpoint_warns_rather_than_fails: invert, so an unstamped checkpoint is fatal [H: no legacy-unstamped path]
- **[DONE H]** test_an_unstamped_file_warns_and_still_loads: invert, so open_features on an unstamped file is fatal [H]
- test_an_unkeyed_cache_is_refused_by_a_keyed_run: delete the final line `_fit(tmp_path / 'c', teacher_cache_path=str(cache)) # legacy contract still honoured`, and assert that an unkeyed run also refuses [C7 keyless fallback dropped]
- **[DONE H]** _derived/_write write unstamped derived splits (test_universe_is_recovered_from_a_derived_split, test_a_derived_split_is_used_as_is_whatever_seed_is_passed, test_the_old_silent_reuse_now_fails_loudly etc.). If resolve_split/universe_names start requiring the stamp, write them via splits.write_ptq_split [H]
- test_nothing_in_the_package_seeds_python_random: keep. It globs rsqr/*.py, so it still covers BitWidthSampler wherever it moves when _quant.py is dropped [C8]
- Add a C7 precision-in-key test beside the cache tests (see new_code_needed)
- **[DONE R2]** *Depends on dropped:* transitively rsqr._quant via rsqr.fit (BitWidthSampler) until the sampler is moved out of _quant.py

## `tests/test_seeds_report.py`  (keep-trim)

- **[DONE 3d]** CONFIGS/NESTED/drop tables: w2a4 -> w3a4 (and add w3a3) [D3, D3b]
- **[DONE 3d]** test_verdict_is_the_protocol_t_interval: rewrite for the two primary endpoints (DiD AND quantized gap student-teacher W4A4, both lower bounds > 0 = REPLICATED) plus the rho@10 geometry verdict. The '§8.3 secondary' section becomes w3a4. 'PROVISIONAL, 4 of 5' depends on n replicates (open, data talk) [D5, D3b, D7]
- **[DONE 3d]** test_no_verdict_without_the_nested_auroc: w2a4 -> w3a4 [D3b]
- **[DONE 3d]** test_random_floor_is_the_mean_over_nets_on_the_report_conditions and test_random_floor_refuses_missing_conditions: these test the --random-probe pilot CSV ('PILOT holdout'). No pilot exists in the new repo and D6 makes the per-replicate floor standard, so delete them, or keep only if --random-probe survives
- **[DONE 3d]** test_signal_retained_is_a_ratio_of_means_against_teacher_fp: drive it from per-replicate floors (_floor) instead of --random-probe [D6]
- **[DONE 3d]** test_a_floor_missing_for_one_replicate_falls_back: with the floor in the standard chain, a missing floor should be an error, not a PROVISIONAL fallback to the pilot [D6]
- **[DONE H]** **[DEFERRED to the H unit, 3d]** _replicate fixture: features.npz holds only split_id. Once seeds_report reads through open_features (H fix), write a valid stamped features file (names/cells/feature_set/split_id)
- _replicate spectrum_summary 'ptq_naive' filter rows: keep as a robustness fixture or drop under D1 (optional)
- test_replicate_name: example paths runs/pillar0_seeds/... are only labels (optional)
- **[DONE H]** **[D3 part DONE 3d; stamped-file part DEFERRED to the H unit]** **Reviewer, missing:** The _with_features fixture (used by test_density_figures_across_replicates) is a second unstamped features writer. It writes split_id only, with no feature_set and no names/labels, so it needs the same stamped-file fix as _replicate once seeds_report goes through open_features. The same test also asserts fig_marginals_density_w2a4.png and loops over w8a8/w4a4/w2a4; that loop follows marginals.CONSISTENCY_PREF and must move to the D3 grid. (H, D3)
- **[DONE 3d]** **Reviewer, missing:** test_per_replicate_floor_is_used_with_the_nested_auroc also passes `--random-probe` (line 309), not only the tests listed. If --random-probe goes under D6, it must be dropped here as well. (D6)
- **[DONE 3d]** *Depends on dropped:* seeds_report --random-probe pilot-floor path (pilot artifacts are not ported; D6)

## `tests/test_spectral.py`  (keep-trim)

- Line 11 import: drop `rankme` and `rankme_centred`; drop `_centred` too if it is used only by the RankMe test [D8]
- test_both_measures_give_k_on_a_flat_spectrum: remove the rankme_centred assert, keep effective_rank [D8]
- test_collapse_reads_as_one: remove the rankme(X) assert, keep effective_rank [D8]
- test_all_measures_are_scale_invariant: iterate over effective_rank only [D8]
- Delete test_rankme_exceeds_participation_ratio_on_a_decaying_spectrum, test_centring_is_what_separates_rankme_from_rankme_centred and test_matches_published_rankme_formula [D8]
- Update the module docstring (Renyi family / RankMe)
- *Depends on dropped:* rsqr_eval.extract.rankme / rankme_centred (removed by D8)
- **[DONE R2]** *Depends on dropped:* transitively rsqr._quant via rsqr_eval.extract until extract.py is trimmed

## `tests/test_tsne.py`  (drop)

- *Depends on dropped:* rsqr_eval.tsne
- *Depends on dropped:* rsqr_eval.embed (via tsne)

## Cross-file issues (critic)

- **[closure/verbatim-snapshot]** The policy for the verbatim snapshot is not the same across groups. rsqr/_quant.py is copied verbatim even though it ends up dropped, so that its four importers still import. rsqr_eval/models/ctclip.py, by contrast, is dropped at copy time, although kept rsqr_eval/models/pillar0.py:51 imports it at module scope. As a result, every Pillar-0 stage fails to import in the snapshot commit: train, extract, fold_bn, finetune, verify_quant and mem_probe with --model pillar0, plus tests/test_io_retry.py. So do stl10_resnet18/vit_b16.fold_batchnorm, which imports pillar0. At module scope ctclip.py imports only os, sys and torch (CT-CLIP's packages load lazily), so it can be copied temporarily on the same terms as _quant.py and deleted in the commit that lands the new Merlin index. The other option is to put the pillar0 index trim in the first trim commit. One of the two has to be chosen explicitly. **RESOLVED 2026-10-21: copied as temporary files (PORTING.md "Temporary", PROVENANCE.md).** This is the only kept-to-dropped import edge among kept non-test modules; the AST graph and grep of importlib/subprocess show no others.  
  Files: `rsqr_eval/models/pillar0.py`, `rsqr_eval/models/ctclip.py`, `rsqr/_quant.py`, `rsqr_eval/models/stl10_resnet18.py`, `rsqr_eval/models/stl10_vit_b16.py`, `tests/test_io_retry.py`
- **[closure/tests-on-dropped]** Five kept test files import dropped modules at module level: test_analysis imports analyze_wonly (and runs `python -m rsqr_eval.analyze_wonly` through subprocess), test_frozen_transfer imports embed_cls, test_probe_rank imports probe_rank, test_probe_rank_grid imports probe_rank, and test_randinit imports embed. Each one fails at collection, so all of its kept tests fail with it, unless the import trim goes into the copy commit. Each test group already lists these trims, but none of them says the trim has to land with the copy. Unlike the source modules, none of these test files has a temporary-copy fallback, because the dropped modules are not copied at all. **RESOLVED 2026-10-21: analyze_wonly.py, embed.py, embed_cls.py and probe_rank.py were copied as temporary files (PORTING.md "Temporary", PROVENANCE.md); R4 and R9 delete them with their tests.**  
  Files: `tests/test_analysis.py`, `tests/test_frozen_transfer.py`, `tests/test_probe_rank.py`, `tests/test_probe_rank_grid.py`, `tests/test_randinit.py`
- **[closure/dynamic-imports]** Checked: the only computed-name imports in kept code are fold_bn.py:175, mem_probe.py:77 and verify_quant.py:55 (`rsqr_eval.models.{args.model}`), models/__init__.py:39 (models.load, which takes dotted paths and is used by tests' `_fixtures.tiny_backbone`), and pillar0.py:71-72 (the HF transformers_modules cache, outside the repo; the models group's new_code_needed replaces it with a loader that reads from the checkpoint folder). The script-to-stage graph is accurate except for submit_stl10_lowbit.sh (`rsqr_eval.$stage`), which is dropped. After the corrections no further kept-to-dropped edges exist.  
  Files: `rsqr_eval/fold_bn.py`, `rsqr_eval/mem_probe.py`, `rsqr_eval/verify_quant.py`, `rsqr_eval/models/__init__.py`, `rsqr_eval/models/pillar0.py`
- **[closure/slurm-resources]** Not caught by any group except for plot_ft_seeds. `_slurm.submit` raises KeyError for any stage without a RESOURCES entry (_slurm.py:117-118). Six kept stages call `_slurm.handle` with names that are missing from RESOURCES: decomp, marginals, probe_rank_cls, seeds_report, ft_seeds_report and plot_ft_seeds. Their `--submit` paths are broken in the archive too. The raw-sbatch chains do not need them, but the cluster-profile rewrite of _slurm should either add the entries or remove `--submit` from these stages. RESOURCES is keyed by stage only, so STL-10 train/extract would inherit Pillar-0's sizes; the profile needs per-backbone overrides.  
  Files: `rsqr_eval/_slurm.py`, `rsqr_eval/decomp.py`, `rsqr_eval/marginals.py`, `rsqr_eval/probe_rank_cls.py`, `rsqr_eval/seeds_report.py`, `rsqr_eval/ft_seeds_report.py`, `rsqr_eval/plot_ft_seeds.py`
- **[verdict/reviewer-vs-classifier]** I checked each disagreement against the files and agree with the reviewers in these cases: - _quant.py line refs: BitWidthSampler is at 47 (sample() at 66), fake_quantize at 39, quantized_forward at 82. - bn_stats users: only extract.py:43/604/609 and bn_recal_probe.py. - The extract '::p' assert must be conditional: ResNet18 has no SDPA site. - labels CONDITION_SETS removal breaks probe_rank_grid's 'protocol15' default. - G2 is not fully fatal: fold_bn.py:295 prints FAIL on 1-cos>=1e-6 but raises only on rel>=1e-2 at :296. - finetune's build_labels branch must stay: tests/_fixtures/tiny_backbone.py:49 defines build_labels. - `--init pretrained` removal needs a stamped tiny checkpoint fixture. - The test_ptq observers-test rewrite: without calibration and with update_observers=False, ptq.py:1054 raises. - mem_probe does not raise; it takes the `seeding` branch. - README: do not change rsqr.fit's w_bits default. METHOD C1 fixes the harness grid, not the package default. The classifier's 'default should read (4,8)' in the fit trims should be dropped or written into METHOD first.  
  Files: `rsqr/_quant.py`, `rsqr/ptq.py`, `rsqr_eval/extract.py`, `rsqr_eval/fold_bn.py`, `rsqr_eval/finetune.py`, `tests/test_ptq.py`, `rsqr_eval/mem_probe.py`, `README.md`, `rsqr/fit.py`
- **[verdict/reviewer-partly-wrong]** arms group, seeds_report D6 correction. The reviewer says load() (seeds_report.py:112) would discard floor rows before replicate_floors sees them. That is wrong for the floor itself: replicate_floors (seeds_report.py:252-279) does its own unfiltered pd.read_csv of `<rN>/<sub>/report/probe_results.csv` and averages `groupby('model')` over every model at fp. The real hazard is the opposite one. If it is pointed at the grid's own report (sub='grid'), it would average teacher, student and floor nets together and call that the floor. The trim must therefore add an explicit floor-model filter to replicate_floors. The load() filter does matter for the other arms, e.g. probe_rank_grid rows of the floor models. So the reviewer is right that --floor-models must be threaded through, but for a different reason.  
  Files: `rsqr_eval/seeds_report.py`
- **[Q10 decided 2026-11-02: floor nets in the grid's own features.npz, extracted at fp in the same job, floor role; --floor-dir removed; Pillar-0 only, nothing in analyze_cls / probe_rank_cls]** **[consistency/D6-floor-design]** The groups give three incompatible designs for the per-replicate floor: - pipeline-core: per-model config lists in extract, with floor nets in the grid's features.npz and model roles in _analysis/analyze_cls. - arms: read the floor from the grid's own probe_results.csv and remove --floor-dir. - examples: a second fp-only extract into rN/randinit inside the same --wrap, keeping seeds_report's --floor-dir layout, plus merge_features for probe_rank_grid. Whichever is chosen also determines the other consumers: - whether spectrum, marginals and analyze must exclude floor models (they take every model by default); - whether analyze needs a separate `--teacher rand_s0` floor run; - how probe_rank_grid and probe_rank_cls get --floor-models; - the seeds_report readers. Choose one before any trim. The archive pattern is two extract calls in one job plus merge_features into grid/features.npz plus model roles. It is the least new code, and it keeps D6's 'same job' wording.  
  Files: `rsqr_eval/extract.py`, `rsqr_eval/_analysis.py`, `rsqr_eval/analyze_cls.py`, `rsqr_eval/seeds_report.py`, `rsqr_eval/probe_rank_grid.py`, `rsqr_eval/probe_rank_cls.py`, `rsqr_eval/spectrum.py`, `rsqr_eval/marginals.py`, `rsqr_eval/merge_features.py`, `examples/pillar0_seeds_extract.sh`, `examples/pillar0_seeds_report.sh`
- **[method-text/B5-inaccurate]** METHOD B5 says 'training has no P observer today (rsqr/ptq.py:828-833 raises)'. Verified: ptq.py:818 `seeding = observers is not None and update_observers` is True on every training forward (fit.py:257, finetune phase 2). So linear_probs is False in training, and P silently goes through attn_impl, which is the log2 `_attn_math`. The 828-833 raise fires only for update_observers=False passes with observers, i.e. validation and evaluate, under linear mode. The same conflation exists at the layer level, in ptq.py `elif not (observers is not None and update_observers)` around line 1046: a live layer whose observer is not ready runs in FP silently during training. METHOD should state the mechanism correctly. The B5/B11 build must: - separate the FP seeding pass (a_bits None) from quantized training; - refuse any site or layer that runs unquantized under a quantized spec, including observer-not-ready during training; - extend B1b to cover a patched site that ran in FP, not only GEMMs that bypass patching. This affects rsqr.fit, finetune phase 2 and mem_probe.  
  Files: `rsqr/ptq.py`, `rsqr/fit.py`, `rsqr_eval/finetune.py`, `rsqr_eval/mem_probe.py`, `METHOD.md`
- **[2026-11-02: items about an STL-10 floor and probe_rank_cls --floor-models are superseded by Q10; STL-10 is descriptive, F2]** **[run-path/STL-10-F1]** No kept script or CLI runs the STL-10 five-replicate design. The stages exist: train, extract (build_labels branch), analyze_cls, spectrum, probe_rank_cls, marginals, train --decomp. What is missing: (1) A CLI for the base split. _vision.write_split (_vision.py:223) has no caller, and `python -m rsqr_eval.splits` is Merlin-only: it loads Merlin labels for the universe and applies the protocol15 gate. (2) A per-seed derived ptq_split.json BEFORE train. train.py:138 needs the derived file; for Pillar-0 fold_bn derives it via resolve_and_persist, and extract derives only after training. A thin `splits derive --base --seed --n-calib --n-dev` is enough, since make_ptq_split already takes the seed. (3) Chain scripts per backbone, modelled on pillar0_seeds*.sh. (4) The floor for STL-10: `random#{0,1,2}` without @ref works via build_model(None). (5) analyze_cls endpoints written to a CSV. (6) probe_rank_cls --floor-models. (7) A multiclass cross-seed report. seeds_report reads only AUROC/Pillar-0 CSVs. (8) `train --decomp` on r1 per backbone. (9) An STL-10 epoch budget. METHOD gives lr and batch size but no epochs; the archive used 50.  
  Files: `rsqr_eval/models/_vision.py`, `rsqr_eval/splits.py`, `rsqr_eval/train.py`, `rsqr_eval/analyze_cls.py`, `rsqr_eval/probe_rank_cls.py`, `rsqr_eval/seeds_report.py`, `rsqr_eval/decomp.py`
- **[run-path/D6-pillar0]** The floor is not in any kept chain. pillar0_seeds_floor.sh is dropped, and pillar0_seeds_report.sh defaults to the pilot's randinit_probe.csv, which is not ported. It needs the design choice in the D6 consistency issue (decided, Q10), plus edits to pillar0_seeds_extract.sh and pillar0_seeds_report.sh: the floor ckpts, --floor-models for probe_rank_grid, --conditions with the frozen A5 list for analyze, the floor analyze and probe_rank_grid, and --secondary-config w3a4 for seeds_report.  
  Files: `examples/pillar0_seeds_extract.sh`, `examples/pillar0_seeds_report.sh`, `examples/pillar0_seeds_floor.sh`
- **[rule form decided, Q9]** **[run-path/A5-step0]** The Pillar-0 chain has no first step. pillar0_seeds.sh starts from the pilot's runs/pillar0_paper/ptq_split.json, which is not ported. It needs: - check_data; - the own Merlin index and universe file; - the A5 count-based condition freeze written as one file that every consumer reads: splits, analyze --conditions/--figure-conditions, probe_rank_grid --conditions, seeds_report, fit_head/finetune CONDS and audit_labels; - splits --replicates. The A5 wording differs from splits.draw_replicates, which rejects a draw. PROTOCOL v2 must pick one rule before splits.py changes.  
  Files: `examples/pillar0_seeds.sh`, `rsqr_eval/splits.py`, `rsqr_eval/labels.py`
- **[coverage/untested-kept-modules]** Kept modules with no test today: - train.py: home of teacher_cache_key (C7) and the early-stopping flag (C5). - analyze_cls.py: the F2 endpoints. Its `order` list silently drops w3a4/w3a3. - models/_vision.py, stl10_resnet18.py, stl10_vit_b16.py: the B1b fused_attn and C4 asserts will live here. - extract.main: tests cover only helpers. - labels.load: A6 `-1` masking is untested. Its only test, resolve_conditions/PROTOCOL lists in test_analysis, is removed by the A5/G trims, so labels.py ends with almost no coverage. - audit_labels, mem_probe, verify_quant, plot_ft, plot_ft_seeds. - BitWidthSampler (C1b) has zero coverage, wherever it moves. - _slurm.submit. Minimum to add: a labels.load masking test on a synthetic CSV; a train.py end-to-end on tiny_backbone covering cache-key precision and early stopping on by default; an extract.main end-to-end (D1/D3/D6/D8 stamps); an analyze_cls endpoint test; a sampler i.i.d. test. Diagnostics (mem_probe, verify_quant, plot_*) can stay untested if stated. Also: dropping test_chunked_attention removes the only test that backward through a patched SDPA gives correct gradients. A non-chunked version belongs with the B5/B11 build.  
  Files: `rsqr_eval/train.py`, `rsqr_eval/analyze_cls.py`, `rsqr_eval/models/_vision.py`, `rsqr_eval/models/stl10_resnet18.py`, `rsqr_eval/models/stl10_vit_b16.py`, `rsqr_eval/extract.py`, `rsqr_eval/labels.py`, `rsqr_eval/audit_labels.py`, `rsqr_eval/mem_probe.py`, `rsqr_eval/verify_quant.py`, `rsqr_eval/plot_ft.py`, `rsqr_eval/plot_ft_seeds.py`, `rsqr/_quant.py`, `tests/test_chunked_attention.py`
- **[coverage/at-risk-after-drop]** Coverage that survives only if a mixed file is trimmed rather than dropped. Confirmed: - spectrum.summarize / rho_teacher_at_10, the pre-registered D7 endpoint, is tested only in tests/test_frozen_transfer.py, which is otherwise embed_cls. - Linear P (B5) is tested only in tests/test_attn_probs_linear.py. - fold_bn.main end-to-end is tested only in tests/test_bn_fold_published.py. - The shared _probe_rank helper tests live in tests/test_probe_rank.py, whose stage is dropped. The tests group's verdicts handle all four correctly. Do not shortcut them to 'drop'.  
  Files: `tests/test_frozen_transfer.py`, `tests/test_attn_probs_linear.py`, `tests/test_bn_fold_published.py`, `tests/test_probe_rank.py`
- **[status 2026-11-02: Q1, Q3, Q4, Q6, Q7, Q8, Q9, Q10, Q13 and the evaluation part of Q11 decided; see METHOD]** **[method-gap]** (Now the 14 open implementation questions in METHOD.md: (a) Q4, (b) Q5, (c) Q6, (d) Q7, (e) Q1, (f) Q3, (g) Q11, (h) Q12, (i) Q2, (j) Q8, (k) Q13, (l) Q9. (g) is partly decided 2026-10-21: BN-live and weight-only are in METHOD G, unit R4; `--conditions auto` is still open. (h): G no longer removes `--bn-stats published`; ON HOLD until the user decides, C6/A7.) Choices the trims require that METHOD does not settle (rule 3: METHOD first): (a) B4 when the range excludes 0 (lo>0 gives z<0): nudge to include 0, or not. (b) E7 vs D2: an mse-selected activation clip makes finetune.observer_tails exit, and no observer equivalent is defined. (c) D7 anchor estimator. Under the raw basis the k=D identity with the pipeline anchor fails (_probe_rank ENDPOINT_TOL). Anchor with probing.unscaled, or drop the check. (d) B8 scope for rsqr.fit validation (it gates checkpoint selection) and for the decomp probe (a reported figure). Both are bf16 today. (e) F2 within-replicate statistics for STL-10. There are no conditions, so D5's condition bootstrap, sign test and Wilcoxon have no analogue. A 'paired image bootstrap' is an unagreed estimator. (f) F2 vs D4 parity. analyze_cls uses 1 repeat and 3 inner folds against D4's 5x5 with 5 inner folds, and it has a qit gradient-head estimator that METHOD does not name. (g) Removing freeze_bn=False (BN-live), the weight-only a_bits=None path and --conditions auto. Implied by A1/C6/E9/A5, but G does not list them. (h) The C6-vs-G tension: removing --bn-stats published while C6 keeps 'compare published' open under A7. (i) The STL-10 training budget (epochs) and early-stopping values. (j) Decomposition probe set: val rows or holdout. (k) D8: the fate of the raw cos_teacher_fp / cos_own_fp columns. (l) The A5 rule form: reject the draw, or admit the conditions that pass on every holdout.  
  Files: `METHOD.md`, `rsqr/ptq.py`, `rsqr_eval/finetune.py`, `rsqr_eval/_probe_rank.py`, `rsqr/fit.py`, `rsqr_eval/decomp.py`, `rsqr_eval/analyze_cls.py`, `rsqr_eval/fold_bn.py`, `rsqr_eval/extract.py`, `rsqr_eval/splits.py`
- **[unclassified]** I compared the full archive file list (find, minus .venv/runs/logs/checkpoints/.git). Every file is in some group. The examples reviewer correctly adds runs/ (tracked), logs/ (logs/README.md and logs/smoke/pillar0_gate.txt are tracked), checkpoints/, rsqr.egg-info/, .venv/, .pytest_cache/ and examples/__pycache__/ (also rsqr_eval/__pycache__ and tests/__pycache__) as drop. All of them are drop. Any copy must be by explicit file list, not by tree, because .claude/settings.json is tracked and pre-allows git rm/mv and sbatch.  
  Files: `runs/`, `logs/`, `checkpoints/`, `rsqr.egg-info/`, `_pycache_ dirs`, `.pytest_cache/`, `.claude/settings.json`
- **[portability/gitignore]** The new data rule must be anchored (`data/*` or `/data/*` with `!data/README.md` and `!data/checksums.sha256`), never a bare `data/`. A bare `data/` would also ignore the proposed new package rsqr_eval/data/ (paths.py, the index builder), and those files would silently never be committed. The archive's unanchored `checkpoints/` already matches data/checkpoints/, which is harmless. The global `*.pt`/`*.npz` rules mean no binary test fixtures can be committed, which matches current practice. The .gitignore must land in the first commit, before anything goes into data/.  
  Files: `.gitignore`
- **[consistency/cross-group-trim-coupling]** Trims that must move together across groups, and that no single group fully lists: - extract `--schemes` and `--attn-probs`, with every kept script that passes them: pillar0_seeds_extract.sh and pillar0_finetune_seeds.sh. finetune_seeds' stage-0 fit extract reuses the grid calibration, which must then carry '::p'. - train `--quantizer`/`--no-freeze-bn`/`--early-stopping`, with pillar0_seeds.sh:121 (`--quantizer` **[DONE R2]**). - C3's observer API, with ptq.py:861 (new attention observers copy p_low/p_high), finetune.observer_tails and tests/test_finetune.py:419. - QuantSpec losing w_granularity, with test_finetune spec fixtures and verify_quant's print. - H's no-unstamped rule, with fixtures in test_analysis, test_marginals, test_randinit, test_seed_replication, test_seeds_report, test_bn_fold_published and test_finetune. A shared stamped-fixture helper is advisable. - The 'EXPLORATORY' label in analyze_ft, ft_seeds_report and plot_ft_seeds, with the asserts in test_finetune.py:249 and test_ft_seeds_report.py:92.  
  Files: `rsqr_eval/extract.py`, `rsqr_eval/train.py`, `rsqr/ptq.py`, `rsqr_eval/finetune.py`, `examples/pillar0_seeds.sh`, `examples/pillar0_seeds_extract.sh`, `examples/pillar0_finetune_seeds.sh`, `tests/test_finetune.py`, `tests/test_ft_seeds_report.py`
- **[SUPERSEDED 2026-11-02: no STL-10 floor (Q10), so moot]** **[minor/D6-STL10-BN]** (Q10) For STL-10 ResNet18, extract.randomize resets BatchNorm running stats to mean 0 / var 1 (via reset_parameters), and extraction runs in eval mode. The 'untrained' floor net therefore has identity-like BN normalisation through 18 layers. Activations may be badly scaled; the probe's StandardScaler absorbs part of that. METHOD D6 does not say how BN is treated in a floor net for a backbone that keeps BN (Pillar-0's T* is folded, so the question does not arise there). Worth one line in METHOD D6 or F2, or a check that the floor features are not degenerate (agreement 'spread').  
  Files: `rsqr_eval/extract.py`, `METHOD.md`
- **[closure, rsqr-package review]** rsqr_eval/train.py passes `quantizer=args.quantizer` (flag `--quantizer` with choice 'dynamic', :72, :194; **[DONE R2]**) and `freeze_bn=args.freeze_bn` (R4) (`--no-freeze-bn`, Merlin help text, :73-78, :196) into fit. The fit trims remove both parameters, but note 6 (cross-group deps) does not mention train.py. Also `--early-stopping` is opt-in (:79), which conflicts with C5 (on). That is the train group's trim, but it is coupled to fit's early-stopping parameterisation.
- **[closure, rsqr-package review]** tests/test_fit.py depends on removed fit features: test_fit_runs_on_both_quantizer_paths is parametrized over 'dynamic' (:51-57), test_bad_quantizer_is_rejected (:71-72), test_dynamic_path_records_no_observer_curve (:90-92) (these three **[DONE R2]**), and the freeze_bn=False tests (:278-306, :356, :383, :467). They must be dropped or rewritten in the same commit as the fit trims.
- **[closure, rsqr-package review]** tests/test_seed_replication.py:351-360 asserts that the keyless legacy contract is still honoured (`_fit(... teacher_cache_path=...)` with no key after removing the .key sidecar). It breaks under the C7/G keyless-cache removal.
- **[closure, rsqr-package review]** tests/test_ptq.py imports the legacy fake_quantize/quantized_forward (:14-15, tests at :487-505; **[DONE R2]**), tests per-tensor weights (:49-58), calls `_mse_clip_absmax(w, 4, per_channel=True)` (:391-393), and has a bad-spec case on w_granularity (:524). All of these break under the ptq trims.
- **[closure, rsqr-package review]** tests/test_finetune.py:419 constructs `EMAPercentileObserver(p_low=0.05, p_high=99.95)`, and :456-459 put `w_granularity` in ptq_selected spec dicts. Both break under the C3 observer API change and the removal of the QuantSpec field.
- **[closure, rsqr-package review]** tests/test_attn_probs_linear.py (set_attention_prob_quantizer, _quantize_probs_log2, RSQR_CHUNKED_ATTENTION; the chunked part **[DONE R1]**; test_chunked_attention.py and test_profile_step.py were not copied), tests/test_chunked_attention.py, tests/test_profile_step.py (_ChunkedQuantAttn, _attn_rows, _quant_ctx) and rsqr_eval/verify_quant.py (spec.w_granularity) depend on ptq internals that the trims delete. They must be dropped, or rewritten to cover linear P and P observers.
- **[closure, rsqr-package review]** examples/resnet18_stl10.py:22/:55 calls the legacy `rsqr.quantized_forward([model], w, a)`. If the examples group keeps this demo, the __init__ export switch breaks it. (Moot: the demo was dropped and not copied; the export switch is **[DONE R2]**.)
- **[closure, pipeline-core review]** Trims here break kept example scripts. Removing train `--quantizer` breaks examples/pillar0_seeds.sh:121, which passes `--quantizer observer` (both **[DONE R2]**). Dropping extract `--schemes` breaks pillar0_seeds_extract.sh:93, pillar0_seeds_floor.sh:93, pillar0_finetune.sh:126 and pillar0_finetune_seeds.sh:183, which all pass `--schemes`. The `--nested-configs fp,w4a4,w2a4` hardcoded at pillar0_seeds_extract.sh:97 and pillar0_seeds_floor.sh:108 also needs the D3 grid. The examples group must change in step, or these flags must stay as accepted no-ops.
- **[SUPERSEDED in part 2026-11-02: the STL-10 cross-replicate report is descriptive, mean ± s.d. only; no t-interval rule, no 'both primaries', F2]** **[closure, pipeline-core review]** new_code_needed has no cross-replicate report for STL-10. seeds_report.py reads only Pillar-0 AUROC CSVs (report/probe_results.csv, auc_nested), and nothing reads analyze_cls's accuracy.csv except embed_cls (dropped). F2 requires the same mean ± s.d. and 95% t-interval rule over the 5 STL-10 replicates for both primaries, w3a4 and rho@10, so a multiclass cross-seed aggregation has to be built or seeds_report extended.
- **[closure, pipeline-core review]** new_code_needed omits the C4 dropout assert, which METHOD H lists as a new guard beside B1b.
- **[closure, pipeline-core review]** merge_features trim 'load inputs through _analysis.open_features': open_features defaults to expect='holdout', so merging fit-partition files (fit_head/QAT inputs) would exit. The trim should say expect=None plus assert_same_partition on both stamps.
- **[DONE 3c]** **[closure, pipeline-core review]** analyze_cls pivots with pivot_table(index=model, columns=config), which averages across schemes without a scheme filter (it ignores the scheme column it parses). This is harmless once D1 leaves only ptq_best, but a fail-on-multiple-schemes guard belongs with the trim that replaces its `order` list.
- **[closure, pipeline-core review]** C6 vs G tension (already in the reviewer's notes, confirmed against the code). fold_bn's published path is the only implementation of 'compare recalibrated vs published in the same FP gate', which C6 keeps open pending A7. Removing it per G is correct today, but record in METHOD that it would be rebuilt. (Superseded 2026-10-21: METHOD G no longer removes it; ON HOLD until the user decides, C6/A7.)
- **[closure, arms review]** Kept tests that the listed trims break, beyond those in the classification's note 4: (a) tests/test_seeds_report.py exercises --random-probe and random_floor (lines 212-230, 264-325), which the D6 trim removes. (b) tests/test_probe_rank_grid.py imports usable_conditions and floor_series (lines 20-22) and tests the chance-floor default and margin exclusion (from line 345), which the D6/D7 trims remove. (c) tests/test_marginals.py lines 87-94 build fixtures with ptq_naive/dynamic_minmax schemes to test pick_cell disambiguation, which D1 removes. (d) tests/test_decomp.py line 100 tests parse_cell('w2afp') and lines 204-210 test the legacy probe_set fallback, which the decomp trims remove or optionally remove. Each needs a matching test trim.
- **[closure, arms review]** D6 puts the random-init nets in the same features.npz as the grid. spectrum and marginals take every model by default, so the floor nets show up in spectrum's fp panel and in marginals_summary.csv. This is cosmetic and nothing crashes (figures.assign_colors cycles), but the arms should exclude floor models or accept --floor-models consistently with probe_rank_grid.
- **[DONE 3c]** **[closure, arms review]** decomp.py line 59 has the same sys.path.insert hack that the classification removes from probe_rank_grid and probe_rank_cls. Not listed for decomp, so the trims are inconsistent; this is not a METHOD.md item.
- **[closure, arms review]** The import closure is otherwise correct, checked against the source. No kept rsqr_eval module imports probe_rank, embed, embed_cls, pca_filter or tsne, and grep finds no string or subprocess references either. probe_rank_cls needs probe_rank_grid.select_cells and _probe_rank. ft_seeds_report needs seeds_report.t_interval/T_LEVEL. train needs decomp. seeds_report needs marginals. All of these are kept.
- **[closure, qat-and-tools review]** No kept file in this group imports a dropped module. Verified by grep: analyze_wonly is referenced only by tests/test_analysis.py (l.19, 97, 109, 207) and in the docstrings of analyze.py and _analysis.py. profile_step is referenced only by tests/test_profile_step.py and _slurm. smoke_scope is referenced only by _slurm and nnfoundation_cnn (dropped). backfill_agreement is called only by examples/pillar0_grid2_merge.sh (submit_pillar0_grid2.sh mentions it in a comment). mem_probe is referenced by attn_validate and nnfoundation_vit (both dropped) and by a commented line in examples/submit_pillar0_a40.sh. The reviewer's dependency notes hold.
- **[closure, qat-and-tools review]** Trim side effects on kept tests are not listed anywhere in the classification: tests/test_finetune.py (--init pretrained, unstamped heads and splits, _write_run without auc_frozen, test_patience_zero_runs_the_whole_budget and the l.807 default assertion if --patience 0 is removed, test_observer_tails_* if C3 rewrites observer_tails) and tests/test_ft_seeds_report.py (the EXPLORATORY assertion and the path-based split refusal). Each trim commit has to carry its test changes.
- **[closure, qat-and-tools review]** Cross-group (ptq.py): `seeding = observers is not None and update_observers` (ptq.py:822) conflates the FP observer-seeding pass with every training forward. The B5/B11 build must split the two. Otherwise RSQR training (fit.py:257) and QAT phase 2 (finetune l.832) never apply linear P quantization, and with log2 removed they have no defined P path at all.
- **[closure, qat-and-tools review]** Outside this group: data/README.md l.21 describes the label CSV as '-1 missing', the README claim the archive refuted (audit_labels: -1 holds affirmative findings, 49.1% for atelectasis). The new CLAUDE.md says 'not determinable, masked'. Worth aligning before audit_labels is re-run under A5.
- **[closure, qat-and-tools review]** Verified OK: plot_ft_seeds has no _slurm.RESOURCES entry (it would hit a KeyError on --submit). Every replicate's W4A4 selection is minmax/percentile (r4 student p99.5), so finetune.observer_tails never hit the mse exit. finetune scores the holdout with end-of-training observer ranges (l.700-705), and best['state'] holds only weights (l.864-869). evaluate() runs under bf16 autocast via _forward. analyze_ft's bootstrap is stratified and paired (stats.bootstrap_indices).
- **[closure, tests review]** No dropped test file is needed by a kept file. Verified by grep: nothing imports test_chunked_attention, test_merlin_l2, test_pca_filter, test_profile_step or test_tsne. There is no conftest.py, and no test references examples/*.sh. The only importlib indirection is `--model _fixtures.tiny_backbone` via rsqr_eval.models.load, which is lazy (models/__init__.py imports no adapter), so the fixtures pair is correctly kept.
- **[closure, tests review]** Coverage claims checked and correct: spectrum.summarize/correlate is exercised only in test_frozen_transfer.py, and _attn_math_linear plus the '::p' keys only in test_attn_probs_linear.py. The kept spectrum and linear-P tests must not be dropped along with those files.
- **[closure, tests review]** The transitive rsqr._quant dependency via extract.py:42 and fit.py:29 is correctly reported (**[DONE R2]**: both imports are gone). The same applies to pillar0.py:51 importing models.ctclip at module scope (test_io_retry cannot import until it is replaced). (ctclip.py is a temporary copy until the new index lands; see [closure/verbatim-snapshot].)
- **[closure, tests review]** test_chunked_attention also held the only test that backward run outside the quantized_forward context still gives correct gradients through a patched SDPA (test_end_to_end_matches_and_survives_backward_outside_context). Once B5/B11 add training-time P quantization, a non-chunked version of that test should go into the B5/B11 new-code item, which today covers only observer attachment.
- **[closure, examples-and-top-level review]** examples/pillar0_seeds_extract.sh and the dropped pillar0_seeds_floor.sh: the floor analyze (`--teacher rand_s0 --nested-configs fp`) must also get the frozen A5 condition list. Otherwise seeds_report.replicate_floors (seeds_report.py:269-272) exits when the floor CSV lacks a condition from the grid's set.
- **[closure, examples-and-top-level review]** The A5 condition list feeds, implicitly, five stages run by the kept scripts: splits, analyze, probe_rank_grid, seeds_report and fit_head/ft (E1 CONDS). The trims handle it only for CONDS and the step-0 comment. A single frozen-list file produced in step 0 and passed everywhere is the missing chain piece.
- **[closure, examples-and-top-level review]** Kept rsqr_eval/models/pillar0.py imports the dropped rsqr_eval/models/ctclip.py at module scope (pillar0.py:51). That is outside this group, but it is a kept-to-dropped dependency the kept chains hit on every Pillar-0 job.
- **[closure, examples-and-top-level review]** Not an error: the classification's claims hold. .claude/settings.json is tracked (verified by a plain-text grep of .git/index), SEED is read with system python3 (pillar0_finetune_seeds.sh:170, 230), X_RES hardcodes gpu:a40 (:127), the archive train.py has --early-stopping opt-in (train.py:79), and seeds_report reads the floor from <rN>/randinit (seeds_report.py:264).

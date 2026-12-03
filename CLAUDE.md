# RSQR on Gefion: project instructions

RSQR fine-tunes a copy of a trained backbone to reproduce its features under randomly sampled
weight/activation bit widths. `README.md` has the package and the repository layout,
`METHOD.md` the method, `data/README.md` the data layout. The current experiments are the
private-BN student against the private-BN teacher without weight updates, for Merlin and
Pillar-0: `addons/privbn_lowbit/README.md`.

## Working agreement (standing user instructions)

1. **The user does all git. Claude runs no git command at all**, read-only `status` / `log` /
   `diff` included. When work is done, say so and list the files touched.
2. **The user launches every job. Claude never submits** (no `sbatch`, no `--submit`, no
   background launches of deliverables). Building a script is not launching it: write it,
   hand over the exact command, stop. Background diagnostics to answer a question are fine.
3. **`METHOD.md` describes the method.** A choice that changes what is measured (quantizer,
   scope, exemption, estimator, data) is agreed with the user and written there before it
   goes into code.
4. **Explain in plain language.** The user wants every method item understandable without
   reading code.
5. **No Claude attribution** in commit messages or anywhere in the repo history.
6. Verify a job's state (`sacct`, filtering batch/extern steps) before reporting it.

## Environment

- Cluster: Gefion. Jobs use `RSQR_CLUSTER=gefion` (partition `defq`, account `iu_0122`, H100
  80 GB only); `python -m rsqr_eval._slurm flags <stage>` prints a stage's sbatch flags.
- The venv is `.venv`, built by `bash scripts/setup_env.sh` (pinned `requirements.txt`,
  Python 3.12; installs `rsqr` editable). Add-on packages live in
  `addons/backbone_compare/.pylib` (`install.sh`).
- Inputs live under `data/` (or `$RSQR_DATA`); code never writes there. Outputs go to
  `runs/`, logs to `logs/`.

## Tests

```bash
.venv/bin/python -m pytest tests/ -q -p no:cacheprovider -rfEs
(cd addons/privbn_lowbit && PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
  ../../.venv/bin/python -m pytest -q -p no:cacheprovider)
(cd addons/backbone_compare && PYTHONPATH=.:.pylib ../../.venv/bin/python -m pytest tests -q -p no:cacheprovider)
```

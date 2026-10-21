"""`--submit`: re-run this exact command as a Slurm job.

One command should be one job. Each stage declares the resources it needs, and passing
`--submit` re-submits the same argv (minus the flag) through sbatch, so there is no separate
batch script to keep in sync with the Python interface — a mismatch that has already cost
this project once, when a comma inside an `--export` value silently truncated a config list.
"""

import os
import shlex
import subprocess
import sys
from typing import Dict, Optional

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VENV = os.environ.get("VENV", f"{REPO}/.venv")

# Pre-Ampere nodes have no bf16, which RSQR's AMP requires.
NO_BF16 = ("hendrixgpu05fl,hendrixgpu06fl,hendrixgpu09fl,hendrixgpu10fl,hendrixgpu11fl,"
           "hendrixgpu12fl,hendrixgpu13fl,hendrixgpu17fl,hendrixgpu18fl,hendrixgpu19fl,"
           "hendrixgpu20fl")

RESOURCES: Dict[str, Dict[str, str]] = {
    # 128G because a 3D backbone's dataloader workers each hold a full volume: Pillar-0's
    # are 2.49GB (11 HU-window channels at 384^3), so 6 workers with prefetch overrun 64G.
    "train":   {"gres": "gpu:1", "mem": "128G", "cpus-per-task": "6",
                "time": "40:00:00", "exclude": NO_BF16},
    "extract": {"gres": "gpu:1", "mem": "96G", "cpus-per-task": "6",
                "time": "24:00:00", "exclude": NO_BF16},
    "analyze": {"mem": "32G", "cpus-per-task": "32", "time": "08:00:00"},
    # Supervised task-loss finetuning. Same shape as "train" -- one backbone under
    # fake-quant at batch size 1, dataloader workers each holding a 2.49GB volume.
    # PINNED TO A 48GB CARD, and not by accident: quantized Pillar-0 training peaks at
    # 42.11GB (commit b567769), so it cannot fit a 40GB A100 -- jobs 4849/4850 OOMed there.
    # `gpu:a100` cannot be used to ask for the 80GB model: this cluster files 40GB and 80GB
    # A100s under the same gres type, on the same nodes, with no feature tag. A40 is where
    # five of the seven successful Pillar-0 trainings ran.
    "finetune": {"gres": "gpu:a40:1", "mem": "128G", "cpus-per-task": "6",
                 "time": "40:00:00"},
    # CPU only: fits one logistic regression per (model, config) cell on the train-pool
    # features and scores the holdout once. Minutes; this exists so --submit works.
    "fit_head": {"mem": "32G", "cpus-per-task": "8", "time": "02:00:00"},
    # CPU only: one matplotlib figure from results.json traces. Seconds.
    "plot_ft": {"mem": "4G", "cpus-per-task": "1", "time": "00:15:00"},
    # CPU only: reads a handful of holdout_scores.npz and bootstraps. Seconds.
    "analyze_ft": {"mem": "16G", "cpus-per-task": "4", "time": "01:00:00"},
    # Same shape of work as "analyze" — a weight-only grid is a different axis, not
    # a bigger one — but the stage name is the RESOURCES key, so it needs its own
    # entry or --submit dies on KeyError.
    "analyze_wonly": {"mem": "32G", "cpus-per-task": "32", "time": "08:00:00"},
    # GPU: the qit-protocol arm trains 5 folds x --seeds heads per cell, which is
    # ~50s each on CPU and seconds on a GPU. The features themselves are tiny.
    "analyze_cls": {"gres": "gpu:1", "mem": "32G", "cpus-per-task": "16",
                    "time": "08:00:00", "exclude": NO_BF16},
    # Shape/memory diagnostic: one synthetic volume, no dataloader, so 2 cpus is plenty.
    # Pinned to A100 because the number it reports is a memory headroom on that card.
    "attn_probe": {"gres": "gpu:a100:1", "mem": "64G", "cpus-per-task": "2",
                   "time": "01:00:00", "exclude": NO_BF16},
    "mem_probe": {"gres": "gpu:a100:1", "mem": "64G", "cpus-per-task": "2",
                  "time": "01:00:00", "exclude": NO_BF16},
    # One real nnFoundationViT training step, timed three ways. Needs an 80 GB card (48 GiB
    # peak at bs 1) and is a speed measurement, so it is pinned to the card it is about.
    # The cluster has 4 H100s, all on hendrixgpu16fl.
    "profile_step": {"gres": "gpu:h100:1", "mem": "64G", "cpus-per-task": "2",
                     "time": "01:00:00"},
    "smoke_scope": {"gres": "gpu:a100:1", "mem": "64G", "cpus-per-task": "2",
                    "time": "01:00:00", "exclude": NO_BF16},
    # Stage 0: one forward per calib scan plus the equivalence gate. No training, but the
    # dataloader still holds 2.49GB volumes, so train-sized memory.
    "fold_bn": {"gres": "gpu:a100:1", "mem": "128G", "cpus-per-task": "6",
                "time": "06:00:00", "exclude": NO_BF16},
    # CPU only, reads features.npz. The cost is the cross-fitted probe basis: one fit per
    # (condition, fold) on the reference cell, which parallelizes inside sklearn.
    "embed": {"mem": "48G", "cpus-per-task": "16", "time": "06:00:00"},
    # CPU only, reads features.npz. One Barnes-Hut t-SNE per cell, single-threaded and ~8s
    # at 2500 scans, so a full grid is minutes; this exists so --submit works, not because
    # the job needs a node.
    "tsne": {"mem": "16G", "cpus-per-task": "4", "time": "01:00:00"},
    # CPU only: one full SVD of the reference cell plus per-cell projections. Cheap.
    "spectrum": {"mem": "48G", "cpus-per-task": "8", "time": "02:00:00"},
    # CPU only, the multiclass sibling of "embed". No t-SNE, so no single-threaded tail;
    # the cost is the C-search on the reference cell, which is one multinomial fit per
    # (C, inner fold) and parallelizes inside sklearn.
    "embed_cls": {"mem": "48G", "cpus-per-task": "16", "time": "06:00:00"},
    # CPU only, reads features.npz. One SVD of the teacher-FP cell, then one probe per
    # (condition, rank) -- the analyze stage's estimator over a k grid instead of a cell
    # grid, so it wants analyze-shaped cores rather than analyze-shaped walltime.
    "probe_rank": {"mem": "32G", "cpus-per-task": "32", "time": "04:00:00"},
    # The same work over a grid of cells read through one fixed basis: ~18 cells against
    # probe_rank's 1, so ~18x the probes (2160 vs 120) and correspondingly more walltime.
    # Memory is a few float64 copies of one [N, D] cell at a time, not the whole grid.
    "probe_rank_grid": {"mem": "48G", "cpus-per-task": "32", "time": "08:00:00"},
    # The multiclass sibling. Far heavier per fit than the CT stages despite fewer cells:
    # one multinomial fit on STL-10's 8000 x 768 takes ~13 s against a fraction of a second
    # on a 200-scan condition, so a 12-cell grid is ~45 core-hours. Jobs are cut at
    # (cell, k, C) so 32 workers actually fill; the longest single job is ~5 min.
    "probe_rank_cls": {"mem": "48G", "cpus-per-task": "32", "time": "08:00:00"},
    # CPU only, reads features.npz. embed's per-(condition, fold) reference heads once, then
    # one down/up-projection per (cell, k) scored against all of them -- matmuls, not fits.
    # Minutes with --embed-csv (C reused); ~35 min on 8 cores if C must be searched.
    "pca_filter": {"mem": "32G", "cpus-per-task": "8", "time": "01:00:00"},
    # CPU only: four [N, D] slices out of features.npz, ten KDEs and two figures.
    # Seconds locally; this exists so --submit does not die on KeyError.
    "marginals": {"mem": "16G", "cpus-per-task": "4", "time": "00:30:00"},
    # CPU only: reads the per-replicate report CSVs, plus the teacher/student cells of each
    # features.npz for the cross-seed density panels. Minutes.
    "seeds_report": {"mem": "16G", "cpus-per-task": "4", "time": "01:00:00"},
    # CPU only: reads a ~1 MB decomp.npz, writes three figures and a CSV. Seconds.
    "decomp": {"mem": "4G", "cpus-per-task": "1", "time": "00:15:00"},
    # CPU only: reads the per-cell analyze_ft CSVs and gate.json files. Seconds.
    "ft_seeds_report": {"mem": "16G", "cpus-per-task": "4", "time": "01:00:00"},
}


def submit(stage: str, extra: Optional[Dict[str, str]] = None) -> str:
    """sbatch the current command with `--submit` stripped. Returns the job id."""
    if stage not in RESOURCES:
        raise KeyError(f"no resources declared for stage {stage!r}")
    res = {**RESOURCES[stage], **(extra or {})}

    argv, skip = [], False
    for i, a in enumerate(sys.argv[1:]):
        if skip:
            skip = False
            continue
        if a == "--submit":
            continue
        if a == "--sbatch":                       # consumed here, not by the stage
            skip = True
            continue
        if a.startswith("--sbatch="):
            continue
        argv.append(a)
    inner = " ".join(shlex.quote(a) for a in argv)
    # BLAS threads pinned to 1: the parallelism that matters is across conditions, and
    # nested threading would oversubscribe the allocated cores.
    #
    # TORCH_DISABLE_NATIVE_JIT=1: torch installs Triton/cuteDSL overrides for some aten
    # ops, and `aten::bmm` gets one whenever the operands look like an outer product
    # (a.shape[2] == 1 and b.shape[1] == 1). Triton then JIT-builds a cuda_utils shim that
    # `#include <Python.h>`, and this cluster has no CPython dev headers --
    # /usr/include/python3.12 exists but is EMPTY, on the compute nodes and the login node
    # alike -- so the build fails and takes the job with it. Killed job 4367 in Pillar-0's
    # backward pass. The switch makes register_op_override bail before installing the
    # override (torch/_native/triton_utils.py:117), leaving stock aten bmm. Note the
    # trigger is shape-driven, not device-driven: this is not an A40 problem, it was simply
    # masked on A100 by an out-of-memory error that happened earlier in the step.
    body = (f"source {shlex.quote(VENV)}/bin/activate && cd {shlex.quote(REPO)} && "
            f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
            f"TORCH_DISABLE_NATIVE_JIT=1 "
            f"python -u -m rsqr_eval.{stage} {inner}")

    # Logs land under logs/ rather than the repo root, which otherwise accumulates
    # dozens of *.out files with nothing to say which run they belong to. logs/README.md
    # is the index; see it before deleting anything.
    log_dir = os.path.join(REPO, "logs", "paper")
    os.makedirs(log_dir, exist_ok=True)
    log = os.path.join(log_dir, f"rsqr_{stage}-%j.out")

    cmd = ["sbatch", "--parsable", f"--job-name=rsqr_{stage}",
           f"--output={log}", f"--error={log}"]
    cmd += [f"--{k}={v}" for k, v in res.items()]
    cmd += [f"--wrap={body}"]

    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"sbatch failed:\n{out.stderr}")
    job = out.stdout.strip()
    print(f"[submit] {stage} -> job {job}")
    print(f"[submit]   log: logs/paper/rsqr_{stage}-{job}.out")
    print(f"[submit]   {' '.join(f'{k}={v}' for k, v in res.items())}")
    return job


def add_argument(parser):
    parser.add_argument("--submit", action="store_true",
                        help="run this command as a Slurm job instead of locally")
    parser.add_argument("--sbatch", action="append", default=None, metavar="KEY=VALUE",
                        help="override an sbatch resource for this run, e.g. "
                             "--sbatch gres=gpu:l40s:1 --sbatch mem=192G. Repeatable. "
                             "Beats editing RESOURCES when only one run needs it.")


def _parse_overrides(pairs):
    out = {}
    for item in pairs or []:
        if "=" not in item:
            sys.exit(f"--sbatch expects KEY=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.lstrip("-")] = v
    return out


def handle(args, stage: str) -> bool:
    """Submit and return True if the caller should exit."""
    if getattr(args, "submit", False):
        submit(stage, _parse_overrides(getattr(args, "sbatch", None)))
        return True
    return False

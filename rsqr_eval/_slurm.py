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

# ── what each stage needs, independent of the cluster ─────────────────────────
#
# `gpu`: None (CPU only), "any" (any bf16-capable card), or "large" (>= 48 GB: the folded
# Pillar-0 W4A4 training step peaks at 40.1 GiB, smoke job 9876). No stage is pinned to a
# card type (METHOD A9, 2026-11-09): low-bit features differ slightly across GPU
# architectures, so everything compared within a replicate is extracted on ONE GPU type
# (since 2026-11-11 possibly in two jobs), and merge_features and the val/test check refuse
# feature files from different GPU types. Memory is host RAM: a 3-D
# backbone's dataloader workers each hold a full Pillar-0 volume (2.49 GB), so 6 workers
# with prefetch need 128G. Times are Hendrix-measured; the four completed Pillar-0 trains
# took 40:05-40:15, hence 48 h.
STAGES: Dict[str, Dict[str, str]] = {
    "train":    {"gpu": "large", "mem": "128G", "cpus-per-task": "6", "time": "48:00:00"},
    "finetune": {"gpu": "large", "mem": "128G", "cpus-per-task": "6", "time": "40:00:00"},
    "extract":  {"gpu": "any", "mem": "96G", "cpus-per-task": "6", "time": "40:00:00"},
    # Sequential recalibration (METHOD C6, 2026-11-13): one pass over the calib scans per
    # BatchNorm, for the G1 halves and again for the full set, so 2 x 8 x 256 = 4,096 scan
    # reads for Pillar-0 plus the gates. Loader-bound: job 539059 read ~2.7 s/scan at 4
    # workers, so expect ~3 h. The node matters more than the card (no CPU fallback).
    "fold_bn":  {"gpu": "any", "mem": "128G", "cpus-per-task": "6", "time": "06:00:00"},
    "mem_probe": {"gpu": "large", "mem": "64G", "cpus-per-task": "2", "time": "01:00:00"},
    # CPU stages. The probe stages parallelise across cells with joblib.
    "analyze":     {"mem": "32G", "cpus-per-task": "32", "time": "08:00:00"},
    # The D4 probe over every STL-10 cell (5x5 CV with nested C, ~1,800 fits per cell).
    "analyze_cls": {"mem": "32G", "cpus-per-task": "32", "time": "08:00:00"},
    "probe_rank_grid": {"mem": "48G", "cpus-per-task": "32", "time": "12:00:00"},
    # One multinomial fit on STL-10's 8000 x 768 takes ~13 s; jobs are cut at
    # (cell, k, C) so 32 workers fill.
    "probe_rank_cls":  {"mem": "48G", "cpus-per-task": "32", "time": "08:00:00"},
    "spectrum":    {"mem": "48G", "cpus-per-task": "8", "time": "02:00:00"},
    "marginals":   {"mem": "16G", "cpus-per-task": "4", "time": "00:30:00"},
    "fit_head":    {"mem": "32G", "cpus-per-task": "8", "time": "02:00:00"},
    "analyze_ft":  {"mem": "16G", "cpus-per-task": "4", "time": "01:00:00"},
    "seeds_report":     {"mem": "16G", "cpus-per-task": "4", "time": "01:00:00"},
    "seeds_report_cls": {"mem": "8G", "cpus-per-task": "2", "time": "01:00:00"},
    "ft_seeds_report":  {"mem": "16G", "cpus-per-task": "4", "time": "01:00:00"},
    # Joins a replicate's two extract directories and recomputes agreement.csv (METHOD A9,
    # D8): ~15 cells (teacher 6, student 6, floor 3) of [5082, D] float32 in memory, one SVD per cell, single-threaded.
    "merge_features": {"mem": "32G", "cpus-per-task": "4", "time": "02:00:00"},
    "decomp":      {"mem": "4G", "cpus-per-task": "1", "time": "00:15:00"},
    "plot_ft":     {"mem": "4G", "cpus-per-task": "1", "time": "00:15:00"},
    "plot_ft_seeds": {"mem": "4G", "cpus-per-task": "1", "time": "00:15:00"},
}

# ── how a cluster spells those needs ─────────────────────────────────────────
#
# `RSQR_CLUSTER` picks the profile. A None value is a blank still to be filled in; a
# profile with a blank that a stage needs refuses to produce flags rather than guess.
NO_BF16 = ("hendrixgpu05fl,hendrixgpu06fl,hendrixgpu09fl,hendrixgpu10fl,hendrixgpu11fl,"
           "hendrixgpu12fl,hendrixgpu13fl,hendrixgpu17fl,hendrixgpu18fl,hendrixgpu19fl,"
           "hendrixgpu20fl")     # pre-Ampere Hendrix nodes: no bf16, which RSQR's AMP needs
# hendrixgpu22fl: QAT jobs 6237/6238/6248 (2026-10-05/06) died there reading files that
# existed -- an intermittent NFS fault. Kept out of every Hendrix GPU job.
HENDRIX_FLAKY = "hendrixgpu22fl"

# Every A100 node. Hendrix files 40 GB and 80 GB A100s under the one gres type `a100`
# with no feature tag (jobs 4849/4850 OOMed on a 40 GB card), so a `large` job, which
# needs ~40 GiB, leaves them all out. With the pre-Ampere nodes and the flaky one also out,
# `gpu:1` then lands on an A40 (hendrixgpu03fl), an L40S (hendrixgpu23-26fl) or an H100
# (hendrixgpu16fl), sinfo 2026-11-09. A node added later is not covered: check sinfo.
HENDRIX_A100 = ("hendrixfut01fl,hendrixfut03fl,hendrixgpu01fl,hendrixgpu02fl,hendrixgpu04fl,"
                "hendrixgpu07fl,hendrixgpu08fl,hendrixgpu14fl,hendrixgpu15fl,hendrixgpu21fl")

PROFILES: Dict[str, Dict[str, Optional[str]]] = {
    "hendrix": {
        "gres_any": "gpu:1",
        "gres_large": "gpu:1",
        "exclude_gpu": f"{NO_BF16},{HENDRIX_FLAKY}",   # every GPU stage
        "exclude_large": HENDRIX_A100,                 # added for `large` stages
        "partition": "", "account": "",          # not used on Hendrix
    },
    # Gefion (sinfo / sacctmgr / scontrol, 2026-11-10): one partition `defq`, 191 DGX nodes
    # of 8 x H100 80 GB HBM3 (gres nvidia_h100_80gb_hbm3), 216 usable CPUs and ~2 TB RAM
    # each, no wall-time limit. Every card is the same type, so both GPU kinds are one gres
    # and nothing is excluded. Account iu_0122 may hold at most 8 GPUs on 1 node at a time.
    "gefion": {
        "gres_any": "gpu:1", "gres_large": "gpu:1", "exclude_gpu": "",
        "partition": "defq", "account": "iu_0122",
    },
}


def cluster() -> str:
    name = os.environ.get("RSQR_CLUSTER", "hendrix")
    if name not in PROFILES:
        sys.exit(f"RSQR_CLUSTER={name!r}: no such profile (have {sorted(PROFILES)})")
    return name


def resources(stage: str, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """sbatch resources for `stage` on the current cluster, `extra` applied last.

    A key in `extra` replaces the profile's value; a key written `+key` appends to it with
    a comma (e.g. `+exclude=node7` adds a node to the profile's exclusions)."""
    if stage not in STAGES:
        raise KeyError(f"no resources declared for stage {stage!r}")
    name = cluster()
    prof, need = PROFILES[name], dict(STAGES[stage])
    gpu = need.pop("gpu", None)
    out: Dict[str, str] = {}
    keys = ["partition", "account"]
    if gpu:
        keys += [f"gres_{gpu}"]
    blank = [k for k in keys if prof.get(k) is None]
    if blank:
        sys.exit(f"the {name!r} cluster profile has no value for {blank}: fill them in "
                 f"PROFILES[{name!r}] in rsqr_eval/_slurm.py before submitting {stage!r}")
    for k in ("partition", "account"):
        if prof[k]:
            out[k] = prof[k]
    if gpu:
        out["gres"] = prof[f"gres_{gpu}"]
        exclude = ",".join(x for x in (prof.get("exclude_gpu"), prof.get(f"exclude_{gpu}")) if x)
        if exclude:
            out["exclude"] = exclude
    out.update(need)
    for k, v in (extra or {}).items():
        if k.startswith("+"):
            k = k[1:]
            out[k] = f"{out[k]},{v}" if out.get(k) else v
        else:
            out[k] = v
    return out


# Kept for callers that read the table directly.
RESOURCES = STAGES


def submit(stage: str, extra: Optional[Dict[str, str]] = None) -> str:
    """sbatch the current command with `--submit` stripped. Returns the job id."""
    res = resources(stage, extra)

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
    # nested threading would oversubscribe the allocated cores. ITK too (SimpleITK, in the
    # official Pillar-0 preprocessing): it sizes its pool from the node, not the cpuset.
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
    body = (f". {shlex.quote(VENV)}/bin/activate && cd {shlex.quote(REPO)} && "
            f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
            f"TORCH_DISABLE_NATIVE_JIT=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 "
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


def flags(stage: str, overrides=()) -> str:
    """`--key=value ...` for a chain script's raw `sbatch` (see `main`)."""
    return " ".join(f"--{k}={v}" for k, v in resources(stage, _parse_overrides(overrides)).items())


def handle(args, stage: str) -> bool:
    """Submit and return True if the caller should exit."""
    if getattr(args, "submit", False):
        submit(stage, _parse_overrides(getattr(args, "sbatch", None)))
        return True
    return False


def main(argv=None):
    """`python -m rsqr_eval._slurm flags STAGE [KEY=VALUE | +KEY=VALUE ...]`

    Prints the sbatch resource flags for STAGE on $RSQR_CLUSTER, for the chain scripts'
    raw `sbatch --wrap`. Imports nothing beyond the standard library, so it is instant on a
    login node whose numpy import stalls on NFS."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] != "flags":
        sys.exit("usage: python -m rsqr_eval._slurm flags STAGE [KEY=VALUE ...]")
    print(flags(argv[1], argv[2:]))


if __name__ == "__main__":
    main()

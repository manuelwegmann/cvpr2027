"""Run chains (step 5, unit D): the cluster profile, the STL-10 split CLI, the scripts.

Nothing here submits a job. The profile is checked for what each stage needs and how a
cluster spells it; the scripts are checked statically (every stage they call exists, every
resource they ask for is in the profile) and by a dry run in a scratch copy of the repo.
"""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rsqr_eval import _slurm

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((REPO / "examples").glob("*.sh"))
# Sourced by the scripts, not run on their own (no ACT prefix of their own).
LIBS = sorted((REPO / "examples" / "lib").glob("*.sh"))


# ── the cluster profile ──────────────────────────────────────────────────────

def test_every_stage_that_can_submit_has_resources():
    """A stage calling `_slurm.handle(args, "x")` with no entry dies with KeyError at
    submission time -- after the login-node import, i.e. as late as possible."""
    used = set()
    for f in (REPO / "rsqr_eval").glob("*.py"):
        used |= set(re.findall(r'_slurm\.(?:handle\(args, |submit\()"([a-z_]+)"',
                               f.read_text()))
    assert used and not used - set(_slurm.STAGES), sorted(used - set(_slurm.STAGES))


def test_the_hendrix_profile_spells_each_gpu_kind(monkeypatch):
    monkeypatch.setenv("RSQR_CLUSTER", "hendrix")
    train, extract, fold = (_slurm.resources(s) for s in ("train", "extract", "fold_bn"))
    # METHOD A9 (2026-11-09): no card type is pinned; every GPU stage asks for any card
    assert train["gres"] == extract["gres"] == fold["gres"] == "gpu:1"
    for r in (train, extract, fold):
        assert "hendrixgpu05fl" in r["exclude"]    # no bf16 on the pre-Ampere nodes
        assert "hendrixgpu22fl" in r["exclude"]    # the flaky node
    # training needs ~40 GiB: every A100 node is out (40 and 80 GB share one gres name),
    # which leaves the A40, L40S and H100 nodes
    train_out = set(train["exclude"].split(","))
    assert set(_slurm.HENDRIX_A100.split(",")) <= train_out
    assert not {"hendrixgpu03fl", "hendrixgpu16fl", "hendrixgpu23fl", "hendrixgpu24fl",
                "hendrixgpu25fl", "hendrixgpu26fl"} & train_out
    assert "hendrixgpu01fl" not in extract["exclude"].split(",")   # extract fits a 40 GB A100
    assert "gres" not in _slurm.resources("analyze")
    assert "exclude" not in _slurm.resources("analyze")
    assert (train["mem"], train["time"]) == ("128G", "48:00:00")


def test_overrides_replace_or_append(monkeypatch):
    monkeypatch.setenv("RSQR_CLUSTER", "hendrix")
    r = _slurm.resources("finetune", {"time": "30:00:00", "+exclude": "node7"})
    assert r["time"] == "30:00:00" and r["exclude"].endswith(",node7")
    assert r["exclude"].startswith(_slurm.NO_BF16)


def test_a_profile_with_blanks_refuses_instead_of_guessing(monkeypatch):
    blank = {"gres_any": None, "gres_large": None, "exclude_gpu": "",
             "partition": None, "account": None}
    monkeypatch.setitem(_slurm.PROFILES, "blank", dict(blank))
    monkeypatch.setenv("RSQR_CLUSTER", "blank")
    with pytest.raises(SystemExit, match="fill them in"):
        _slurm.resources("train")
    with pytest.raises(SystemExit, match="fill them in"):
        _slurm.resources("analyze")                # partition/account are blank too
    monkeypatch.setitem(_slurm.PROFILES, "blank", dict(
        blank, gres_any="gpu:h100:1", gres_large="gpu:h100:1", partition="p", account="a"))
    r = _slurm.resources("extract")
    assert (r["gres"], r["partition"], r["account"]) == ("gpu:h100:1", "p", "a")
    assert "exclude" not in r
    monkeypatch.setenv("RSQR_CLUSTER", "nowhere")
    with pytest.raises(SystemExit, match="no such profile"):
        _slurm.resources("train")


def test_the_gefion_profile_is_filled_in(monkeypatch):
    """Gefion (2026-11-10): one partition, all H100 80 GB, project account on every job."""
    monkeypatch.setenv("RSQR_CLUSTER", "gefion")
    for stage in ("train", "extract", "fold_bn", "mem_probe"):
        r = _slurm.resources(stage)
        assert (r["gres"], r["partition"], r["account"]) == ("gpu:1", "defq", "iu_0122")
        assert "exclude" not in r                  # one card type, nothing to leave out
    r = _slurm.resources("analyze")
    assert (r["partition"], r["account"]) == ("defq", "iu_0122") and "gres" not in r
    out = subprocess.run(
        [sys.executable, "-m", "rsqr_eval._slurm", "flags", "train", "time=200:00:00"],
        cwd=REPO, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(REPO), RSQR_CLUSTER="gefion"))
    assert out.returncode == 0, out.stderr
    assert "--partition=defq --account=iu_0122 --gres=gpu:1" in out.stdout
    assert "--time=200:00:00" in out.stdout and "hendrix" not in out.stdout


def test_the_flags_cli_needs_only_the_standard_library(monkeypatch):
    """The scripts call it on the login node, where importing numpy stalls on NFS."""
    out = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "rsqr_eval._slurm", "flags", "train",
         "mem=32G"], cwd=REPO, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(REPO), RSQR_CLUSTER="hendrix"))
    assert out.returncode == 0, out.stderr
    assert "--gres=gpu:1" in out.stdout and "--mem=32G" in out.stdout
    assert "hendrixgpu21fl" in out.stdout                     # an A100 node, left out
    heavy = [m for m in ("numpy", "torch", "pandas") if re.search(rf"\| {m}$", out.stderr, re.M)]
    assert not heavy, heavy


# ── STL-10 split CLI ─────────────────────────────────────────────────────────

def test_stl10_splits_fix_the_holdout_and_carve_each_replicate_with_its_seed(
        tmp_path, monkeypatch):
    from types import SimpleNamespace
    from rsqr_eval import models, splits, stl10_splits
    names_ho = [f"test_{i:05d}" for i in range(80)]
    names_fit = [f"train_{i:05d}" for i in range(50)]

    def write_split(path):
        blob = {"dataset": "stl10", "n_dataset": 130,
                "holdout_names": names_ho, "fit_names": names_fit}
        Path(path).write_text(json.dumps(blob))
        return blob

    monkeypatch.setattr(models, "load", lambda name: SimpleNamespace(write_split=write_split))
    stl10_splits.main(["--model", "stl10_x", "--out", str(tmp_path), "--replicates", "3",
                       "--n-calib", "5", "--n-dev", "5"])
    reps = [splits.load_ptq_split(str(tmp_path / f"r{i}" / "ptq_split.json")) for i in (1, 2, 3)]
    for i, sp in enumerate(reps, start=1):
        assert sp["holdout_names"] == names_ho                   # fixed (F1)
        assert sp["seed"] == i                                   # train --seed i must match
        assert sorted(sp["calib_names"] + sp["dev_names"] + sp["train_names"]) == names_fit
    assert len({sp["split_id"] for sp in reps}) == 3
    assert reps[0]["calib_names"] != reps[1]["calib_names"]
    man = json.loads((tmp_path / "splits_manifest.json").read_text())
    assert [r["seed"] for r in man["replicates"]] == [1, 2, 3]


# ── the scripts ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("script", SCRIPTS + LIBS, ids=lambda p: p.name)
def test_scripts_call_existing_stages_with_profile_resources(script):
    text = script.read_text()
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    for mod in set(re.findall(r"-m rsqr_eval\.([a-z_0-9]+)", text)):
        assert (REPO / "rsqr_eval" / f"{mod}.py").exists(), (script.name, mod)
    for stage in set(re.findall(r"\$SLURM_FLAGS ([a-z_]+)", text)):
        assert stage in _slurm.STAGES, (script.name, stage)
    assert "--gres=" not in text and "--mem=" not in text and "hendrixgpu" not in text, \
        "resources belong to the profile"


def _submits(text):
    """(resource argument, body) of every `submit NAME DEP RES BODY` call in a script."""
    out = []
    for m in re.finditer(r'\bsubmit "[^"]*" ("[^"]*"|\S+) ("[^"]*"|\S+) \\?\s*"', text):
        start = m.end()
        i, depth = start, 0
        while i < len(text):                     # the body ends at the first unescaped "
            if text[i] == "\\":
                i += 2
                continue
            if text[i] == '"' and depth == 0:
                break
            if text[i:i + 2] == "$(":
                depth += 1
            elif text[i] == ")" and depth:
                depth -= 1
            i += 1
        out.append((m.group(2).strip('"'), text[start:i]))
    return out


@pytest.mark.parametrize("script", SCRIPTS + LIBS, ids=lambda p: p.name)
def test_every_extract_job_takes_the_extract_stage_resources(script):
    """Every job running rsqr_eval.extract takes its resources from the profile's `extract`
    stage. No card type is pinned (METHOD A9): what keeps compared features on one GPU type
    is the GPU check in merge_features and in analyze's val/test check (on Gefion every
    card is the same type)."""
    text = script.read_text()
    pinned = set(re.findall(r'(\w+)=\$\(\$SLURM_FLAGS extract\b', text))
    jobs = [res for res, body in _submits(text) if "rsqr_eval.extract" in body]
    for res in jobs:
        assert res.lstrip("$") in pinned, (script.name, res)
    if "rsqr_eval.extract" in text:
        assert jobs, "the parser found no extract job: it would pass vacuously"
    assert _slurm.STAGES["extract"]["gpu"] == "any"


def test_the_stl10_chain_dry_run_trains_extracts_and_reports(tmp_path):
    """In a scratch copy of the repo: every replicate gets train -> extract -> analysis,
    the seed is the replicate's, only DECOMP_REPS track the decomposition, and nothing is
    submitted."""
    for d in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    for r in (1, 2):
        rd = tmp_path / "runs" / "stl10_resnet18" / f"r{r}"
        rd.mkdir(parents=True)
        (rd / "ptq_split.json").write_text("{}")
    (tmp_path / "runs" / "stl10_resnet18" / "splits_manifest.json").write_text("{}")
    out = subprocess.run(["bash", "examples/stl10_seeds.sh"], cwd=tmp_path,
                         capture_output=True, text=True,
                         env=dict(os.environ, ARCHS="resnet18", REPLICATES="1 2",
                                  PYTHONPATH=str(tmp_path), RSQR_CLUSTER="hendrix"))
    assert out.returncode == 0, out.stderr
    log = out.stderr
    for r in (1, 2):
        for job in ("train", "extract", "arms"):
            assert f"# stl_{job}_resnet18_r{r}" in log
    assert "# stl_decomp_resnet18_r1" in log and "stl_decomp_resnet18_r2" not in log
    assert re.search(r"--seed\\ 2\\ ", log) and "nothing submitted" in log
    assert "# stl_report_resnet18" in log
    pinned = _slurm.resources("extract")["gres"]
    jobs = {m.group(1): m.group(2) for m in re.finditer(r"# (\S+)[^\n]*\n(sbatch[^\n]*)", log)}
    for r in (1, 2):
        x = jobs[f"stl_extract_resnet18_r{r}"]
        assert f"--gres={pinned}" in x
        assert "--ckpt\\ teacher" in x and f"r{r}/s_rand/checkpoint_best.pt" in x
        assert f"r{r}/ptq_split.json" in x
        arms = jobs[f"stl_arms_resnet18_r{r}"]
        assert f"--dependency=afterok:PENDING_stl_extract_resnet18_r{r}" in arms
        assert f"--out\\ {tmp_path}/runs/stl10_resnet18/r{r}/grid/report" in arms
    # the report reads exactly where the arms write (seeds_report_cls.ARMS)
    from rsqr_eval import seeds_report_cls
    assert all(p.startswith("report/") for p in seeds_report_cls.ARMS.values())


def test_the_stl10_chain_refuses_a_student_that_did_not_finish(tmp_path):
    """rsqr.fit writes results.json at every new best, so a run killed at the wall clock
    leaves one behind; only `completed` makes a student reusable."""
    for d in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    rd = tmp_path / "runs" / "stl10_resnet18" / "r1"
    (rd / "s_rand").mkdir(parents=True)
    (rd / "ptq_split.json").write_text("{}")
    (tmp_path / "runs" / "stl10_resnet18" / "splits_manifest.json").write_text("{}")
    env = dict(os.environ, ARCHS="resnet18", REPLICATES="1", PYTHONPATH=str(tmp_path),
               RSQR_CLUSTER="hendrix")
    (rd / "s_rand" / "results.json").write_text(json.dumps({"best_epoch": 7}))
    out = subprocess.run(["bash", "examples/stl10_seeds.sh"], cwd=tmp_path,
                         capture_output=True, text=True, env=env)
    assert out.returncode != 0 and "not marked completed" in out.stdout
    (rd / "s_rand" / "results.json").write_text(json.dumps({"completed": True}))
    out = subprocess.run(["bash", "examples/stl10_seeds.sh"], cwd=tmp_path,
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0 and "reusing" in out.stderr
    assert "# stl_train_resnet18_r1" not in out.stderr


def test_the_pillar0_l40s_script_runs_a_separate_copy_of_the_replicate(tmp_path):
    """Dry run in a scratch copy: the replicate's inputs are copied into their own folder
    (teacher cache excluded) and the source is never written; an L40S train job sized to its
    workers, with the lean loader, writing only there; extract afterok train, analyze afterok
    extract; refusals for a finished student and for a staged copy that differs."""
    for d in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    src = tmp_path / "runs" / "pillar0_seeds"
    rs = src / "r1"
    rs.mkdir(parents=True)
    for f in ("T_star.pt", "T_star.json", "ptq_split.json", "teacher_cache.pt"):
        (rs / f).write_text(f)
    (rs / "split.json").write_text(json.dumps({"seed": 7}))
    for f in ("conditions.json", "splits_manifest.json"):
        (src / f).write_text(f)
    before = {p: p.stat().st_mtime_ns for p in src.rglob("*")}
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="hendrix",
               SKIP_QUEUE_CHECK="1")
    run = lambda: subprocess.run(["bash", "examples/pillar0_seed_l40s.sh"], cwd=tmp_path,
                                 capture_output=True, text=True, env=env)
    out = run()
    assert out.returncode == 0, out.stdout + out.stderr
    d = tmp_path / "runs" / "pillar0_seeds_l40s"
    rd = d / "r1"
    for f in ("T_star.pt", "T_star.json", "ptq_split.json", "split.json"):
        assert (rd / f).read_bytes() == (rs / f).read_bytes()
    assert not (rd / "teacher_cache.pt").exists()
    assert (d / "conditions.json").exists() and (d / "splits_manifest.json").exists()
    assert {p: p.stat().st_mtime_ns for p in src.rglob("*")} == before
    jobs = {m.group(1): m.group(2)
            for m in re.finditer(r"# (\S+)[^\n]*\n(sbatch[^\n]*)", out.stderr)}
    assert set(jobs) == {"seed_train_r1_l40s", "seedx_r1_l40s", "seeda_r1_l40s"}
    for body in jobs.values():
        assert "runs/pillar0_seeds/" not in body
    t = jobs["seed_train_r1_l40s"]
    assert "--gres=gpu:l40s:1" in t and "--cpus-per-task=8" in t and "--mem=96G" in t
    assert "--workers\\ 6\\ --prefetch-factor\\ 1\\ --no-pin-memory" in t
    assert "--seed\\ 7\\ " in t and "pillar0_seeds_l40s/r1/s_rand_lr3e-5" in t
    assert "--dependency=afterok:PENDING_seed_train_r1_l40s" in jobs["seedx_r1_l40s"]
    assert f"--gres={_slurm.resources('extract')['gres']}" in jobs["seedx_r1_l40s"]
    assert "--dependency=afterok:PENDING_seedx_r1_l40s" in jobs["seeda_r1_l40s"]
    assert "pillar0_seeds_l40s/conditions.json" in jobs["seeda_r1_l40s"]
    assert run().returncode == 0                      # staging again is a no-op
    (rd / "ptq_split.json").write_text("other")
    out = run()
    assert out.returncode != 0 and "differs" in out.stdout
    (rd / "ptq_split.json").write_bytes((rs / "ptq_split.json").read_bytes())
    (rd / "s_rand_lr3e-5").mkdir()
    (rd / "s_rand_lr3e-5" / "results.json").write_text("{}")
    out = run()
    assert out.returncode != 0 and "refusing" in out.stdout


def test_the_pillar0_chain_on_gefion_passes_the_budget_knobs(tmp_path):
    """Dry run in a scratch copy on the gefion profile: fold then train per replicate (and
    the extraction behind them), the project account and partition on every job, the
    budget knobs reaching train.py, and the defaults (20 epochs, the whole train pool)
    unchanged when the knobs are unset."""
    for d in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    d = tmp_path / "runs" / "pillar0_seeds"
    for r in (1, 2):
        (d / f"r{r}").mkdir(parents=True)
        (d / f"r{r}" / "split.json").write_text(json.dumps({"seed": r}))
    (d / "splits_manifest.json").write_text("{}")
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion", REPLICATES="1 2")

    def jobs(**kw):
        out = subprocess.run(["bash", "examples/pillar0_seeds.sh"], cwd=tmp_path,
                             capture_output=True, text=True, env=dict(env, **kw))
        assert out.returncode == 0, out.stdout + out.stderr
        assert "nothing submitted" in out.stderr
        return {m.group(1): m.group(2)
                for m in re.finditer(r"# (\S+)[^\n]*\n(sbatch[^\n]*)", out.stderr)}

    j = jobs(MAX_STEPS="700", VAL_EVERY="70", N_TRAIN="2030", TRAIN_TIME="30:00:00",
             WORKERS="32")
    assert set(j) == {f"{job}_r{r}" for r in (1, 2) for job in (
        "seed_fold", "seed_train", "seedxt", "seedxs", "seedm", "seeda")}
    for name, sb in j.items():
        assert "--partition=defq" in sb and "--account=iu_0122" in sb and "hendrix" not in sb
    t = j["seed_train_r2"]
    assert "--dependency=afterok:PENDING_seed_fold_r2" in t
    assert "--time=30:00:00" in t and "--cpus-per-task=34" in t and "--mem=320G" in t
    assert "--max-steps\\ 700\\ " in t and "--val-every\\ 70\\ " in t
    assert "--max-samples\\ 2030\\ " in t and "--seed\\ 2\\ " in t
    t = jobs()["seed_train_r1"]
    # METHOD A4/C2b/C5 (2026-11-11): the pilot's 36,540 steps, 10 rounds, window 3,
    # patience 3; no epoch budget.
    assert "--max-steps\\ 36540\\ " in t and "--val-every\\ 3654\\ " in t
    assert "--val-window\\ 3\\ " in t and "--patience\\ 3\\ " in t
    assert "--epochs" not in t and "--max-samples" not in t
    # Loader host RAM (job 408 was killed by it): 16 workers, one queued volume each, no
    # pinned copies, and the CPUs and memory sized from the worker count.
    assert "--workers\\ 16\\ --prefetch-factor\\ 1\\ --no-pin-memory" in t
    assert "--cpus-per-task=18" in t and "--mem=192G" in t
    t = jobs(PIN="1", PREFETCH="2", WORKERS="8")["seed_train_r1"]
    assert "--workers\\ 8\\ --prefetch-factor\\ 2\\ " in t and "--no-pin-memory" not in t


def _fake_job_env(tmp_path):
    """A `.venv/bin/activate` and a `python` that only succeed, plus a fake `sbatch` that
    records every --wrap body (NUL-separated) and prints a job id."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "python").write_text("#!/bin/sh\nexit 0\n")
    (stub / "sbatch").write_text(
        '#!/bin/sh\nfor a in "$@"; do case "$a" in --wrap=*) '
        f'printf "%s\\0" "${{a#--wrap=}}" >> {tmp_path}/wraps;; esac; done\necho 123\n')
    # The carbontracker CLI: records its arguments, drops its own options, runs the
    # command and returns its exit code (as the real one does, job 539024).
    (stub / "carbontracker").write_text(
        f'#!/bin/sh\necho "$*" >> {tmp_path}/carbon_calls\n'
        'while [ $# -gt 0 ]; do case "$1" in --country|--log-dir) shift 2;; *) break;; '
        'esac; done\nexec "$@"\n')
    for f in ("python", "sbatch", "carbontracker"):
        (stub / f).chmod(0o755)
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True, exist_ok=True)
    (venv / "activate").write_text(f'PATH="{stub}:$PATH"\nexport PATH\n')
    return stub


def _run_under_sh(body, cwd):
    """sbatch --wrap runs its body with /bin/sh, which is dash on Gefion (no `source`, no
    `[[`): a body that only works in bash dies on its first line (jobs 538568/538569)."""
    sh = shutil.which("dash") or "/bin/sh"
    return subprocess.run([sh, "-c", body], cwd=cwd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(cwd)})


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_every_job_prefix_runs_under_plain_sh(script, tmp_path):
    _fake_job_env(tmp_path)
    m = re.search(r'^ACT="([^"]*)"', script.read_text(), re.M)
    assert m, f"{script.name}: no ACT= job prefix found"
    act = (m.group(1).replace("$R", str(tmp_path))
           .replace("$THREADS", "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"))
    out = _run_under_sh(f"{act} python -c pass", tmp_path)
    assert out.returncode == 0, (script.name, out.stderr)


def test_the_pillar0_chain_jobs_run_under_plain_sh(tmp_path):
    """Submit the chain for real against a fake sbatch, then run every captured --wrap body
    under /bin/sh with a stub python: each must get past its prefix and exit 0."""
    for d in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    stub = _fake_job_env(tmp_path)
    (tmp_path / ".venv" / "bin" / "python").symlink_to(sys.executable)
    d = tmp_path / "runs" / "pillar0_seeds" / "r1"
    d.mkdir(parents=True)
    (d / "split.json").write_text(json.dumps({"seed": 1}))
    (d.parent / "splits_manifest.json").write_text("{}")
    out = subprocess.run(["bash", "examples/pillar0_seeds.sh", "--submit"], cwd=tmp_path,
                         capture_output=True, text=True,
                         env=dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}",
                                  PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion",
                                  REPLICATES="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    bodies = [b for b in (tmp_path / "wraps").read_text().split("\0") if b]
    assert len(bodies) == 6            # fold, train, teacher part, student part, merge, analyze
    # what the stub extract's test pass would have left for the val pass to copy
    for part, model in (("teacher", "teacher"), ("s_rand_lr3e-5", "s_rand_lr3e-5")):
        _stage_part_grid(d / "grid_parts" / part, model)
    for body in bodies:
        assert not body.startswith("source ")
        res = _run_under_sh(body, tmp_path)
        assert res.returncode == 0, (body[:80], res.stderr)


def _stage_part_grid(part, model):
    """The files an extract part's test pass leaves in grid/ for its val pass to copy."""
    g = part / "grid"
    (g / "calibration").mkdir(parents=True)
    files = {"ptq_split.json": "split", "ptq_selected.json": f"sel-{model}",
             f"calibration/{model}.npz": f"cal-{model}"}
    for f, text in files.items():
        (g / f).write_text(text)
    return files


def test_the_submit_path_body_runs_under_plain_sh(tmp_path, monkeypatch):
    _fake_job_env(tmp_path)
    monkeypatch.setattr(_slurm, "VENV", str(tmp_path / ".venv"))
    monkeypatch.setenv("RSQR_CLUSTER", "gefion")
    monkeypatch.setattr(sys, "argv", ["x", "--model", "pillar0", "--submit"])
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="123\n", stderr="")
    monkeypatch.setattr(_slurm.subprocess, "run", fake_run)
    monkeypatch.setattr(_slurm, "REPO", str(tmp_path))
    _slurm.submit("train")
    body = next(a for a in seen["cmd"] if a.startswith("--wrap="))[len("--wrap="):]
    monkeypatch.undo()           # _slurm.subprocess IS subprocess: restore the real run()
    assert subprocess.run is not fake_run
    res = _run_under_sh(body, tmp_path)
    assert res.returncode == 0, res.stderr


def test_the_pillar0_chain_sizes_the_train_job_to_its_workers():
    """The train job gets WORKERS + 2 CPUs and passes the same WORKERS to train.py, so the
    dataloader never has more processes than the job has CPUs."""
    text = (REPO / "examples" / "pillar0_seeds.sh").read_text()
    assert re.search(r'^WORKERS=\$\{WORKERS:-\d+\}', text, re.M)
    assert "cpus-per-task=$((WORKERS + 2))" in text and "mem=$TRAIN_MEM" in text
    train = [body for res, body in _submits(text) if "rsqr_eval.train" in body]
    assert train and all("--workers $WORKERS" in b for b in train)


# ── the Pillar-0 extract and report chains: val beside test (METHOD D4, A9) ─────

def _pillar0_copy(tmp_path, reps=(1,)):
    for d in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True, exist_ok=True)
    if not (venv / "python").exists():
        (venv / "python").symlink_to(sys.executable)
    d = tmp_path / "runs" / "pillar0_seeds"
    for r in reps:
        (d / f"r{r}" / "s_rand_lr3e-5").mkdir(parents=True)
        (d / f"r{r}" / "s_rand_lr3e-5" / "checkpoint_best.pt").write_text("x")
        (d / f"r{r}" / "s_rand_lr3e-5" / "results.json").write_text('{"completed": true}')
        (d / f"r{r}" / "T_star.pt").write_text("x")
    (d / "conditions.json").write_text("{}")
    return d


def _dry_jobs(out):
    """{job name: its sbatch line, with printf %q's backslash escapes undone}."""
    return {m.group(1): re.sub(r"\\(.)", r"\1", m.group(2))
            for m in re.finditer(r"# (\S+)[^\n]*\n(sbatch[^\n]*)", out.stderr)}


ST = "s_rand_lr3e-5"


def _part_calls(job):
    """(test call, val call) of an extract part job, and its --ckpt lists."""
    calls = job.split("python -u -m rsqr_eval.extract")
    assert len(calls) == 3, "a part's test and val extractions belong to one job"
    return calls[1], calls[2]


def _assert_part(job, rd, part, ckpts):
    """One part job: test into <part>/grid, the copy of split + selection + calibration
    into <part>/grid_val, then val there with --skip-selection and the same models."""
    p = f"{rd}/grid_parts/{part}"
    test_call, val_call = _part_calls(job)
    assert f"--feature-set holdout --out {p}/grid " in test_call
    assert "--skip-selection" not in test_call
    assert (f"mkdir -p {p}/grid_val/calibration && cp {p}/grid/ptq_split.json "
            f"{p}/grid/ptq_selected.json {p}/grid_val/ && cp -R {p}/grid/calibration/. "
            f"{p}/grid_val/calibration/ && ") in test_call
    assert "ln " not in job                                       # copies, not symlinks
    assert f"--skip-selection --feature-set val --out {p}/grid_val" in val_call
    ck = lambda c: re.findall(r"--ckpt (\S+)", c)                  # noqa: E731
    assert ck(test_call) == ck(val_call) == ckpts
    for c in (test_call, val_call):
        assert c.count(f"--split {rd}/ptq_split.json") == 1
    assert f"--gres={_slurm.resources('extract')['gres']}" in job
    assert "export OMP_NUM_THREADS=1" in job       # the pins reach BOTH extractions


def _teacher_ckpts(rd):
    return [f"teacher={rd}/T_star.pt"] + [f"rand_s{s}=random@{rd}/T_star.pt#{s}"
                                          for s in (0,)]   # METHOD D6: one floor net


def _ct(rd, job):
    """The carbontracker prefix a replicate's job carries (logs/carbon/r<i>/<job>)."""
    rd = Path(rd)
    return f"carbontracker --country DK --log-dir {rd.parents[2]}/logs/carbon/{rd.name}/{job} "


def _assert_merge(job, rd):
    for fs in ("grid", "grid_val"):
        assert (f"[ -f {rd}/{fs}/features.npz ] || {_ct(rd, 'seedm')}"
                f"python -u -m rsqr_eval.merge_features "
                f"--into {rd}/grid_parts/teacher/{fs} --add {rd}/grid_parts/{ST}/{fs} "
                f"--out {rd}/{fs} )") in job
    assert "--gres" not in job                                    # a CPU job


def test_the_extract_chain_extracts_each_replicate_in_two_parts_then_merges(tmp_path):
    """METHOD A9 (2026-11-11), D4: per replicate a teacher part (T* + 1 floor net) and a
    student part (the student only), each one extract job doing test then val with the
    copied selection; a CPU merge afterok both, writing grid and grid_val; analyze afterok
    the merge, fitting on grid_val. The wall times are the two knobs."""
    d = _pillar0_copy(tmp_path, reps=(1, 2))
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion",
               REPLICATES="1 2")
    run = lambda **kw: subprocess.run(["bash", "examples/pillar0_seeds_extract.sh"],  # noqa
                                      cwd=tmp_path, capture_output=True, text=True,
                                      env=dict(env, **kw))
    out = run()
    assert out.returncode == 0, out.stdout + out.stderr
    jobs = _dry_jobs(out)
    assert set(jobs) == {f"{j}_r{r}" for r in (1, 2)
                         for j in ("seedxt", "seedxs", "seedm", "seeda")}
    for r in (1, 2):
        rd = f"{d}/r{r}"
        xt, xs, m, a = (jobs[f"{j}_r{r}"] for j in ("seedxt", "seedxs", "seedm", "seeda"))
        _assert_part(xt, rd, "teacher", _teacher_ckpts(rd))
        _assert_part(xs, rd, ST, [f"{ST}={rd}/{ST}/checkpoint_best.pt"])
        assert "--dependency" not in xt and "--dependency" not in xs   # students exist
        assert "--time=64:00:00" in xt and "--time=56:00:00" in xs
        assert f"--dependency=afterok:PENDING_seedxt_r{r}:PENDING_seedxs_r{r}" in m
        _assert_merge(m, rd)
        assert f"--dependency=afterok:PENDING_seedm_r{r}" in a
        assert (f"rsqr_eval.analyze --features {rd}/grid/features.npz "
                f"--fit-features {rd}/grid_val/features.npz") in a
    j = _dry_jobs(run(EXTRACT_TEACHER_TIME="120:00:00", EXTRACT_STUDENT_TIME="80:00:00",
                      FLOOR="0", ANALYZE="0"))
    assert "--time=120:00:00" in j["seedxt_r1"] and "--time=80:00:00" in j["seedxs_r1"]
    assert re.findall(r"--ckpt (\S+)", _part_calls(j["seedxt_r1"])[0]) == \
        [f"teacher={d}/r1/T_star.pt"]
    assert "seeda_r1" not in j
    # METHOD D6: one floor net (seed 0) by default; FLOOR_SEEDS adds others later.
    j = _dry_jobs(run(FLOOR_SEEDS="1 2"))
    assert re.findall(r"--ckpt (\S+)", _part_calls(j["seedxt_r1"])[0]) == \
        [f"teacher={d}/r1/T_star.pt"] + [f"rand_s{s}=random@{d}/r1/T_star.pt#{s}"
                                         for s in (1, 2)]


def test_the_extract_chain_reuses_finished_parts_and_merges(tmp_path):
    """A part is complete, and gets no job, only with BOTH its feature files; the merge then
    waits on what is left. A replicate is skipped only when both merged files exist."""
    d = _pillar0_copy(tmp_path)
    rd = d / "r1"
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion", REPLICATES="1")
    run = lambda: subprocess.run(["bash", "examples/pillar0_seeds_extract.sh"],  # noqa
                                 cwd=tmp_path, capture_output=True, text=True, env=env)

    def touch(*rel):
        for r_ in rel:
            (rd / r_).parent.mkdir(parents=True, exist_ok=True)
            (rd / r_).write_text("x")

    (rd / ST / "results.json").write_text('{"best_epoch": 3}')       # still training
    out = run()
    assert _dry_jobs(out) == {} and "has not finished training" in out.stderr
    (rd / ST / "results.json").write_text('{"completed": true}')
    touch("grid_parts/teacher/grid/features.npz")                 # half a teacher part
    assert "seedxt_r1" in _dry_jobs(run())
    touch("grid_parts/teacher/grid_val/features.npz")              # a whole one
    out = run()
    jobs = _dry_jobs(out)
    assert "seedxt_r1" not in jobs and "reusing the teacher part" in out.stderr
    assert "--dependency=afterok:PENDING_seedxs_r1 " in jobs["seedm_r1"] + " "
    touch(f"grid_parts/{ST}/grid/features.npz", f"grid_parts/{ST}/grid_val/features.npz")
    jobs = _dry_jobs(run())
    assert set(jobs) == {"seedm_r1", "seeda_r1"}
    assert "--dependency" not in jobs["seedm_r1"]
    touch("grid/features.npz")                         # test merged, val not yet
    assert set(_dry_jobs(run())) == {"seedm_r1", "seeda_r1"}
    touch("grid_val/features.npz")
    out = run()
    assert _dry_jobs(out) == {} and "r1: reusing" in out.stderr


def test_the_extract_chain_jobs_run_under_plain_sh_and_copy_the_selection(tmp_path):
    """(i) Every captured --wrap body runs under /bin/sh (dash on Gefion) with a stub
    python; each part's copies land in its own grid_val as regular files, never nested."""
    d = _pillar0_copy(tmp_path)
    stub = _fake_job_env(tmp_path)
    parts = {"teacher": "teacher", ST: ST}
    staged = {p: _stage_part_grid(d / "r1" / "grid_parts" / p, m) for p, m in parts.items()}
    out = subprocess.run(["bash", "examples/pillar0_seeds_extract.sh", "--submit"],
                         cwd=tmp_path, capture_output=True, text=True,
                         env=dict(os.environ, PATH=f"{stub}:{os.environ['PATH']}",
                                  PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion",
                                  REPLICATES="1"))
    assert out.returncode == 0, out.stdout + out.stderr
    bodies = [b for b in (tmp_path / "wraps").read_text().split("\0") if b]
    assert len(bodies) == 4                         # teacher part, student part, merge, analyze
    for body in bodies:
        assert not body.startswith("source ")
        res = _run_under_sh(body, tmp_path)
        assert res.returncode == 0, (body[:80], res.stderr)
    for p, files in staged.items():
        v = d / "r1" / "grid_parts" / p / "grid_val"
        for f, text in files.items():
            assert (v / f).read_text() == text and not (v / f).is_symlink(), f
        assert not (v / "calibration" / "calibration").exists()
    # a rerun (calibration already there) copies into it again, never nests
    assert _run_under_sh(bodies[0], tmp_path).returncode == 0
    assert not (d / "r1" / "grid_parts" / "teacher" / "grid_val" / "calibration"
                / "calibration").exists()


def test_both_pillar0_chains_queue_the_same_extraction(tmp_path):
    """pillar0_seeds.sh queues the extraction behind the fold and the training;
    pillar0_seeds_extract.sh queues it for a student that exists. Same bodies (one shared
    file), different dependencies: in the first, the teacher part waits for the fold only
    and runs beside training, the student part waits for training."""
    d = _pillar0_copy(tmp_path)
    (d / "r1" / "split.json").write_text(json.dumps({"seed": 1}))
    (d / "splits_manifest.json").write_text("{}")
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion", REPLICATES="1")

    def run(script):
        out = subprocess.run(["bash", f"examples/{script}"], cwd=tmp_path,
                             capture_output=True, text=True, env=env)
        assert out.returncode == 0, out.stdout + out.stderr
        return _dry_jobs(out)

    wrap = lambda sb: sb[sb.index("--wrap="):]                          # noqa: E731
    res = d / "r1" / ST / "results.json"
    res.unlink()                                       # the train job has yet to run
    seeds = run("pillar0_seeds.sh")
    res.write_text('{"completed": true}')              # it has finished
    extract = run("pillar0_seeds_extract.sh")
    for j in ("seedxt_r1", "seedxs_r1", "seedm_r1", "seeda_r1"):
        assert wrap(seeds[j]) == wrap(extract[j]), j
    assert "seed_fold_r1" not in seeds                               # T* exists
    assert "--dependency" not in seeds["seedxt_r1"]                  # so it starts at once
    assert "--dependency=afterok:PENDING_seed_train_r1 " in seeds["seedxs_r1"]
    assert "--dependency=afterok:PENDING_seedxt_r1:PENDING_seedxs_r1 " in seeds["seedm_r1"]


def test_the_pillar0_chain_extracts_the_teacher_beside_training(tmp_path):
    """fold -> {train, teacher part}; train -> student part; both -> merge -> analyze. And
    it refuses extraction outputs that describe an earlier student or an earlier T*, but
    reuses a finished teacher part of the T* it keeps."""
    for dname in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / dname, tmp_path / dname,
                        ignore=shutil.ignore_patterns("__pycache__"))
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    d = tmp_path / "runs" / "pillar0_seeds"
    rd = d / "r1"
    rd.mkdir(parents=True)
    (rd / "split.json").write_text(json.dumps({"seed": 1}))
    (d / "splits_manifest.json").write_text("{}")
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion", REPLICATES="1")
    run = lambda: subprocess.run(["bash", "examples/pillar0_seeds.sh"], cwd=tmp_path,  # noqa
                                 capture_output=True, text=True, env=env)
    out = run()
    assert out.returncode == 0, out.stdout + out.stderr
    j = _dry_jobs(out)
    after = lambda job: re.search(r"--dependency=afterok:(\S+)", j[job])  # noqa: E731
    assert after("seed_train_r1").group(1) == "PENDING_seed_fold_r1"
    assert after("seedxt_r1").group(1) == "PENDING_seed_fold_r1"
    assert after("seedxs_r1").group(1) == "PENDING_seed_train_r1"
    assert after("seedm_r1").group(1) == "PENDING_seedxt_r1:PENDING_seedxs_r1"
    assert after("seeda_r1").group(1) == "PENDING_seedm_r1"
    _assert_part(j["seedxt_r1"], str(rd), "teacher", _teacher_ckpts(str(rd)))
    _assert_part(j["seedxs_r1"], str(rd), ST, [f"{ST}={rd}/{ST}/checkpoint_best.pt"])
    _assert_merge(j["seedm_r1"], str(rd))

    # a teacher part without T*: the fold would make a T* it does not describe
    (rd / "grid_parts" / "teacher").mkdir(parents=True)
    out = run()
    assert out.returncode != 0 and "earlier T*" in out.stdout.replace("\n", " ")
    # with T*, a finished teacher part is reused
    (rd / "T_star.pt").write_text("x")
    for fs in ("grid", "grid_val"):
        (rd / "grid_parts" / "teacher" / fs).mkdir()
        (rd / "grid_parts" / "teacher" / fs / "features.npz").write_text("x")
    out = run()
    assert out.returncode == 0, out.stdout + out.stderr
    j = _dry_jobs(out)
    assert "seed_fold_r1" not in j and "seedxt_r1" not in j
    assert after("seedm_r1").group(1) == "PENDING_seedxs_r1"
    # a student part or a merged grid describes an earlier student
    for stale in (rd / "grid_parts" / ST, rd / "grid" / "features.npz",
                  rd / "grid_val" / "features.npz"):
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text("x") if stale.suffix else stale.mkdir()
        out = run()
        assert out.returncode != 0 and "earlier student" in out.stdout, stale
        shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    assert run().returncode == 0


def test_the_report_chain_fits_the_rank_probes_on_val(tmp_path):
    """(i) probe_rank_grid gets the replicate's grid_val features; a replicate without them
    is skipped."""
    d = _pillar0_copy(tmp_path, reps=(1, 2))
    for r in (1, 2):
        (d / f"r{r}" / "grid").mkdir()
        (d / f"r{r}" / "grid" / "features.npz").write_text("x")
    (d / "r1" / "grid_val").mkdir()
    (d / "r1" / "grid_val" / "features.npz").write_text("x")
    out = subprocess.run(["bash", "examples/pillar0_seeds_report.sh"], cwd=tmp_path,
                         capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=str(tmp_path),
                                  RSQR_CLUSTER="gefion", REPLICATES="1 2"))
    assert out.returncode == 0, out.stdout + out.stderr
    jobs = _dry_jobs(out)
    assert "seedr_r1" in jobs and "seedr_r2" not in jobs
    assert "r2: no" in out.stderr
    rd = f"{d}/r1"
    assert (f"rsqr_eval.probe_rank_grid --features {rd}/grid/features.npz "
            f"--fit-features {rd}/grid_val/features.npz") in jobs["seedr_r1"]
    assert f"--replicates {rd}/grid " in jobs["seeds_report"] + " "
    # Energy and emissions (examples/lib/carbon.sh): every report command is wrapped.
    arms = jobs["seedr_r1"].replace("\\", "")
    for st in ("spectrum", "probe_rank_grid", "marginals"):
        assert _ct(rd, "seedr") + f"python -u -m rsqr_eval.{st} " in arms, st
    assert (f"carbontracker --country DK --log-dir {tmp_path}/logs/carbon/seeds_report "
            "python -u -m rsqr_eval.seeds_report") in jobs["seeds_report"].replace("\\", "")


def test_every_pillar0_job_command_runs_under_carbontracker(tmp_path):
    """Energy and emissions: every Python command of every job of a replicate (fold, train,
    both extract parts, merge, analyze) runs under the carbontracker CLI, logging to
    logs/carbon/r<i>/<job>, so `carbontracker report logs/carbon/r1` sums a replicate.
    CARBON=0 drops it. Measurement only: the commands themselves are unchanged."""
    for dname in ("rsqr", "rsqr_eval", "examples"):     # a fresh replicate, as above
        shutil.copytree(REPO / dname, tmp_path / dname,
                        ignore=shutil.ignore_patterns("__pycache__"))
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    d = tmp_path / "runs" / "pillar0_seeds"
    (d / "r1").mkdir(parents=True)
    (d / "r1" / "split.json").write_text(json.dumps({"seed": 1}))
    (d / "splits_manifest.json").write_text("{}")
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="gefion", REPLICATES="1")
    run = lambda **kw: subprocess.run(["bash", "examples/pillar0_seeds.sh"],  # noqa
                                      cwd=tmp_path, capture_output=True, text=True,
                                      env=dict(env, **kw))
    out = run()
    assert out.returncode == 0, out.stdout + out.stderr
    jobs = {k: v.replace("\\", "") for k, v in _dry_jobs(out).items()}
    rd = d / "r1"
    want = {"seed_fold_r1": ("seed_fold", ["fold_bn"]),
            "seed_train_r1": ("seed_train", ["train"]),
            "seedxt_r1": ("seedxt", ["extract", "extract"]),
            "seedxs_r1": ("seedxs", ["extract", "extract"]),
            "seedm_r1": ("seedm", ["merge_features", "merge_features"]),
            "seeda_r1": ("seeda", ["analyze"])}
    assert set(jobs) == set(want)
    for name, (job, stages) in want.items():
        body = jobs[name]
        found = re.findall(r"(\S+ )?python -u -m rsqr_eval\.(\w+)", body)
        assert [st for _, st in found] == stages, name
        assert body.count(_ct(rd, job) + "python -u -m rsqr_eval.") == len(stages), name
    assert "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True " + _ct(rd, "seed_train") \
        in jobs["seed_train_r1"]
    off = _dry_jobs(run(CARBON="0"))
    assert off and all("carbontracker" not in b for b in off.values())

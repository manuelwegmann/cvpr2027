"""The cluster profile (rsqr_eval._slurm) and the job body it submits.

Nothing here submits a job. The profile is checked for what each stage needs and how a
cluster spells it; the submit path's job body is run under plain sh.
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from rsqr_eval import _slurm

REPO = Path(__file__).resolve().parents[1]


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
    monkeypatch.setitem(_slurm.STAGES, "big", {"gpu": "large", "mem": "128G",
                                               "cpus-per-task": "6", "time": "48:00:00"})
    big, extract = (_slurm.resources(s) for s in ("big", "extract"))
    # no card type is pinned; every GPU stage asks for any card
    assert big["gres"] == extract["gres"] == "gpu:1"
    for r in (big, extract):
        assert "hendrixgpu05fl" in r["exclude"]    # no bf16 on the pre-Ampere nodes
        assert "hendrixgpu22fl" in r["exclude"]    # the flaky node
    # a large stage needs ~40 GiB: every A100 node is out (40 and 80 GB share one gres
    # name), which leaves the A40, L40S and H100 nodes
    big_out = set(big["exclude"].split(","))
    assert set(_slurm.HENDRIX_A100.split(",")) <= big_out
    assert not {"hendrixgpu03fl", "hendrixgpu16fl", "hendrixgpu23fl", "hendrixgpu24fl",
                "hendrixgpu25fl", "hendrixgpu26fl"} & big_out
    assert "hendrixgpu01fl" not in extract["exclude"].split(",")   # extract fits a 40 GB A100
    assert "gres" not in _slurm.resources("marginals")
    assert "exclude" not in _slurm.resources("marginals")
    assert (big["mem"], big["time"]) == ("128G", "48:00:00")


def test_overrides_replace_or_append(monkeypatch):
    monkeypatch.setenv("RSQR_CLUSTER", "hendrix")
    r = _slurm.resources("extract", {"time": "30:00:00", "+exclude": "node7"})
    assert r["time"] == "30:00:00" and r["exclude"].endswith(",node7")
    assert r["exclude"].startswith(_slurm.NO_BF16)


def test_a_profile_with_blanks_refuses_instead_of_guessing(monkeypatch):
    blank = {"gres_any": None, "gres_large": None, "exclude_gpu": "",
             "partition": None, "account": None}
    monkeypatch.setitem(_slurm.PROFILES, "blank", dict(blank))
    monkeypatch.setenv("RSQR_CLUSTER", "blank")
    with pytest.raises(SystemExit, match="fill them in"):
        _slurm.resources("extract")
    with pytest.raises(SystemExit, match="fill them in"):
        _slurm.resources("marginals")              # partition/account are blank too
    monkeypatch.setitem(_slurm.PROFILES, "blank", dict(
        blank, gres_any="gpu:h100:1", gres_large="gpu:h100:1", partition="p", account="a"))
    r = _slurm.resources("extract")
    assert (r["gres"], r["partition"], r["account"]) == ("gpu:h100:1", "p", "a")
    assert "exclude" not in r
    monkeypatch.setenv("RSQR_CLUSTER", "nowhere")
    with pytest.raises(SystemExit, match="no such profile"):
        _slurm.resources("extract")


def test_the_gefion_profile_is_filled_in(monkeypatch):
    """Gefion: one partition, all H100 80 GB, project account on every job."""
    monkeypatch.setenv("RSQR_CLUSTER", "gefion")
    for stage in ("extract",):
        r = _slurm.resources(stage)
        assert (r["gres"], r["partition"], r["account"]) == ("gpu:1", "defq", "iu_0122")
        assert "exclude" not in r                  # one card type, nothing to leave out
    r = _slurm.resources("marginals")
    assert (r["partition"], r["account"]) == ("defq", "iu_0122") and "gres" not in r
    out = subprocess.run(
        [sys.executable, "-m", "rsqr_eval._slurm", "flags", "extract", "time=200:00:00"],
        cwd=REPO, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(REPO), RSQR_CLUSTER="gefion"))
    assert out.returncode == 0, out.stderr
    assert "--partition=defq --account=iu_0122 --gres=gpu:1" in out.stdout
    assert "--time=200:00:00" in out.stdout and "hendrix" not in out.stdout


def test_the_flags_cli_needs_only_the_standard_library(monkeypatch):
    """The scripts call it on the login node, where importing numpy stalls on NFS."""
    out = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "rsqr_eval._slurm", "flags", "extract",
         "mem=32G"], cwd=REPO, capture_output=True, text=True,
        env=dict(os.environ, PYTHONPATH=str(REPO), RSQR_CLUSTER="hendrix"))
    assert out.returncode == 0, out.stderr
    assert "--gres=gpu:1" in out.stdout and "--mem=32G" in out.stdout
    assert "hendrixgpu22fl" in out.stdout                     # the flaky node, left out
    heavy = [m for m in ("numpy", "torch", "pandas") if re.search(rf"\| {m}$", out.stderr, re.M)]
    assert not heavy, heavy


# ── the job body ─────────────────────────────────────────────────────────────

def _fake_job_env(tmp_path):
    """A `.venv/bin/activate` and a `python` that only succeed, plus a fake `sbatch` that
    records every --wrap body (NUL-separated) and prints a job id."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "python").write_text("#!/bin/sh\nexit 0\n")
    (stub / "sbatch").write_text(
        '#!/bin/sh\nfor a in "$@"; do case "$a" in --wrap=*) '
        f'printf "%s\\0" "${{a#--wrap=}}" >> {tmp_path}/wraps;; esac; done\necho 123\n')
    for f in ("python", "sbatch"):
        (stub / f).chmod(0o755)
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True, exist_ok=True)
    (venv / "activate").write_text(f'PATH="{stub}:$PATH"\nexport PATH\n')
    return stub


def _run_under_sh(body, cwd):
    """sbatch --wrap runs its body with /bin/sh, which is dash on Gefion (no `source`, no
    `[[`): a body that only works in bash dies on its first line."""
    sh = shutil.which("dash") or "/bin/sh"
    return subprocess.run([sh, "-c", body], cwd=cwd, capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(cwd)})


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
    _slurm.submit("extract")
    body = next(a for a in seen["cmd"] if a.startswith("--wrap="))[len("--wrap="):]
    monkeypatch.undo()           # _slurm.subprocess IS subprocess: restore the real run()
    assert subprocess.run is not fake_run
    res = _run_under_sh(body, tmp_path)
    assert res.returncode == 0, res.stderr

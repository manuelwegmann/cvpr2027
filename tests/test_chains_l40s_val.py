"""The Hendrix L40S copy of the chain runs the val extraction like the main chain (review of the probe unit).


"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from rsqr_eval import probing

REPO = Path(__file__).resolve().parents[1]

def test_the_l40s_extract_job_runs_the_val_pass_with_the_copied_selection(tmp_path):
    for d in ("rsqr", "rsqr_eval", "examples"):
        shutil.copytree(REPO / d, tmp_path / d, ignore=shutil.ignore_patterns("__pycache__"))
    venv = tmp_path / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    src = tmp_path / "runs" / "pillar0_seeds"
    rs = src / "r1"
    rs.mkdir(parents=True)
    for f in ("T_star.pt", "T_star.json", "ptq_split.json"):
        (rs / f).write_text(f)
    (rs / "split.json").write_text(json.dumps({"seed": 7}))
    for f in ("conditions.json", "splits_manifest.json"):
        (src / f).write_text(f)
    env = dict(os.environ, PYTHONPATH=str(tmp_path), RSQR_CLUSTER="hendrix",
               SKIP_QUEUE_CHECK="1")
    out = subprocess.run(["bash", "examples/pillar0_seed_l40s.sh"], cwd=tmp_path,
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    jobs = {m.group(1): re.sub(r"\\(.)", r"\1", m.group(2))
            for m in re.finditer(r"# (\S+)[^\n]*\n(sbatch[^\n]*)", out.stderr)}
    rd = tmp_path / "runs" / "pillar0_seeds_l40s" / "r1"
    x = jobs["seedx_r1_l40s"]
    calls = x.split("python -u -m rsqr_eval.extract")
    assert len(calls) == 3, "test and val extraction belong to one job"
    test_call, val_call = calls[1], calls[2]
    assert f"--feature-set holdout --out {rd}/grid " in test_call
    assert (f"mkdir -p {rd}/grid_val/calibration && cp {rd}/grid/ptq_split.json "
            f"{rd}/grid/ptq_selected.json {rd}/grid_val/ && cp -R {rd}/grid/calibration/. "
            f"{rd}/grid_val/calibration/ && ") in test_call
    assert f"--skip-selection --feature-set val --out {rd}/grid_val" in val_call
    ck = lambda c: re.findall(r"--ckpt (\S+)", c)
    assert ck(test_call) == ck(val_call)
    assert "export OMP_NUM_THREADS=1" in x
    assert f"--fit-features {rd}/grid_val/features.npz" in jobs["seeda_r1_l40s"]

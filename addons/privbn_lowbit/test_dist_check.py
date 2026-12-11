"""dist_check's part B on CPU (2 processes, gloo) with a toy network: the independent BN
update check agrees with what training did, and it can tell a per-scan update from the
batch's; the no-update phase leaves the weights alone; prefill_shared equals a direct search.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def test_dist_check_part_b_on_cpu(tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "RSQR_PROGRESS_INTERVAL": "0",
           "PYTHONPATH": os.pathsep.join(str(p) for p in (
               HERE, ROOT / "addons/backbone_compare", ROOT / "addons/backbone_compare/.pylib",
               ROOT))}
    p = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        "--nproc-per-node=2", str(HERE / "_dist_check_toy.py"),
                        "--out", str(tmp_path)], env=env, capture_output=True, text=True,
                       timeout=900, cwd=HERE)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-6000:]
    r = json.load(open(tmp_path / "report.json"))
    b = r["B"]
    rows = b["bn_updates"]
    assert b["bn_ok"] and len(rows) == 4
    # the recomputation agrees far below the tolerance ...
    assert max(x["err_mean"] for x in rows) < 1e-5 and max(x["err_var"] for x in rows) < 1e-5
    # ... and a per-scan (batch 1) update would have missed it by far more than the tolerance
    assert min(max(x["local_mean"], x["local_var"]) for x in rows) > 10 * 1e-3
    assert all(x["others_unchanged"] for x in rows)
    assert b["noupdate"]["weights_unchanged"] == {"returned": True, "saved": True}
    assert b["noupdate"]["optimizer_steps_skipped"] == 2
    assert r["prefill_exact"] and r["prefill_layers"] == 3
    st = b["student"]
    assert len(st["rounds"][-1]["timing"]["step_s"]) == 4 and "teacher_cache_s" in st["timing_setup"]


def test_estimate_scales_each_measured_phase(tmp_path, monkeypatch):
    """estimate_pillar0 on synthetic measurements: cache 600 rows in 60 s, seeding 30 s,
    validation rounds 100 s, 40 steps of 2 s after a 20 s start, 10 s rest; mirror steps
    half the student's at 2 GPUs; extraction 7.7 s/scan."""
    import estimate_pillar0 as E
    (tmp_path / "smoke/train").mkdir(parents=True)
    (tmp_path / "smoke/eval_obs/features").mkdir(parents=True)
    (tmp_path / "dist_check").mkdir()
    steps = [20.0] + [2.0] * 39
    json.dump({"timing": {"teacher_cache_s": 60.0, "teacher_cache_rows_computed": 600,
                          "observer_seed_s": 30.0},
               "loss_curve": [{"timing": {"val_s": 60.0, "fp_fidelity_s": 40.0}},
                              {"timing": {"val_s": 60.0, "fp_fidelity_s": 40.0,
                                          "train_s": sum(steps), "step_s": steps,
                                          "data_wait_s": [0.1] * 40}}]},
              open(tmp_path / "smoke/train/results.json", "w"))
    wall = 60 + 30 + 200 + sum(steps) + 10
    json.dump({"wall_s": wall}, open(tmp_path / "smoke/train/status.json", "w"))
    json.dump({"wall_s": 7.7 * 120, "n_val": 60, "n_test": 60},
              open(tmp_path / "smoke/eval_obs/features/student.json", "w"))
    rnd = lambda s: {"rounds": [{"timing": {"step_s": s}}]}  # noqa: E731
    json.dump({"B": {"student": rnd([9.0, 2.0, 2.0, 2.0]), "noupdate": rnd([9.0, 1.0, 1.0])},
               "C": {}}, open(tmp_path / "dist_check/report.json", "w"))
    import sys
    monkeypatch.setattr(sys, "argv", ["estimate_pillar0.py", "--out", str(tmp_path)])
    E.main()
    r = json.load(open(tmp_path / "smoke/estimate.json"))["estimate"][0]
    excess = sum(steps) - 40 * 2.0                            # 18 s per round
    student = (15448 / 10 + 30 + 9 * 100 + 8 * excess + 1896 * 2.0 + 10) / 3600
    mirror = (30 + 9 * 100 + 8 * excess + 1896 * 1.0 + 10) / 3600
    assert abs(r["student_wall_h"] - round(student, 2)) < 1e-9
    assert abs(r["mirror_wall_h"] - round(mirror, 2)) < 1e-9
    assert abs(r["extract_per_model_h"] - round(10100 * 7.7 / 3600, 2)) < 1e-9
    assert abs(r["gpu_h_total"] - round(8 * (student + mirror) + 2 * 10100 * 7.7 / 3600, 1)) < 1e-9

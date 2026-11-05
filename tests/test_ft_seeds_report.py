"""The QAT-init cross-seed report: planted per-cell analyze_ft outputs in, known aggregates out.

Planted, because each would make the report plausible and wrong:

  * the spread is the SAMPLE s.d. over replicates (ddof=1) and the interval is scipy's t;
  * `frozen_gap` / `qat_added` pair the student's step-0 head against the TEACHER's at the
    same config -- the pilot's reading of its W4A4 result rests on that subtraction;
  * a >2x difference in run length is flagged (the void v2 W2A4 shape);
  * a failed FP ceiling is reported, and a cell without Stage 2 is flagged missing;
  * a run trained under another replicate's split is refused.
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rsqr_eval import ft_seeds_report, splits

COND = "renal_cyst"
STUDENT = "s_rand_lr3e-5"
# replicate -> (delta, frozen_gap, (student last_step, teacher last_step))
PLANT = {"r1": (0.020, 0.025, (700, 650)),
         "r2": (0.030, 0.020, (780, 600)),
         "r3": (0.010, 0.015, (300, 800))}


SPEC = {"w_bits": 4, "a_bits": 4, "w_policy": "minmax", "a_policy": "percentile",
        "a_percentile": 99.9}


def _rep_split(root, rep):
    """The replicate's own stamped ptq_split.json (distinct scans per replicate)."""
    names = [f"{rep}_s{i}" for i in range(40)]
    split = {"holdout_names": names[:10], "calib_names": names[10:15],
             "dev_names": names[15:20], "train_names": names[20:]}
    (root / rep).mkdir(parents=True, exist_ok=True)
    splits.write_ptq_split(split, str(root / rep / "ptq_split.json"))
    return splits.split_fingerprint(split)


def _cell(root, rep, delta, gap, steps, cond=COND, gate=True, split_rep=None,
          student_pct=99.9):
    _rep_split(root, rep)
    d = root / rep / "ft" / cond
    (d / "stage1").mkdir(parents=True)
    (d / "report").mkdir(parents=True)
    with open(d / "stage1" / "gate.json", "w") as fh:
        json.dump({"passed": gate, "delta": 0.04 if gate else 0.001, "ci_lo": 0.02,
                   "ci_hi": 0.06, "auc_finetuned": 0.85, "auc_frozen_this_run": 0.81}, fh)
    if not gate:
        return
    runs = []
    for arm, floor, auc, last in (("teacher", 0.78, 0.82, steps[1]),
                                  (STUDENT, 0.78 + gap, 0.82 + delta, steps[0])):
        rd = d / f"qat_w4a4_{arm}"
        rd.mkdir()
        spec = {**SPEC, "a_percentile": student_pct} if arm == STUDENT else SPEC
        with open(rd / "results.json", "w") as fh:
            json.dump({"quant_spec": spec,
                       "split_id": _rep_split(root, split_rep or rep)}, fh)
        runs.append({"arm": arm, "config": "w4a4", "auc": auc, "auc_fp_eval": 0.83,
                     "frozen_head_floor": floor, "stage0_floor": floor,
                     "gain_over_floor": auc - floor, "stop_reason": "patience",
                     "best_step": last - 260, "last_step": last, "n": 990, "dir": str(rd)})
    pd.DataFrame(runs).to_csv(d / "report" / "finetune_runs.csv", index=False)
    pd.DataFrame([{"config": "w4a4", "arm": STUDENT, "reference": "teacher",
                   "auc_arm": 0.82 + delta, "auc_reference": 0.82, "delta": delta,
                   "ci_lo": delta - 0.017, "ci_hi": delta + 0.017, "p_two_sided": 0.01,
                   "n_scans": 990, "n_boot": 10000}]).to_csv(
        d / "report" / "paired_delta.csv", index=False)


@pytest.fixture
def root(tmp_path):
    for rep, (delta, gap, steps) in PLANT.items():
        _cell(tmp_path, rep, delta, gap, steps)
        (tmp_path / rep / "ft" / "stage0_fit").mkdir()      # must not be read as a condition
    return tmp_path


def test_aggregates_match_planted_values(root, tmp_path):
    out = tmp_path / "out"
    ft_seeds_report.main(["--root", str(root), "--out", str(out)])
    s = pd.read_csv(out / "ft_seeds_summary.csv")
    assert len(s) == 1 and s.n[0] == 3
    d = np.array([v[0] for v in PLANT.values()])
    g = np.array([v[1] for v in PLANT.values()])
    assert s.delta_mean[0] == pytest.approx(d.mean())
    assert s.delta_sd[0] == pytest.approx(d.std(ddof=1))
    half = stats.t.ppf(0.975, 2) * d.std(ddof=1) / np.sqrt(3)
    assert s.delta_t_lo[0] == pytest.approx(d.mean() - half)
    assert s.delta_t_hi[0] == pytest.approx(d.mean() + half)
    assert s.frozen_gap_mean[0] == pytest.approx(g.mean())
    assert s.qat_added_mean[0] == pytest.approx((d - g).mean())
    assert s.n_positive[0] == 3
    long = pd.read_csv(out / "ft_seeds_long.csv").set_index("replicate")
    assert bool(long.loc["r3", "budget_flag"]) and not bool(long.loc["r1", "budget_flag"])
    assert s.n_budget_flag[0] == 1
    text = (out / "summary.txt").read_text()
    assert "QAT-initialization arm (METHOD E)" in text and "BUDGET >2x" in text \
        and "missing" not in text


def test_failed_ceiling_is_reported_and_its_missing_stage2_flagged(root, tmp_path):
    # The ceiling no longer blocks Stage 2, so a cell with a failed Stage 1 and no
    # report is a missing result, not an expected one.
    _cell(root, "r4", 0, 0, (0, 0), gate=False)
    out = tmp_path / "out"
    ft_seeds_report.main(["--root", str(root), "--out", str(out)])
    gates = pd.read_csv(out / "ft_seeds_gates.csv")
    assert gates.passed.sum() == 3 and len(gates) == 4
    assert pd.read_csv(out / "ft_seeds_summary.csv").n[0] == 3
    text = (out / "summary.txt").read_text()
    assert "DID NOT BEAT FROZEN HEAD r4" in text
    assert "r4/renal_cyst: no analyze_ft report (its Stage 1 failed" in text


def test_absent_report_shrinks_n_and_is_listed(root, tmp_path):
    (root / "r5" / "ft" / COND).mkdir(parents=True)
    out = tmp_path / "out"
    ft_seeds_report.main(["--root", str(root), "--out", str(out)])
    assert pd.read_csv(out / "ft_seeds_summary.csv").n[0] == 3
    text = (out / "summary.txt").read_text()
    assert "no Stage-1 gate" not in text            # the gate is optional
    assert "r5/renal_cyst: no analyze_ft report" in text


def test_run_from_another_replicates_split_is_refused(tmp_path):
    _cell(tmp_path, "r1", 0.02, 0.02, (700, 700), split_rep="r2")
    with pytest.raises(SystemExit, match="not replicate r1"):
        ft_seeds_report.main(["--root", str(tmp_path), "--out", str(tmp_path / "out")])


def test_a_run_without_results_json_is_refused(tmp_path):
    """Its split_id is what ties it to the replicate (METHOD H); a missing file is not
    something to skip."""
    _cell(tmp_path, "r1", 0.02, 0.02, (700, 700))
    (tmp_path / "r1" / "ft" / COND / f"qat_w4a4_{STUDENT}" / "results.json").unlink()
    with pytest.raises(SystemExit, match="no results.json"):
        ft_seeds_report.main(["--root", str(tmp_path), "--out", str(tmp_path / "out")])


def test_differing_quantizers_are_flagged(root, tmp_path):
    _cell(root, "r4", 0.02, 0.02, (700, 700), student_pct=99.5)
    out = tmp_path / "out"
    ft_seeds_report.main(["--root", str(root), "--out", str(out)])
    long = pd.read_csv(out / "ft_seeds_long.csv").set_index("replicate")
    assert not bool(long.loc["r4", "same_quantizer"]) and bool(long.loc["r1", "same_quantizer"])
    assert pd.read_csv(out / "ft_seeds_summary.csv").n_quantizer_differs[0] == 1
    text = (out / "summary.txt").read_text()
    assert "QUANTIZER: a_percentile 99.5 vs 99.9" in text

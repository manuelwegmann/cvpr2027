"""The cross-seed report: planted per-replicate tables in, known aggregates out.

What would make the report plausible and wrong, and is planted here:

  * the spread must be the SAMPLE s.d. over replicates (ddof=1) -- ddof=0 understates it by
    sqrt(n/(n-1)), 12% at n=5, silently;
  * the §8.2 verdict must be the t-interval PROTOCOL.md fixed, checked against scipy;
  * the same replicate passed twice must be refused, since it halves the spread and reads
    as agreement;
  * a missing replicate must shrink `n`, not be filled or crash.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rsqr_eval import seeds_report

CONFIGS = ["fp", "w8a8", "w4a4", "w2a4"]
STUDENT = "s_rand_lr3e-5"
# Planted W4A4 DiDs, one per replicate.
DID = {"r1": 0.010, "r2": 0.012, "r3": 0.014, "r4": 0.011}
NESTED = ("fp", "w4a4", "w2a4")


def _replicate(root, rep, did, split_id=None, conditions=("a", "b"), configs=CONFIGS):
    d = root / rep / "grid"
    (d / "report" / "spectrum").mkdir(parents=True)
    (d / "report" / "probe_rank_grid").mkdir(parents=True)
    (d / "report" / "marginals").mkdir(parents=True)
    np.savez(d / "features.npz", split_id=np.array(split_id or f"sid_{rep}"))
    with open(d / "report" / "conditions.json", "w") as fh:
        json.dump({"selected": list(conditions)}, fh)

    rows = []
    for m in ("teacher", STUDENT):
        for c in configs:
            drop = {"fp": np.nan, "w8a8": 0.001, "w4a4": 0.012, "w2a4": 0.030}[c]
            if m == STUDENT and c != "fp":
                drop = drop - did
            rows.append({"model": m, "config": c, "auc": 0.85, "auc_primary": 0.80 - (
                0 if np.isnan(drop) else drop), "auc_sd": 0.002, "drop_from_own_fp": drop,
                "did": (did if (m == STUDENT and c != "fp") else np.nan),
                "fidelity_cos": 1.0})
    pd.DataFrame(rows).to_csv(d / "report" / "summary_by_cell.csv", index=False)
    _probe_results(d, did, conditions, configs)

    ss, sp, pg, mg = [], [], [], []
    for m in ("teacher", STUDENT):
        for c in configs:
            scheme = "fp" if c == "fp" else "ptq_best"
            rho = 1.0 if (m, c) == ("teacher", "fp") else 0.9 + did
            ss.append({"model": m, "config": c, "scheme": scheme,
                       "rho_teacher_at_10": rho, "rho_own_at_10": rho})
            # a row under another scheme that must be filtered out
            ss.append({"model": m, "config": c, "scheme": "scheme_b",
                       "rho_teacher_at_10": -9.0, "rho_own_at_10": -9.0})
            for k in (1, 10, 100, 1152):
                sp.append({"model": m, "config": c, "scheme": scheme, "k": k,
                           "rho_vs_teacher_fp": rho / k ** 0.1})
                pg.append({"model": m, "config": c, "k": k, "auc_mean": 0.8,
                           "ret_mean": 0.9 + did})
            mg.append({"model": m, "config": c, "median_abs_shift_own_sd": 0.2 + did,
                       "median_sd_ratio_own": 1.0, "n_dims": 10})
    pd.DataFrame(ss).to_csv(d / "report/spectrum/spectrum_summary.csv", index=False)
    pd.DataFrame(sp).to_csv(d / "report/spectrum/spectrum.csv", index=False)
    pd.DataFrame(pg).to_csv(d / "report/probe_rank_grid/probe_rank_grid_mean.csv",
                            index=False)
    pd.DataFrame(mg).to_csv(d / "report/marginals/marginals_summary.csv", index=False)
    # the unprojected teacher-FP anchor `pc_signal` divides by
    pd.DataFrame([{"condition": c, "model": "teacher", "config": "fp", "scheme": "fp",
                   "probe": "raw", "k": 1152, "auc": 0.80} for c in conditions]).to_csv(
        d / "report/probe_rank_grid/probe_rank_grid.csv", index=False)
    return str(d)


def _probe_results(d, did, conditions, configs, nested=NESTED):
    """Per-condition table. Nested DiD per condition is did -/+ 0.002 (mean `did`); the
    swept one is did + 0.001 + the same spread, so a report reading the wrong column is
    off by 0.001. Swept AUROCs sit 0.017 above nested, as measured on r1."""
    rows = []
    for i, cond in enumerate(conditions):
        dc = did + (0.002 if i % 2 else -0.002)
        for m in ("teacher", STUDENT):
            for c in configs:
                drop = {"fp": 0.0, "w8a8": 0.001, "w4a4": 0.012, "w2a4": 0.030}[c]
                nest = 0.80 - drop + (dc if (m == STUDENT and c != "fp") else 0.0)
                swept = nest + 0.017 + (0.001 if (m == STUDENT and c != "fp") else 0.0)
                rows.append({"condition": cond, "model": m, "config": c,
                             "scheme": "fp" if c == "fp" else "ptq_best", "auc": swept,
                             "auc_nested": nest if c in nested else np.nan})
    pd.DataFrame(rows).to_csv(d / "report" / "probe_results.csv", index=False)


def _run(tmp_path, dirs, *extra):
    out = tmp_path / "report"
    seeds_report.main(["--replicates", *dirs, "--student", STUDENT, "--out", str(out),
                       *extra])
    return out, pd.read_csv(out / "seeds_summary.csv")


def _dirs(tmp_path, reps=DID):
    return [_replicate(tmp_path, r, v) for r, v in reps.items()]


def test_mean_and_sample_sd_over_replicates(tmp_path):
    out, agg = _run(tmp_path, _dirs(tmp_path))
    row = agg[(agg.metric == "did") & (agg.config == "w4a4")].iloc[0]
    v = np.array(list(DID.values()))
    assert row["mean"] == pytest.approx(v.mean())
    assert row["sd"] == pytest.approx(v.std(ddof=1))
    assert row["n"] == len(v)
    # an unfiltered scheme_b row would drag this to ~-4
    rho = agg[(agg.metric == "rho_teacher_at_10") & (agg.model == STUDENT)
              & (agg.config == "w4a4")].iloc[0]
    assert rho["mean"] == pytest.approx(0.9 + v.mean())


def test_verdict_is_the_protocol_t_interval(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path))
    v = np.array(list(DID.values()))
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    text = (out / "summary.txt").read_text()
    assert f"[{v.mean() - half:+.4f}, {v.mean() + half:+.4f}]" in text
    assert "REPLICATED" in text and "NOT REPLICATED" not in text
    assert "PROVISIONAL, 4 of 5" in text
    # each replicate's own condition-bootstrap CI is quoted beside it, from NESTED AUROC,
    # with the swept DiD (off by +0.001 in the fixture) shown for reference only
    assert "r1  DiD +0.0100   condition-bootstrap 95% CI [+0.0080, +0.0120]" in text
    assert "(swept C: +0.0110)" in text
    w2 = text.split("§8.3 secondary")[1]
    assert "r1  DiD +0.0100" in w2 and "no verdict" not in w2


def test_no_verdict_without_the_nested_auroc(tmp_path):
    """The verdict is defined on nested AUROC (PROTOCOL §7). A replicate analysed before
    --nested-configs included w2a4 has none there: say so, never fall back to swept."""
    dirs = _dirs(tmp_path)
    for d, (rep, v) in zip(dirs, DID.items()):
        _probe_results(Path(d), v, ("a", "b"), CONFIGS, nested=("fp", "w4a4"))
    out, agg = _run(tmp_path, dirs)
    w2 = (out / "summary.txt").read_text().split("§8.3 secondary")[1]
    assert "no verdict" in w2
    nested = agg[agg.metric == "did_nested"]
    assert set(nested.config) == {"w4a4"}
    assert nested["mean"].iloc[0] == pytest.approx(np.mean(list(DID.values())))


def test_the_t_interval_helper_matches_scipy():
    v = [0.0104, 0.0114, 0.0136, 0.0136]
    m, lo, hi = seeds_report.t_interval(v)
    ref = stats.t.interval(0.95, len(v) - 1, loc=np.mean(v), scale=stats.sem(v))
    assert (lo, hi) == pytest.approx(ref)
    assert np.isnan(seeds_report.t_interval([0.01])[1])


def test_the_same_replicate_twice_is_refused(tmp_path):
    dirs = [_replicate(tmp_path, "r1", 0.01, split_id="same"),
            _replicate(tmp_path, "r2", 0.02, split_id="same")]
    with pytest.raises(SystemExit, match="share split_id"):
        _run(tmp_path, dirs)


def test_different_condition_sets_are_refused(tmp_path):
    dirs = [_replicate(tmp_path, "r1", 0.01),
            _replicate(tmp_path, "r2", 0.02, conditions=("a", "b", "c"))]
    with pytest.raises(SystemExit, match="condition sets"):
        _run(tmp_path, dirs)


def test_different_config_grids_are_refused(tmp_path):
    dirs = [_replicate(tmp_path, "r1", 0.01),
            _replicate(tmp_path, "r2", 0.02, configs=["fp", "w4a4"])]
    with pytest.raises(SystemExit, match="config grids"):
        _run(tmp_path, dirs)


def test_a_missing_replicate_or_arm_shrinks_n(tmp_path):
    dirs = _dirs(tmp_path)
    os.remove(os.path.join(dirs[0], "report/marginals/marginals_summary.csv"))
    out, agg = _run(tmp_path, dirs + [str(tmp_path / "r9" / "grid")])
    assert agg[agg.metric == "did"].n.max() == 4
    assert agg[agg.metric == "marg_shift_own_sd"].n.max() == 3
    assert "r1: marginals" in (out / "summary.txt").read_text()


def test_all_figures_are_written(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path))
    for f in ("fig_auroc", "fig_drop", "fig_rho10", "fig_rho10_own", "fig_rho_k",
              "fig_pc_auroc_k", "fig_retention_k", "fig_marginals_shift", "fig_marginals_sd_ratio"):
        assert (out / f"{f}.png").exists(), f


def test_a_single_run_draws_without_spread(tmp_path):
    out, agg = _run(tmp_path, _dirs(tmp_path, {"r1": 0.01}))
    assert agg.sd.isna().all()
    assert (out / "fig_rho_k.png").exists()
    assert "REPLICATED" not in (out / "summary.txt").read_text()


def test_replicate_name():
    assert seeds_report.replicate_name("runs/pillar0_seeds/r2/grid") == "r2"
    assert seeds_report.replicate_name("runs/pillar0_seeds/r2/grid/") == "r2"
    assert seeds_report.replicate_name("runs/other/report_x") == "report_x"


def test_random_floor_is_the_mean_over_nets_on_the_report_conditions(tmp_path):
    rp = tmp_path / "rand.csv"
    pd.DataFrame({"condition": ["a", "b", "zzz"] * 2,
                  "model": ["rand_s0"] * 3 + ["rand_s1"] * 3, "config": "fp",
                  "auc": [0.60, 0.70, 0.99, 0.64, 0.66, 0.99]}).to_csv(rp, index=False)
    m, sd, n = seeds_report.random_floor(str(rp), ["a", "b"])
    assert (m, n) == (pytest.approx(0.65), 2)          # "zzz" is not a report condition
    assert sd == pytest.approx(np.std([0.65, 0.65], ddof=1))
    out, _ = _run(tmp_path, _dirs(tmp_path), "--random-probe", str(rp))
    text = (out / "summary.txt").read_text()
    assert "PILOT holdout" in text and "AUROC 0.6500" in text


def test_random_floor_refuses_missing_conditions(tmp_path):
    rp = tmp_path / "rand.csv"
    pd.DataFrame({"condition": ["a"], "model": ["rand_s0"], "auc": [0.6]}).to_csv(
        rp, index=False)
    with pytest.raises(SystemExit, match="lacks conditions"):
        seeds_report.random_floor(str(rp), ["a", "b"])


def _with_features(d, seed, hot=(3, 1, 5)):
    """Overwrite a replicate's features.npz with real cells; variance planted in `hot`."""
    rng = np.random.default_rng(seed)
    payload, cells = {"split_id": np.array(f"sid{seed}")}, []
    for m in ("teacher", STUDENT):
        for c in ("fp", "w8a8", "w4a4", "w2a4"):
            key = f"feat_{m}__{c}" + ("" if c == "fp" else "__ptq_best")
            X = rng.standard_normal((300, 8))
            for r, h in enumerate(hot):
                X[:, h] *= 6.0 - r
            payload[key] = X.astype(np.float32)
            cells.append(f"{m}|{c}|{'fp' if c == 'fp' else 'ptq_best'}|{key}")
    payload["cells"] = np.array(cells)
    np.savez(os.path.join(d, "features.npz"), **payload)


def test_density_figures_across_replicates(tmp_path):
    dirs = _dirs(tmp_path)
    for i, d in enumerate(dirs):
        _with_features(d, i)
    out, _ = _run(tmp_path, dirs, "--n-dims", "3")
    for c in ("w8a8", "w4a4", "w2a4"):
        assert (out / f"fig_marginals_density_{c}.png").exists()
    assert (out / f"fig_marginals_density_consistency_{STUDENT}.png").exists()
    text = (out / "summary.txt").read_text()
    assert "[3, 1, 5]" in text and "identical as a set" in text


def _rand_csv(tmp_path):
    rp = tmp_path / "rand.csv"
    pd.DataFrame({"condition": ["a", "b"] * 2, "model": ["r0", "r0", "r1", "r1"],
                  "auc": [0.60, 0.70, 0.60, 0.70]}).to_csv(rp, index=False)   # floor 0.65
    return str(rp)


def test_signal_retained_is_a_ratio_of_means_against_teacher_fp(tmp_path):
    """teacher fp 0.80, floor 0.65: teacher w4a4 (0.788) retains 100*0.138/0.15 = 92.0;
    a student's FP sits at 100 by construction only because the fixture gives it the
    teacher's FP AUROC -- its denominator is the TEACHER's, not its own."""
    out, agg = _run(tmp_path, _dirs(tmp_path), "--random-probe", _rand_csv(tmp_path))
    sr = agg[agg.metric == "signal_retained"].set_index(["model", "config"])
    assert sr.loc[("teacher", "fp"), "mean"] == pytest.approx(100.0)
    assert sr.loc[("teacher", "w4a4"), "mean"] == pytest.approx(92.0)
    v = 100 * (0.80 - 0.012 + np.array(list(DID.values())) - 0.65) / 0.15
    assert sr.loc[(STUDENT, "w4a4"), "mean"] == pytest.approx(v.mean())
    assert sr.loc[(STUDENT, "w4a4"), "sd"] == pytest.approx(v.std(ddof=1))
    pc = agg[agg.metric == "pc_signal_retained"]
    assert pc["mean"].to_numpy() == pytest.approx(100.0)       # auc_mean 0.80 == anchor
    assert 1152 in set(pc.k)                                   # kept in the table ...
    assert (out / "fig_signal_retained.png").exists()
    assert (out / "fig_pc_signal_retained_k.png").exists()
    assert not (out / "fig_retention_k.png").exists()          # chance version replaced
    assert "Signal retained" in (out / "summary.txt").read_text()


def _floor(d, rep_i, nested=0.65, swept=0.70, conditions=("a", "b")):
    """`<replicate>/randinit/report/probe_results.csv` beside `<replicate>/grid`: three
    nets whose per-condition AUROCs average to `nested` / `swept` (+ a per-replicate
    offset, so a floor shared across replicates would be detected)."""
    rd = Path(d).parent / "randinit" / "report"
    rd.mkdir(parents=True)
    off = 0.01 * rep_i
    pd.DataFrame([{"condition": c, "model": f"rand_s{k}", "config": "fp", "scheme": "fp",
                   "auc": swept + off + (0.02 if k == 0 else -0.01),
                   "auc_nested": nested + off + (0.02 if k == 0 else -0.01)}
                  for c in conditions for k in range(3)]).to_csv(
        rd / "probe_results.csv", index=False)


def test_per_replicate_floor_is_used_with_the_nested_auroc(tmp_path):
    """PROTOCOL §8.3: each replicate's own floor, on nested AUROC. Fixture: teacher nested
    fp 0.80, w4a4 0.788; floor r_i = 0.65 + 0.01 i (nested), so teacher w4a4 retains
    100 * (0.138 - 0.01 i) / (0.15 - 0.01 i)."""
    dirs = _dirs(tmp_path)
    for i, d in enumerate(dirs):
        _floor(d, i)
    out, agg = _run(tmp_path, dirs, "--random-probe", _rand_csv(tmp_path))
    sr = agg[agg.metric == "signal_retained"].set_index(["model", "config"])
    i = np.arange(len(dirs))
    v = 100 * (0.138 - 0.01 * i) / (0.15 - 0.01 * i)
    assert sr.loc[("teacher", "w4a4"), "mean"] == pytest.approx(v.mean())
    assert sr.loc[("teacher", "w4a4"), "sd"] == pytest.approx(v.std(ddof=1))
    text = (out / "summary.txt").read_text()
    assert "PROVISIONAL" not in text.split("=== random-init floor ===")[1].split("===")[0]
    assert "r1: nested 0.6500  swept 0.7000  (3 nets)" in text


def test_a_floor_missing_for_one_replicate_falls_back(tmp_path):
    dirs = _dirs(tmp_path)
    _floor(dirs[0], 0)
    out, _ = _run(tmp_path, dirs, "--random-probe", _rand_csv(tmp_path))
    floor = (out / "summary.txt").read_text().split("=== random-init floor ===")[1]
    assert "PROVISIONAL" in floor and "SWEPT" in floor


def test_log_axis_is_still_available(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path), "--pca-xscale", "log")
    assert (out / "fig_rho_k.png").exists()

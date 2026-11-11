"""The cross-seed report: planted per-replicate tables in, known aggregates out.

What would make the report plausible and wrong, and is planted here:

  * the spread must be the SAMPLE s.d. over replicates (ddof=1) -- ddof=0 understates it by
    sqrt(n/(n-1)), 12% at n=5, silently;
  * the intervals must be the t-intervals METHOD fixes, checked against scipy: D5's DiD and
    quantized gap and D7's rho@10, on the one Pillar-0 estimator (the probe fit on val and
    scored on test, "val_fit", METHOD D4 2026-11-11) -- and no verdict or p-value may
    appear (METHOD D5/D7, 2026-11-09: numbers and intervals, commented by the authors);
  * outputs of the retired estimators (nested / swept C) must be refused, never averaged in;
  * the same replicate passed twice must be refused, since it halves the spread and reads
    as agreement;
  * a missing replicate must shrink `n`, not be filled or crash;
  * the floor is each replicate's own (METHOD D6), never a fallback.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rsqr_eval import seeds_report

T_LABEL = "95% t-interval (df=3):"

CONFIGS = ["fp", "w8a8", "w4a4", "w3a4", "w3a3"]
STUDENT = "s_rand_lr3e-5"
# Planted W4A4 DiDs, one per replicate.
DID = {"r1": 0.010, "r2": 0.012, "r3": 0.014, "r4": 0.011}
DROP = {"fp": 0.0, "w8a8": 0.001, "w4a4": 0.012, "w3a4": 0.030, "w3a3": 0.050}
FLOORS = ["rand_s0", "rand_s1", "rand_s2"]
END_CONFIGS = ("w8a8", "w4a4", "w3a4", "w3a3")


def _auc(model, c, did, student_fp):
    """Condition-mean test AUROC of the val-fit probe. The student's FP differs from the
    teacher's, so its DiD (= did) and its quantized gap (= did + student_fp - 0.80) are
    different numbers."""
    if model == "teacher":
        return 0.80 - DROP[c]
    return student_fp - DROP[c] + (did if c != "fp" else 0.0)


def _replicate(root, rep, did, split_id=None, conditions=("a", "b"), configs=CONFIGS,
               student_fp=0.795, rho_gap=0.1, floor_models=FLOORS, ends=END_CONFIGS):
    d = root / rep / "grid"
    (d / "report" / "spectrum").mkdir(parents=True)
    (d / "report" / "probe_rank_grid").mkdir(parents=True)
    (d / "report" / "marginals").mkdir(parents=True)
    np.savez(d / "features.npz", split_id=np.array(split_id or f"sid_{rep}"),
             feature_set=np.array("holdout"))
    with open(d / "report" / "conditions.json", "w") as fh:
        json.dump({"selected": list(conditions), "floor_models": list(floor_models)}, fh)
    i = int(rep[1:]) if rep[1:].isdigit() else 0
    floor = 0.65 + 0.01 * i                 # per replicate, so a shared floor is detectable

    rows, sig = [], []
    for m in ("teacher", STUDENT):
        a_fp = _auc(m, "fp", did, student_fp)
        for c in configs:
            a = _auc(m, c, did, student_fp)
            # `auc` is over the figure conditions only and sits above by a config-dependent
            # amount, so a report reading the wrong column is a different number
            rows.append({"model": m, "config": c, "auc": a + 0.017 + 0.002 * CONFIGS.index(c),
                         "auc_primary": a,
                         "drop_from_own_fp": (a_fp - a) if c != "fp" else np.nan,
                         "did": np.nan, "fidelity_cos": 1.0})
            sig.append({"model": m, "config": c,
                        "signal_retained": 100 * (a - floor) / (0.80 - floor),
                        "estimator": "val_fit", "floor": floor, "teacher_fp": 0.80})
    pd.DataFrame(rows).to_csv(d / "report" / "summary_by_cell.csv", index=False)
    pd.DataFrame(sig).to_csv(d / "report" / "signal_retained.csv", index=False)
    _endpoints(d, did, student_fp, [c for c in configs if c in ends])

    ss, sp, pg, mg = [], [], [], []
    for m in ("teacher", STUDENT):
        for c in configs:
            scheme = "fp" if c == "fp" else "ptq_best"
            rho = (1.0 if c == "fp" else 0.8) if m == "teacher" else 0.8 + rho_gap + did
            ss.append({"model": m, "config": c, "scheme": scheme,
                       "rho_teacher_at_10": rho, "rho_own_at_10": rho})
            # a row under another scheme that must be filtered out
            ss.append({"model": m, "config": c, "scheme": "scheme_b",
                       "rho_teacher_at_10": -9.0, "rho_own_at_10": -9.0})
            for k in (1, 10, 100, 1152):
                sp.append({"model": m, "config": c, "scheme": scheme, "k": k,
                           "rho_vs_teacher_fp": rho / k ** 0.1})
                pg.append({"model": m, "config": c, "k": k, "auc_mean": 0.8,
                           "ret_mean": 0.9 + did, "estimator": "val_fit"})
            mg.append({"model": m, "config": c, "median_abs_shift_own_sd": 0.2 + did,
                       "median_sd_ratio_own": 1.0, "n_dims": 10})
    pd.DataFrame(ss).to_csv(d / "report/spectrum/spectrum_summary.csv", index=False)
    pd.DataFrame(sp).to_csv(d / "report/spectrum/spectrum.csv", index=False)
    pd.DataFrame(pg).to_csv(d / "report/probe_rank_grid/probe_rank_grid_mean.csv",
                            index=False)
    pd.DataFrame(mg).to_csv(d / "report/marginals/marginals_summary.csv", index=False)
    return str(d)


def _endpoints(d, did, student_fp, ends, estimator="val_fit"):
    """analyze's endpoints.csv: DiD = did and gap = did + student_fp - 0.80 at every
    quantized cell in `ends`, all on the val-fit estimator."""
    rows = []
    for c in [c for c in CONFIGS if c != "fp" and c in ends]:
        for ep, v in (("did", did), ("gap", did + student_fp - 0.80)):
            rows.append({"student": STUDENT, "config": c,
                         "role": {"w4a4": "primary", "w3a4": "secondary"}.get(
                             c, "descriptive"),
                         "estimator": estimator, "endpoint": ep, "mean": v,
                         "ci_lo": v - 0.002, "ci_hi": v + 0.002, "n": 2, "wins": 2})
    pd.DataFrame(rows).to_csv(Path(d) / "report" / "endpoints.csv", index=False)


def _run(tmp_path, dirs, *extra):
    out = tmp_path / "report"
    seeds_report.main(["--replicates", *dirs, "--student", STUDENT, "--out", str(out),
                       *extra])
    return out, pd.read_csv(out / "seeds_summary.csv")


def _dirs(tmp_path, reps=DID, **kw):
    return [_replicate(tmp_path, r, v, **kw) for r, v in reps.items()]


def test_mean_and_sample_sd_over_replicates(tmp_path):
    out, agg = _run(tmp_path, _dirs(tmp_path))
    v = np.array(list(DID.values()))
    row = agg[(agg.metric == "did") & (agg.config == "w4a4")].iloc[0]
    assert row["mean"] == pytest.approx(v.mean())
    assert row["sd"] == pytest.approx(v.std(ddof=1))
    assert row["n"] == len(v)
    gap = agg[(agg.metric == "gap") & (agg.config == "w4a4")].iloc[0]
    assert gap["mean"] == pytest.approx(v.mean() - 0.005)
    drop = agg[(agg.metric == "drop_from_own_fp") & (agg.model == STUDENT)
               & (agg.config == "w4a4")].iloc[0]
    assert drop["mean"] == pytest.approx(0.012 - v.mean())
    auc = agg[(agg.metric == "auc_primary") & (agg.model == STUDENT)
              & (agg.config == "w4a4")].iloc[0]
    assert auc["mean"] == pytest.approx(0.795 - 0.012 + v.mean())   # not the `auc` column
    # one estimator: no nested or swept variant of any metric survives
    assert not [m for m in set(agg.metric) if "nested" in m or "swept" in m]
    # an unfiltered scheme_b row would drag this to ~-4
    rho = agg[(agg.metric == "rho_teacher_at_10") & (agg.model == STUDENT)
              & (agg.config == "w4a4")].iloc[0]
    assert rho["mean"] == pytest.approx(0.9 + v.mean())


def _interval(v):
    v = np.asarray(v)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"[{v.mean() - half:+.4f}, {v.mean() + half:+.4f}]"


def _section(text, head):
    return text.split(head)[1].split("\n===")[0]


VERDICT_WORDS = ("REPLICATED", "lower bound", "both required", "EXCLUDES", "verdict",
                 "sign p", "Wilcoxon", "PASS", "FAIL")


def test_both_headline_quantities_with_their_intervals_and_no_verdict(tmp_path):
    """METHOD D5: DiD and gap at w4a4, each with its t-interval. Each replicate's own
    endpoints.csv row is quoted. Nothing in the report is a verdict or a p-value, and no
    other estimator is printed beside it."""
    out, _ = _run(tmp_path, _dirs(tmp_path))
    text = (out / "summary.txt").read_text()
    prim = _section(text, "METHOD D5 headline quantities at w4a4")
    v = np.array(list(DID.values()))
    assert f"DiD {T_LABEL} {_interval(v)}" in prim
    assert f"GAP {T_LABEL} {_interval(v - 0.005)}" in prim
    assert ("r1  DiD +0.0100   condition-bootstrap 95% CI [+0.0080, +0.0120]   wins 2/2"
            "\n") in prim
    for word in VERDICT_WORDS + ("swept", "nested", "NESTED"):
        assert word not in text, word


def test_a_negative_gap_is_reported_as_its_number(tmp_path):
    """A student whose FP sits 0.02 below the teacher's loses less (DiD > 0) but is worse
    quantized (gap = did - 0.02 < 0): both intervals are printed as they are."""
    out, _ = _run(tmp_path, _dirs(tmp_path, student_fp=0.78))
    prim = _section((out / "summary.txt").read_text(), "METHOD D5 headline quantities")
    v = np.array(list(DID.values()))
    assert f"DiD {T_LABEL} {_interval(v)}" in prim
    assert f"GAP {T_LABEL} {_interval(v - 0.02)}" in prim


def test_the_rho_interval_is_a_t_interval_over_replicates(tmp_path):
    out, agg = _run(tmp_path, _dirs(tmp_path))
    v = 0.1 + np.array(list(DID.values()))
    r = agg[(agg.metric == "rho_diff_at_10") & (agg.config == "w4a4")].iloc[0]
    assert (r["mean"], r["sd"]) == pytest.approx((v.mean(), v.std(ddof=1)))
    rho = _section((out / "summary.txt").read_text(), "METHOD D7 headline geometry quantity")
    assert f"rho@10 diff {T_LABEL} {_interval(v)}" in rho
    assert "r1  rho@10 student - teacher +0.1100" in rho


def test_a_rho_interval_below_zero_is_printed_without_a_call(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path, rho_gap=-0.2))
    rho = _section((out / "summary.txt").read_text(), "METHOD D7 headline geometry quantity")
    v = -0.2 + np.array(list(DID.values()))
    assert f"rho@10 diff {T_LABEL} {_interval(v)}" in rho
    for word in VERDICT_WORDS:
        assert word not in rho, word


def _row_mean(agg, metric, config="w4a4"):
    return float(agg[(agg.metric == metric) & (agg.config == config)].iloc[0]["mean"])


def test_the_planned_number_of_replicates_is_not_provisional(tmp_path):
    assert seeds_report.PLANNED_REPLICATES == 3                # METHOD D5, 2026-11-09
    out, _ = _run(tmp_path, _dirs(tmp_path, dict(list(DID.items())[:3])))
    text = (out / "summary.txt").read_text()
    assert "PROVISIONAL" not in text


def test_fewer_than_the_planned_replicates_is_provisional(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path, dict(list(DID.items())[:2])))
    text = (out / "summary.txt").read_text()
    assert "-- PROVISIONAL, 2 of 3 replicates" in text


def test_the_secondary_cell_is_w3a4_and_carries_no_decision_rule(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path))
    sec = _section((out / "summary.txt").read_text(), "D3b secondary cell w3a4")
    assert "r1  DiD +0.0100" in sec and "GAP" in sec and T_LABEL in sec
    assert "REPLICATED" not in sec and "lower bound" not in sec


def test_no_estimate_without_a_val_fit_row(tmp_path):
    """The headline quantities are defined on the val-fit test AUROC (METHOD D4). A
    replicate whose endpoints.csv has no row at w3a4 says so, and nothing fills it."""
    dirs = _dirs(tmp_path, ends=("w8a8", "w4a4"))
    out, agg = _run(tmp_path, dirs)
    sec = _section((out / "summary.txt").read_text(), "D3b secondary cell w3a4")
    assert "no estimate in report/endpoints.csv" in sec and "r1  DiD" not in sec
    assert set(agg[agg.metric == "did"].config) == {"w8a8", "w4a4"}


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


def test_the_same_directory_twice_is_refused(tmp_path):
    """Keyed by replicate, split_ids cannot see a directory passed twice; it would count
    once in some arms and twice in others, with a false s.d. of 0."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    with pytest.raises(SystemExit, match="more than once"):
        _run(tmp_path, dirs + [dirs[0]])


def test_all_figures_are_written(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path))
    for f in ("fig_auroc", "fig_signal_retained", "fig_drop", "fig_rho10", "fig_rho10_own",
              "fig_rho_k", "fig_pc_auroc_k", "fig_pc_signal_retained_k",
              "fig_marginals_shift", "fig_marginals_sd_ratio"):
        assert (out / f"{f}.png").exists(), f
    assert not (out / "fig_retention_k.png").exists()          # the chance-floor version


def test_a_single_run_draws_without_spread(tmp_path):
    out, agg = _run(tmp_path, _dirs(tmp_path, {"r1": 0.01}))
    assert agg.sd.isna().all()
    assert (out / "fig_rho_k.png").exists()
    text = (out / "summary.txt").read_text()
    assert "REPLICATED" not in text
    assert "no interval (fewer than 2 replicates)" in _section(
        text, "METHOD D7 headline geometry quantity")


def test_replicate_name():
    assert seeds_report.replicate_name("runs/pillar0_seeds/r2/grid") == "r2"
    assert seeds_report.replicate_name("runs/pillar0_seeds/r2/grid/") == "r2"
    assert seeds_report.replicate_name("runs/other/report_x") == "report_x"


def _with_features(d, seed, hot=(3, 1, 5)):
    """Overwrite a replicate's features.npz with real cells; variance planted in `hot`."""
    rng = np.random.default_rng(seed)
    payload, cells = {"split_id": np.array(f"sid{seed}"),
                      "feature_set": np.array("holdout")}, []
    for m in ("teacher", STUDENT):
        for c in CONFIGS:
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
    for c in ("w8a8", "w4a4", "w3a4", "w3a3"):
        assert (out / f"fig_marginals_density_{c}.png").exists()
    assert (out / f"fig_marginals_density_consistency_{STUDENT}.png").exists()
    text = (out / "summary.txt").read_text()
    assert "[3, 1, 5]" in text and "identical as a set" in text


def test_signal_retained_is_each_replicates_own_against_its_floor_nets(tmp_path):
    """METHOD D6: read from each replicate's signal_retained.csv (val-fit test AUROC, its own
    floor nets). Fixture floor r_i = 0.65 + 0.01 i, teacher fp 0.80: teacher w4a4 (0.788)
    retains 100 * (0.138 - 0.01 i) / (0.15 - 0.01 i)."""
    out, agg = _run(tmp_path, _dirs(tmp_path))
    sr = agg[agg.metric == "signal_retained"].set_index(["model", "config"])
    i = np.arange(1, len(DID) + 1)
    v = 100 * (0.138 - 0.01 * i) / (0.15 - 0.01 * i)
    assert sr.loc[("teacher", "w4a4"), "mean"] == pytest.approx(v.mean())
    assert sr.loc[("teacher", "w4a4"), "sd"] == pytest.approx(v.std(ddof=1))
    assert sr.loc[("teacher", "fp"), "mean"] == pytest.approx(100.0)
    pc = agg[agg.metric == "pc_signal_retained"]
    assert pc["mean"].iloc[0] == pytest.approx(100 * (0.9 + np.mean(list(DID.values()))))
    assert 1152 in set(pc.k)                                   # kept in the table
    text = (out / "summary.txt").read_text()
    floor = _section(text, "random-init floor (METHOD D6, per replicate)")
    for i, rep in enumerate(DID, start=1):
        assert (f"{rep}: {0.65 + 0.01 * i:.4f} (val_fit), floor nets rand_s0, rand_s1, "
                f"rand_s2") in floor
    assert "PROVISIONAL" not in floor and "chance" not in text


def test_a_replicate_without_floor_nets_is_refused(tmp_path):
    """The floor is part of the standard chain (METHOD D6): no pilot or chance fallback."""
    dirs = _dirs(tmp_path, {"r1": 0.01})
    dirs += _dirs(tmp_path, {"r2": 0.02}, floor_models=[])
    with pytest.raises(SystemExit, match="without floor nets"):
        _run(tmp_path, dirs)


@pytest.mark.parametrize("estimator", ["auc_nested", "auc"])
def test_signal_retained_on_a_retired_estimator_is_refused(tmp_path, estimator):
    """(h) The old analyze wrote signal retained on nested AUROC, or on swept AUROC as a
    fallback; either is another estimator and is refused, by replicate."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    f = Path(dirs[1]) / "report" / "signal_retained.csv"
    pd.read_csv(f).assign(estimator=estimator).to_csv(f, index=False)
    with pytest.raises(SystemExit, match=rf"retired estimator: r2: .*\['{estimator}'\]"):
        _run(tmp_path, dirs)


def test_captions_and_titles_take_the_condition_count_from_the_replicates(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path, conditions=("a", "b", "c")))
    text = (out / "summary.txt").read_text()
    assert "Probe AUROC, 3 conditions, fit on val, scored on test" in text
    assert "15 primary" not in text


def test_log_axis_is_still_available(tmp_path):
    out, _ = _run(tmp_path, _dirs(tmp_path), "--pca-xscale", "log")
    assert (out / "fig_rho_k.png").exists()


@pytest.fixture
def drawn(monkeypatch):
    """Every series_lines call, by file name, without rendering."""
    from rsqr_eval import figures
    seen = {}
    monkeypatch.setattr(figures, "series_lines",
                        lambda pivot, **kw: seen.__setitem__(os.path.basename(kw["path"]),
                                                             kw))
    return seen


def test_the_auroc_figure_draws_the_floor_and_annotates_the_endpoint_cells(
        tmp_path, drawn):
    """The AUROC figure and signal retained are on the same (val-fit) estimator, so the
    floor line is drawn, from the replicates' own floor nets."""
    _run(tmp_path, _dirs(tmp_path))
    floors = 0.65 + 0.01 * np.arange(1, len(DID) + 1)
    assert drawn["fig_auroc.png"]["hline"] == pytest.approx(floors.mean())
    assert drawn["fig_signal_retained.png"]["annotate"] == ("w4a4", "w3a4")
    assert "official val" in drawn["fig_auroc.png"]["caption"]
    for f in ("fig_auroc.png", "fig_signal_retained.png", "fig_drop.png"):
        assert "nested" not in drawn[f]["caption"] and "SWEPT" not in drawn[f]["caption"]


@pytest.mark.parametrize("estimators", [("nested", "swept"), ("nested",), ("swept",)])
def test_endpoints_of_a_retired_estimator_are_refused(tmp_path, estimators):
    """(h) A replicate analysed by the old analyze (nested and swept C, cross-validated
    inside the holdout) is refused with its name, not averaged in or silently dropped."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02, "r3": 0.03})
    frames = []
    for est in estimators:
        _endpoints(dirs[2], 0.03, 0.795, END_CONFIGS, estimator=est)
        frames.append(pd.read_csv(Path(dirs[2]) / "report" / "endpoints.csv"))
    pd.concat(frames).to_csv(Path(dirs[2]) / "report" / "endpoints.csv", index=False)
    with pytest.raises(SystemExit, match=r"retired estimator: r3: .*endpoints.csv"):
        _run(tmp_path, dirs)
    assert not (tmp_path / "report" / "summary.txt").exists()


def test_a_mixed_endpoints_file_is_refused(tmp_path):
    """(h) val_fit rows beside old ones are no better: the file is not one analysis."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    f = Path(dirs[0]) / "report" / "endpoints.csv"
    e = pd.read_csv(f)
    pd.concat([e, e.assign(estimator="swept")]).to_csv(f, index=False)
    with pytest.raises(SystemExit, match=r"r1: .*\['swept'\]"):
        _run(tmp_path, dirs)


def test_an_old_summary_by_cell_is_refused(tmp_path):
    """(h) The old summary_by_cell carried the nested condition means and a per-repeat sd."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    f = Path(dirs[1]) / "report" / "summary_by_cell.csv"
    pd.read_csv(f).assign(auc_nested=0.8, auc_sd=0.002).to_csv(f, index=False)
    with pytest.raises(SystemExit, match=r"r2: .*summary_by_cell.csv carries"):
        _run(tmp_path, dirs)


def test_an_endpoints_file_without_an_estimator_column_is_refused(tmp_path):
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    f = Path(dirs[1]) / "report" / "endpoints.csv"
    pd.read_csv(f).drop(columns="estimator").to_csv(f, index=False)
    with pytest.raises(SystemExit, match="no estimator column"):
        _run(tmp_path, dirs)


def test_a_replicate_without_conditions_json_is_refused(tmp_path):
    """Without it neither its condition set nor its floor nets can be checked."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    os.remove(os.path.join(dirs[1], "report", "conditions.json"))
    with pytest.raises(SystemExit, match="no .*conditions.json"):
        _run(tmp_path, dirs)


def test_a_student_absent_from_the_replicates_is_refused(tmp_path):
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    with pytest.raises(SystemExit, match="check --teacher / --student"):
        seeds_report.main(["--replicates", *dirs, "--student", "s_typo",
                           "--out", str(tmp_path / "out")])


def test_a_repeated_endpoints_row_is_refused_by_name(tmp_path):
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    f = Path(dirs[1]) / "report" / "endpoints.csv"
    e = pd.read_csv(f)
    pd.concat([e, e.iloc[:1]]).to_csv(f, index=False)
    with pytest.raises(SystemExit, match=r"repeats rows in replicate\(s\) \['r2'\]"):
        _run(tmp_path, dirs)


def test_an_unstamped_features_file_is_refused(tmp_path):
    """METHOD H: the replicate check reads features.npz through open_features."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    np.savez(os.path.join(dirs[1], "features.npz"), split_id=np.array("sid_r2"))
    with pytest.raises(SystemExit, match="no feature_set stamp"):
        _run(tmp_path, dirs)


@pytest.mark.parametrize("payload, match", [
    ({"split_id": "sid_r2"}, "no feature_set stamp"),
    ({"feature_set": "holdout"}, "no split_id stamp"),
    ({"split_id": "sid_r2", "feature_set": "fit"}, "cross-validates")])
def test_the_replicate_check_alone_refuses_a_bad_features_file(tmp_path, payload, match):
    """With --no-densities the replicate check is the only reader of features.npz."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    np.savez(os.path.join(dirs[1], "features.npz"),
             **{k: np.array(v) for k, v in payload.items()})
    with pytest.raises(SystemExit, match=match):
        _run(tmp_path, dirs, "--no-densities")


def test_a_replicate_without_features_npz_is_refused(tmp_path):
    """Its split_id is what makes it a distinct replicate (METHOD H)."""
    dirs = _dirs(tmp_path, {"r1": 0.01, "r2": 0.02})
    os.remove(os.path.join(dirs[1], "features.npz"))
    with pytest.raises(SystemExit, match="no features.npz"):
        _run(tmp_path, dirs, "--no-densities")


def test_pca_probes_without_the_val_fit_stamp_are_refused(tmp_path):
    """probe_rank_grid_mean.csv from before 2026-11-11 (C by CV inside the holdout) carries
    no estimator stamp; averaging it into the D7 arm would mix estimators (review of the
    probe unit)."""
    dirs = [_replicate(tmp_path, f"r{i}", v) for i, v in ((1, 0.01), (2, 0.02), (3, 0.03))]
    p = Path(dirs[1]) / "report/probe_rank_grid/probe_rank_grid_mean.csv"
    pd.read_csv(p).drop(columns="estimator").to_csv(p, index=False)
    with pytest.raises(SystemExit, match="probe_rank_grid_mean.csv has no estimator"):
        _run(tmp_path, dirs)

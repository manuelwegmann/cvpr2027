"""Analysis-stage guards: merging feature files, config coverage, and the DiD arithmetic.

The bugs these cover are all of one shape — an analysis that produces a plausible table
while quietly dropping or averaging the wrong thing. A crash is cheap; a report that is
wrong and looks right is what costs a paper.
"""

import argparse
import json
import os
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _analysis, analyze, stats
from rsqr_eval.labels import resolve_conditions

CONDS = ["atelectasis", "pleural_effusion"]


def _write_features(path, models_configs, *, n=120, d=8, seed=0, shift=0.0, floors=(),
                    feature_set="holdout", split_id="test_split", label_names=CONDS):
    """A minimal stage-2 features file: `models_configs` is {model: [config, ...]};
    `floors` are stamped as `floor_models`, as extract does for random-init nets.
    `feature_set="val"` writes the official-val side of the same grid (other scans, other
    rows, the same split_id), which analyze fits its probes on (METHOD D4)."""
    rng = np.random.default_rng(seed)
    y = np.array([1, 0] * (n // 2), dtype=np.float32)
    labels = np.stack([y, y[::-1]], axis=1)
    side = "" if feature_set == "holdout" else f"{feature_set}|"
    payload = {"names": np.array([f"{side}scan{i}" for i in range(n)]),
               "labels": labels, "label_names": np.array(label_names)}
    cells = []
    for model, configs in models_configs.items():
        for cfg in configs:
            scheme = "fp" if cfg == "fp" else "ptq_best"
            key = f"feat_{model}__{cfg}" + ("" if cfg == "fp" else f"__{scheme}")
            # Teacher features are a deterministic function of the model+config (and the
            # side) alone, so two files agree exactly unless `shift` deliberately breaks
            # them. crc32, not hash(): Python salts string hashes per process, so hash()
            # redrew the data on every run.
            g = np.random.default_rng(zlib.crc32(f"{side}{model}|{cfg}".encode()))
            payload[key] = (g.normal(size=(n, d)).astype(np.float32)
                            + y[:, None] * 0.8 + shift)
            cells.append(f"{model}|{cfg}|{scheme}|{key}")
    payload["cells"] = np.array(cells)
    payload["models"] = np.array(list(models_configs))
    payload["configs"] = np.array(sorted({c for v in models_configs.values() for c in v}))
    payload["schemes"] = np.array(["fp", "ptq_best"])
    payload["floor_models"] = np.array(list(floors), dtype=str)
    payload["feature_set"], payload["split_id"] = np.array(feature_set), np.array(split_id)
    np.savez_compressed(path, **payload)
    return path


def _write_pair(tmp_path, stem, models_configs, **kw):
    """The test file and its val twin (same grid, same split_id): `(test, val)` paths."""
    t = _write_features(tmp_path / f"{stem}.npz", models_configs, **kw)
    v = _write_features(tmp_path / f"{stem}_val.npz", models_configs,
                        **dict(kw, feature_set="val"))
    return t, v


def _run(tmp_path, pairs, *extra, out="rep"):
    """`_analysis.run` on `pairs` [(test, val), ...] with the small-fixture settings."""
    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    argv = []
    for t, v in pairs:
        argv += ["--features", str(t), "--fit-features", str(v)]
    args = ap.parse_args(argv + ["--out", str(tmp_path / out), "--conditions",
                                 ",".join(CONDS), "--repeats", "1", "--folds", "3",
                                 "--n-jobs", "1", *extra])
    _analysis.run(args, stage="analyze", config_order=analyze.CONFIG_ORDER, label="t",
                  caption_ptq="test")
    return tmp_path / out


# ── the condition list (METHOD A5) ─────────────────────────────────────────

def test_the_admitted_list_is_read_from_its_file_and_overrides_still_parse(tmp_path):
    f = tmp_path / "conditions.json"
    f.write_text(json.dumps({"admitted": ["b", "a"], "min_pos": 50, "min_neg": 50}))
    assert resolve_conditions(str(f)) == ["b", "a"]
    assert resolve_conditions("a, b ,c") == ["a", "b", "c"]
    with pytest.raises(SystemExit, match="no condition file"):
        resolve_conditions(str(tmp_path / "absent.json"))


def test_figure_one_defaults_to_the_full_condition_list():
    """No --figure-conditions means the --conditions list itself (None), so figure 1 is
    drawn once rather than twice over the same conditions."""
    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    with pytest.raises(SystemExit):                  # no default list (METHOD A5)
        ap.parse_args(["--features", "f.npz", "--fit-features", "v.npz", "--out", "o"])
    args = ap.parse_args(["--features", "f.npz", "--fit-features", "v.npz", "--out", "o",
                          "--conditions", "c.json"])
    assert args.conditions == "c.json" and args.figure_conditions is None
    assert args.stats is True and args.secondary_config == "w3a4"
    # METHOD D4 (2026-11-11): 5 x 5 CV inside val; the nested/swept knobs are gone.
    assert (args.folds, args.repeats, args.seed) == (5, 5, 0)
    assert args.fit_features == ["v.npz"]
    for gone in ("signal_threshold", "min_per_class", "inner_folds", "nested_configs"):
        assert not hasattr(args, gone), gone


def test_the_val_features_are_required():
    """METHOD D4: every Pillar-0 probe is fit on val, so there is no run without them."""
    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    with pytest.raises(SystemExit):
        ap.parse_args(["--features", "f.npz", "--out", "o", "--conditions", "c.json"])


def test_a_retired_figure_set_name_exits_before_probing(tmp_path):
    """An old command still passing `protocol8` must stop, not quietly draw figure 1 over
    a different set: the name now parses as one unknown condition, which matches nothing."""
    pair = _write_pair(tmp_path, "f", {"teacher": GRID, "s": GRID})
    with pytest.raises(SystemExit, match="disjoint"):
        _run(tmp_path, [pair], "--figure-conditions", "protocol8")
    assert not (tmp_path / "rep" / "probe_results.csv").exists()


# ── merging feature files ──────────────────────────────────────────────────

GRID = ["fp", "w8a8", "w4a4", "w3a4", "w3a3"]           # within the METHOD D3 grid


def test_two_files_merge_with_the_teacher_kept_once(tmp_path):
    a = _write_features(tmp_path / "a.npz", {"teacher": GRID, "s_a": GRID})
    b = _write_features(tmp_path / "b.npz", {"teacher": GRID, "s_b": GRID})
    merged = _analysis.load_features([str(a), str(b)], "teacher")
    cells = [c.split("|")[0] for c in merged["cells"]]
    assert cells.count("teacher") == len(GRID)
    assert set(cells) == {"teacher", "s_a", "s_b"}


def test_merge_refuses_when_the_teachers_disagree(tmp_path):
    """The whole point of the merge is that both files describe ONE teacher."""
    a = _write_features(tmp_path / "a.npz", {"teacher": GRID, "s_a": GRID})
    b = _write_features(tmp_path / "b.npz", {"teacher": GRID, "s_b": GRID},
                        shift=1e-4)
    with pytest.raises(SystemExit, match="differs between"):
        _analysis.load_features([str(a), str(b)], "teacher")


def test_merge_refuses_when_the_scans_disagree(tmp_path):
    a = _write_features(tmp_path / "a.npz", {"teacher": GRID, "s_a": GRID}, n=120)
    b = _write_features(tmp_path / "b.npz", {"teacher": GRID, "s_b": GRID}, n=60)
    with pytest.raises(SystemExit, match="do not describe the same scans"):
        _analysis.load_features([str(a), str(b)], "teacher")


# ── config coverage: the silent-collapse regression ────────────────────────

def test_an_unknown_config_aborts_instead_of_being_dropped(tmp_path):
    """A config the entry point does not order must be a hard error, not a missing column.

    The order is also the column filter, so a weight-only config routed through `analyze`
    once kept a lone `fp` column and exited 0."""
    assert "w4afp" not in analyze.CONFIG_ORDER
    f, v = _write_pair(tmp_path, "f", {"teacher": ["fp", "w4afp"], "s": ["fp", "w4afp"]})
    out = subprocess.run(
        [sys.executable, "-m", "rsqr_eval.analyze", "--features", str(f),
         "--fit-features", str(v),
         "--out", str(tmp_path / "rep"), "--conditions", ",".join(CONDS),
         "--figure-conditions", CONDS[0], "--repeats", "1", "--folds", "3",
         "--n-jobs", "1"],
        capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode != 0
    assert "CONFIG_ORDER" in out.stdout + out.stderr


# ── the arithmetic ─────────────────────────────────────────────────────────

def test_did_is_each_model_against_its_own_fp():
    df = pd.DataFrame([
        # teacher loses 0.10 at w4a4; student loses 0.04 -> DiD = +0.06
        dict(condition="c1", model="teacher", config="fp", auc=0.80),
        dict(condition="c1", model="teacher", config="w4a4", auc=0.70),
        dict(condition="c1", model="s", config="fp", auc=0.60),
        dict(condition="c1", model="s", config="w4a4", auc=0.56),
    ])
    did = _analysis.did_table(df, ["c1"], "teacher", ["fp", "w4a4"], ["teacher", "s"])
    assert did.loc["s", "w4a4"] == pytest.approx(0.06)
    assert "fp" not in did.columns          # fp is the baseline, never a bar
    assert "teacher" not in did.index       # the teacher IS the zero line


def test_did_per_condition_is_teacher_drop_minus_student_drop():
    """The printed endpoint goes through did_per_condition, not did_table, so it gets its
    own hand-computed check: the summary test derives its expected value from this same
    function and cannot see a sign error in it."""
    df = pd.DataFrame([
        # c1: teacher loses 0.10, student 0.04 -> +0.06; c2 has no student row -> dropped
        dict(condition="c1", model="teacher", config="fp", auc=0.80),
        dict(condition="c1", model="teacher", config="w4a4", auc=0.70),
        dict(condition="c1", model="s", config="fp", auc=0.60),
        dict(condition="c1", model="s", config="w4a4", auc=0.56),
        dict(condition="c2", model="teacher", config="fp", auc=0.90),
        dict(condition="c2", model="teacher", config="w4a4", auc=0.50),
    ])
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc")
    d = _analysis.did_per_condition(wide, ["c1", "c2"], "teacher", "s", "w4a4")
    assert d.tolist() == pytest.approx([0.06])


def test_did_averages_after_differencing_not_before():
    """Conditions differ wildly in label count and base rate, so a difference of two
    condition-averages would weight them by nothing meaningful."""
    df = pd.DataFrame([
        dict(condition="c1", model="teacher", config="fp", auc=0.90),
        dict(condition="c1", model="teacher", config="w4a4", auc=0.70),
        dict(condition="c1", model="s", config="fp", auc=0.90),
        dict(condition="c1", model="s", config="w4a4", auc=0.90),
        dict(condition="c2", model="teacher", config="fp", auc=0.60),
        dict(condition="c2", model="teacher", config="w4a4", auc=0.60),
        dict(condition="c2", model="s", config="fp", auc=0.60),
        dict(condition="c2", model="s", config="w4a4", auc=0.50),
    ])
    did = _analysis.did_table(df, ["c1", "c2"], "teacher", ["fp", "w4a4"], ["teacher", "s"])
    assert did.loc["s", "w4a4"] == pytest.approx((0.20 + -0.10) / 2)


# ── fidelity ───────────────────────────────────────────────────────────────

def _agreement(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_fidelity_merges_every_agreement_file(tmp_path):
    """One CSV per extract job; reading only the first drops all but one student."""
    common = dict(config="fp", scheme="fp", cos_centred_teacher_fp=1.0)
    a = _agreement(tmp_path / "a.csv", [
        {**common, "model": "teacher"},
        dict(model="s_a", config="fp", scheme="fp", cos_centred_teacher_fp=0.97)])
    b = _agreement(tmp_path / "b.csv", [
        {**common, "model": "teacher"},
        dict(model="s_b", config="fp", scheme="fp", cos_centred_teacher_fp=0.99)])
    fid = _analysis.fidelity_table([a, b], ["fp"], ["teacher", "s_a", "s_b"], "ptq_best")
    assert list(fid.index) == ["teacher", "s_a", "s_b"]
    assert fid.loc["s_b", "fp"] == pytest.approx(0.99)


def test_fidelity_refuses_disagreeing_shared_rows(tmp_path):
    a = _agreement(tmp_path / "a.csv", [
        dict(model="teacher", config="fp", scheme="fp", cos_centred_teacher_fp=1.0)])
    b = _agreement(tmp_path / "b.csv", [
        dict(model="teacher", config="fp", scheme="fp", cos_centred_teacher_fp=0.9)])
    with pytest.raises(SystemExit, match="disagree"):
        _analysis.fidelity_table([a, b], ["fp"], ["teacher"], "ptq_best")


def test_fidelity_survives_a_missing_agreement_file(tmp_path):
    """The fidelity figure comes from extract, not from probing — a missing file must
    degrade the report, never kill a run that has already paid for the probes."""
    assert _analysis.fidelity_table([str(tmp_path / "nope.csv")], ["fp"], ["t"],
                                    "ptq_best").empty


# ── end to end ─────────────────────────────────────────────────────────────

def test_a_merged_run_produces_all_three_figures(tmp_path):
    a = _write_pair(tmp_path, "a", {"teacher": GRID, "s_a": GRID})
    b = _write_pair(tmp_path, "b", {"teacher": GRID, "s_b": GRID})
    _agreement(tmp_path / "agreement.csv",
               [dict(model=m, config=c, scheme="fp" if c == "fp" else "ptq_best",
                     cos_centred_teacher_fp=1.0 if m == "teacher" else 0.9)
                for m in ("teacher", "s_a", "s_b") for c in GRID])
    _run(tmp_path, [a, b], "--agreement", str(tmp_path / "agreement.csv"),
         "--figure-conditions", CONDS[0], "--stats")

    for f in ("fig1_auroc.png", "fig2_did.png", "fig3_fidelity.png",
              "summary_by_cell.csv", "summary.txt", "test_scores.npz"):
        assert (tmp_path / "rep" / f).exists(), f
    assert not (tmp_path / "rep" / "oof_scores.npz").exists()

    # summary_by_cell.csv replaced six separate (model x config) matrices; each of them
    # must still be one pivot away, or the consolidation lost information. No per-repeat
    # spread exists any more (one fit, one score per cell), and no nested column.
    tidy = pd.read_csv(tmp_path / "rep" / "summary_by_cell.csv")
    assert set(tidy.columns) >= {"model", "config", "auc", "auc_primary",
                                 "drop_from_own_fp", "did", "fidelity_cos"}, tidy.columns
    assert not set(tidy.columns) & {"auc_sd", "auc_nested"}, tidy.columns
    assert not tidy[["model", "config"]].duplicated().any()
    assert tidy.groupby("model").did.apply(lambda s: s.notna().any()).any()
    summary = (tmp_path / "rep" / "summary.txt").read_text()
    assert "difference-in-differences at w4a4" in summary


def _stats_run(tmp_path, *extra):
    grid = ["fp", "w8a8", "w4a4", "w3a4", "w3a3"]
    pair = _write_pair(tmp_path, "f", {"teacher": grid, "s_a": grid})
    _agreement(tmp_path / "agreement.csv",
               [dict(model=m, config=c, scheme="fp" if c == "fp" else "ptq_best",
                     cos_centred_teacher_fp=1.0) for m in ("teacher", "s_a") for c in grid])
    _run(tmp_path, [pair], "--agreement", str(tmp_path / "agreement.csv"),
         "--figure-conditions", CONDS[0], "--schemes", "ptq_best", "--repeats", "2",
         "--stats", *extra)
    return (pd.read_csv(tmp_path / "rep" / "probe_results.csv"),
            (tmp_path / "rep" / "summary.txt").read_text())


VAL_FIT = "test AUROC of the val-fit probe"


def test_one_estimator_covers_every_config(tmp_path):
    """D4/D5 (2026-11-11): the val-fit probe's test AUROC is the only estimator and absolute
    AUROC is reported for every (model, cell), so every cell carries it, and both endpoints
    are printed once for every quantized config, labelled primary / secondary /
    descriptive. Nothing nested or swept survives, and no per-repeat spread."""
    df, summary = _stats_run(tmp_path)
    assert df.auc.notna().all() and df.best_C.notna().all() and df.cv_auc.notna().all()
    assert not [c for c in df.columns
                if c.startswith(("auc_nested", "auc_C")) or c == "auc_sd"], df.columns
    for cfg in ("w8a8", "w4a4", "w3a4", "w3a3"):
        for title in ("difference-in-differences", "quantized gap (student - teacher)"):
            assert summary.count(f"{title} at {cfg}, ptq_best, {VAL_FIT}") == 1
    assert f"{VAL_FIT} (2 primary conditions) [primary]" in summary
    assert f"{VAL_FIT} (2 primary conditions) [secondary]" in summary
    assert "[descriptive]" in summary
    for gone in ("nested", "swept", "optimism", "partition noise", "sd across repeats"):
        assert gone not in summary, gone
    # the figure-1 subset (--figure-conditions) never gets an endpoint
    assert not [l for l in summary.splitlines()
                if "difference-in-differences" in l and "figure conditions" in l]


def test_probe_results_carry_the_val_and_test_counts_and_the_val_curve(tmp_path):
    """probe_results.csv: `auc` on test, `best_C`, `cv_auc` = the val curve at best_C,
    `cv_auc_C<k>` the val curve, and the label counts of each side."""
    from rsqr_eval import probing
    df, _ = _stats_run(tmp_path)
    curve = [f"cv_auc_C{c:g}" for c in probing.C_GRID]
    assert set(curve) <= set(df.columns)
    for _, r in df.iterrows():
        assert r.cv_auc == pytest.approx(r[f"cv_auc_C{r.best_C:g}"])
        assert r.cv_auc == pytest.approx(max(r[c] for c in curve))
    # 120 scans per side, the two fixture conditions alternate 1/0
    assert set(df.n_pos) == set(df.n_neg) == {60}
    assert set(df.n_pos_val) == set(df.n_neg_val) == {60}


def test_dids_are_computed_from_the_auc_column(tmp_path):
    df, summary = _stats_run(tmp_path)
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc")
    d = _analysis.did_per_condition(wide, CONDS, "teacher", "s_a", "w4a4")
    assert len(d) == len(CONDS)                     # endpoint always included
    # Compared as numbers, not as 4-decimal strings: AUROC on this fixture is a multiple of
    # 1/3600, so the DiD can sit exactly on a rounding tie, and read_csv is not round-trip
    # exact (1 ULP), so the summary and the CSV could round a tie apart.
    section = summary.split(f"difference-in-differences at w4a4, ptq_best, {VAL_FIT}")[1]
    section = section.split("===")[1]
    line = next(l for l in section.splitlines() if l.split()[:1] == ["s_a"])
    printed = float(line.split("DiD=")[1].split()[0])
    assert abs(printed - d.mean()) <= 0.5e-4 + 1e-12


# ── a dead cell must not take down the summary for the healthy ones ───────────
#
# A Merlin w3a4 cell once overflowed (4.6M NaN over 2496 of 2500 rows). LAPACK answers a
# non-finite matrix with LinAlgError rather than NaN, so `agreement_table` used to raise
# *after* E3 had written features.npz — losing the summary for 67 healthy cells, and 16 h
# of GPU with it, over one dead cell.

def _payload_with_one_dead_cell(n=64, d=16):
    rng = np.random.default_rng(0)
    fp = rng.normal(size=(n, d))
    payload = {
        "feat_teacher__fp": fp,
        "feat_teacher__w8a8__ptq_best": fp + 0.01 * rng.normal(size=(n, d)),
        "feat_teacher__w3a4__ptq_best": fp.copy(),
        "feat_s_rand__fp": fp + 0.05 * rng.normal(size=(n, d)),
    }
    dead = payload["feat_teacher__w3a4__ptq_best"]
    dead[: n - 2] = np.nan          # most rows dead, a couple survive
    dead[0, 0] = np.inf
    cells = [("teacher", "fp", "fp", "feat_teacher__fp"),
             ("teacher", "w8a8", "ptq_best", "feat_teacher__w8a8__ptq_best"),
             ("teacher", "w3a4", "ptq_best", "feat_teacher__w3a4__ptq_best"),
             ("s_rand", "fp", "fp", "feat_s_rand__fp")]
    return payload, cells


def test_agreement_table_survives_a_non_finite_cell(capsys):
    from rsqr_eval.extract import agreement_table

    payload, cells = _payload_with_one_dead_cell()
    df = agreement_table(payload, cells)

    assert len(df) == len(cells), "a dead cell must still get a row, not vanish"
    dead = df[df.config == "w3a4"].iloc[0]
    assert np.isnan(dead.effective_rank) and np.isnan(dead.spread)
    assert dead.n_nonfinite_rows == 62

    healthy = df[df.config != "w3a4"]
    assert healthy.effective_rank.notna().all(), "healthy cells must be unaffected"
    assert (healthy.n_nonfinite_rows == 0).all()
    assert "w3a4" in capsys.readouterr().out, "the dead cell must be named, not swallowed"


def test_agreement_table_is_unchanged_when_every_cell_is_finite():
    """The guard must be inert on healthy input — it runs on every completed extract."""
    from rsqr_eval.extract import agreement_table

    payload, cells = _payload_with_one_dead_cell()
    payload["feat_teacher__w3a4__ptq_best"] = payload["feat_teacher__fp"] * 0.9
    df = agreement_table(payload, cells)
    assert df.effective_rank.notna().all()
    assert (df.n_nonfinite_rows == 0).all()


def test_agreement_table_reports_each_cells_effective_rank():
    from rsqr_eval.extract import agreement_table, effective_rank

    payload, cells = _payload_with_one_dead_cell()
    payload["feat_teacher__w3a4__ptq_best"] = payload["feat_teacher__fp"] * 0.9
    df = agreement_table(payload, cells)
    want = [effective_rank(payload[key].astype(np.float64)) for *_, key in cells]
    assert df.effective_rank.tolist() == pytest.approx(want, rel=1e-12)


# ── D5 second endpoint, endpoints.csv, D6 floor nets, removed selection ──────

def test_the_quantized_gap_is_student_minus_teacher_at_the_cell():
    """D5's second endpoint: is the quantized student better in absolute terms? Each
    model's fp plays no part, unlike the DiD."""
    df = pd.DataFrame([
        dict(condition="c1", model="teacher", config="fp", auc=0.80),
        dict(condition="c1", model="teacher", config="w4a4", auc=0.70),
        dict(condition="c1", model="s", config="fp", auc=0.60),
        dict(condition="c1", model="s", config="w4a4", auc=0.56),
        dict(condition="c2", model="teacher", config="fp", auc=0.90),
        dict(condition="c2", model="teacher", config="w4a4", auc=0.50),
    ])
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc")
    g = _analysis.gap_per_condition(wide, ["c1", "c2"], "teacher", "s", "w4a4")
    assert g.tolist() == pytest.approx([-0.14])


def test_endpoints_csv_carries_both_endpoints_with_their_roles(tmp_path):
    df, summary = _stats_run(tmp_path)
    ep = pd.read_csv(tmp_path / "rep" / "endpoints.csv")
    assert set(ep.endpoint) == {"did", "gap"} and set(ep.estimator) == {"val_fit"}
    assert set(ep.student) == {"s_a"}
    assert ep.groupby("config").role.agg(set).to_dict() == {
        "w4a4": {"primary"}, "w3a4": {"secondary"}, "w8a8": {"descriptive"},
        "w3a3": {"descriptive"}}
    assert not ep.duplicated(["student", "config", "estimator", "endpoint"]).any()
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc")
    for endpoint, fn in (("did", _analysis.did_per_condition),
                         ("gap", _analysis.gap_per_condition)):
        row = ep[(ep.config == "w4a4") & (ep.endpoint == endpoint)].iloc[0]
        v = fn(wide, CONDS, "teacher", "s_a", "w4a4")
        mean, lo, hi = stats.bootstrap_mean_over_conditions(v)
        assert (row["mean"], row.ci_lo, row.ci_hi) == pytest.approx((v.mean(), lo, hi))
        assert row["n"] == len(CONDS) and row.ci_lo < row.ci_hi


def test_floor_nets_are_never_students_and_give_signal_retained(tmp_path):
    """D6: a stamped floor net is probed at fp, kept out of every student table and
    endpoint, and enters only as F in 100 * (A - F) / (T - F), a ratio of means."""
    grid = ["fp", "w8a8", "w4a4"]
    pair = _write_pair(tmp_path, "f",
                       {"teacher": grid, "s_a": grid, "rand_s0": ["fp"], "rand_s1": ["fp"]},
                       floors=("rand_s0", "rand_s1"))
    rep = _run(tmp_path, [pair])
    probes = pd.read_csv(rep / "probe_results.csv")
    assert set(probes[probes.model.str.startswith("rand")].config) == {"fp"}
    ep = pd.read_csv(rep / "endpoints.csv")
    assert set(ep.student) == {"s_a"}
    tidy = pd.read_csv(rep / "summary_by_cell.csv")
    assert not tidy.model.str.startswith("rand").any()

    sig = pd.read_csv(rep / "signal_retained.csv")
    assert set(sig.model) == {"teacher", "s_a"} and set(sig.estimator) == {"val_fit"}
    m = probes.groupby(["model", "config"]).auc.mean()
    floor = probes[probes.model.str.startswith("rand")].auc.mean()
    t_fp = m[("teacher", "fp")]
    for _, r in sig.iterrows():
        want = 100 * (m[(r.model, r.config)] - floor) / (t_fp - floor)
        assert r.signal_retained == pytest.approx(want)
    assert sig[(sig.model == "teacher") & (sig.config == "fp")].signal_retained.iloc[0] \
        == pytest.approx(100.0)
    assert "signal retained" in (rep / "summary.txt").read_text()


def test_conditions_auto_is_refused(tmp_path):
    f, v = _write_pair(tmp_path, "f", {"teacher": ["fp", "w4a4"]})
    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    args = ap.parse_args(["--features", str(f), "--fit-features", str(v),
                          "--out", str(tmp_path / "rep"), "--conditions", "auto"])
    with pytest.raises(SystemExit, match="label counts only"):
        _analysis.run(args, stage="analyze", config_order=analyze.CONFIG_ORDER, label="t",
                      caption_ptq="test")
    assert not (tmp_path / "rep" / "probe_results.csv").exists()


@pytest.mark.parametrize("subset", [False, True])
def test_figure_one_is_drawn_once_unless_a_subset_is_asked_for(tmp_path, subset):
    grid = ["fp", "w4a4"]
    pair = _write_pair(tmp_path, "f", {"teacher": grid, "s_a": grid})
    rep = _run(tmp_path, [pair], "--no-stats",
               *(["--figure-conditions", CONDS[0]] if subset else []))
    assert (rep / "fig1_auroc.png").exists()
    assert (rep / f"fig1_auroc_all{len(CONDS)}.png").exists() == subset
    assert ("figure conditions" in (rep / "summary.txt").read_text()) == subset


def test_the_agreement_table_has_no_raw_cosine_columns():
    """D8 / question 13: raw cosine saturates near 1 on features sharing a mean direction;
    only the centred one is reported."""
    from rsqr_eval.extract import agreement_table

    payload, cells = _payload_with_one_dead_cell()
    payload["feat_teacher__w3a4__ptq_best"] = payload["feat_teacher__fp"] * 0.9
    cols = set(agreement_table(payload, cells).columns)
    assert {"cos_centred_teacher_fp", "cos_centred_own_fp", "cka_teacher_fp"} <= cols
    assert not cols & {"cos_teacher_fp", "cos_own_fp"}


def test_a_floor_net_from_a_second_features_file_is_still_a_floor_net(tmp_path):
    """Floor nets can arrive in their own file; merged with the grid they keep the role."""
    grid = ["fp", "w4a4"]
    a = _write_pair(tmp_path, "a", {"teacher": grid, "s_a": grid})
    b = _write_pair(tmp_path, "b", {"teacher": grid, "rand_s0": ["fp"]}, floors=("rand_s0",))
    _run(tmp_path, [a, b])
    assert set(pd.read_csv(tmp_path / "rep" / "endpoints.csv").student) == {"s_a"}
    assert (tmp_path / "rep" / "signal_retained.csv").exists()


def test_the_secondary_cell_is_labelled_secondary(tmp_path):
    """D3b: w3a4 is the pre-registered secondary cell, so its endpoints carry that role."""
    grid = ["fp", "w8a8", "w4a4", "w3a4"]
    _run(tmp_path, [_write_pair(tmp_path, "f", {"teacher": grid, "s_a": grid})])
    ep = pd.read_csv(tmp_path / "rep" / "endpoints.csv")
    roles = ep.groupby("config").role.agg(set).to_dict()
    assert roles == {"w4a4": {"primary"}, "w3a4": {"secondary"}, "w8a8": {"descriptive"}}
    assert "[secondary]" in (tmp_path / "rep" / "summary.txt").read_text()


def test_outputs_carry_the_role_of_every_model(tmp_path):
    """The cross-replicate report reads roles from here instead of inferring them, and
    summary_by_cell carries the condition mean of the val-fit test AUROC per cell."""
    grid = ["fp", "w4a4"]
    pair = _write_pair(tmp_path, "f", {"teacher": grid, "s_a": grid, "rand_s0": ["fp"]},
                       floors=("rand_s0",))
    rep = _run(tmp_path, [pair])
    probes = pd.read_csv(rep / "probe_results.csv")
    assert probes.groupby("model").role.agg(set).to_dict() == {
        "teacher": {"teacher"}, "s_a": {"student"}, "rand_s0": {"floor"}}
    assert json.loads((rep / "conditions.json").read_text())["floor_models"] == ["rand_s0"]
    tidy = pd.read_csv(rep / "summary_by_cell.csv").set_index(["model", "config"])
    want = probes[probes.model != "rand_s0"].groupby(["model", "config"]).auc.mean()
    for key, v in want.items():
        assert tidy.loc[key, "auc_primary"] == pytest.approx(v)


def test_the_endpoint_stays_primary_when_it_is_also_the_secondary(tmp_path):
    df, summary = _stats_run(tmp_path, "--secondary-config", "w4a4")
    ep = pd.read_csv(tmp_path / "rep" / "endpoints.csv")
    assert set(ep[ep.config == "w4a4"].role) == {"primary"}
    assert summary.count(f"difference-in-differences at w4a4, ptq_best, {VAL_FIT}") == 1


def test_the_full_list_in_another_order_still_draws_figure_one_once(tmp_path):
    grid = ["fp", "w4a4"]
    _run(tmp_path, [_write_pair(tmp_path, "f", {"teacher": grid, "s_a": grid})], "--no-stats",
         "--figure-conditions", ",".join(CONDS[::-1]))
    assert not (tmp_path / "rep" / f"fig1_auroc_all{len(CONDS)}.png").exists()


def test_the_teacher_cannot_be_a_floor_net(tmp_path):
    grid = ["fp", "w4a4"]
    pair = _write_pair(tmp_path, "f", {"teacher": grid, "s_a": grid}, floors=("teacher",))
    with pytest.raises(SystemExit, match="floor net"):
        _run(tmp_path, [pair], "--no-stats")


# ── METHOD D4 (2026-11-11): fit on val, score on test ─────────────────────────

def _payloads(tmp_path, grid=("fp", "w4a4"), models=("teacher", "s_a")):
    t, v = _write_pair(tmp_path, "f", {m: list(grid) for m in models})
    test = _analysis.load_features([str(t)], "teacher")
    val = _analysis.load_val_features([str(v)], "teacher", test, [str(t)])
    return test, val


def test_folds_are_built_on_val_and_shared_by_every_cell(tmp_path, monkeypatch):
    """(d) Every cell of a condition gets the SAME val fold sets, built from that
    condition's masked val labels with seed + 1000 * condition index; the test rows reach
    the probe only as the scoring side."""
    from rsqr_eval import probing
    test, val = _payloads(tmp_path, grid=("fp", "w8a8", "w4a4"))
    seen = []
    real = probing.val_fit_auc

    def spy(Xv, yv, Xt, yt, fold_sets, **kw):
        seen.append((len(Xv), len(Xt), yv.copy(), fold_sets))
        return real(Xv, yv, Xt, yt, fold_sets, **kw)

    monkeypatch.setattr(probing, "val_fit_auc", spy)
    cells = _analysis.select_cells(test, ["ptq_best"])
    args = argparse.Namespace(folds=3, repeats=2, seed=5, n_jobs=1)
    df, store = _analysis.probe_grid(test, val, CONDS, cells, args)
    assert len(seen) == len(cells) * len(CONDS)
    names = [str(s) for s in test["label_names"]]
    for i, cond in enumerate(CONDS):
        block = seen[i * len(cells):(i + 1) * len(cells)]
        _, yv = _analysis.masked_labels(val, cond)
        want = probing.folds_for(yv, 3, 2, 5 + 1000 * names.index(cond))
        for n_v, n_t, y, folds in block:
            assert (n_v, n_t) == (len(val["names"]), len(test["names"]))
            assert np.array_equal(y, yv)
            assert len(folds) == 2 and all(len(f) == 3 for f in folds)
            for got, ref in zip(folds, want):
                for (a, b), (c, d) in zip(got, ref):
                    assert np.array_equal(a, c) and np.array_equal(b, d)
        # one fold object for the whole condition, not one per cell
        assert len({id(f) for *_, f in block}) == 1
    # the store holds one test score vector per (condition, cell) and the test labels
    for cond in CONDS:
        _, yt = _analysis.masked_labels(test, cond)
        assert np.array_equal(store[f"__y__|{cond}"], yt)
        for c in cells:
            s = store[f"{cond}|{c['key']}"]
            row = df[(df.condition == cond) & (df.model == c["model"])
                     & (df.config == c["config"])].iloc[0]
            assert probing.auc(yt, s) == pytest.approx(row.auc)


def test_the_test_labels_move_only_the_test_auroc(tmp_path):
    """(c) at the stage level: permuting the TEST labels changes `auc` but leaves every
    cell's best_C and val curve exactly as they were."""
    test, val = _payloads(tmp_path)
    cells = _analysis.select_cells(test, ["ptq_best"])
    args = argparse.Namespace(folds=3, repeats=2, seed=0, n_jobs=1)
    base, _ = _analysis.probe_grid(test, val, CONDS, cells, args)
    shuffled = dict(test)
    shuffled["labels"] = test["labels"][np.random.default_rng(0).permutation(len(test["names"]))]
    perm, _ = _analysis.probe_grid(shuffled, val, CONDS, cells, args)
    curve = [c for c in base.columns if c.startswith("cv_auc")]
    assert (base.best_C.to_numpy() == perm.best_C.to_numpy()).all()
    assert np.array_equal(base[curve].to_numpy(), perm[curve].to_numpy())
    assert not np.allclose(base.auc, perm.auc)


@pytest.mark.parametrize("change, match", [
    (dict(split_id="other_split"), "different partitions"),
    (dict(feature_set="holdout"), "'val'"),
    (dict(label_names=CONDS[::-1]), "label_names"),
    (dict(models_configs={"teacher": ["fp", "w4a4"], "s_a": ["fp"]}), "different cells"),
    (dict(floors=("s_a",)), "floor nets"),
])
def test_val_features_that_do_not_match_the_test_grid_are_refused(tmp_path, change, match):
    """(f) The val side must be the same replicate's grid: same split_id, `feature_set`
    val, the same label columns, cells and floor nets. Each mismatch exits before any
    probe is fit."""
    grid = {"teacher": ["fp", "w4a4"], "s_a": ["fp", "w4a4"]}
    t = _write_features(tmp_path / "f.npz", grid)
    kw = dict(feature_set="val")
    kw.update({k: v for k, v in change.items() if k != "models_configs"})
    v = _write_features(tmp_path / "f_val.npz", change.get("models_configs", grid), **kw)
    with pytest.raises(SystemExit, match=match):
        _run(tmp_path, [(t, v)])
    assert not (tmp_path / "rep" / "probe_results.csv").exists()


def test_the_test_file_passed_as_the_val_file_is_refused(tmp_path):
    """(f) Fitting on the scans the probe is scored on is the failure D4 exists to rule
    out: the test file's stamp says holdout, and a val-stamped copy of it shares its scans."""
    grid = {"teacher": ["fp", "w4a4"], "s_a": ["fp", "w4a4"]}
    t = _write_features(tmp_path / "f.npz", grid)
    with pytest.raises(SystemExit, match="'val'"):
        _run(tmp_path, [(t, t)])
    clone = dict(np.load(t))
    clone["feature_set"] = np.array("val")
    np.savez(tmp_path / "clone.npz", **clone)
    with pytest.raises(SystemExit, match="in both the val and the test"):
        _run(tmp_path, [(t, tmp_path / "clone.npz")])


def test_val_files_merge_under_the_teacher_checks(tmp_path):
    """Several val files are merged like the test files: a teacher that disagrees across
    them is refused."""
    a = _write_pair(tmp_path, "a", {"teacher": GRID, "s_a": GRID})
    b_t = _write_features(tmp_path / "b.npz", {"teacher": GRID, "s_b": GRID})
    b_v = _write_features(tmp_path / "b_val.npz", {"teacher": GRID, "s_b": GRID},
                          feature_set="val", shift=1e-4)
    with pytest.raises(SystemExit, match="differs between"):
        _run(tmp_path, [a, (b_t, b_v)])


def test_too_few_val_labels_for_the_folds_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="too few"):
        _analysis.check_val_counts(np.array([1, 1, 0, 0, 0, 0]), "c", 3)
    _analysis.check_val_counts(np.array([1, 1, 1, 0, 0, 0]), "c", 3)


def test_val_and_test_features_from_different_gpus_are_refused(tmp_path):
    """METHOD A9: the val features a probe is fit on and the test features it is scored on
    are one replicate's grid, so they must come from one GPU type (review of the probe
    unit). Read from each file's extract_provenance.json, as merge_features does."""
    grid = {"teacher": ["fp", "w4a4"], "s_a": ["fp", "w4a4"]}
    (tmp_path / "grid").mkdir()
    (tmp_path / "grid_val").mkdir()
    t = _write_features(tmp_path / "grid" / "features.npz", grid)
    v = _write_features(tmp_path / "grid_val" / "features.npz", grid, feature_set="val")
    for d, gpu in (("grid", "NVIDIA H100 80GB HBM3"), ("grid_val", "NVIDIA A40")):
        (tmp_path / d / "extract_provenance.json").write_text(json.dumps({"gpu": gpu}))
    with pytest.raises(SystemExit, match="different GPU types"):
        _run(tmp_path, [(t, v)])
    (tmp_path / "grid_val" / "extract_provenance.json").write_text(
        json.dumps({"gpu": "NVIDIA H100 80GB HBM3"}))
    _run(tmp_path, [(t, v)])                        # the same card: accepted

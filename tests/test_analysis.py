"""Analysis-stage guards: merging feature files, config coverage, and the DiD arithmetic.

The bugs these cover are all of one shape — an analysis that produces a plausible table
while quietly dropping or averaging the wrong thing. A crash is cheap; a report that is
wrong and looks right is what costs a paper.
"""

import argparse
import os
import subprocess
import sys
import zlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _analysis, analyze
from rsqr_eval.labels import PROTOCOL_15, resolve_conditions

CONDS = ["atelectasis", "pleural_effusion"]


def _write_features(path, models_configs, *, n=120, d=8, seed=0, shift=0.0):
    """A minimal stage-2 features file: `models_configs` is {model: [config, ...]}."""
    rng = np.random.default_rng(seed)
    y = np.array([1, 0] * (n // 2), dtype=np.float32)
    labels = np.stack([y, y[::-1]], axis=1)
    payload = {"names": np.array([f"scan{i}" for i in range(n)]),
               "labels": labels, "label_names": np.array(CONDS)}
    cells = []
    for model, configs in models_configs.items():
        for cfg in configs:
            scheme = "fp" if cfg == "fp" else "ptq_best"
            key = f"feat_{model}__{cfg}" + ("" if cfg == "fp" else f"__{scheme}")
            # Teacher features are a deterministic function of the model+config alone, so
            # two files agree exactly unless `shift` deliberately breaks them. crc32, not
            # hash(): Python salts string hashes per process, so hash() redrew the data on
            # every run.
            g = np.random.default_rng(zlib.crc32(f"{model}|{cfg}".encode()))
            payload[key] = (g.normal(size=(n, d)).astype(np.float32)
                            + y[:, None] * 0.8 + shift)
            cells.append(f"{model}|{cfg}|{scheme}|{key}")
    payload["cells"] = np.array(cells)
    payload["models"] = np.array(list(models_configs))
    payload["configs"] = np.array(sorted({c for v in models_configs.values() for c in v}))
    payload["schemes"] = np.array(["fp", "ptq_best"])
    np.savez_compressed(path, **payload)
    return path


# ── frozen condition list ──────────────────────────────────────────────────

def test_the_primary_list_has_fifteen_distinct_conditions():
    assert len(PROTOCOL_15) == len(set(PROTOCOL_15)) == 15


def test_named_set_resolves_and_overrides_still_parse():
    assert resolve_conditions("protocol15") == PROTOCOL_15
    assert resolve_conditions("a, b ,c") == ["a", "b", "c"]


def test_figure_one_defaults_to_the_full_condition_list():
    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    args = ap.parse_args(["--features", "f.npz", "--out", "o"])
    assert args.conditions == args.figure_conditions == "protocol15"


def test_a_retired_figure_set_name_exits_before_probing(tmp_path):
    """An old command still passing `protocol8` must stop, not quietly draw figure 1 over
    a different set: the name now parses as one unknown condition, which matches nothing."""
    f = _write_features(tmp_path / "f.npz", {"teacher": GRID, "s": GRID})
    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    args = ap.parse_args(["--features", str(f), "--out", str(tmp_path / "rep"),
                          "--conditions", ",".join(CONDS), "--figure-conditions", "protocol8",
                          "--repeats", "1", "--folds", "3", "--n-jobs", "1"])
    with pytest.raises(SystemExit, match="disjoint"):
        _analysis.run(args, stage="analyze", config_order=analyze.CONFIG_ORDER,
                      label="t", caption_ptq="test")
    assert not (tmp_path / "rep" / "probe_results.csv").exists()


# ── merging feature files ──────────────────────────────────────────────────

GRID = ["fp", "w8a8", "w4a4", "w2a4"]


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
    f = _write_features(tmp_path / "f.npz",
                        {"teacher": ["fp", "w4afp"], "s": ["fp", "w4afp"]})
    out = subprocess.run(
        [sys.executable, "-m", "rsqr_eval.analyze", "--features", str(f),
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
    a = _write_features(tmp_path / "a.npz", {"teacher": GRID, "s_a": GRID})
    b = _write_features(tmp_path / "b.npz", {"teacher": GRID, "s_b": GRID})
    _agreement(tmp_path / "agreement.csv",
               [dict(model=m, config=c, scheme="fp" if c == "fp" else "ptq_best",
                     cos_centred_teacher_fp=1.0 if m == "teacher" else 0.9)
                for m in ("teacher", "s_a", "s_b") for c in GRID])

    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    args = ap.parse_args([
        "--features", str(a), "--features", str(b),
        "--agreement", str(tmp_path / "agreement.csv"),
        "--out", str(tmp_path / "rep"), "--conditions", ",".join(CONDS),
        "--figure-conditions", CONDS[0], "--repeats", "1", "--folds", "3",
        "--n-jobs", "1", "--stats"])
    _analysis.run(args, stage="analyze", config_order=analyze.CONFIG_ORDER,
                  label="t", caption_ptq="test")

    for f in ("fig1_auroc.png", "fig2_did.png", "fig3_fidelity.png",
              "summary_by_cell.csv", "summary.txt"):
        assert (tmp_path / "rep" / f).exists(), f

    # summary_by_cell.csv replaced six separate (model x config) matrices; each of them
    # must still be one pivot away, or the consolidation lost information.
    tidy = pd.read_csv(tmp_path / "rep" / "summary_by_cell.csv")
    assert set(tidy.columns) >= {"model", "config", "auc", "auc_primary", "auc_sd",
                                 "drop_from_own_fp", "did", "fidelity_cos"}, tidy.columns
    assert not tidy[["model", "config"]].duplicated().any()
    assert tidy.groupby("model").did.apply(lambda s: s.notna().any()).any()
    summary = (tmp_path / "rep" / "summary.txt").read_text()
    assert "difference-in-differences at w4a4" in summary


def _stats_run(tmp_path, *extra):
    grid = ["fp", "w8a8", "w4a4", "w2a4"]
    f = _write_features(tmp_path / "f.npz", {"teacher": grid, "s_a": grid})
    _agreement(tmp_path / "agreement.csv",
               [dict(model=m, config=c, scheme="fp" if c == "fp" else "ptq_best",
                     cos_centred_teacher_fp=1.0) for m in ("teacher", "s_a") for c in grid])
    ap = argparse.ArgumentParser()
    _analysis.add_common_args(ap, endpoint="w4a4")
    args = ap.parse_args([
        "--features", str(f), "--agreement", str(tmp_path / "agreement.csv"),
        "--out", str(tmp_path / "rep"), "--conditions", ",".join(CONDS),
        "--figure-conditions", CONDS[0], "--schemes", "ptq_best", "--repeats", "2",
        "--folds", "3", "--inner-folds", "3", "--n-jobs", "1", "--stats", *extra])
    _analysis.run(args, stage="analyze", config_order=analyze.CONFIG_ORDER, label="t",
                  caption_ptq="test")
    return (pd.read_csv(tmp_path / "rep" / "probe_results.csv"),
            (tmp_path / "rep" / "summary.txt").read_text())


def test_nested_auc_covers_the_protocol_endpoint_configs_by_default(tmp_path):
    """PROTOCOL §7/§8: the nested AUROC is the primary estimator at fp, w4a4 AND w2a4
    (the §8.3 secondary). Configs outside --nested-configs carry none, so a nested
    average can never silently mix in swept cells."""
    df, summary = _stats_run(tmp_path)
    has = df.groupby("config").auc_nested.apply(lambda s: s.notna().all())
    assert has[["fp", "w4a4", "w2a4"]].all() and not df[df.config == "w8a8"].auc_nested.notna().any()
    for cfg in ("w4a4", "w2a4"):
        assert f"difference-in-differences at {cfg}, ptq_best, nested C, PRIMARY" in summary
        assert f"difference-in-differences at {cfg}, ptq_best, swept C, descriptive" in summary
    # the figure-1 subset (--figure-conditions) never gets an endpoint
    assert not [l for l in summary.splitlines()
                if "difference-in-differences" in l and "figure conditions" in l]


def test_nested_dids_are_computed_from_the_nested_column(tmp_path):
    df, summary = _stats_run(tmp_path, "--nested-configs", "fp")
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc_nested")
    d = _analysis.did_per_condition(wide, CONDS, "teacher", "s_a", "w4a4")
    assert len(d) == len(CONDS)                     # endpoint always included
    # Compared as numbers, not as 4-decimal strings. AUROC on this fixture is a multiple of
    # 1/7200, so the DiD can sit exactly on a rounding tie (0.04875 once), and read_csv is
    # not round-trip exact (1 ULP), so the summary and the CSV could round a tie apart.
    section = summary.split("nested C, PRIMARY")[1].split("===")[1]
    line = next(l for l in section.splitlines() if l.split()[:1] == ["s_a"])
    printed = float(line.split("DiD=")[1].split()[0])
    assert abs(printed - d.mean()) <= 0.5e-4 + 1e-12
    assert "at w2a4, ptq_best, nested" not in summary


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

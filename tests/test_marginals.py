"""Guards for the per-dimension marginal figure.

The output is two PNGs, which nothing in CI can read, so the checks sit on the three
decisions that would produce a plausible-looking figure pointing the wrong way:

  * **dimension selection** must rank by variance in the REFERENCE cell, not in whichever
    cell happens to be first. Planting the variance in known columns and asking for them
    back is the whole test;
  * **scheme disambiguation** must not silently pair a teacher's PTQ under one scheme
    against a student's under another. A file holding two schemes is built here and the
    resolution is asserted, along with the refusal when it stays ambiguous;
  * **the student's FP cell must be on the figure.** It is the control that separates
    fine-tuning drift from quantization robustness, and a refactor that dropped it would
    still draw a perfectly readable three-curve panel.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import marginals


HOT = [7, 3, 11]                                  # planted high-variance columns, in order


def _features(path, n=200, d=16, seed=0, schemes=("ptq_best",), floor=False):
    """Two models x {fp, w4a4}. Variance is planted in `HOT`, descending, in the TEACHER's
    FP cell only -- every other cell gets its variance planted in different columns, so a
    selector that ranked the wrong cell would return a different set."""
    rng = np.random.default_rng(seed)
    payload, cells = {}, []

    def cell(model, config, scheme, hot, scale, base):
        key = f"feat_{model}__{config}" + ("" if scheme == "fp" else f"__{scheme}")
        X = rng.standard_normal((n, d)) * base
        for rank, c in enumerate(hot):
            X[:, c] *= scale * (3.0 - rank)       # descending, so order is testable
        payload[key] = X.astype(np.float32)
        cells.append(f"{model}|{config}|{scheme}|{key}")

    # The student's variance is planted in DIFFERENT columns, so a selector that ranked
    # the student's cell would return a different set -- but its baseline is chosen so the
    # two models still share a scale on the drawn dimensions, leaving `check_commensurable`
    # free to mean something.
    cell("teacher", "fp", "fp", HOT, 10.0, 0.1)
    if floor:                                     # listed before the student on purpose
        cell("rand_s0", "fp", "fp", [5, 6, 8], 10.0, 1.0)
        payload["floor_models"] = np.array(["rand_s0"])
    for s in schemes:
        cell("teacher", "w4a4", s, HOT, 10.0, 0.1)
    cell("student", "fp", "fp", [1, 2, 4], 10.0, 1.0)
    for s in schemes:
        cell("student", "w4a4", s, [1, 2, 4], 10.0, 1.0)

    payload.update(names=np.array([f"scan{i:04d}" for i in range(n)]),
                   labels=np.zeros((n, 1), dtype=np.float32),
                   label_names=np.array(["cond"]),
                   cells=np.array(cells), feature_set=np.array("holdout"),
                   split_id=np.array("test_split"))
    np.savez_compressed(path, **payload)
    return path


def test_top_dims_ranks_the_reference_by_variance():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 12))
    X[:, 5] *= 9.0
    X[:, 2] *= 6.0
    X[:, 8] *= 3.0
    dims, share = marginals.top_dims(X, 3)
    assert list(dims) == [5, 2, 8]
    assert 0.0 < share < 1.0
    # The share is the selected columns' fraction of total variance, and it is what the
    # caption prints to stop the ten panels being read as the whole representation.
    v = X.var(0)
    assert share == pytest.approx(v[[5, 2, 8]].sum() / v.sum())


def test_top_dims_clamps_to_the_available_width():
    dims, share = marginals.top_dims(np.random.default_rng(0).standard_normal((50, 4)), 10)
    assert len(dims) == 4
    assert share == pytest.approx(1.0)


def test_pick_cell_prefers_ptq_best_when_several_schemes_exist(tmp_path):
    z = np.load(_features(tmp_path / "f.npz", schemes=("scheme_a", "ptq_best")))
    cells = marginals.load_cells(z)
    assert marginals.pick_cell(cells, "teacher", "w4a4").scheme == "ptq_best"
    assert marginals.pick_cell(cells, "teacher", "w4a4", "scheme_a").scheme == "scheme_a"


def test_pick_cell_refuses_an_ambiguous_choice(tmp_path):
    z = np.load(_features(tmp_path / "f.npz", schemes=("scheme_a", "scheme_b")))
    cells = marginals.load_cells(z)
    with pytest.raises(SystemExit, match="ambiguous"):
        marginals.pick_cell(cells, "teacher", "w4a4")


def test_pick_cell_reports_what_the_model_does_have(tmp_path):
    z = np.load(_features(tmp_path / "f.npz"))
    cells = marginals.load_cells(z)
    with pytest.raises(SystemExit, match="no cell for"):
        marginals.pick_cell(cells, "teacher", "w2a2")


def _run(tmp_path, *extra):
    out = tmp_path / "report"
    marginals.main(["--features", str(_features(tmp_path / "f.npz")),
                    "--out", str(out), "--n-dims", "3", "--ncol", "3", *extra])
    return out


def test_end_to_end_writes_the_figures_and_the_tables(tmp_path):
    out = _run(tmp_path)
    for f in ("marginals_density_w4a4.png", "marginals_w4a4.csv",
              "marginals_density_consistency_student.png",
              "marginals_consistency_student.csv"):
        assert (out / f).exists(), f
        assert (out / f).stat().st_size > 0


def test_the_table_carries_all_four_series_including_student_fp(tmp_path):
    import pandas as pd
    df = pd.read_csv(_run(tmp_path) / "marginals_w4a4.csv")
    # The student's FP column is the control the comparison rests on; a refactor that
    # dropped it would still produce a readable figure, so it is asserted by name.
    for want in ("teacher fp:mean", "teacher w4a4:mean",
                 "student fp:mean", "student w4a4:mean"):
        assert want in df.columns, want
    assert list(df.var_rank) == [1, 2, 3]
    assert list(df.dim) == HOT            # ranked by the TEACHER's FP variance, in order


def test_a_constant_column_does_not_break_the_density_estimate(tmp_path):
    """A quantized cell can in principle collapse a dimension to one value, and
    `gaussian_kde` raises on the singular covariance that produces."""
    path = _features(tmp_path / "f.npz")
    z = dict(np.load(path))
    z["feat_teacher__w4a4__ptq_best"][:, HOT[0]] = 0.25
    np.savez_compressed(path, **z)
    out = tmp_path / "report"
    marginals.main(["--features", str(path), "--out", str(out),
                    "--n-dims", "3", "--ncol", "3"])
    assert (out / "marginals_density_w4a4.png").exists()


def test_default_student_is_the_first_non_teacher_model(tmp_path, capsys):
    _run(tmp_path)
    assert "'student'" in capsys.readouterr().out


# ── the within-model consistency figure ──────────────────────────────────────

def test_consistency_configs_prefer_the_standard_three_when_present():
    cells = [marginals.Cell("s", c, "fp" if c == "fp" else "ptq_best", f"k{c}")
             for c in ("fp", "w8a8", "w6a6", "w4a4", "w3a4", "w3a3")]       # the D3 grid
    assert marginals.resolve_consistency_configs(cells, "s", None) == \
        ["w8a8", "w4a4", "w3a4"]
    assert marginals.resolve_consistency_configs(cells, "s", ["w6a6"]) == ["w6a6"]


def test_consistency_configs_fall_back_to_degradation_order():
    """A file holding none of the preferred three still gets a figure, ordered by
    severity rather than by whatever order the cells happen to sit in."""
    cells = [marginals.Cell("s", c, "ptq_best", f"k{c}") for c in ("w4a2", "w4a6", "w6a6")]
    assert marginals.resolve_consistency_configs(cells, "s", None) == \
        ["w6a6", "w4a6", "w4a2"]


def test_consistency_figure_spans_fp_and_the_requested_configs(tmp_path):
    import pandas as pd
    out = _run(tmp_path)
    df = pd.read_csv(out / "marginals_consistency_student.csv")
    # Series are labelled by config alone -- the model is in the title, not repeated per
    # legend entry -- and that naming reaches the CSV columns too.
    assert "fp:mean" in df.columns and "w4a4:mean" in df.columns
    assert not any("student" in c or "teacher" in c for c in df.columns)
    assert list(df.dim) == HOT        # same dimensions as the four-curve figure


def test_no_consistency_skips_only_that_figure(tmp_path):
    out = _run(tmp_path, "--no-consistency")
    assert (out / "marginals_density_w4a4.png").exists()
    assert not (out / "marginals_density_consistency_student.png").exists()


def test_scale_mismatch_is_reported_not_swallowed(tmp_path, capsys):
    """STL-10's `s_w28a28` carries row norms ~20x the teacher's; overlaying it on a shared
    raw axis flattens every other curve into the origin, so the run must say so."""
    path = _features(tmp_path / "f.npz")
    z = dict(np.load(path))
    z["feat_student__fp"] = z["feat_student__fp"] * 50.0
    z["feat_student__w4a4__ptq_best"] = z["feat_student__w4a4__ptq_best"] * 50.0
    np.savez_compressed(path, **z)
    marginals.main(["--features", str(path), "--out", str(tmp_path / "r"),
                    "--n-dims", "3", "--ncol", "3"])
    assert "differ in scale" in capsys.readouterr().out


def test_commensurable_passes_when_scales_match():
    rng = np.random.default_rng(0)
    s = [marginals.Series(f"m{i}", rng.standard_normal((40, 3)), "#000", False)
         for i in range(3)]
    assert marginals.check_commensurable(s)


def test_the_default_fixture_is_commensurable(tmp_path, capsys):
    """Guards the guard: if the planted models were routinely mismatched in scale, the
    warning would fire on every run and stop carrying information."""
    _run(tmp_path)
    assert "differ in scale" not in capsys.readouterr().out


def test_full_precision_is_solid_and_quantized_is_dashed():
    """The convention started out inverted and read backwards: a dashed line is the
    departure from a baseline, so FP -- the thing every other curve is compared against --
    must be the solid one. One helper decides it for both figures."""
    assert marginals.is_dashed("fp") is False
    for cfg in ("w8a8", "w4a4", "w2a4", "w4afp"):
        assert marginals.is_dashed(cfg) is True, cfg


def test_summary_recovers_a_planted_shift_and_scale_against_own_fp():
    """w4a4 = own FP shifted by 0.5 own-FP SD and scaled to 0.8x on every dimension, so both
    medians are known exactly; FP rows are the identity."""
    rng = np.random.default_rng(3)
    n, d = 4000, 6
    fp = rng.standard_normal((n, d)) * np.arange(1, d + 1) + 2.0
    q = (fp - fp.mean(0)) * 0.8 + fp.mean(0) + 0.5 * fp.std(0)
    z = {"feat_m__fp": fp, "feat_m__w4a4__ptq_best": q}
    cells = [marginals.Cell("m", "fp", "fp", "feat_m__fp"),
             marginals.Cell("m", "w4a4", "ptq_best", "feat_m__w4a4__ptq_best")]
    s = marginals.summarize_marginals(z, cells, ["m"], np.arange(d)).set_index("config")
    assert list(s.index) == ["fp", "w4a4"]
    assert s.loc["fp", "median_abs_shift_own_sd"] == pytest.approx(0.0)
    assert s.loc["fp", "median_sd_ratio_own"] == pytest.approx(1.0)
    assert s.loc["w4a4", "median_abs_shift_own_sd"] == pytest.approx(0.5)
    assert s.loc["w4a4", "median_sd_ratio_own"] == pytest.approx(0.8)


def test_all_configs_draws_one_figure_each_and_writes_the_summary(tmp_path):
    f = _features(str(tmp_path / "f.npz"))
    out = tmp_path / "out"
    marginals.main(["--features", f, "--out", str(out), "--configs", "all",
                    "--no-consistency"])
    assert (out / "marginals_density_w4a4.png").exists()
    import pandas as pd
    s = pd.read_csv(out / "marginals_summary.csv")
    assert set(s.model) == {"teacher", "student"}
    assert set(s.config) == {"fp", "w4a4"}


def test_floor_nets_are_never_the_student_and_never_summarised(tmp_path, capsys):
    """A stamped floor net (METHOD D6) sits before the student in the file, so the
    default-student choice would pick it; it is an untrained control, not a model whose
    marginals are in question."""
    import pandas as pd
    out = tmp_path / "report"
    marginals.main(["--features", str(_features(tmp_path / "f.npz", floor=True)),
                    "--out", str(out), "--n-dims", "3", "--ncol", "3"])
    assert "using 'student'" in capsys.readouterr().out
    summ = pd.read_csv(out / "marginals_summary.csv")
    assert "rand_s0" not in set(summ.model)

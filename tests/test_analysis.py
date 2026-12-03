"""Guards of the analysis loaders (_analysis) and extract's agreement table: merging
feature files, refusing val features that do not match the test grid, and a dead cell
that must not take down the healthy ones.
"""

import json
import os
import sys
import zlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _analysis
from rsqr_eval.labels import resolve_conditions

CONDS = ["atelectasis", "pleural_effusion"]


def _write_features(path, models_configs, *, n=120, d=8, seed=0, shift=0.0, floors=(),
                    feature_set="holdout", split_id="test_split", label_names=CONDS):
    """A minimal stage-2 features file: `models_configs` is {model: [config, ...]};
    `floors` are stamped as `floor_models`, as extract does for random-init nets.
    `feature_set="val"` writes the official-val side of the same grid (other scans, other
    rows, the same split_id), which probes are fit on."""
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


def _load(tmp_path, pairs):
    """The test and val payloads of `pairs` [(test, val), ...], as subspace loads them."""
    tests, vals = [str(t) for t, _ in pairs], [str(v) for _, v in pairs]
    test = _analysis.load_features(tests, "teacher")
    return test, _analysis.load_val_features(vals, "teacher", test, tests)


# ── the condition list ─────────────────────────────────────────────────────

def test_the_admitted_list_is_read_from_its_file_and_overrides_still_parse(tmp_path):
    f = tmp_path / "conditions.json"
    f.write_text(json.dumps({"admitted": ["b", "a"], "min_pos": 50, "min_neg": 50}))
    assert resolve_conditions(str(f)) == ["b", "a"]
    assert resolve_conditions("a, b ,c") == ["a", "b", "c"]
    with pytest.raises(SystemExit, match="no condition file"):
        resolve_conditions(str(tmp_path / "absent.json"))


# ── merging feature files ──────────────────────────────────────────────────

GRID = ["fp", "w8a8", "w4a4", "w3a4", "w3a3"]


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


def test_the_agreement_table_has_no_raw_cosine_columns():
    """Raw cosine saturates near 1 on features sharing a mean direction; only the centred
    one is reported."""
    from rsqr_eval.extract import agreement_table

    payload, cells = _payload_with_one_dead_cell()
    payload["feat_teacher__w3a4__ptq_best"] = payload["feat_teacher__fp"] * 0.9
    cols = set(agreement_table(payload, cells).columns)
    assert {"cos_centred_teacher_fp", "cos_centred_own_fp", "cka_teacher_fp"} <= cols
    assert not cols & {"cos_teacher_fp", "cos_own_fp"}


# ── val features: fit on val, score on test ──────────────────────────────────

@pytest.mark.parametrize("change, match", [
    (dict(split_id="other_split"), "different partitions"),
    (dict(feature_set="holdout"), "'val'"),
    (dict(label_names=CONDS[::-1]), "label_names"),
    (dict(models_configs={"teacher": ["fp", "w4a4"], "s_a": ["fp"]}), "different cells"),
    (dict(floors=("s_a",)), "floor nets"),
])
def test_val_features_that_do_not_match_the_test_grid_are_refused(tmp_path, change, match):
    """The val side must be the same grid: same split_id, `feature_set` val, the same label
    columns, cells and floor nets."""
    grid = {"teacher": ["fp", "w4a4"], "s_a": ["fp", "w4a4"]}
    t = _write_features(tmp_path / "f.npz", grid)
    kw = dict(feature_set="val")
    kw.update({k: v for k, v in change.items() if k != "models_configs"})
    v = _write_features(tmp_path / "f_val.npz", change.get("models_configs", grid), **kw)
    with pytest.raises(SystemExit, match=match):
        _load(tmp_path, [(t, v)])


def test_the_test_file_passed_as_the_val_file_is_refused(tmp_path):
    """Fitting on the scans the probe is scored on is refused: the test file's stamp says
    holdout, and a val-stamped copy of it shares its scans."""
    grid = {"teacher": ["fp", "w4a4"], "s_a": ["fp", "w4a4"]}
    t = _write_features(tmp_path / "f.npz", grid)
    with pytest.raises(SystemExit, match="'val'"):
        _load(tmp_path, [(t, t)])
    clone = dict(np.load(t))
    clone["feature_set"] = np.array("val")
    np.savez(tmp_path / "clone.npz", **clone)
    with pytest.raises(SystemExit, match="in both the val and the test"):
        _load(tmp_path, [(t, tmp_path / "clone.npz")])


def test_val_files_merge_under_the_teacher_checks(tmp_path):
    """Several val files are merged like the test files: a teacher that disagrees across
    them is refused."""
    a = _write_pair(tmp_path, "a", {"teacher": GRID, "s_a": GRID})
    b_t = _write_features(tmp_path / "b.npz", {"teacher": GRID, "s_b": GRID})
    b_v = _write_features(tmp_path / "b_val.npz", {"teacher": GRID, "s_b": GRID},
                          feature_set="val", shift=1e-4)
    with pytest.raises(SystemExit, match="differs between"):
        _load(tmp_path, [a, (b_t, b_v)])


def test_too_few_val_labels_for_the_folds_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="too few"):
        _analysis.check_val_counts(np.array([1, 1, 0, 0, 0, 0]), "c", 3)
    _analysis.check_val_counts(np.array([1, 1, 1, 0, 0, 0]), "c", 3)


def test_val_and_test_features_from_different_gpus_are_refused(tmp_path):
    """The val features a probe is fit on and the test features it is scored on must come
    from one GPU type. Read from each file's extract_provenance.json, as merge_features
    does."""
    grid = {"teacher": ["fp", "w4a4"], "s_a": ["fp", "w4a4"]}
    (tmp_path / "grid").mkdir()
    (tmp_path / "grid_val").mkdir()
    t = _write_features(tmp_path / "grid" / "features.npz", grid)
    v = _write_features(tmp_path / "grid_val" / "features.npz", grid, feature_set="val")
    for d, gpu in (("grid", "NVIDIA H100 80GB HBM3"), ("grid_val", "NVIDIA A40")):
        (tmp_path / d / "extract_provenance.json").write_text(json.dumps({"gpu": gpu}))
    with pytest.raises(SystemExit, match="different GPU types"):
        _load(tmp_path, [(t, v)])
    (tmp_path / "grid_val" / "extract_provenance.json").write_text(
        json.dumps({"gpu": "NVIDIA H100 80GB HBM3"}))
    _load(tmp_path, [(t, v)])                        # the same card: accepted

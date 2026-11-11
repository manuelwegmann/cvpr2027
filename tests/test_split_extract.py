"""A replicate's grid extracted in two jobs and merged equals the one-job grid (METHOD A9,
decided 2026-11-11; PROTOCOL §11).

On the tiny backbone, through the real CLIs and the chain's own sequence (test pass, copy
of split + selected policies + calibration, `--skip-selection` val pass):

  * one job: teacher + student + two floor nets;
  * two jobs: teacher + floor nets, then the student alone, each into its own directory,
    joined per feature set by `merge_features` on the directories.

Every feature cell must be bitwise identical, every selected policy and calibration
identical, and agreement.csv -- the one output that compares models with each other, so
the student's job cannot write it whole -- identical too once the merge recomputes it.
The merged directories carry the stamps and a provenance whose GPU the val/test check reads,
and the merge refuses parts it cannot make one grid of.
"""

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _fixtures import tiny_backbone as tb                               # noqa: E402
from rsqr_eval import _analysis, extract, merge_features, splits       # noqa: E402

TB = "_fixtures.tiny_backbone"
CONFIGS = "fp,w4a4,w3a4"
STUDENT = "s1"


def _split(rd):
    """An official-style split of the tiny dataset: test, val, calib, dev, train."""
    names = [f"T{i:05d}" for i in range(tb.N_SCANS)]
    split = {"source_split": "synthetic", "seed": 0, "n_dataset": tb.N_SCANS,
             "holdout_names": names[:100], "val_names": names[100:150],
             "calib_names": names[150:190], "dev_names": names[190:230],
             "train_names": names[230:]}
    path = rd / "ptq_split.json"
    splits.write_ptq_split(split, str(path))
    return path


def _checkpoints(rd):
    """T* and a student that differs from it, each beside the split it was built under."""
    torch.save(tb.build_model(None).state_dict(), rd / "T_star.pt")
    student = tb.build_model(None)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in student.parameters():
            p.add_(0.2 * torch.randn(p.shape, generator=g))
    (rd / STUDENT).mkdir()
    torch.save(student.state_dict(), rd / STUDENT / "checkpoint_best.pt")
    shutil.copy(rd / "ptq_split.json", rd / STUDENT / "ptq_split.json")
    teacher = f"teacher={rd / 'T_star.pt'}"
    floors = [f"rand_s{s}=random@{rd / 'T_star.pt'}#{s}" for s in (0, 1)]
    return teacher, f"{STUDENT}={rd / STUDENT / 'checkpoint_best.pt'}", floors


def _extract(mp, split, out, ckpts, feature_set, skip):
    argv = ["extract", "--model", TB, "--split", str(split), "--out", str(out),
            "--configs", CONFIGS, "--feature-set", feature_set, "--allow-cpu"]
    for c in ckpts:
        argv += ["--ckpt", c]
    if skip:
        argv.append("--skip-selection")
    mp.setattr(sys, "argv", argv)
    extract.main()


def _job(mp, split, d, ckpts):
    """One extract job as examples/lib/pillar0_extract.sh runs it: test, copy, val."""
    _extract(mp, split, d / "grid", ckpts, "holdout", skip=False)
    (d / "grid_val").mkdir()
    for f in ("ptq_split.json", "ptq_selected.json"):
        shutil.copy(d / "grid" / f, d / "grid_val" / f)
    shutil.copytree(d / "grid" / "calibration", d / "grid_val" / "calibration")
    _extract(mp, split, d / "grid_val", ckpts, "val", skip=True)


@pytest.fixture(scope="module")
def grids(tmp_path_factory):
    rd = tmp_path_factory.mktemp("r1")
    split = _split(rd)
    teacher, student, floors = _checkpoints(rd)
    with pytest.MonkeyPatch.context() as mp:
        _job(mp, split, rd / "single", [teacher, student, *floors])     # the old chain
        _job(mp, split, rd / "parts" / "teacher", [teacher, *floors])
        _job(mp, split, rd / "parts" / STUDENT, [student])
    for fs in ("grid", "grid_val"):
        merge_features.main(["--into", str(rd / "parts" / "teacher" / fs),
                             "--add", str(rd / "parts" / STUDENT / fs),
                             "--out", str(rd / "merged" / fs)])
    return rd


@pytest.mark.parametrize("fs", ["grid", "grid_val"])
def test_two_jobs_and_a_merge_give_the_one_job_features_bitwise(grids, fs):
    single = np.load(grids / "single" / fs / "features.npz")
    merged = np.load(grids / "merged" / fs / "features.npz")
    assert set(single.files) == set(merged.files)
    feats = [k for k in single.files if k.startswith("feat_")]
    assert len(feats) == 3 * 2 + 2                  # teacher and s1 x 3 configs, 2 floors
    for k in feats:
        assert single[k].dtype == merged[k].dtype == np.float32
        assert single[k].tobytes() == merged[k].tobytes(), k
    # every index array and stamp, in the same order as the one job wrote it
    for k in set(single.files) - set(feats):
        assert np.array_equal(single[k], merged[k]), k
    assert [str(m) for m in merged["models"]] == ["teacher", STUDENT, "rand_s0", "rand_s1"]


@pytest.mark.parametrize("fs", ["grid", "grid_val"])
def test_the_policies_and_calibrations_are_the_one_job_ones(grids, fs):
    sel = lambda d: json.loads((d / fs / "ptq_selected.json").read_text())["selected"]  # noqa
    s, m = sel(grids / "single"), sel(grids / "merged")
    assert m == s and list(m) == list(s)            # specs, search grids, scores, order
    assert {"teacher::w4a4", f"{STUDENT}::w3a4"} <= set(m)
    assert not any(k.startswith("rand_") for k in m)                         # D6
    cal = lambda d: sorted(os.listdir(d / fs / "calibration"))                # noqa: E731
    assert cal(grids / "single") == cal(grids / "merged") == ["s1.npz", "teacher.npz"]
    for f in cal(grids / "single"):
        a = np.load(grids / "single" / fs / "calibration" / f)
        b = np.load(grids / "merged" / fs / "calibration" / f)
        assert a.files == b.files
        assert all(np.array_equal(a[k], b[k]) for k in a.files), f
    assert (splits.load_ptq_split(str(grids / "merged" / fs / "ptq_split.json"))
            == splits.load_ptq_split(str(grids / "single" / fs / "ptq_split.json")))


@pytest.mark.parametrize("fs", ["grid", "grid_val"])
def test_the_recomputed_agreement_table_is_the_one_job_table_exactly(grids, fs):
    """Exact, not to round-off: the merge feeds `agreement_table` the same float32 cells, in
    the same order, as the one job did in memory, through the same code on the same machine.
    (Across machines the BLAS kernels may differ, which would move the last digits only.)
    The student's own job had no teacher, so its table lacks the teacher-FP columns that
    the merged one has: the recompute is what fills them."""
    single = (grids / "single" / fs / "agreement.csv").read_text()
    merged = (grids / "merged" / fs / "agreement.csv").read_text()
    assert merged == single
    own = pd.read_csv(grids / "parts" / STUDENT / fs / "agreement.csv")
    assert "cka_teacher_fp" not in own.columns and "cka_own_fp" in own.columns
    m = pd.read_csv(grids / "merged" / fs / "agreement.csv")
    assert m.loc[m.model == STUDENT, "cka_teacher_fp"].notna().all()
    assert len(m) == 3 * 2 + 2


def test_the_merged_files_carry_the_stamps_and_a_checkable_gpu(grids):
    sid = splits.load_ptq_split(str(grids / "ptq_split.json"))["split_id"]
    t = _analysis.open_features(str(grids / "merged" / "grid" / "features.npz"))
    v = _analysis.open_features(str(grids / "merged" / "grid_val" / "features.npz"),
                                expect="val")
    for z, fs in ((t, "holdout"), (v, "val")):
        assert (str(z["feature_set"]), str(z["split_id"])) == (fs, sid)
        assert [str(f) for f in z["floor_models"]] == ["rand_s0", "rand_s1"]
    for fs in ("grid", "grid_val"):
        prov = json.loads((grids / "merged" / fs / "extract_provenance.json").read_text())
        part = json.loads((grids / "parts" / STUDENT / fs / "extract_provenance.json")
                          .read_text())
        assert prov["gpu"] == part["gpu"]               # the parts' GPU, not the merge's
        assert [p["dir"] for p in prov["merged_from"]] == [
            str(grids / "parts" / "teacher" / fs), str(grids / "parts" / STUDENT / fs)]
        assert merge_features.extract_gpu(str(grids / "merged" / fs / "features.npz")) \
            == merge_features.extract_gpu(str(grids / "single" / fs / "features.npz"))

    # analyze's val/test check runs on the merged pair and reads their GPU
    paths = [str(grids / "merged" / "grid" / "features.npz")]
    test = _analysis.load_features(paths, "teacher")
    vpaths = [str(grids / "merged" / "grid_val" / "features.npz")]
    _analysis.load_val_features(vpaths, "teacher", test, paths)
    prov_path = grids / "merged" / "grid_val" / "extract_provenance.json"
    saved = prov_path.read_text()
    try:
        prov_path.write_text(json.dumps(dict(json.loads(saved), gpu="NVIDIA A40")))
        with pytest.raises(SystemExit, match="different GPU types"):
            _analysis.load_val_features(vpaths, "teacher", test, paths)
    finally:
        prov_path.write_text(saved)


# ── what the merge refuses ───────────────────────────────────────────────────

def _copy_part(grids, tmp_path, part=STUDENT, fs="grid"):
    dst = tmp_path / part / fs
    shutil.copytree(grids / "parts" / part / fs, dst)
    return dst


def _merge(grids, other, out):
    return merge_features.merge_grid([str(grids / "parts" / "teacher" / "grid"), str(other)],
                                     str(out))


def test_the_merge_refuses_parts_from_different_gpu_types(grids, tmp_path):
    s = _copy_part(grids, tmp_path)
    (s / "extract_provenance.json").write_text(json.dumps({"gpu": "NVIDIA A40"}))
    with pytest.raises(SystemExit, match="different GPU types"):
        _merge(grids, s, tmp_path / "out")
    (s / "extract_provenance.json").unlink()            # an unrecorded GPU is refused too
    with pytest.raises(SystemExit, match="not a finished extract directory"):
        _merge(grids, s, tmp_path / "out")
    assert not (tmp_path / "out" / "features.npz").exists()


def test_the_merge_refuses_parts_under_different_splits(grids, tmp_path):
    # a features file stamped with another split_id
    s = _copy_part(grids, tmp_path)
    z = dict(np.load(s / "features.npz"))
    z["split_id"] = np.array("0123456789ab")
    np.savez_compressed(s / "features.npz", **z)
    with pytest.raises(SystemExit, match="split_id"):
        _merge(grids, s, tmp_path / "out")
    # a part extracted under another ptq_split.json
    s2 = _copy_part(grids, tmp_path / "b")
    sp = splits.load_ptq_split(str(s2 / "ptq_split.json"))
    sp["calib_names"], sp["dev_names"] = sp["dev_names"], sp["calib_names"]
    del sp["split_id"]
    splits.write_ptq_split(sp, str(s2 / "ptq_split.json"))
    with pytest.raises(SystemExit, match="different splits"):
        _merge(grids, s2, tmp_path / "out")
    # test with val: not one partition
    with pytest.raises(SystemExit):
        _merge(grids, grids / "parts" / STUDENT / "grid_val", tmp_path / "out")
    assert not (tmp_path / "out" / "features.npz").exists()


def test_the_merge_refuses_a_policy_two_parts_disagree_on(grids, tmp_path):
    s = _copy_part(grids, tmp_path)
    blob = json.loads((s / "ptq_selected.json").read_text())
    t = json.loads((grids / "parts" / "teacher" / "grid" / "ptq_selected.json").read_text())
    spec = dict(t["selected"]["teacher::w4a4"]["spec"])
    spec["a_percentile"] = 12.5
    blob["selected"]["teacher::w4a4"] = {"spec": spec, "grid": []}
    (s / "ptq_selected.json").write_text(json.dumps(blob))
    with pytest.raises(SystemExit, match="different selected policies"):
        _merge(grids, s, tmp_path / "out")
    # the same policy in both parts is not a conflict
    blob["selected"]["teacher::w4a4"] = t["selected"]["teacher::w4a4"]
    (s / "ptq_selected.json").write_text(json.dumps(blob))
    _merge(grids, s, tmp_path / "out")


def test_the_merge_never_overwrites_a_grid(grids, tmp_path, capsys):
    with pytest.raises(SystemExit, match="never overwrites"):
        _merge(grids, grids / "parts" / STUDENT / "grid", grids / "merged" / "grid")
    with pytest.raises(SystemExit):
        merge_features.main(["--into", str(grids / "parts" / "teacher" / "grid"),
                             "--add", str(grids / "parts" / STUDENT / "grid" / "features.npz"),
                             "--out", str(tmp_path / "x")])
    assert "extract directories, or all as files" in capsys.readouterr().err


# ── review additions (each caught a surviving planted bug) ──────────────────
def _gpu_parts(grids, tmp_path, fs, gpu):
    """Copies of both parts of feature set `fs` whose provenance records `gpu`."""
    out = []
    for part in ("teacher", STUDENT):
        d = tmp_path / part / fs
        shutil.copytree(grids / "parts" / part / fs, d)
        p = d / "extract_provenance.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text()), gpu=gpu)))
        out.append(str(d))
    return out


def test_the_merged_provenance_records_the_parts_gpu_not_the_merge_nodes(grids, tmp_path):
    """The merge runs on a CPU node; the merged grid must still say which GPU its cells came
    from, or analyze's val/test check (and any later merge) cannot see a GPU mismatch."""
    for fs in ("grid", "grid_val"):
        parts = _gpu_parts(grids, tmp_path / "in", fs, "NVIDIA H100 80GB HBM3")
        merge_features.merge_grid(parts, str(tmp_path / "out" / fs))
        assert merge_features.extract_gpu(str(tmp_path / "out" / fs / "features.npz")) \
            == "NVIDIA H100 80GB HBM3"
    # and analyze refuses a merged val grid from another GPU type than the merged test grid
    prov = tmp_path / "out" / "grid_val" / "extract_provenance.json"
    prov.write_text(json.dumps(dict(json.loads(prov.read_text()), gpu="NVIDIA A40")))
    paths = [str(tmp_path / "out" / "grid" / "features.npz")]
    test = _analysis.load_features(paths, "teacher")
    with pytest.raises(SystemExit, match="different GPU types"):
        _analysis.load_val_features([str(tmp_path / "out" / "grid_val" / "features.npz")],
                                    "teacher", test, paths)


def test_the_merge_refuses_a_calibration_two_parts_disagree_on(grids, tmp_path):
    """Two parts holding calibration/<m>.npz with different contents: one model, two
    activation ranges, no way to tell which its cells used."""
    s = tmp_path / STUDENT / "grid"
    shutil.copytree(grids / "parts" / STUDENT / "grid", s)
    t_cal = grids / "parts" / "teacher" / "grid" / "calibration" / "teacher.npz"
    z = dict(np.load(t_cal))
    k = next(k for k in z if k.startswith("counts::"))
    z[k] = z[k] + 1
    np.savez_compressed(s / "calibration" / "teacher.npz", **z)
    with pytest.raises(SystemExit, match="calibration/teacher.npz differs"):
        merge_features.merge_grid([str(grids / "parts" / "teacher" / "grid"), str(s)],
                                  str(tmp_path / "out"))
    assert not (tmp_path / "out" / "features.npz").exists()
    # the same file in both parts is not a conflict
    shutil.copyfile(t_cal, s / "calibration" / "teacher.npz")
    merge_features.merge_grid([str(grids / "parts" / "teacher" / "grid"), str(s)],
                              str(tmp_path / "out"))


def test_the_merge_refuses_parts_whose_models_carry_different_configs(grids, tmp_path):
    """A student part rerun with another CONFIGS beside a reused teacher part would give a
    grid no single job produces: the endpoint at the missing config would lose its student
    (review of the unit)."""
    s = tmp_path / STUDENT / "grid"
    shutil.copytree(grids / "parts" / STUDENT / "grid", s)
    z = dict(np.load(s / "features.npz"))
    cells = [str(c) for c in z["cells"]]
    drop = next(c for c in cells if c.split("|")[1] != "fp")
    z.pop(drop.split("|")[3])
    z["cells"] = np.array([c for c in cells if c != drop])
    np.savez_compressed(s / "features.npz", **z)
    with pytest.raises(SystemExit, match="carry different configs"):
        merge_features.merge_grid([str(grids / "parts" / "teacher" / "grid"), str(s)],
                                  str(tmp_path / "out"))
    assert not (tmp_path / "out" / "features.npz").exists()

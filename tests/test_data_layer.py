"""The data layer (step 5): one path resolver, the Merlin scan index, check_data, the
admitted condition list.

Checked on a synthetic data tree in the agreed layout (data/README.md). The real index was
verified separately against the archive's 5,042 names on Hendrix (2026-11-04): same set,
same sorted order.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

from rsqr_eval.data import merlin_index, paths


def _vol(path, shape=(4, 5, 6)):
    import nibabel as nib
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4)), str(path))


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data/ tree: five scans on disk, of which three are in both tables."""
    root = tmp_path / "data"
    v = root / "merlin" / "merlin_data"
    for name in ("AC1.nii.gz", "AC2.nii.gz", "sub/AC3.nii", "AC4.nii.gz", "AC5.nii.gz"):
        _vol(v / name)
    (v / "teacher_cache").mkdir()
    (v / "teacher_cache" / "x.pt").write_bytes(b"not a volume")
    m = root / "merlin"
    # AC4 has no report row, AC5 no label row; AC9 has rows but no volume.
    pd.DataFrame({"study id": ["AC1", " AC2 ", "AC3", "AC5", "AC9", None],
                  "Findings": ["a", "", "c", "e", "z", "orphan"]}).to_excel(
        m / "reports_final.xlsx", index=False)
    pd.DataFrame({"VolumeName": ["AC1", "AC2.nii.gz ", "AC3", "AC4", "AC9"],
                  "cond_a": [1, 0, 1, 0, 1], "cond_b": [-1, -1, 0, 1, 0]}).to_csv(
        m / "zero_shot_findings_disease_cls.csv", index=False)
    pd.DataFrame({"VolumeName": ["AC1"]}).to_csv(m / "metadata.csv", index=False)
    s = root / "stl10" / "stl10_binary"
    s.mkdir(parents=True)
    for f in ("train_X.bin", "train_y.bin", "test_X.bin", "test_y.bin", "class_names.txt"):
        (s / f).write_bytes(b"")
    c = root / "checkpoints" / "Pillar0-AbdomenCT"
    c.mkdir(parents=True)
    for f in ("model.safetensors", "config.json", "multimodal_msa.py"):
        (c / f).write_text("")
    (c / "config_clip_mmatlas.py").write_text("WHERE = __file__\n")
    (c / "modeling_clip_mmatlas.py").write_text("from .config_clip_mmatlas import WHERE\n")
    t = root / "torch_home" / "hub" / "checkpoints"
    t.mkdir(parents=True)
    for f in ("resnet18-f37072fd.pth", "vit_b_16-c867db91.pth"):
        (t / f).write_bytes(b"")
    monkeypatch.setenv("RSQR_DATA", str(root))
    return root


def test_rsqr_data_moves_every_path(data, monkeypatch):
    assert paths.root() == data
    assert paths.merlin_labels() == data / "merlin" / "zero_shot_findings_disease_cls.csv"
    assert paths.pillar0_checkpoint() == data / "checkpoints" / "Pillar0-AbdomenCT"
    monkeypatch.delenv("RSQR_DATA")
    assert paths.root() == paths.REPO_ROOT / "data"


def test_the_index_keeps_scans_with_a_report_row_and_a_label_row(data):
    """METHOD A2, CT-CLIP's rule: a volume on disk, a non-null report id, a label row.
    `.nii` is accepted beside `.nii.gz`; non-volume files are ignored."""
    idx = merlin_index.build()
    assert idx.names == ["AC1", "AC2", "AC3"]
    assert [os.path.basename(p) for p, in idx.samples] == ["AC1.nii.gz", "AC2.nii.gz",
                                                           "AC3.nii"]


def test_ids_are_normalised_the_same_way_for_the_index_and_the_labels(data):
    """AC2's report id carries spaces and its label id a suffix: it is still one scan, in
    the index and with its own labels (not all -1)."""
    from rsqr_eval import labels
    assert "AC2" in merlin_index.build().names
    m, names = labels.load(["AC2"])
    assert names == ["cond_a", "cond_b"] and m.tolist() == [[0, -1]]


def test_the_index_is_in_scan_name_order_whatever_the_folders(data):
    """Moving volumes between folders must not reorder the universe: AC1 moved into a
    folder that sorts last by path still comes first."""
    v = data / "merlin" / "merlin_data"
    (v / "zz").mkdir()
    (v / "AC1.nii.gz").rename(v / "zz" / "AC1.nii.gz")
    assert merlin_index.build().names == ["AC1", "AC2", "AC3"]


def test_a_scan_found_twice_is_refused(data):
    _vol(data / "merlin" / "merlin_data" / "AC1.nii")
    with pytest.raises(SystemExit, match="found twice"):
        merlin_index.build()


def test_pillar0_names_and_code_come_from_the_data_tree(data, monkeypatch):
    """Scan names are the index's; the model code is imported from the checkpoint folder
    itself, not from a ~/.cache copy."""
    from rsqr_eval.models import pillar0
    ds = pillar0.build_dataset()
    assert [pillar0.sample_name(ds, i) for i in range(len(ds))] == ["AC1", "AC2", "AC3"]
    monkeypatch.setattr(pillar0, "REPO", str(paths.pillar0_checkpoint()))
    for k in [k for k in sys.modules if k.startswith(pillar0._REMOTE_PKG)]:
        monkeypatch.delitem(sys.modules, k)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)   # whatever the test env says
    modeling, config = pillar0._remote_modules()
    assert not (paths.pillar0_checkpoint() / "__pycache__").exists(), "wrote under data/"
    assert sys.dont_write_bytecode is False                  # restored
    assert config.WHERE == str(paths.pillar0_checkpoint() / "config_clip_mmatlas.py")
    assert modeling.WHERE == config.WHERE
    for k in [k for k in sys.modules if k.startswith(pillar0._REMOTE_PKG)]:
        monkeypatch.delitem(sys.modules, k)


def test_check_data_passes_on_a_complete_tree_and_fails_on_a_gap(data, capsys):
    from rsqr_eval import check_data
    check_data.main(["--open", "3"])
    out = capsys.readouterr().out
    assert "5 volume files, 3 in the index" in out and "all checks passed" in out
    (data / "torch_home" / "hub" / "checkpoints" / "vit_b_16-c867db91.pth").unlink()
    with pytest.raises(SystemExit, match="FAILED: torch_home"):
        check_data.main(["--only", "torch_home,stl10"])


def test_check_data_refuses_a_label_value_that_is_not_a_label(data):
    from rsqr_eval import check_data
    f = data / "merlin" / "zero_shot_findings_disease_cls.csv"
    pd.read_csv(f).assign(cond_a=[1, 0, 2, 0, 1]).to_csv(f, index=False)
    with pytest.raises(SystemExit, match="only -1 / 0 / 1"):
        check_data.main(["--only", "merlin"])


def test_the_splits_step_writes_the_admitted_condition_list(data, tmp_path, monkeypatch):
    """Universe from the index; the list every analysis stage reads (METHOD A5)."""
    from rsqr_eval import labels, splits
    out = tmp_path / "seeds"
    monkeypatch.setattr(sys, "argv", ["splits", "--out", str(out), "--n-holdout", "2",
                                      "--replicates", "2", "--min-pos", "1",
                                      "--min-neg", "0"])
    splits.main()
    blob = json.loads((out / "conditions.json").read_text())
    assert (blob["min_pos"], blob["min_neg"], blob["n_replicates"]) == (1, 0, 2)
    man = json.loads((out / "splits_manifest.json").read_text())
    want = [c for c in ("cond_a", "cond_b")
            if all(r["counts"][c][0] >= 1 for r in man["replicates"])]
    assert blob["admitted"] == want
    assert labels.resolve_conditions(str(out / "conditions.json")) == want
    for i in (1, 2):
        sp = json.loads((out / f"r{i}" / "split.json").read_text())
        assert sorted(sp["holdout_names"] + sp["fit_names"]) == ["AC1", "AC2", "AC3"]


def test_the_analysis_stages_require_the_condition_list(tmp_path, capsys):
    from rsqr_eval import probe_rank_grid
    with pytest.raises(SystemExit):
        probe_rank_grid.main(["--features", "f.npz", "--fit-features", "v.npz",
                              "--out", str(tmp_path)])
    assert "--conditions is required" in capsys.readouterr().err

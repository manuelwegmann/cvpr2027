"""CPU tests of ctrate.py on a fake CT-RATE folder (no volumes are read, no model is built)."""
import argparse
import csv
import json

import numpy as np
import pytest

import ctrate

CONDS = ["Cardiomegaly", "Rare finding"]


def _fake(tmp_path, n_fit=120, n_score=110, seed=0):
    """A data root with tiny 'volumes', label files and a manifest. Cardiomegaly is
    balanced; 'Rare finding' has too few positives to be admitted."""
    rng = np.random.default_rng(seed)
    root, rows = tmp_path / "ctrate", []
    labels = {"train": [], "valid": []}
    for split, n in (("train", n_fit), ("valid", n_score)):
        for i in range(n):
            vol = f"{split}_{i}_a_1.nii.gz"
            path = f"dataset/{split}_fixed/{split}_{i}/{split}_{i}_a/{vol}"
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(b"x" * 10)
            rows.append(dict(split=split, patient=f"{split}_{i}", study=f"{split}_{i}_a",
                             volume=vol, path=path, bytes=10, sha256="", manufacturer="Philips",
                             kernel="B", series_description=""))
            labels[split].append([vol, int(i % 2), int(i < 3)])
    man = tmp_path / "manifest.csv"
    with man.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for split, f in ctrate.LABEL_FILES.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        with (root / f).open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["VolumeName", *CONDS])
            w.writerows(labels[split])
    return root, man


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root, man = _fake(tmp_path)
    monkeypatch.setattr(ctrate, "_data_root", lambda: root)
    return root, man, tmp_path / "out"


def test_scans_lists_and_admission(fake):
    root, man, out = fake
    ctrate.make_scans(out, manifest=man, root=root)
    s = json.load(open(out / "scans.json"))
    c = json.load(open(out / "conditions.json"))
    assert s["fit"][:2] == ["train_0_a_1", "train_1_a_1"] and len(s["fit"]) == 120
    assert s["score"][0] == "valid_0_a_1" and len(s["score"]) == 110
    assert c["admitted"] == ["Cardiomegaly"]
    assert {d["condition"]: d["n_pos"] for d in c["counts_score"]} == {"Cardiomegaly": 55,
                                                                      "Rare finding": 3}
    with pytest.raises(SystemExit, match="fixed once"):
        ctrate.make_scans(out, manifest=man, root=root)


def test_scans_refuses_wrong_size(fake):
    root, man, out = fake
    next(root.rglob("*.nii.gz")).write_bytes(b"short")
    with pytest.raises(SystemExit, match="wrong size"):
        ctrate.make_scans(out, manifest=man, root=root)


def test_lists_refuse_changed_manifest(fake):
    root, man, out = fake
    ctrate.make_scans(out, manifest=man, root=root)
    man.write_text(man.read_text() + "\n")
    with pytest.raises(SystemExit, match="changed"):
        ctrate._lists(argparse.Namespace(out=str(out)))


def test_probe_and_report(fake):
    """A feature that carries the label gives AUROC 1; pure noise about 0.5."""
    from bbc.extract import _save
    root, man, out = fake
    ctrate.make_scans(out, manifest=man, root=root)
    s = json.load(open(out / "scans.json"))
    names = s["fit"] + s["score"]
    y = np.array([int(n.split("_")[1]) % 2 for n in names])
    rng = np.random.default_rng(1)
    X = rng.normal(size=(len(names), 8))
    X[:, 0] += 5 * y
    (out / "features").mkdir()
    _save(str(out / "features" / "teacher.npz"), names, {"fp": list(X.astype(np.float32))})
    ctrate.probe(argparse.Namespace(out=str(out), jobs=1))
    import pandas as pd
    r = pd.read_csv(out / "probe_results.csv")
    assert list(r.condition) == ["Cardiomegaly"] and list(r.cell) == ["fp"]
    assert r.auroc[0] > 0.99 and r.n_pos_score[0] == 55 and r.n_neg_fit[0] == 60
    md = (out / "summary.md").read_text()
    assert "| published Merlin | fp |" in md and "Cardiomegaly | 60 / 60 | 55 / 55" in md


def test_probe_refuses_wrong_order(fake):
    from bbc.extract import _save
    root, man, out = fake
    ctrate.make_scans(out, manifest=man, root=root)
    s = json.load(open(out / "scans.json"))
    names = s["score"] + s["fit"]
    (out / "features").mkdir()
    _save(str(out / "features" / "teacher.npz"), names,
          {"fp": list(np.zeros((len(names), 4), np.float32))})
    with pytest.raises(SystemExit, match="order"):
        ctrate.probe(argparse.Namespace(out=str(out), jobs=1))


def test_real_manifest_shape():
    """The committed manifest: one volume per patient, 5,000 fit and 1,203 score."""
    m = ctrate.read_manifest()
    assert len(m["fit"]) == 5000 and len(m["score"]) == 1203
    pats = [r["patient"] for s in m.values() for r in s]
    assert len(pats) == len(set(pats))


def test_quant_probe_report_in_eval_dir(fake, tmp_path, monkeypatch):
    """noupdate and main3 features under --eval-dir quant: the lists stay in <out>, the
    teacher fp outputs are not touched, the summary holds the Merlin means and main3 minus
    noupdate per cell."""
    from bbc.extract import _save
    import pandas as pd
    root, man, out = fake
    ctrate.make_scans(out, manifest=man, root=root)
    s = json.load(open(out / "scans.json"))
    names = s["fit"] + s["score"]
    y = np.array([int(n.split("_")[1]) % 2 for n in names])
    rng = np.random.default_rng(2)
    cells = [f"w{w}a{a}" for w, a in ctrate.QUANT_CELLS]
    for m, signal in (("noupdate", (5, 2, 0)), ("main3", (5, 5, 5))):
        X = {}
        for k, g in zip(cells, signal):
            x = rng.normal(size=(len(names), 8))
            x[:, 0] += g * y
            X[k] = list(x.astype(np.float32))
        (out / "quant" / "features").mkdir(parents=True, exist_ok=True)
        _save(str(out / "quant" / "features" / f"{m}.npz"), names, X)
    # the Merlin evaluations the report reads its reference means from
    for m in ("noupdate", "main3"):
        d = tmp_path / "runs" / m / "ev"
        d.mkdir(parents=True)
        pd.DataFrame({"model": ["student"] * 3 + ["teacher"], "cell": cells + ["w2a4"],
                      "condition": ["c1"] * 4, "auroc": [0.9, 0.8, 0.7, 0.1]}
                     ).to_csv(d / "probe_results.csv", index=False)
    monkeypatch.setattr(ctrate, "REPO", tmp_path)
    monkeypatch.setattr(ctrate, "SOURCES", {m: (f"runs/{m}", "ev") for m in ("noupdate", "main3")})
    ctrate.probe(argparse.Namespace(out=str(out), jobs=1, eval_dir="quant"))
    assert not (out / "probe_results.csv").exists()
    r = pd.read_csv(out / "quant" / "probe_results.csv")
    assert set(r.model) == {"noupdate", "main3"} and set(r.cell) == set(cells)
    a = r.set_index(["model", "cell"]).auroc
    assert a["main3", "w2a4"] > 0.99 and abs(a["noupdate", "w2a4"] - 0.5) < 0.15
    md = (out / "quant" / "summary.md").read_text()
    line = next(l for l in md.splitlines() if l.startswith("| no-update teacher (1 / 1 "))
    assert line.endswith("| 0.700 |") and "| 0.900 |" in line
    assert "| w2a4 | +" in md and "| 1/1 |" in md
    assert "Δ w8a8" in md and "| published Merlin | fp |" not in md


def test_check_source():
    from rsqr.ptq import QuantSpec
    specs = ctrate.quant_specs(99.9)
    ref = {"student_sha256": "ab" * 32, "activation_ranges": "observers: ...",
           "quant_specs": {f"w{w}a{a}": QuantSpec(w_bits=w, a_bits=a, w_policy="mse",
                                                   a_policy="percentile", a_percentile=99.9
                                                   ).to_dict() for w, a in ctrate.QUANT_CELLS}}
    ctrate.check_source("noupdate", "ab" * 32, specs, ref)
    with pytest.raises(SystemExit, match="sha256"):
        ctrate.check_source("noupdate", "cd" * 32, specs, ref)
    with pytest.raises(SystemExit, match="observers"):
        ctrate.check_source("noupdate", "ab" * 32, specs,
                            {**ref, "activation_ranges": "calibrated: ..."})
    with pytest.raises(SystemExit, match="differs"):
        ctrate.check_source("noupdate", "ab" * 32, ctrate.quant_specs(99.0), ref)


@pytest.mark.parametrize("m", ["noupdate", "main3"])
def test_real_sources(m):
    """The real checkpoints are the ones their Merlin evaluations used, with these specs."""
    from bbc.extract import sha256
    run, ck, ref_f = ctrate._source(m)
    if not ck.exists():
        pytest.skip(f"no {ck}")
    ref = json.load(open(ref_f))
    ctrate.check_source(m, sha256(ck), ctrate.quant_specs(ref["observers"]["percentile"]), ref)

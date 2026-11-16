"""bbc.quant: published weights at W4A4, probe fit on val, scored on test. CPU only."""

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(3, 8)
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        return self.head(torch.relu(self.stem(x.flatten(1))))


def _env(monkeypatch, tmp_path, val, test, calib):
    from bbc import models, quant
    from rsqr_eval.data import merlin_index
    torch.manual_seed(0)
    toy = _Toy().eval()

    def pre(p):
        i = float(Path(p).name.split(".")[0][2:])
        return torch.tensor([[i, np.sin(i), -0.5 * i]], dtype=torch.float32)

    spec = models.Backbone(name="merlin", feat_dim=4, build=lambda: copy.deepcopy(toy),
                           preprocess=pre, checkpoint=str(tmp_path / "w.bin"),
                           source="test", features="head", preprocessing="none")
    (tmp_path / "w.bin").write_bytes(b"x")
    monkeypatch.setattr(models, "get", lambda n: spec)
    monkeypatch.setattr(quant, "exempt_for", lambda m: ("stem",))
    monkeypatch.setattr(merlin_index, "build", lambda: merlin_index.MerlinIndex(
        [(str(tmp_path / f"{n}.nii.gz"),) for n in val + test]))
    out = tmp_path / "run"
    (out / "quant").mkdir(parents=True)
    json.dump({"val": val, "test": test, "calib": calib},
              open(out / "quant" / "scans.json", "w"))
    return quant, out, toy, pre


def test_extract_fp_exact_w4a4_as_ptq_and_resumes(monkeypatch, tmp_path):
    from bbc import extract as bx
    from rsqr.ptq import calibrate, quantized_forward
    val = [f"AC{i}" for i in range(6)]
    test = [f"AC{i}" for i in range(10, 15)]
    calib = val[:3]
    quant, out, toy, pre = _env(monkeypatch, tmp_path, val, test, calib)
    args = ["extract", "--model", "merlin", "--out", str(out), "--workers", "0",
            "--allow-cpu", "--save-every", "4"]

    real_save, calls = bx._save, {"n": 0}

    def crashing_save(path, done, feats):
        real_save(path, done, feats)
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt
    monkeypatch.setattr(bx, "_save", crashing_save)
    with pytest.raises(KeyboardInterrupt):
        quant.main(args)
    fdir = out / "quant" / "features"
    assert (fdir / "merlin.partial.npz").exists() and (fdir / "merlin.calib.npz").exists()
    monkeypatch.setattr(bx, "_save", real_save)
    quant.main(args)

    z = np.load(fdir / "merlin.npz")
    names = val + test
    assert list(z["names"]) == names and sorted(z.files) == ["X_fp", "X_w4a4", "names"]
    X = torch.cat([pre(f"{n}.nii.gz") for n in names])
    with torch.no_grad():
        np.testing.assert_allclose(z["X_fp"], toy(X).numpy(), rtol=1e-6)
        # The reference: calibrate on the calib scans only, then quantize at the spec.
        ref = copy.deepcopy(toy)
        cal = calibrate(ref, [pre(f"{n}.nii.gz") for n in calib], n_batches=-1)
        with quantized_forward([ref], quant.qspec(), cal, exempt=("stem",), exempt_bits=8):
            want = torch.cat([ref(X[i:i + 1]) for i in range(len(names))]).numpy()
    np.testing.assert_allclose(z["X_w4a4"], want, rtol=1e-5, atol=1e-6)
    assert not np.allclose(z["X_w4a4"], z["X_fp"])
    prov = json.load(open(fdir / "merlin.json"))
    assert prov["exempt_layers"] == ["stem"] and prov["calibration"]["n_scans"] == 3
    assert prov["quant_spec"]["w_policy"] == "mse"
    assert prov["quant_spec"]["a_percentile"] == 99.0
    assert prov["n_val"] == 6 and prov["n_test"] == 5


def test_qspec_is_w4a4_mse_p99():
    from bbc.quant import qspec
    q = qspec()
    assert (q.tag, q.w_policy, q.a_policy, q.a_percentile) == ("w4a4", "mse",
                                                               "percentile", 99.0)


def test_probe_fits_on_val_scores_on_test(tmp_path):
    from bbc import quant
    rng = np.random.default_rng(0)
    nv, nt = 200, 150
    val = [f"AC{i:04d}" for i in range(nv)]
    test = [f"AC{i:04d}" for i in range(nv, nv + nt)]
    y = rng.integers(0, 2, nv + nt)
    lab = np.where(rng.random(nv + nt) < 0.1, -1, y)
    pd.DataFrame({"study id": val + test, "cond_a": lab}).to_csv(tmp_path / "labels.csv",
                                                               index=False)
    json.dump({"admitted": ["cond_a"]}, open(tmp_path / "conditions.json", "w"))
    q = tmp_path / "quant"
    (q / "features").mkdir(parents=True)
    json.dump({"val": val, "test": test, "calib": val[:5]}, open(q / "scans.json", "w"))
    good = y[:, None] * 1.5 + rng.normal(size=(nv + nt, 6))
    noise = rng.normal(size=(nv + nt, 6))
    np.savez(q / "features" / "merlin.npz", names=np.array(val + test), X_fp=good,
             X_w4a4=noise)
    summ = quant.probe(str(tmp_path), str(tmp_path / "labels.csv"), n_folds=3, repeats=2)
    res = pd.read_csv(q / "probe_results.csv").set_index("precision")
    assert set(res.model) == {"merlin"} and len(res) == 2
    assert res.loc["fp", "n_pos_test"] + res.loc["fp", "n_neg_test"] == (lab[nv:] != -1).sum()
    assert res.loc["fp", "n_pos_val"] + res.loc["fp", "n_neg_val"] == (lab[:nv] != -1).sum()
    assert res.loc["fp", "auroc"] > 0.9 and 0.3 < res.loc["w4a4", "auroc"] < 0.7
    assert summ.iloc[0]["quantized - fp"] < -0.2
    assert "cond_a" in (q / "summary.md").read_text()

    # The test labels choose nothing: flipping them changes only the test AUROC.
    from rsqr_eval.probing import folds_for, val_fit_auc
    mv, mt = lab[:nv] != -1, lab[nv:] != -1
    yv, yt = lab[:nv][mv], lab[nv:][mt]
    folds = folds_for(yv, 3, 2, quant.SEED)
    r1, _ = val_fit_auc(good[:nv][mv], yv, good[nv:][mt], yt, folds)
    r2, _ = val_fit_auc(good[:nv][mv], yv, good[nv:][mt], 1 - yt, folds)
    assert r1["best_C"] == r2["best_C"] and abs(r1["auc"] + r2["auc"] - 1) < 1e-9


def test_merlin_stem_exemption_names_the_first_conv():
    from bbc.models.merlin import MerlinImageEncoder, architecture
    from bbc.quant import exempt_for
    from rsqr.ptq import QUANTIZABLE
    net = MerlinImageEncoder(architecture()).eval()
    q = [n for n, m in net.named_modules() if isinstance(m, QUANTIZABLE)]
    assert exempt_for("merlin") == ("i3.conv1",) and "i3.conv1" in q
    # The stem is the first layer the forward runs.
    seen = []
    hs = [m.register_forward_pre_hook(lambda m, i, n=n: seen.append(n))
          for n, m in net.named_modules() if isinstance(m, QUANTIZABLE)]
    with torch.no_grad():
        net(torch.zeros(1, 1, 32, 32, 16))
    for h in hs:
        h.remove()
    assert seen[0] == "i3.conv1"
    # The fc head is never run: the features stop at the average pool.
    assert not any(s.startswith("i3.fc") for s in seen)


def test_pillar0_exemptions_match_real_layers():
    from rsqr_eval.data import paths
    if not Path(paths.pillar0_checkpoint()).exists():
        pytest.skip("no Pillar-0 checkpoint")
    from fnmatch import fnmatch
    from bbc.models import pillar0
    from bbc.quant import exempt_for
    from rsqr.ptq import QUANTIZABLE
    net = pillar0.build()
    q = [n for n, m in net.named_modules() if isinstance(m, QUANTIZABLE)]
    for pat in exempt_for("pillar0"):
        assert any(fnmatch(n, pat) for n in q), pat


def test_extra_bits_skip_fp_reuse_calibration(monkeypatch, tmp_path):
    """--bits w3a3,w2a4 --skip-fp: only the quantized columns, in their own file, from the
    calibration the default run saved (not recalibrated), each equal to rsqr.ptq at its spec."""
    from rsqr.ptq import Calibration, quantized_forward
    val = [f"AC{i}" for i in range(4)]
    test = [f"AC{i}" for i in range(10, 13)]
    quant, out, toy, pre = _env(monkeypatch, tmp_path, val, test, val[:2])
    base = ["extract", "--model", "merlin", "--out", str(out), "--workers", "0",
            "--allow-cpu"]
    quant.main(base)
    fdir = out / "quant" / "features"
    cal_file = fdir / "merlin.calib.npz"
    before = cal_file.read_bytes()

    import rsqr.ptq as ptq
    monkeypatch.setattr(ptq, "calibrate", lambda *a, **k: pytest.fail("recalibrated"))
    quant.main(base + ["--bits", "w3a3,w2a4", "--skip-fp"])
    assert cal_file.read_bytes() == before
    z = np.load(fdir / "merlin.w3a3+w2a4.npz")
    assert sorted(z.files) == ["X_w2a4", "X_w3a3", "names"]
    assert list(z["names"]) == val + test
    X = torch.cat([pre(f"{n}.nii.gz") for n in val + test])
    cal = Calibration.load(str(cal_file))
    for tag in ("w3a3", "w2a4"):
        ref = copy.deepcopy(toy)
        with torch.no_grad(), quantized_forward([ref], quant.qspec(tag), cal,
                                                exempt=("stem",), exempt_bits=8):
            want = torch.cat([ref(X[i:i + 1]) for i in range(len(X))]).numpy()
        np.testing.assert_allclose(z[f"X_{tag}"], want, rtol=1e-5, atol=1e-6)
    assert not np.allclose(z["X_w3a3"], z["X_w2a4"])
    prov = json.load(open(fdir / "merlin.w3a3+w2a4.json"))
    assert prov["precisions"] == ["w3a3", "w2a4"]
    assert prov["quant_specs"]["w2a4"]["w_bits"] == 2
    assert prov["quant_specs"]["w2a4"]["a_bits"] == 4
    # The default file is untouched.
    assert sorted(np.load(fdir / "merlin.npz").files) == ["X_fp", "X_w4a4", "names"]


def test_variants_and_specs():
    from bbc.quant import qspec, variants_of
    assert variants_of(["w4a4"]) == (["fp", "w4a4"], "")
    assert variants_of(["w3a3", "w2a4"], fp=False) == (["w3a3", "w2a4"], ".w3a3+w2a4")
    q = qspec("w2a4")
    assert (q.w_bits, q.a_bits, q.w_policy, q.a_percentile) == (2, 4, "mse", 99.0)
    with pytest.raises(SystemExit):
        qspec("w4afp")


def test_probe_merges_files_and_refuses_duplicates(tmp_path):
    from bbc import quant
    rng = np.random.default_rng(1)
    nv, nt = 160, 120
    val = [f"AC{i:04d}" for i in range(nv)]
    test = [f"AC{i:04d}" for i in range(nv, nv + nt)]
    y = rng.integers(0, 2, nv + nt)
    pd.DataFrame({"study id": val + test, "cond_a": y}).to_csv(tmp_path / "labels.csv",
                                                             index=False)
    json.dump({"admitted": ["cond_a"]}, open(tmp_path / "conditions.json", "w"))
    q = tmp_path / "quant"
    (q / "features").mkdir(parents=True)
    json.dump({"val": val, "test": test, "calib": val[:5]}, open(q / "scans.json", "w"))
    f = lambda s: y[:, None] * s + rng.normal(size=(nv + nt, 5))   # noqa: E731
    nm = np.array(val + test)
    np.savez(q / "features" / "merlin.npz", names=nm, X_fp=f(2.0), X_w4a4=f(1.0))
    np.savez(q / "features" / "merlin.w3a3+w2a4.npz", names=nm, X_w3a3=f(0.5),
             X_w2a4=f(0.0))
    np.savez(q / "features" / "merlin.calib.npz", junk=np.zeros(1))
    np.savez(q / "features" / "merlin.x.partial.npz", names=nm[:2], X_w8a8=f(1)[:2])
    summ = quant.probe(str(tmp_path), str(tmp_path / "labels.csv"), n_folds=3, repeats=1)
    res = pd.read_csv(q / "probe_results.csv")
    assert list(res.precision) == ["fp", "w4a4", "w3a3", "w2a4"]
    assert list(summ.precision) == ["w4a4", "w3a3", "w2a4"]
    a = res.set_index("precision").auroc
    assert a["fp"] > a["w2a4"] and 0.3 < a["w2a4"] < 0.7
    md = (q / "summary.md").read_text()
    assert "merlin:w2a4-fp" in md and "merlin:w3a3" in md

    np.savez(q / "features" / "merlin.w4a4.npz", names=nm, X_w4a4=f(1.0))
    with pytest.raises(SystemExit, match="in both"):
        quant.probe(str(tmp_path), str(tmp_path / "labels.csv"), n_folds=3, repeats=1)

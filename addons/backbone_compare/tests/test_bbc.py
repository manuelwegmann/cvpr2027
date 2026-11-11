"""Tests for the backbone-comparison add-on.

    cd addons/backbone_compare && PYTHONPATH=.:.pylib ../../.venv/bin/python -m pytest tests -q

CPU only. Tests needing the downloaded weights or the Merlin data skip without them.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

HERE = Path(__file__).parent


def _have(p):
    return Path(p).exists()


# ── nnFoundation ───────────────────────────────────────────────────────────

def test_rope_matches_timm_1_0_22():
    """The 3-D RoPE table equals timm 1.0.22's RotaryEmbeddingCat (the version
    dynamic_network_architectures was written against), fixture generated with it."""
    from bbc.models.nnfoundation import RopeCat3D
    ref = np.load(HERE / "fixtures" / "rope_timm1022_d44_f345_r24.npy")
    got = RopeCat3D(44, in_pixels=False, feat_shape=(3, 4, 5),
                    ref_feat_shape=(24, 24, 24)).get_embed().numpy()
    assert got.shape == ref.shape and np.array_equal(got, ref)


def test_body_bbox_finds_body_and_ignores_table():
    from bbc.models.nnfoundation import body_bbox
    hu = np.full((40, 60, 80), -1000.0, np.float32)
    hu[10:30, 10:50, 20:60] = 40.0           # body
    hu[5:35, 55:57, 0:80] = 200.0            # a thin "table", separate component
    sl = body_bbox(hu, margin=0.0, step=1)
    assert sl == (slice(10, 30), slice(10, 50), slice(20, 60))
    sl = body_bbox(hu, margin=0.1, step=1)   # 5% of the extent per side
    assert sl == (slice(9, 31), slice(8, 52), slice(18, 62))
    assert body_bbox(np.full((4, 4, 4), -1000.0)) == (slice(0, 4),) * 3


def test_nnfoundation_preprocess(tmp_path):
    import SimpleITK as sitk
    from bbc.models.nnfoundation import PATCH, preprocess
    vol = np.full((50, 64, 64), -1000, np.int16)
    vol[5:45, 8:56, 8:56] = 30
    img = sitk.GetImageFromArray(vol)
    img.SetSpacing((0.8, 0.8, 2.5))
    p = tmp_path / "AC0.nii.gz"
    sitk.WriteImage(img, str(p))
    x = preprocess(str(p))
    assert tuple(x.shape) == (1, *PATCH) and x.dtype == torch.float32
    assert torch.isfinite(x).all()


# ── Merlin ─────────────────────────────────────────────────────────────────

def test_merlin_wrapper_equals_original_forward():
    """The wrapper (no gradient checkpointing, [B, 2048] out) computes exactly what the
    vendored I3ResNet.forward returns with ImageEmbedding=True."""
    from bbc.models.merlin import MerlinImageEncoder, architecture
    torch.manual_seed(0)
    i3 = architecture().eval()
    x = torch.rand(2, 1, 64, 64, 32)
    with torch.no_grad():
        ref = i3(x)                              # [1, B, 2048]
        got = MerlinImageEncoder(i3)(x)          # [B, 2048]
    assert tuple(ref.shape) == (1, 2, 2048) and tuple(got.shape) == (2, 2048)
    assert torch.equal(ref[0], got)


# ── weights (skip without the downloads) ───────────────────────────────────

@pytest.mark.parametrize("name", ["merlin", "nnfoundation_cnn", "nnfoundation_vit"])
def test_weights_load_and_randomize(name):
    from bbc import models
    from rsqr_eval.extract import randomize
    spec = models.get(name)
    if not _have(spec.checkpoint):
        pytest.skip(f"no {spec.checkpoint} (fetch_weights.sh)")
    m = spec.build()                              # strict loads inside
    assert not m.training
    r = randomize(spec.build(), seed=0)
    pm, pr = dict(m.named_parameters()), dict(r.named_parameters())
    changed = sum(not torch.equal(pm[k], pr[k]) for k in pm)
    assert changed == len(pm), f"{len(pm) - changed} parameters survived randomize"


# ── extract: resume and ordering, on a toy backbone ────────────────────────

class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 4)

    def forward(self, x):
        return self.lin(x.flatten(1))


def _toy_env(monkeypatch, tmp_path, names):
    from bbc import extract, models
    from rsqr_eval.data import merlin_index
    torch.manual_seed(123)        # not a randomize() seed, or "random" == "pretrained"
    toy = _Toy()
    spec = models.Backbone(
        name="toy", feat_dim=4, build=lambda: __import__("copy").deepcopy(toy).eval(),
        preprocess=lambda p: torch.tensor([[float(Path(p).name.split(".")[0][2:]), 1.0,
                                            -1.0]]),
        checkpoint=str(tmp_path / "w.bin"), source="test", features="lin",
        preprocessing="none")
    (tmp_path / "w.bin").write_bytes(b"x")
    monkeypatch.setattr(models, "get", lambda n: spec)
    monkeypatch.setattr(models, "NAMES", ("toy",))
    monkeypatch.setattr(merlin_index, "build", lambda: merlin_index.MerlinIndex(
        [(str(tmp_path / f"{n}.nii.gz"),) for n in names]))
    out = tmp_path / "run"
    out.mkdir()
    json.dump({"names": names}, open(out / "scans.json", "w"))
    return extract, out, toy


def test_extract_writes_ordered_features_and_resumes(monkeypatch, tmp_path):
    names = [f"AC{i}" for i in range(7)]
    extract, out, toy = _toy_env(monkeypatch, tmp_path, names)
    args = ["--model", "toy", "--out", str(out), "--workers", "0", "--allow-cpu",
            "--save-every", "3", "--random-seeds", "0,1"]

    # Simulate a crash after the first save: the partial file holds 3 scans.
    real_save = extract._save
    calls = {"n": 0}

    def crashing_save(path, done, feats):
        real_save(path, done, feats)
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt
    monkeypatch.setattr(extract, "_save", crashing_save)
    with pytest.raises(KeyboardInterrupt):
        extract.main(args)
    assert (out / "features" / "toy.partial.npz").exists()
    monkeypatch.setattr(extract, "_save", real_save)
    extract.main(args)

    z = np.load(out / "features" / "toy.npz")
    assert list(z["names"]) == names
    assert sorted(z.files) == ["X_pretrained", "X_random_s0", "X_random_s1", "names"]
    with torch.no_grad():
        want = toy(torch.tensor([[float(i), 1.0, -1.0] for i in range(7)])).numpy()
    np.testing.assert_allclose(z["X_pretrained"], want, rtol=1e-6)
    assert not np.allclose(z["X_random_s0"], z["X_pretrained"])
    assert not np.allclose(z["X_random_s0"], z["X_random_s1"])
    assert not (out / "features" / "toy.partial.npz").exists()
    prov = json.load(open(out / "features" / "toy.json"))
    assert prov["n_scans"] == 7 and prov["non_finite_rows"] == 0

    # Smoke runs never touch features/.
    extract.main(args + ["--max-scans", "2"])
    assert list(np.load(out / "features_smoke" / "toy.npz")["names"]) == names[:2]


# ── probe, end to end on synthetic features ────────────────────────────────

def test_probe_end_to_end(tmp_path):
    from bbc import probe
    rng = np.random.default_rng(0)
    n = 240
    names = [f"AC{i:04d}" for i in range(n)]
    y = rng.integers(0, 2, n)
    lab = np.where(rng.random(n) < 0.1, -1, y)          # 10% masked
    pd = __import__("pandas")
    pd.DataFrame({"study id": names, "cond_a": lab, "cond_b": 1 - y}).to_csv(
        tmp_path / "labels.csv", index=False)
    json.dump({"names": names}, open(tmp_path / "scans.json", "w"))
    json.dump({"admitted": ["cond_a"]}, open(tmp_path / "conditions.json", "w"))
    (tmp_path / "features").mkdir()
    signal = y[:, None] * 1.5 + rng.normal(size=(n, 8))
    noise = rng.normal(size=(n, 8))
    np.savez(tmp_path / "features" / "good.npz", names=np.array(names),
             X_pretrained=signal, X_random_s0=noise)
    np.savez(tmp_path / "features" / "bad.partial.npz", names=np.array(names[:3]),
             X_pretrained=noise[:3])
    gain = probe.run(str(tmp_path), str(tmp_path / "labels.csv"), n_folds=3, inner=3,
                     jobs=1)
    res = pd.read_csv(tmp_path / "probe_results.csv")
    assert set(res.model) == {"good"} and len(res) == 2
    assert int(res.n_pos.iloc[0] + res.n_neg.iloc[0]) == int((lab != -1).sum())
    a = res.set_index("init").auroc
    assert a["pretrained"] > 0.9 and 0.3 < a["random_s0"] < 0.7
    assert gain.iloc[0]["gain"] > 0.2
    assert (tmp_path / "summary.md").read_text().count("|") > 10


# ── real data (skip without it) ────────────────────────────────────────────

def test_test_split_and_conditions():
    from rsqr_eval.data import paths
    if not _have(paths.merlin_reports()):
        pytest.skip("no Merlin tables")
    from bbc import scans
    names = scans.test_names()
    assert len(names) == 5082 and names == sorted(names)
    admitted, counts = scans.admit(names)
    assert len(counts) == 30 and len(admitted) == 23
    for c in ("abdominal_aortic_aneurysm", "appendicitis", "hepatic_steatosis"):
        assert c not in admitted

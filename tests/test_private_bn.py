"""The private-BN procedure in the package: rsqr.fit(bn="private", w_clip="mse",
checkpoint="final"), rsqr.quantized and rsqr.load_student. CPU, tiny models."""

import json

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import rsqr
from rsqr.private_bn import Cell, PrivateBN, cells_in

CELLS = [(4, 4), (4, 5), (5, 4), (5, 5)]


class _Feats(Dataset):
    def __init__(self, n=80, dim=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, dim, generator=g) * 2 + 0.5

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], 0


def _bn_model(seed=0):
    """Linear -> BN -> GELU -> Linear, with non-trivial published statistics."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32), nn.GELU(), nn.Linear(32, 8))
    m.train()
    with torch.no_grad():
        for _ in range(10):
            m(torch.randn(8, 16) * 2 + 0.5)
    return m.eval()


@pytest.fixture(autouse=True)
def _reset_cell():
    yield
    Cell.now = None


def _fit(tmp_path, model=None, **kw):
    kw = {"w_bits": (4, 5), "a_bits": (4, 5), "batch_size": 2, "max_steps": 6,
          "val_every": 3, "lr": 1e-2, "device": torch.device("cpu"), "num_workers": 0,
          "output_dir": str(tmp_path), "bn": "private", "w_clip": "mse",
          "checkpoint": "final", **kw}
    return rsqr.fit(_bn_model() if model is None else model, _Feats(), **kw)


def test_private_bn_replaces_bn_and_moves_only_grid_cells(tmp_path):
    model = _bn_model()
    pub = {k: v.clone() for k, v in model.state_dict().items() if "running" in k}
    s = _fit(tmp_path, model=model)
    bns = [m for m in s.modules() if isinstance(m, PrivateBN)]
    assert len(bns) == 1 and sorted(bns[0].cells) == CELLS
    assert not any(isinstance(m, nn.BatchNorm1d) for m in s.modules())
    assert isinstance(model[1], nn.BatchNorm1d), "the caller's model is untouched"
    sd = s.state_dict()
    for k, v in pub.items():                       # FP statistics stay the published ones
        assert torch.equal(sd[k], v)
    moved = [c for c in CELLS if not torch.equal(bns[0].stats(c)[1], pub["1.running_var"])]
    assert moved                                   # at least one drawn cell was updated
    r = json.loads((tmp_path / "results.json").read_text())
    assert r["n_private_bn"] == 1 and r["n_bn"] == 0
    assert r["w_clip"] == "mse" and r["checkpoint"] == "final"


def test_checkpoint_final_returns_and_saves_the_last_student(tmp_path):
    """val_window 1 would select a round; "final" must not."""
    s = _fit(tmp_path, val_window=1, patience=1)
    ck = torch.load(tmp_path / "checkpoint_best.pt", weights_only=True)
    assert ck["epoch"] == -1
    for k, v in s.state_dict().items():
        assert torch.equal(ck["student"][k], v)
    assert ck["quant"] == {"w_policy": "mse", "exempt": [], "exempt_bits": 8}
    assert s.rsqr_quant["observers"] == ck["observers"]
    r = json.loads((tmp_path / "results.json").read_text())
    assert len([e for e in r["loss_curve"] if e["epoch"] > 0]) == 2      # both rounds ran


def test_weight_clip_is_mse_in_training(tmp_path, monkeypatch):
    import rsqr.ptq as ptq
    seen, orig = [], ptq.weight_absmax

    def spy(w, spec):
        seen.append(spec.w_policy)
        return orig(w, spec)
    monkeypatch.setattr(ptq, "weight_absmax", spy)
    _fit(tmp_path)
    assert seen and set(seen) == {"mse"}


def test_defaults_unchanged(tmp_path):
    """bn="frozen", w_clip="minmax", checkpoint="best" stay the defaults."""
    s = rsqr.fit(_bn_model(), _Feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=2,
                 batch_size=2, device=torch.device("cpu"), num_workers=0,
                 output_dir=str(tmp_path))
    assert not any(isinstance(m, PrivateBN) for m in s.modules())
    assert s.rsqr_quant["w_policy"] == "minmax"


def test_bad_options_refused(tmp_path):
    for kw in ({"bn": "switchable"}, {"w_clip": "pct"}, {"checkpoint": "last"}):
        with pytest.raises(ValueError):
            _fit(tmp_path, **kw)


def test_quantized_runs_the_cell_and_restores(tmp_path):
    s = _fit(tmp_path)
    x = _Feats(n=8, seed=3).x
    with torch.no_grad():
        fp = s(x)
        with rsqr.quantized(s, 4, 4):
            assert Cell.now == (4, 4)
            q44 = s(x)
        assert Cell.now is None
        with rsqr.quantized(s, 5, 5):
            q55 = s(x)
        assert torch.equal(s(x), fp)               # nothing left patched
    assert not torch.equal(q44, fp) and not torch.equal(q44, q55)


def test_quantized_refuses_train_mode_unknown_cell_and_plain_models(tmp_path):
    s = _fit(tmp_path)
    x = _Feats(n=4, seed=3).x
    s.train()
    with pytest.raises(RuntimeError, match="eval"):
        with rsqr.quantized(s, 4, 4):
            pass
    s.eval()
    with pytest.raises(RuntimeError, match="no private BN statistics"):
        with torch.no_grad(), rsqr.quantized(s, 3, 4):
            s(x)
    with pytest.raises(ValueError, match="no RSQR quantizer"):
        with rsqr.quantized(_bn_model(), 4, 4):
            pass


def test_load_student_reproduces_the_returned_student(tmp_path):
    s = _fit(tmp_path, exempt=("0",))
    path = tmp_path / "checkpoint_best.pt"
    t = rsqr.load_student(_bn_model(), path)
    assert cells_in(t.state_dict()) == CELLS
    assert t.rsqr_quant["exempt"] == ["0"] and not t.training
    x = _Feats(n=8, seed=3).x
    with torch.no_grad():
        assert torch.equal(s(x), t(x))
        for c in CELLS:
            with rsqr.quantized(s, *c):
                a = s(x)
            with rsqr.quantized(t, *c):
                b = t(x)
            assert torch.equal(a, b), c


def test_load_student_old_checkpoint_needs_the_settings(tmp_path):
    _fit(tmp_path)
    path = tmp_path / "checkpoint_best.pt"
    ck = torch.load(path, weights_only=True)
    del ck["quant"]
    old = tmp_path / "old.pt"
    torch.save(ck, old)
    with pytest.raises(ValueError, match="predates"):
        rsqr.load_student(_bn_model(), old)
    t = rsqr.load_student(_bn_model(), old, w_clip="mse", exempt=(), exempt_bits=8)
    assert t.rsqr_quant["w_policy"] == "mse"
    with pytest.raises(ValueError, match="differs"):
        rsqr.load_student(_bn_model(), path, w_clip="minmax")


def test_model_without_bn_is_unaffected(tmp_path):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))
    s = _fit(tmp_path, model=m)
    assert not any(isinstance(x, PrivateBN) for x in s.modules())
    with torch.no_grad(), rsqr.quantized(s, 4, 4):
        s(_Feats(n=4).x)

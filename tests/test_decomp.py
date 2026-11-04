"""The principal-component decomposition of the objective, and the training-time probe.

Two things have to hold for the tracked curves to mean anything: the three terms must sum
to the measured loss exactly (for any orthonormal basis, which is what lets the basis come
from different rows than the moments), and attaching the probe must not change training.
"""

import random

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from rsqr.fit import fit
from rsqr_eval import decomp


def _sphere(n, d, seed):
    return decomp.unit(np.random.default_rng(seed).normal(size=(n, d)) + 1.5)


def _orthonormal(d, seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q


def _total(m):
    return sum(float(t) for t in decomp.terms(m["lam"], m["s"], m["cross"], m["mean_off"]))


# ── the identity ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n", [10, 200])          # fewer and more rows than dimensions
@pytest.mark.parametrize("basis", ["teacher", "foreign", "random"])
def test_terms_sum_to_the_measured_loss_for_any_orthonormal_basis(n, basis):
    T = _sphere(n, 32, 0)
    S = decomp.unit(T + 0.3 * np.random.default_rng(1).normal(size=T.shape))
    U = {"teacher": decomp.teacher_basis(T),
         "foreign": decomp.teacher_basis(_sphere(300, 32, 7)),
         "random": _orthonormal(32, 3)}[basis]
    m = decomp.moments(T, S, U)
    assert m["loss"] == pytest.approx(np.mean(2 - 2 * (S * T).sum(1)), abs=1e-12)
    assert _total(m) == pytest.approx(m["loss"], abs=1e-12)
    assert all(float(t) >= -1e-12 for t in decomp.terms(m["lam"], m["s"], m["cross"],
                                                         m["mean_off"]))


def test_identical_embeddings_score_zero_everywhere():
    T = _sphere(100, 16, 0)
    m = decomp.moments(T, T, decomp.teacher_basis(T))
    assert all(abs(float(t)) < 1e-12 for t in decomp.terms(m["lam"], m["s"], m["cross"],
                                                           m["mean_off"]))
    assert np.allclose(decomp.rho(m["lam"], m["s"], m["cross"]), 1.0)


def test_each_term_isolates_its_own_defect():
    # The algebra does not need unit rows, so each defect can be planted cleanly.
    T = np.random.default_rng(0).normal(size=(400, 8))
    U = decomp.teacher_basis(T)
    mt, a = T.mean(0), (T - T.mean(0)) @ U

    def split(S):
        m = decomp.moments(T, S, U)
        return [float(t) for t in decomp.terms(m["lam"], m["s"], m["cross"],
                                               m["mean_off"])], m

    (mo, sp, mi), _ = split(T + 0.5)                                  # pure translation
    assert mo == pytest.approx(8 * 0.25) and sp == pytest.approx(0, abs=1e-12)
    assert mi == pytest.approx(0, abs=1e-12)

    (mo, sp, mi), m = split(mt + (a * np.r_[2.0, np.ones(7)]) @ U.T)  # stretch along u_1
    assert mo == pytest.approx(0, abs=1e-12) and mi == pytest.approx(0, abs=1e-10)
    assert sp == pytest.approx(m["lam"][0] * (2 - 1) ** 2)

    (mo, sp, mi), m = split(mt + (a * np.r_[-1.0, np.ones(7)]) @ U.T)  # flip u_1
    assert mo == pytest.approx(0, abs=1e-12) and sp == pytest.approx(0, abs=1e-12)
    assert mi == pytest.approx(4 * m["lam"][0])
    assert decomp.rho(m["lam"], m["s"], m["cross"])[0] == pytest.approx(-1.0)


def test_misalignment_goes_silent_when_the_student_variance_collapses():
    """The trap the module docstring warns about: s_k -> 0 zeroes the weight."""
    T = np.random.default_rng(0).normal(size=(400, 8))
    U = decomp.teacher_basis(T)
    S = T.mean(0) + 1e-6 * np.random.default_rng(1).normal(size=T.shape)
    m = decomp.moments(T, S, U)
    mo, sp, mi = decomp.terms(m["lam"], m["s"], m["cross"], m["mean_off"])
    assert mi < 1e-4 < sp


def test_schedule_and_cells():
    s = decomp.log_schedule(9950, 25)
    assert s[0] == 0 and s[-1] == 9950 and s == sorted(set(s)) and len(s) <= 25
    assert s[:4] == [0, 1, 2, 3]
    assert decomp.log_schedule(0, 25) == [0]
    assert decomp.parse_cell("fp") == (None, None)
    assert decomp.parse_cell("w4a4") == (4, 4)
    assert decomp.parse_cell("w2afp") == (2, None)
    with pytest.raises(ValueError):
        decomp.parse_cell("a4w4")


# ── the probe inside fit ────────────────────────────────────────────────────

class _Feats(Dataset):
    def __init__(self, n=96, dim=16):
        self.x = torch.randn(n, dim, generator=torch.Generator().manual_seed(0))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], 0


def _model():
    torch.manual_seed(0)       # BatchNorm exercises the freeze-and-restore path
    return nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32), nn.GELU(),
                         nn.Linear(32, 12))


def _run(tmp_path, probe, accum_steps=1):
    random.seed(1234)          # the bit-width draw, so two runs can be compared bitwise
    student = fit(_model(), _Feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=3,
                  batch_size=2, accum_steps=accum_steps, device=torch.device("cpu"),
                  output_dir=str(tmp_path), early_stopping=False, _probe=probe)
    import json
    curve = json.loads((tmp_path / "results.json").read_text())["loss_curve"]
    return student.state_dict(), curve


class _Holdout(Dataset):
    """Rows the fit never sees, drawn from the same distribution as `_Feats`."""
    def __init__(self, n=40, dim=16):
        self.x = torch.randn(n, dim, generator=torch.Generator().manual_seed(99))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], 0


@pytest.mark.parametrize("holdout", [False, True])
@pytest.mark.parametrize("accum_steps", [1, 2])
def test_probe_leaves_training_bitwise_unchanged(tmp_path, accum_steps, holdout):
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    off_state, off_curve = _run(tmp_path / "off", None, accum_steps)
    probe = decomp.Probe(tmp_path / "on" / "decomp.npz", ["fp", "w8a8", "w4a4"], 8,
                         holdout=_Holdout() if holdout else None)
    on_state, on_curve = _run(tmp_path / "on", probe, accum_steps)
    assert off_curve == on_curve
    assert off_state.keys() == on_state.keys()
    for k in off_state:
        assert torch.equal(off_state[k], on_state[k]), k


def test_probe_records_the_schedule_and_its_file_is_self_consistent(tmp_path):
    probe = decomp.Probe(tmp_path / "decomp.npz", ["fp", "w8a8", "w4a4"], 8)
    _run(tmp_path, probe)
    n_tr = int(0.9 * 96)
    total = 3 * -(-n_tr // 2)                 # 3 epochs at batch_size=2
    d = decomp.load(tmp_path / "decomp.npz")
    assert list(d["steps"]) == decomp.log_schedule(total, 8)
    assert int(d["n_basis"]) == n_tr and int(d["n_probe"]) == 96 - n_tr
    assert d["s"].shape == (len(d["steps"]), 3, 12)
    total_terms = d["mean"] + d["spectrum"] + d["misalign"]
    assert np.abs(total_terms - d["loss"]).max() < 1e-10
    fp, w4 = d["cells"].index("fp"), d["cells"].index("w4a4")
    assert d["loss"][0, fp] < 1e-10          # step 0: the student IS the teacher
    assert d["loss"][0, w4] > 1e-4           # ...but not under quantization
    assert d["loss"][-1, fp] > 0             # and it drifts once it trains


def test_plot_and_csv(tmp_path):
    probe = decomp.Probe(tmp_path / "decomp.npz", ["fp", "w4a4"], 6)
    _run(tmp_path, probe)
    d = decomp.load(tmp_path / "decomp.npz")
    decomp.write_csv(d, tmp_path / "terms.csv")
    decomp.draw(d, tmp_path / "fig")
    rows = (tmp_path / "terms.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + len(d["steps"]) * 2
    for f in ("terms.png", "rho_heatmap.png", "variance_ratio.png"):
        assert (tmp_path / "fig" / f).stat().st_size > 0


def test_holdout_probe_targets_are_the_teachers_own_features(tmp_path):
    probe = decomp.Probe(tmp_path / "decomp.npz", ["fp", "w4a4"], 6, holdout=_Holdout())
    _run(tmp_path, probe)
    with torch.no_grad():
        want = decomp.unit(_model().eval()(_Holdout().x).numpy())
    assert np.abs(probe.T - want).max() < 1e-6
    d = decomp.load(tmp_path / "decomp.npz")
    assert d["probe_set"] == "holdout" and int(d["n_probe"]) == len(_Holdout())
    assert int(d["n_basis"]) == int(0.9 * 96)
    fp, w4 = d["cells"].index("fp"), d["cells"].index("w4a4")
    assert d["loss"][0, fp] < 1e-10 and d["loss"][0, w4] > 1e-4
    assert np.abs(d["mean"] + d["spectrum"] + d["misalign"] - d["loss"]).max() < 1e-10


def test_a_file_without_probe_set_is_refused(tmp_path):
    """METHOD H: no legacy default; every file Probe writes records its probe set."""
    probe = decomp.Probe(tmp_path / "decomp.npz", ["fp"], 4)
    _run(tmp_path, probe)
    z = dict(np.load(tmp_path / "decomp.npz"))
    z.pop("probe_set")
    np.savez(tmp_path / "old.npz", **z)
    with pytest.raises(KeyError):
        decomp.load(tmp_path / "old.npz")


def test_holdout_probe_refuses_a_student_that_is_not_the_teacher(tmp_path):
    """The holdout targets are the untrained student's features; if it does not reproduce
    the teacher cache, every point would be measured against the wrong targets."""
    from types import SimpleNamespace
    cache = torch.randn(10, 4)
    ctx = SimpleNamespace(teacher_cache=cache, train_pos=torch.arange(6),
                          probe_pos=torch.arange(6, 10), total_steps=5,
                          forward=lambda w, a: torch.randn(4, 4),
                          stage=lambda ds: pytest.fail("staged despite the mismatch"))
    probe = decomp.Probe(tmp_path / "decomp.npz", ["fp"], 4, holdout=_Holdout())
    with pytest.raises(RuntimeError, match="does not reproduce the teacher cache"):
        probe.setup(ctx)


def test_default_cells_are_the_d3_grid():
    """METHOD D3: fp, w8a8, w6a6, w4a4, w3a4, w3a3 -- the extract grid's configs, in the
    shared order, each one a cell the probe can parse."""
    from rsqr_eval import decomp, figures
    assert decomp.DEFAULT_CELLS == ("fp", "w8a8", "w6a6", "w4a4", "w3a4", "w3a3")
    assert list(decomp.DEFAULT_CELLS) == sorted(decomp.DEFAULT_CELLS,
                                                key=figures.CONFIG_ORDER.index)
    assert [decomp.parse_cell(c) for c in decomp.DEFAULT_CELLS][1:] == [
        (8, 8), (6, 6), (4, 4), (3, 4), (3, 3)]

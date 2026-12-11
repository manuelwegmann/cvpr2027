"""CPU tests of the low-bit private-BN add-on. From addons/privbn_lowbit:

    PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
      ../../.venv/bin/python -m pytest test_privbn_lowbit.py -q -p no:cacheprovider
"""

import argparse
import collections
import contextlib
import copy
import importlib
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

import private_bn as pbn
import privbn_lowbit as P

rf = importlib.import_module("rsqr.fit")
ORIG_QUANT_CTX = rf._quant_ctx
ORIG_SAMPLER = rf.BitWidthSampler
ORIG_OBS = rf._OBS_INIT_BATCHES
ORIG_ADAM = torch.optim.Adam


def _net(seed=0):
    """Conv -> BN -> ReLU twice, with non-trivial "published" statistics and affine."""
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Conv3d(1, 4, 3, padding=1), nn.BatchNorm3d(4), nn.ReLU(),
                      nn.Conv3d(4, 8, 3, padding=1), nn.BatchNorm3d(8), nn.ReLU(),
                      nn.AdaptiveAvgPool3d(1), nn.Flatten())
    m.train()
    with torch.no_grad():
        for _ in range(20):
            m(torch.randn(4, 1, 6, 6, 6) * 2 + 0.5)
        for bn in (m[1], m[4]):
            bn.weight.uniform_(0.5, 2.0)
            bn.bias.uniform_(-0.5, 0.5)
    return m.eval()


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.setattr(rf, "_quant_ctx", ORIG_QUANT_CTX)
    monkeypatch.setattr(rf, "BitWidthSampler", ORIG_SAMPLER)
    monkeypatch.setattr(rf, "_OBS_INIT_BATCHES", ORIG_OBS)
    P.configure("merlin")
    P.configure_setup("main")
    yield
    P.configure("merlin")
    P.configure_setup("main")
    P.StepSampler.watch = ()
    pbn.Cell.now = None


def _bufs(m):
    return {k: v.clone() for k, v in m.state_dict().items() if "mean" in k or "var" in k}


# ── design constants ───────────────────────────────────────────────────────

def test_grid_and_cells():
    assert len(P.GRID_CELLS) == 35
    assert {w for w, _ in P.GRID_CELLS} == set(range(2, 9))
    assert {a for _, a in P.GRID_CELLS} == set(range(4, 9))
    assert set(P.EVAL_CELLS) <= set(P.GRID_CELLS)
    assert [P.key(c) for c in P.EVAL_CELLS] == ["w8a8", "w4a4", "w2a8", "w2a4"]
    assert P.N_ES == 280 and P.N_SELECT == 256 and P.CLIPS == (99.0, 99.9, 99.99)
    assert P.LR == 1e-5 and P.BATCH == 8 and P.W_POLICY == "mse"
    assert 15175 // P.BATCH == 1896 and -(-1896 // P.ROUNDS) == 237


# ── the training-quantizer patch ───────────────────────────────────────────

def _record(monkeypatch):
    seen = []

    def spy(modules, spec, **kw):
        seen.append((spec, kw, pbn.Cell.now))
        from contextlib import nullcontext
        return nullcontext()
    monkeypatch.setattr(rf, "_static_quantized_forward", spy)
    return seen


def test_patch_changes_only_the_weight_clip(monkeypatch):
    seen = _record(monkeypatch)
    obs = {"x": object()}
    with ORIG_QUANT_CTX(None, 2, 4, obs, True, exempt=("e",), exempt_bits=8):
        pass
    P.patch_fit()
    with rf._quant_ctx(None, 2, 4, obs, True, exempt=("e",), exempt_bits=8):
        pass
    (s0, kw0, _), (s1, kw1, _) = seen
    assert s0.w_policy == "minmax" and s1.w_policy == "mse"
    assert s1.to_dict() == {**s0.to_dict(), "w_policy": "mse"}
    assert kw0 == kw1


def test_patch_tells_the_bns_the_cell_and_restores_it(monkeypatch):
    seen = []

    class Inner:
        def __enter__(self):
            seen.append(pbn.Cell.now)

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(rf, "_static_quantized_forward", lambda *a, **k: Inner())
    P.patch_fit()
    P.patch_fit()                                     # idempotent
    assert rf._quant_ctx._privbn_lowbit
    pbn.Cell.now = None
    with rf._quant_ctx(None, 3, 5, {}, False):
        assert pbn.Cell.now == (3, 5)
    assert seen == [(3, 5)] and pbn.Cell.now is None
    with pytest.raises(ValueError):
        with rf._quant_ctx(None, 2, 4, {}, False):
            raise ValueError
    assert pbn.Cell.now is None


class _Vols(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 1, 6, 6, 6, generator=g) * 2 + 0.5

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], i


def test_through_fit_mse_clip_and_private_cells(tmp_path, monkeypatch):
    """fit with the patch: every quantized weight range is an MSE one, the published
    statistics stay, only grid cells' statistics move, and the final student is saved."""
    import rsqr.ptq as ptq
    policies = []
    orig = ptq.weight_absmax

    def spy(w, spec):
        policies.append(spec.w_policy)
        return orig(w, spec)
    monkeypatch.setattr(ptq, "weight_absmax", spy)
    cells = [(2, 4), (2, 5), (3, 4), (3, 5)]
    m = _net()
    pbn.add_private_bn(m, cells)
    before = _bufs(m)
    P.patch_fit()
    s = rf.fit(m, _Vols(32, 0), w_bits=(2, 3), a_bits=(4, 5), lr=1e-2, batch_size=4,
               n_train=32, max_steps=8, val_every=4, val_window=3, val_dataset=_Vols(16, 1),
               early_stopping=False, output_dir=str(tmp_path), device=torch.device("cpu"),
               num_workers=0, exempt=("0",))
    assert policies and set(policies) == {"mse"}
    after = _bufs(s)
    for k in ("1.running_mean", "1.running_var", "4.running_var"):
        assert torch.equal(after[k], before[k]), "published statistics must not move"
    moved = {k.split(".")[1].split("_")[1] for k in before if not torch.equal(before[k], after[k])}
    assert moved and moved <= {P.key(c) for c in cells}
    ck = torch.load(tmp_path / "checkpoint_best.pt", weights_only=True)
    assert ck["epoch"] == -1
    assert pbn.Cell.now is None
    d = P.drift(s, cells)
    assert set(d) == {P.key(c) for c in cells}


def test_fixed_train_cell(tmp_path):
    """--train-cell 2 4: fit gets the one cell as its ranges, every step and every
    validation batch run it, and only that cell's private statistics move."""
    assert P.train_ranges() == (P.W_GRID, P.A_GRID)
    assert P.train_ranges((2, 4)) == ((2, 2), (4, 4))
    with pytest.raises(SystemExit):
        P.train_ranges((1, 4))
    cells = [(2, 4), (2, 5), (3, 4), (3, 5)]
    m = _net()
    pbn.add_private_bn(m, cells)
    before = _bufs(m)
    P.patch_fit()
    seen = []
    orig = rf._quant_ctx

    def spy(student, w_bits, a_bits, *a, **k):
        seen.append((w_bits, a_bits))
        return orig(student, w_bits, a_bits, *a, **k)
    rf._quant_ctx = spy
    w_rng, a_rng = P.train_ranges((2, 4))
    s = rf.fit(m, _Vols(32, 0), w_bits=w_rng, a_bits=a_rng, lr=1e-2, batch_size=4,
               n_train=32, max_steps=8, val_every=4, val_window=3, val_dataset=_Vols(16, 1),
               early_stopping=False, output_dir=str(tmp_path), device=torch.device("cpu"),
               num_workers=0, exempt=("0",))
    assert seen and set(seen) == {(2, 4)}
    after = _bufs(s)
    moved = {k.split(".")[1].split("_")[1] for k in before if not torch.equal(before[k], after[k])}
    assert moved == {"w2a4"}



@pytest.mark.parametrize("a_bits", [(4, 5), (2, 3)])       # (2, 3): the a2 setups' low cells
def test_no_weight_updates_through_fit(tmp_path, a_bits):
    """train --no-weight-updates: rsqr.fit runs as training does (the same scans in the same
    order, the same cell draws for the same `random` state, every optimizer step reached),
    the drawn cells' private statistics and the observer ranges move, and no weight changes:
    the returned and the saved network keep the input's parameters bitwise, and the FP
    features stay the teacher's. A normal run beside it does change the weights. Both
    patches are undone afterwards."""
    import random
    cells = [(w, a) for w in (2, 3) for a in a_bits]
    P.patch_fit()

    def run(out, no_upd):
        m = _net()
        pbn.add_private_bn(m, cells)
        ref = {k: p.detach().clone() for k, p in m.named_parameters()}
        bufs = _bufs(m)
        seen = []

        def hook(mod, inp):                  # training forwards only; copied into fit's student
            if torch.is_grad_enabled() and mod.training:
                seen.append((pbn.Cell.now, float(inp[0].sum())))
        m.register_forward_pre_hook(hook)
        random.seed(5)
        with (P.no_weight_updates() if no_upd else contextlib.nullcontext({})) as rec, \
                P.count_draws() as draws:
            s = rf.fit(m, _Vols(32, 0), w_bits=(2, 3), a_bits=a_bits, lr=1e-2, batch_size=4,
                       n_train=32, max_steps=8, val_every=4, val_window=3,
                       val_dataset=_Vols(16, 1), early_stopping=False, output_dir=str(out),
                       device=torch.device("cpu"), num_workers=0, exempt=("0",))
        return s, ref, bufs, seen, rec, draws

    s0, ref0, _, seen0, _, draws0 = run(tmp_path / "a", False)
    s1, ref1, bufs1, seen1, rec, draws1 = run(tmp_path / "b", True)
    assert torch.optim.Adam is ORIG_ADAM and rf.BitWidthSampler is ORIG_SAMPLER
    assert len(seen1) == 8 and seen1 == seen0          # same scans, order and cells
    assert rec["optimizer_steps"] == 8
    for d, seen in ((draws0, seen0), (draws1, seen1)):     # every run counts its draws
        assert set(d) == {P.key(c) for c in cells} and sum(d.values()) == 8
        assert {k: n for k, n in d.items() if n} == dict(collections.Counter(P.key(c) for c, _ in seen))
    assert any(not torch.equal(p, ref0[k]) for k, p in s0.named_parameters())
    assert P._weights_unchanged(s1, ref1, tmp_path / "b" / "checkpoint_best.pt") == \
        {"returned": True, "saved": True}
    after = _bufs(s1)
    for k in ("1.running_mean", "1.running_var", "4.running_var"):
        assert torch.equal(after[k], bufs1[k]), "published statistics must not move"
    moved = {k.split(".")[1].split("_")[1] for k in bufs1 if not torch.equal(bufs1[k], after[k])}
    assert moved == {k for k, n in draws1.items() if n}  # exactly the drawn cells' statistics
    res = json.load(open(tmp_path / "b" / "results.json"))
    assert res["observer_curve"][-1]["hi_median"] != res["observer_curve"][0]["hi_median"]
    assert all(abs(r["val_fp_cos_centred"] - 1) < 1e-6 for r in res["loss_curve"])
    assert torch.load(tmp_path / "b" / "checkpoint_best.pt", weights_only=True)["epoch"] == -1


def test_no_weight_updates_needs_private_bn(tmp_path, monkeypatch):
    P.configure("pillar0")
    monkeypatch.setattr(P, "PRIVATE_BN", False)          # a backbone without private BN
    with pytest.raises(SystemExit, match="private BN"):
        P.train(argparse.Namespace(out=str(tmp_path), smoke=False, workers=0, prefetch=2,
                                   train_cell=None, no_weight_updates=True))

def test_mse_clip_keeps_more_ternary_weights_than_minmax():
    from rsqr.ptq import QuantSpec, quantize_weight
    torch.manual_seed(0)
    w = torch.randn(16, 64)
    z = {p: float((quantize_weight(w, QuantSpec(w_bits=2, a_bits=None, w_policy=p)) == 0)
                  .float().mean()) for p in ("minmax", "mse")}
    assert z["minmax"] > 0.8 and z["mse"] < z["minmax"]


# ── scans ──────────────────────────────────────────────────────────────────

def test_make_scans(tmp_path, monkeypatch):
    import pandas as pd
    import bbc.scans
    train = [f"t{i:05d}" for i in range(500)]
    val = [f"v{i:05d}" for i in range(700)]
    test = [f"s{i:05d}" for i in range(600)]
    calib = sorted(np.random.default_rng(1).choice(val, 64, replace=False).tolist())
    q = tmp_path / "q.json"
    json.dump({"val": val, "test": test, "calib": calib, "calib_rule": "r"}, open(q, "w"))
    monkeypatch.setattr(P, "_official", lambda: (train, val, test))

    def admit(names, labels_csv=None, min_pos=50, min_neg=50):
        ok = ["a", "b"] if names[0].startswith("v") else ["b", "c"]
        return ok, pd.DataFrame({"condition": ["a", "b", "c"], "n_pos": [1, 2, 3],
                                 "n_neg": [1, 2, 3]})
    monkeypatch.setattr(bbc.scans, "admit", admit)
    out = tmp_path / "o"
    P.make_scans(out, quant_scans=q)
    s = json.load(open(out / "scans.json"))
    assert s["train"] == train and s["val"] == val and s["test"] == test
    assert s["calib"] == calib
    assert len(s["es"]) == 280 and len(s["select"]) == 256
    for a, b in (("es", "select"), ("es", "calib"), ("select", "calib")):
        assert not set(s[a]) & set(s[b]), (a, b)
    assert set(s["es"]) | set(s["select"]) <= set(val)
    assert json.load(open(out / "conditions.json"))["admitted"] == ["b"]
    with pytest.raises(SystemExit):
        P.make_scans(out, quant_scans=q)
    json.dump({"val": val[:-1], "test": test, "calib": calib}, open(q, "w"))
    with pytest.raises(SystemExit):
        P.make_scans(tmp_path / "o2", quant_scans=q)


# ── select / extract / probe / report, end to end on a tiny backbone ───────

def _tiny_models():
    teacher = _net(0)
    student = copy.deepcopy(teacher)
    pbn.add_private_bn(student, P.GRID_CELLS)
    with torch.no_grad():
        for p in student.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
        for mod in student.modules():               # give the eval cells their own stats
            if isinstance(mod, pbn.PrivateBN):
                for c in P.EVAL_CELLS:
                    mean, var = mod.stats(c)
                    mean.add_(0.2 * c[0] / 8)
                    var.mul_(1 + 0.1 * c[1] / 8)
    return {"teacher": teacher.eval(), "student": student.eval()}


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    nets = _tiny_models()
    g = torch.Generator().manual_seed(3)
    val = [f"v{i:03d}" for i in range(80)]
    test = [f"s{i:03d}" for i in range(80)]
    names = val + test + [f"c{i}" for i in range(6)] + [f"e{i}" for i in range(10)]
    vols = {n: torch.randn(1, 6, 6, 6, generator=g) * 2 + 0.5 for n in names}
    lists = {"val": val, "test": test, "calib": names[160:166], "select": names[166:]}
    monkeypatch.setattr(P, "_lists", lambda args: lists)
    monkeypatch.setattr(P, "load", lambda m, root, dev: copy.deepcopy(nets[m]))

    def loader(ns, args, batch_size=1):
        for i in range(0, len(ns), batch_size):
            b = ns[i:i + batch_size]
            yield torch.stack([vols[n] for n in b]), b
    monkeypatch.setattr(P, "_loader", loader)

    # Labels with signal in the teacher's features: three conditions.
    from rsqr_eval import labels as L
    with torch.no_grad():
        f = nets["teacher"](torch.stack([vols[n] for n in val + test])).numpy()
    conds = ["a", "b", "c"]
    Y = np.stack([(f[:, j] > np.median(f[:, j])).astype(np.float32) for j in range(3)], 1)
    Y[5, 1] = L.MISSING
    lab = dict(zip(val + test, Y))
    monkeypatch.setattr(L, "load", lambda ns, csv=None: (np.stack([lab[n] for n in ns]),
                                                         conds))
    json.dump({"admitted": ["a", "b", "c"]}, open(tmp_path / "conditions.json", "w"))
    (tmp_path / "train").mkdir()
    torch.save({"epoch": -1, "student": nets["student"].state_dict()},
               tmp_path / "train" / "checkpoint_best.pt")             # hashed in provenance
    return argparse.Namespace(out=str(tmp_path), smoke=False, allow_cpu=True, workers=0,
                              prefetch=2, batch=4, jobs=1), nets


def test_select_extract_probe_report(tiny):
    args, nets = tiny
    root = P._eval_root(args)
    assert root == P._root(args) / "eval_qw"
    for m in P.MODELS:
        P.select(argparse.Namespace(**{**vars(args), "model": m}))
    sel = {m: json.load(open(root / f"selection.{m}.json")) for m in P.MODELS}
    for m in P.MODELS:
        assert set(sel[m]["cells"]) == {P.key(c) for c in P.EVAL_CELLS}
        for v in sel[m]["cells"].values():
            assert v["clip"] == max(P.CLIPS, key=lambda p: v["cosine"][f"{p:g}"])

    from rsqr.ptq import Calibration
    cal = {(m, c): Calibration.load(str(root / "calib" / f"{m}.{P.key(c)}.npz"))
           for m in P.MODELS for c in P.EVAL_CELLS}
    same = lambda a, b: all(np.array_equal(a.hists[k].counts, b.hists[k].counts)
                            for k in a.hists)
    # Histograms are recorded with the cell's quantized weights and FP activations. The
    # teacher has one set of BN statistics, so its histograms depend on w_bits only.
    assert same(cal[("teacher", (2, 8))], cal[("teacher", (2, 4))])
    assert not same(cal[("teacher", (8, 8))], cal[("teacher", (2, 4))])
    # The student's also follow each cell's private statistics.
    assert not same(cal[("student", (2, 8))], cal[("student", (2, 4))])
    for m in P.MODELS:
        for v in sel[m]["cells"].values():
            assert 0 < v["upper_range_median"] <= v["upper_range_max"]
        assert sel[m]["histograms"] == P.HIST_PASS

    for m in P.MODELS:
        P.extract(argparse.Namespace(**{**vars(args), "model": m}))
    z = np.load(root / "features" / "student.npz")
    assert list(z["names"]) == P._lists(args)["val"] + P._lists(args)["test"]
    assert {k for k in z.files if k.startswith("X_")} == \
        {f"X_{k}" for k in ["fp", "w8a8", "w4a4", "w2a8", "w2a4"]}
    prov = json.load(open(root / "features" / "student.json"))
    assert prov["histograms"] == P.HIST_PASS
    assert set(prov["feature_spread"]) == {"fp", "w8a8", "w4a4", "w2a8", "w2a4"}
    assert prov["quant_specs"]["w2a4"]["w_policy"] == "mse"
    assert prov["quant_specs"]["w2a4"]["a_percentile"] == sel["student"]["cells"]["w2a4"]["clip"]

    P.probe(args)
    import pandas as pd
    r = pd.read_csv(root / "probe_results.csv")
    assert len(r) == 2 * 5 * 3 and r.auroc.notna().all()
    assert (r[r.condition == "b"].n_pos_val + r[r.condition == "b"].n_neg_val == 79).all()
    t_fp = r[(r.model == "teacher") & (r.cell == "fp")].auroc
    assert (t_fp > 0.8).all()                      # the labels were built from these features
    md = (root / "summary.md").read_text()
    assert "Test AUROC, mean over 3 conditions" in md and "student higher" in md
    assert "Activation clip" in md and "upper range" in md
    assert not (P._root(args) / "summary.md").exists()           # all of it in eval_qw/

    # --compare: another run's probe results set beside this run's (here this run's rows,
    # the student's AUROCs raised by 0.01; the teacher's are equal, so the check reads 0)
    other = r.copy()
    other.loc[other.model == "student", "auroc"] += 0.01
    other.to_csv(P._root(args) / "other.csv", index=False)
    P.report(argparse.Namespace(**{**vars(args), "compare": [f"S={P._root(args) / 'other.csv'}"]}))
    md = (root / "summary.md").read_text()
    assert "## Beside the students" in md and "| S |" in md
    assert "+0.010 / " in md                                          # S − this student
    assert "S 0." in md                                               # teacher check: 0


def test_extract_fp_and_cell_rows_match_direct_forwards(tiny):
    """Row content: fp = the model as is (published BN); a cell = quantized_forward with that
    cell's calibration, chosen clip and private statistics."""
    from rsqr.ptq import Calibration, quantized_forward
    args, nets = tiny
    root = P._eval_root(args)
    a = argparse.Namespace(**{**vars(args), "model": "student"})
    P.select(a)
    P.extract(a)
    z = np.load(root / "features" / "student.npz")
    lists = P._lists(args)
    net = nets["student"]
    n0 = lists["val"][:4]
    vols = [x for x, _ in P._loader(n0, args, 4)][0]
    with torch.no_grad():
        pbn.Cell.now = None
        assert np.allclose(z["X_fp"][:4], net(vols).numpy(), atol=1e-5)
        c = (2, 4)
        sel = json.load(open(root / "selection.student.json"))["cells"]["w2a4"]["clip"]
        cal = Calibration.load(str(root / "calib" / "student.w2a4.npz"))
        pbn.Cell.now = c
        with quantized_forward([net], P.qspec(c, sel), cal, exempt=P.EXEMPT,
                               exempt_bits=P.EXEMPT_BITS):
            ref = net(vols).numpy()
        pbn.Cell.now = None
    assert np.allclose(z["X_w2a4"][:4], ref, atol=1e-5)
    assert not np.allclose(z["X_w2a4"][:4], z["X_fp"][:4], atol=1e-3)


def test_histograms_recorded_with_the_cells_quantized_weights(tiny):
    """The saved histograms equal a calibrate() pass inside a weight-only quantized_forward
    at that cell (Cell.now set), and differ from the FP-weight pass the first full run used.
    That pass gives a trained student constant features at w <= 4."""
    from rsqr.ptq import Calibration, calibrate, quantized_forward, QuantSpec
    args, nets = tiny
    a = argparse.Namespace(**{**vars(args), "model": "student"})
    P.select(a)
    assert pbn.Cell.now is None
    net = nets["student"]
    xs = [x for x, _ in P._loader(P._lists(args)["calib"], args)]
    c = (2, 4)
    saved = Calibration.load(str(P._eval_root(args) / "calib" / "student.w2a4.npz"))
    with torch.no_grad():
        pbn.Cell.now = c
        with quantized_forward([net], QuantSpec(w_bits=2, a_bits=None, w_policy="mse"), None,
                               exempt=P.EXEMPT, exempt_bits=P.EXEMPT_BITS):
            ref = calibrate(net, [(x,) for x in xs], n_batches=-1)
        fpw = calibrate(net, [(x,) for x in xs], n_batches=-1)
        pbn.Cell.now = None
    assert set(saved.hists) == set(ref.hists)
    for k in ref.hists:
        assert np.allclose(saved.hists[k].counts, ref.hists[k].counts)
        assert saved.hists[k].lo == pytest.approx(ref.hists[k].lo)
        assert saved.hists[k].hi == pytest.approx(ref.hists[k].hi)
    first_conv = next(k for k in ref.hists)          # its input is the scan itself
    later = [k for k in ref.hists if k != first_conv]
    assert any(not np.allclose(saved.hists[k].counts, fpw.hists[k].counts) for k in later)
    # record_histograms restores whatever cell was set before it.
    pbn.Cell.now = (8, 8)
    P.record_histograms(net, c, xs[:1], torch.device("cpu"))
    assert pbn.Cell.now == (8, 8)


# ── Pillar-0: batch 8 on 8 GPUs (one scan each), private BN, cached MSE ranges ──
# (accumulation, ACCUM > 1, is still covered below with ACCUM set by hand)

def test_pillar0_config_keeps_merlins_step_arithmetic():
    P.configure("pillar0")
    assert P.BACKBONE == "pillar0" and (P.BATCH, P.ACCUM, P.WORLD) == (1, 1, 8)
    assert P.BATCH * P.ACCUM * P.WORLD == P.EFFECTIVE_BATCH == 8
    assert 15175 // P.EFFECTIVE_BATCH == 1896 and 1896 * 8 == 15168
    assert P.N_ES == 280 and P.OBS_SEED_SCANS == 256
    assert P.PRIVATE_BN and P.WCACHE and P.N_BN == 8 and P.SMOKE_VAL_EVERY == 40
    assert "visual.patch_embeds.abdomen_ct.conv_down.0" in P.EXEMPT
    assert P.EXEMPT_BITS == 8 and P.EVAL_BATCH == 1
    P.patch_fit()
    assert rf._OBS_INIT_BATCHES == 32                  # 32 batches of 8, as Merlin
    rf._OBS_INIT_BATCHES = ORIG_OBS
    P.configure("merlin")
    assert (P.BATCH, P.ACCUM, P.WORLD, P.EXEMPT, P.WCACHE, P.SMOKE_VAL_EVERY) == \
        (8, 1, 1, ("i3.conv1",), False, 20)


def test_pillar0_train_refuses_to_run_outside_torchrun(tmp_path, monkeypatch):
    P.configure("pillar0")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(SystemExit, match="nproc-per-node=8"):
        P.train(argparse.Namespace(out=str(tmp_path), smoke=False, workers=0, prefetch=2,
                                   train_cell=None, no_weight_updates=False))
    P.configure("merlin")
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(SystemExit, match="one GPU"):
        P.train(argparse.Namespace(out=str(tmp_path), smoke=False, workers=0, prefetch=2,
                                   train_cell=None, no_weight_updates=False))


def test_patch_fit_merlin_leaves_sampler_and_observer_seeding_alone():
    P.patch_fit()
    assert rf.BitWidthSampler is ORIG_SAMPLER and rf._OBS_INIT_BATCHES == 32 == ORIG_OBS


def test_step_sampler_holds_one_cell_per_optimizer_step():
    class Seq:
        configs = [(2, 4), (3, 5)]

        def __init__(self):
            self.i = 0

        def sample(self):
            self.i += 1
            return (self.i, self.i)
    s = P.StepSampler(Seq(), 8)
    draws = [s.sample() for _ in range(24)]
    assert draws == [(1, 1)] * 8 + [(2, 2)] * 8 + [(3, 3)] * 8
    assert s.configs == [(2, 4), (3, 5)]


def test_step_sampler_refuses_unchanged_weights_between_steps():
    w = nn.Parameter(torch.randn(4, 4))
    P.StepSampler.watch = (w,)
    s = P.StepSampler(ORIG_SAMPLER((2, 3), (4, 5)), 2)
    s.sample(), s.sample()
    with torch.no_grad():
        w.add_(1.0)
    s.sample(), s.sample()                       # changed in between: fine
    with pytest.raises(RuntimeError, match="unchanged"):
        s.sample()


@pytest.mark.parametrize("foreach", [False, True])
def test_optimizer_steps_bump_the_version_the_cache_relies_on(foreach):
    p = nn.Parameter(torch.randn(3))
    opt = torch.optim.Adam([p], lr=1e-3, foreach=foreach)
    p.sum().backward()
    v = p._version
    opt.step()
    assert p._version != v


def test_versioned_ranges_equal_a_fresh_search_and_expire_on_writes():
    from rsqr.ptq import QuantSpec, quantized_forward
    m = _net()
    cache = P.VersionedRanges().bind(m)
    x = torch.randn(2, 1, 6, 6, 6)
    spec = QuantSpec(w_bits=2, a_bits=None, w_policy="mse")

    def fwd(c):
        with quantized_forward([m], spec, None, freeze_weights=True, weight_range_cache=c):
            return m(x)
    with torch.no_grad():
        a = fwd(cache)
        assert cache.misses == 2 and cache.hits == 0          # two convs, searched
        assert torch.equal(fwd(cache), a) and cache.hits == 2
        m[0].weight.mul_(1.5)                                  # a write: first conv expires
        b = fwd(cache)
        assert cache.misses == 3 and cache.hits == 3
        assert torch.equal(b, fwd({}))                         # = a search from scratch
        assert torch.equal(b, fwd(None))


def _cells_seen(net):
    """Record (Cell.now) of every training-mode forward with grad on."""
    seen = []

    def hook(mod, inp):
        if torch.is_grad_enabled() and mod.training:
            seen.append(pbn.Cell.now)
    net.register_forward_pre_hook(hook)
    return seen


def _fit_tiny(tmp_path, monkeypatch, wcache, seed=0):
    import random
    m = _net()
    P.configure("pillar0")
    P.EXEMPT = ("0",)
    P.BATCH, P.ACCUM, P.WORLD, P.WCACHE = 2, 3, 1, wcache
    monkeypatch.setattr(P, "OBS_SEED_SCANS", 8)
    monkeypatch.setattr(rf, "_quant_ctx", ORIG_QUANT_CTX)
    monkeypatch.setattr(rf, "BitWidthSampler", ORIG_SAMPLER)
    P.patch_fit()
    P.WRANGE.reset()
    P.StepSampler.watch = ()
    seen = _cells_seen(m)                  # the hook is deep-copied into fit's student
    random.seed(seed)
    s = rf.fit(m, _Vols(36, 0), w_bits=(2, 4), a_bits=(4, 6), lr=1e-2, batch_size=2,
               accum_steps=3, n_train=36, max_steps=6, val_every=3, val_window=3,
               val_dataset=_Vols(18, 1), early_stopping=False,
               output_dir=str(tmp_path), device=torch.device("cpu"), num_workers=0,
               exempt=P.EXEMPT)
    return s, seen


def test_through_fit_accumulated_steps_one_cell_each_and_cache_changes_nothing(
        tmp_path, monkeypatch):
    s1, seen = _fit_tiny(tmp_path / "a", monkeypatch, wcache=True)
    hits, misses = P.WRANGE.hits, P.WRANGE.misses
    assert P.WRANGE.model_id == id(s1)                 # bound to fit's copy, not the model
    assert len(P.StepSampler.watch) == 2 and all(
        any(w is p for p in s1.parameters()) for w in P.StepSampler.watch)
    assert rf._OBS_INIT_BATCHES == 4                   # 8 scans at batch 2
    assert len(seen) == 6 * 3                          # 6 optimizer steps x 3 micro-batches
    steps = [seen[i:i + 3] for i in range(0, 18, 3)]
    assert all(len(set(st)) == 1 and st[0] is not None for st in steps)
    assert len({st[0] for st in steps}) > 1            # the cell changes between steps
    # 2 convs: searched on the first micro-batch of each step and once per cell in each of
    # the 3 validation passes (rounds 0-2), reused otherwise.
    assert misses <= 2 * 6 + 2 * 9 * 3 and hits >= 2 * 2 * 6
    s0, seen0 = _fit_tiny(tmp_path / "b", monkeypatch, wcache=False)
    assert P.WRANGE.hits == 0 == P.WRANGE.misses                  # unused without WCACHE
    assert seen0 == seen
    a, b = s1.state_dict(), s0.state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a), "the cache must not change the run"
    for f in ("results.json",):
        ra = json.load(open(tmp_path / "a" / f))
        rb = json.load(open(tmp_path / "b" / f))
        assert [r["val_loss"] for r in ra["loss_curve"]] == \
            [r["val_loss"] for r in rb["loss_curve"]]


def test_make_scans_same_as(tmp_path, monkeypatch):
    import pandas as pd
    import bbc.scans
    train = [f"t{i:05d}" for i in range(500)]
    val = [f"v{i:05d}" for i in range(700)]
    test = [f"s{i:05d}" for i in range(600)]
    calib = sorted(np.random.default_rng(1).choice(val, 64, replace=False).tolist())
    q = tmp_path / "q.json"
    json.dump({"val": val, "test": test, "calib": calib}, open(q, "w"))
    monkeypatch.setattr(P, "_official", lambda: (train, val, test))
    monkeypatch.setattr(bbc.scans, "admit", lambda names, *a, **k: (
        ["a"], pd.DataFrame({"condition": ["a"], "n_pos": [1], "n_neg": [1]})))
    P.make_scans(tmp_path / "m", quant_scans=q)
    P.make_scans(tmp_path / "p", quant_scans=q, same_as=tmp_path / "m" / "scans.json")
    assert json.load(open(tmp_path / "p" / "scans.json")) == \
        json.load(open(tmp_path / "m" / "scans.json"))
    s = json.load(open(tmp_path / "m" / "scans.json"))
    s["es"] = s["es"][::-1][:-1] + [s["select"][0]]
    json.dump(s, open(tmp_path / "other.json", "w"))
    with pytest.raises(SystemExit, match="differ"):
        P.make_scans(tmp_path / "q", quant_scans=q, same_as=tmp_path / "other.json")


# ── setup a2: a 2-8, 3 passes, extra evaluation cells ──────────────────────

def test_setup_a2_grid_cells_and_back():
    P.configure_setup("a2")
    assert P.SETUP == "a2" and P.PASSES == 3 and P.A_GRID == (2, 8)
    assert len(P.GRID_CELLS) == 49 and {a for _, a in P.GRID_CELLS} == set(range(2, 9))
    assert [P.key(c) for c in P.EVAL_CELLS] == ["w8a8", "w4a4", "w2a8", "w2a4", "w8a2", "w4a2",
                                                 "w2a2", "w3a3"]
    assert set(P.EVAL_CELLS) <= set(P.GRID_CELLS)
    assert P.N_ES == 392 and P.N_SELECT == 256 and P.LR == 1e-5 and P.ROUNDS == 8
    steps = 3 * (15175 // 8)
    assert steps == 5688 and -(-steps // P.ROUNDS) == 711
    assert P.parse_cell("w3a3") == (3, 3) and P.parse_cell("w2a2") == (2, 2)
    m = _net()
    assert pbn.add_private_bn(m, P.GRID_CELLS) == 2
    assert P.drift(m).keys() == {P.key(c) for c in P.GRID_CELLS}       # default: this grid
    P.configure_setup("main")
    assert len(P.GRID_CELLS) == 35 and P.N_ES == 280 and P.PASSES == 1
    assert [P.key(c) for c in P.EVAL_CELLS] == ["w8a8", "w4a4", "w2a8", "w2a4"]
    with pytest.raises(SystemExit):
        P.parse_cell("w2a2")


def test_setup_main3_is_main_for_three_passes():
    P.configure_setup("main3")
    try:
        assert P.SETUP == "main3" and P.PASSES == 3 and P.A_GRID == (4, 8)
        assert len(P.GRID_CELLS) == 35 and P.N_ES == 280
        assert [P.key(c) for c in P.EVAL_CELLS] == ["w8a8", "w4a4", "w2a8", "w2a4"]
        with pytest.raises(SystemExit):
            P.parse_cell("w2a2")
    finally:
        P.configure_setup("main")


def _scan_lists(tmp_path, monkeypatch, n_val=800):
    import pandas as pd
    import bbc.scans
    train = [f"t{i:05d}" for i in range(500)]
    val = [f"v{i:05d}" for i in range(n_val)]
    test = [f"s{i:05d}" for i in range(600)]
    calib = sorted(np.random.default_rng(1).choice(val, 64, replace=False).tolist())
    q = tmp_path / "q.json"
    json.dump({"val": val, "test": test, "calib": calib}, open(q, "w"))
    monkeypatch.setattr(P, "_official", lambda: (train, val, test))
    monkeypatch.setattr(bbc.scans, "admit", lambda names, *a, **k: (
        ["a"], pd.DataFrame({"condition": ["a"], "n_pos": [1], "n_neg": [1]})))
    return q


def test_make_scans_a2_extends_es_and_keeps_select(tmp_path, monkeypatch):
    """a2's lists: main's es plus the next 112 of the draw after select; train, val, test,
    calib and select equal to main's; marked 'setup': 'a2'. Main's file is unchanged by the
    rewrite (no 'setup' key, es = the first 280)."""
    q = _scan_lists(tmp_path, monkeypatch)
    P.make_scans(tmp_path / "m", quant_scans=q)
    m = json.load(open(tmp_path / "m" / "scans.json"))
    assert "setup" not in m and len(m["es"]) == 280
    rest = sorted(set(m["val"]) - set(m["calib"]))
    perm = np.random.default_rng(P.SEED).permutation(rest).tolist()
    assert m["es"] == sorted(perm[:280]) and m["select"] == sorted(perm[280:536])
    P.configure_setup("a2")
    P.make_scans(tmp_path / "a", quant_scans=q, same_as=tmp_path / "m" / "scans.json")
    a = json.load(open(tmp_path / "a" / "scans.json"))
    assert a["setup"] == "a2" and len(a["es"]) == 392
    assert a["es"] == sorted(perm[:280] + perm[536:648])
    for k in ("train", "val", "test", "calib", "select"):
        assert a[k] == m[k], k
    for x, y in (("es", "select"), ("es", "calib"), ("select", "calib")):
        assert not set(a[x]) & set(a[y]), (x, y)
    bad = dict(m, select=m["select"][1:] + [m["es"][0]])               # select must match
    json.dump(bad, open(tmp_path / "bad.json", "w"))
    with pytest.raises(SystemExit, match="differ"):
        P.make_scans(tmp_path / "b", quant_scans=q, same_as=tmp_path / "bad.json")
    with pytest.raises(SystemExit, match="es scans"):                  # too few val scans
        P.make_scans(tmp_path / "c", quant_scans=_scan_lists(tmp_path, monkeypatch, 700))


def test_setup_a2_1pass_is_a2_for_one_pass(tmp_path, monkeypatch):
    """a2_1pass: a2's grid, evaluation cells and lists (es 392, select as main's), 1 pass;
    its lists pass --same-as main's and are a2's exactly except the setup mark."""
    P.configure_setup("a2")
    cells, ev = list(P.GRID_CELLS), list(P.EVAL_CELLS)
    q = _scan_lists(tmp_path, monkeypatch)
    P.make_scans(tmp_path / "a", quant_scans=q)
    P.configure_setup("main")
    P.make_scans(tmp_path / "m", quant_scans=q)
    P.configure_setup("a2_1pass")
    assert P.PASSES == 1 and P.GRID_CELLS == cells and P.EVAL_CELLS == ev and P.N_ES == 392
    P.make_scans(tmp_path / "p", quant_scans=q, same_as=tmp_path / "m" / "scans.json")
    a = json.load(open(tmp_path / "a" / "scans.json"))
    p = json.load(open(tmp_path / "p" / "scans.json"))
    lists = ("train", "val", "test", "calib", "es", "select")
    assert p["setup"] == "a2_1pass" and all(p[k] == a[k] for k in lists)
    with pytest.raises(SystemExit, match="--setup a2_1pass"):
        P.configure_setup("a2")
        P._lists(argparse.Namespace(out=str(tmp_path / "p"), smoke=False))


def test_setup_low_1pass_grid_cells_and_back():
    """low_1pass: w 2-4 x a 2-4 (9 cells), 1 pass, es 72, evaluated at fp and W4A4, W2A4,
    W4A2, W2A2, W3A3; fit gets the 2-4 ranges; main restores w 2-8 and main's cells."""
    P.configure_setup("low_1pass")
    try:
        assert P.SETUP == "low_1pass" and P.PASSES == 1
        assert P.W_GRID == (2, 4) and P.A_GRID == (2, 4)
        assert P.GRID_CELLS == [(w, a) for w in (2, 3, 4) for a in (2, 3, 4)]
        assert [P.key(c) for c in P.EVAL_CELLS] == ["w4a4", "w2a4", "w4a2", "w2a2", "w3a3"]
        assert P.N_ES == 72 and P.N_SELECT == 256 and P.LR == 1e-5
        assert P.train_ranges() == ((2, 4), (2, 4))
        for c in ("w8a8", "w2a8", "w8a2", "w4a5"):
            with pytest.raises(SystemExit):
                P.parse_cell(c)
        m = _net()
        assert pbn.add_private_bn(m, P.GRID_CELLS) == 2
        assert P.drift(m).keys() == {P.key(c) for c in P.GRID_CELLS}
    finally:
        P.configure_setup("main")
    assert P.W_GRID == (2, 8) and len(P.GRID_CELLS) == 35 and P.N_ES == 280
    assert [P.key(c) for c in P.EVAL_CELLS] == ["w8a8", "w4a4", "w2a8", "w2a4"]


def test_make_scans_low_1pass_takes_the_first_72_of_main_es(tmp_path, monkeypatch):
    """low_1pass's lists: es = the first 72 of main's draw (inside main's 280); train, val,
    test, calib and select equal to main's; --same-as main's passes, a changed select
    fails; steps of other setups refuse the lists."""
    q = _scan_lists(tmp_path, monkeypatch)
    P.make_scans(tmp_path / "m", quant_scans=q)
    m = json.load(open(tmp_path / "m" / "scans.json"))
    rest = sorted(set(m["val"]) - set(m["calib"]))
    perm = np.random.default_rng(P.SEED).permutation(rest).tolist()
    P.configure_setup("low_1pass")
    try:
        P.make_scans(tmp_path / "l", quant_scans=q, same_as=tmp_path / "m" / "scans.json")
        lo = json.load(open(tmp_path / "l" / "scans.json"))
        assert lo["setup"] == "low_1pass" and lo["es"] == sorted(perm[:72])
        assert set(lo["es"]) <= set(m["es"])
        for k in ("train", "val", "test", "calib", "select"):
            assert lo[k] == m[k], k
        bad = dict(m, select=m["select"][1:] + [m["es"][-1]])
        json.dump(bad, open(tmp_path / "bad.json", "w"))
        with pytest.raises(SystemExit, match="differ"):
            P.make_scans(tmp_path / "b", quant_scans=q, same_as=tmp_path / "bad.json")
        with pytest.raises(SystemExit, match="--setup main"):
            P._lists(argparse.Namespace(out=str(tmp_path / "m"), smoke=False))
    finally:
        P.configure_setup("main")
    with pytest.raises(SystemExit, match="--setup low_1pass"):
        P._lists(argparse.Namespace(out=str(tmp_path / "l"), smoke=False))


def test_make_scans_main3_equals_main(tmp_path, monkeypatch):
    """main3's lists are main's, every one (es too), marked 'setup': 'main3'; --same-as
    main's file passes, and steps of main refuse them (and main3's steps refuse main's)."""
    q = _scan_lists(tmp_path, monkeypatch)
    P.make_scans(tmp_path / "m", quant_scans=q)
    m = json.load(open(tmp_path / "m" / "scans.json"))
    P.configure_setup("main3")
    try:
        P.make_scans(tmp_path / "t", quant_scans=q, same_as=tmp_path / "m" / "scans.json")
        t = json.load(open(tmp_path / "t" / "scans.json"))
        assert t["setup"] == "main3"
        for k in ("train", "val", "test", "calib", "es", "select"):
            assert t[k] == m[k], k
        ns = lambda out: argparse.Namespace(out=str(out), smoke=False)  # noqa: E731
        with pytest.raises(SystemExit, match="--setup main"):
            P._lists(ns(tmp_path / "m"))
    finally:
        P.configure_setup("main")
    with pytest.raises(SystemExit, match="--setup main3"):
        P._lists(argparse.Namespace(out=str(tmp_path / "t"), smoke=False))


def test_steps_refuse_lists_of_another_setup(tmp_path, monkeypatch):
    q = _scan_lists(tmp_path, monkeypatch)
    P.make_scans(tmp_path / "m", quant_scans=q)
    P.configure_setup("a2")
    P.make_scans(tmp_path / "a", quant_scans=q)
    ns = lambda out: argparse.Namespace(out=str(out), smoke=False)      # noqa: E731
    assert len(P._lists(ns(tmp_path / "a"))["es"]) == 392
    with pytest.raises(SystemExit, match="--setup main"):
        P._lists(ns(tmp_path / "m"))
    P.configure_setup("main")
    assert len(P._lists(ns(tmp_path / "m"))["es"]) == 280
    with pytest.raises(SystemExit, match="--setup a2"):
        P._lists(ns(tmp_path / "a"))
    with pytest.raises(SystemExit, match="--setup a2"):
        P.report(argparse.Namespace(out=str(tmp_path / "a"), smoke=False, eval_dir=None,
                                    models=None, compare=None))
    with pytest.raises(SystemExit, match="Merlin's"):
        P.main(["report", "--out", str(tmp_path / "a"), "--backbone", "pillar0",
                "--setup", "a2"])


@pytest.mark.parametrize("setup,w_grid,a_grid,n_es,passes", [
    ("a2", (2, 8), (2, 8), 392, 3), ("main3", (2, 8), (4, 8), 280, 3),
    ("a2_1pass", (2, 8), (2, 8), 392, 1), ("low_1pass", (2, 4), (2, 4), 72, 1)])
@pytest.mark.parametrize("smoke", [False, True])
def test_train_hands_fit_three_passes_over_the_same_scans(tmp_path, monkeypatch, smoke, setup,
                                                          w_grid, a_grid, n_es, passes):
    """train --setup a2 / main3 / a2_1pass / low_1pass: fit gets the w 2-8 x a 2-8 / 2-8 x
    4-8 / 2-8 x 2-8 / 2-4 x 2-4 grid, 3 / 3 / 1 / 1 x 1,896 steps over the same 15,168
    scans as main (smoke: x 40 over 320), validation every 711 / 711 / 237 / 237 steps
    (smoke 20 per pass) on 392 / 280 / 392 / 72 es scans; status.json records the setup
    and passes."""
    import types
    import bbc.extract
    import bbc.models
    P.configure_setup(setup)
    lists = {"train": [f"t{i:05d}" for i in range(15175)], "es": [f"e{i}" for i in range(n_es)]}
    if smoke:
        lists["train"] = lists["train"][:P.SMOKE_STEPS * P.BATCH]
    monkeypatch.setattr(P, "_lists", lambda a: lists)
    monkeypatch.setattr(P, "_paths", lambda: None)
    monkeypatch.setattr(P, "build", lambda m: _net())
    monkeypatch.setattr(bbc.models, "get", lambda name: types.SimpleNamespace(preprocess=None))
    monkeypatch.setattr(bbc.extract, "_Scans", lambda names, paths, pre: list(names))
    got = {}

    def fake_fit(model, dataset, **kw):
        got.update(kw, dataset=dataset)
        return model
    monkeypatch.setattr(rf, "fit", fake_fit)
    P.train(argparse.Namespace(out=str(tmp_path), smoke=smoke, workers=0, prefetch=2,
                               train_cell=None, no_weight_updates=False))
    per_pass = 40 if smoke else 1896
    assert got["w_bits"] == w_grid and got["a_bits"] == a_grid
    assert got["max_steps"] == passes * per_pass and got["n_train"] == 8 * per_pass
    assert got["val_every"] == (20 * passes if smoke else -(-passes * per_pass // 8))
    assert len(got["val_dataset"]) == n_es
    assert got["val_window"] > -(-got["max_steps"] // got["val_every"])  # never fills
    assert got["lr"] == 1e-5 and got["batch_size"] == 8 and got["early_stopping"] is False
    st = json.load(open(tmp_path / ("smoke" if smoke else "") / "train" / "status.json"))
    assert st["setup"] == setup and st["passes"] == passes and st["steps"] == passes * per_pass
    assert st["w_grid"] == list(w_grid) and st["a_grid"] == list(a_grid)


def test_through_fit_three_passes_each_a_full_reshuffle(tmp_path, monkeypatch):
    """rsqr.fit in step mode with max_steps = 3 passes' worth: the training positions come
    as three consecutive permutations of the n_train scans (each scan 3 times, no step
    straddling a pass), the first equal to a 1-pass run's, and the logged passes reach 3."""
    takes = {}

    class Rec(rf._PassOrder):
        def take(self, k):
            out = super().take(k)
            takes.setdefault(self.tag, []).extend(out)
            return out

    def run(out, steps, tag):
        monkeypatch.setattr(rf, "_PassOrder", type("R", (Rec,), {"tag": tag}))
        m = _net()
        pbn.add_private_bn(m, [(2, 2), (2, 3)])
        P.patch_fit()
        rf.fit(m, _Vols(32, 0), w_bits=(2, 2), a_bits=(2, 3), lr=1e-3, batch_size=4,
               n_train=32, max_steps=steps, val_every=8, val_window=steps,
               val_dataset=_Vols(8, 1), early_stopping=False, output_dir=str(out),
               device=torch.device("cpu"), num_workers=0, exempt=("0",))
        return json.load(open(out / "results.json"))

    res = run(tmp_path / "a", 24, "three")
    run(tmp_path / "b", 8, "one")
    t = takes["three"]
    assert len(t) == 96
    for p in range(3):
        assert sorted(t[32 * p:32 * (p + 1)]) == list(range(32)), p
    assert t[:32] == takes["one"]
    assert t[32:64] != t[:32]
    assert res["loss_curve"][-1]["passes"] == 3 and res["loss_curve"][-1]["step"] == 24


# ── the real Pillar-0 ──────────────────────────────────────────────────────

def test_pillar0_teacher_and_student_as_released_bn_untouched():
    pytest.importorskip("timm")
    from rsqr.ptq import QUANTIZABLE
    from fnmatch import fnmatch
    from rsqr_eval.models import pillar0 as p0
    if not (p0.paths.pillar0_checkpoint() / "model.safetensors").exists():
        pytest.skip("no Pillar-0 checkpoint")
    P.configure("pillar0")
    t, s = P.build("teacher"), P.build("student")
    assert len([m for m in t.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]) == 8
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in s.modules())
    pbns = [m for m in s.modules() if isinstance(m, pbn.PrivateBN)]
    assert len(pbns) == 8 and all(len(m.cells) == 35 for m in pbns)
    st, ss = t.state_dict(), s.state_dict()
    # every teacher tensor is in the student unchanged (BN: published statistics, gamma,
    # beta); the student adds one mean/var per cell, each starting at the published ones
    assert all(torch.equal(st[k], ss[k]) for k in st if not k.endswith("num_batches_tracked"))
    for k in ss:
        if k not in st:
            base = k.rsplit(".", 1)[0] + (".running_mean" if ".mean_w" in k else ".running_var")
            assert torch.equal(ss[k], st[base]), k
    names = [n for n, m in s.named_modules() if isinstance(m, QUANTIZABLE)]
    for pat in P.EXEMPT:
        assert any(fnmatch(n, pat) for n in names), pat
    with pytest.raises(SystemExit):
        P.build("other")


# ── the real Merlin ────────────────────────────────────────────────────────

def test_merlin_student_has_35_private_cells_and_starts_as_published():
    pytest.importorskip("monai")
    pub, st = P.build("teacher"), P.build("student")
    pbns = [m for m in st.modules() if isinstance(m, pbn.PrivateBN)]
    assert len(pbns) == 155 and all(len(m.cells) == 35 for m in pbns)
    x = torch.rand(1, 1, 32, 32, 16)
    with torch.no_grad():
        a = pub(x)
        assert torch.allclose(st(x), a, rtol=1e-4, atol=1e-6)
        pbn.Cell.now = (2, 4)
        assert torch.allclose(st(x), a, rtol=1e-4, atol=1e-6)


# ── --bn-from: a cell evaluated with another cell's private statistics ─────

def test_parse_bn_from():
    assert P.parse_bn_from(None) == {}
    assert P.parse_bn_from(["w2a8=w2a4"]) == {(2, 8): (2, 4)}
    assert P.parse_bn_from(["w2a8=w2a4", "w4a4=estimated"]) == \
        {(2, 8): (2, 4), (4, 4): "estimated"}
    for bad in (["w2a8"], ["w2a8=w2a8"], ["w3a5=w2a4"], ["w2a8=w9a4"],
                ["w2a8=w2a4", "w2a8=w3a4"], ["w8a8=fp"], ["w8a8=published"],
                ["w8a8=estimated", "w8a8=w2a4"]):
        with pytest.raises(SystemExit):
            P.parse_bn_from(bad)


def test_bn_from_copies_the_statistics_in_memory_only(monkeypatch):
    monkeypatch.setattr(P, "N_BN", 2)
    net = _tiny_models()["student"]
    before = _bufs(net)
    assert P.bn_from(net, {(2, 8): (2, 4)}) == 2
    after = _bufs(net)
    for k, v in after.items():
        if k.endswith(("mean_w2a8", "var_w2a8")):
            src = k.replace("w2a8", "w2a4")
            assert torch.equal(v, before[src])
            if k.endswith("var_w2a8"):              # the tiny model's means coincide
                assert not torch.equal(v, before[k])
        else:
            assert torch.equal(v, before[k])
    monkeypatch.setattr(P, "PRIVATE_BN", False)          # a backbone without private BN
    with pytest.raises(SystemExit):
        P.bn_from(net, {(2, 8): (2, 4)})


def test_select_extract_probe_with_bn_from(tiny, monkeypatch):
    """--bn-from w2a8=w2a4 into its own folder: the w2a8 column is the student at W2A8 with
    W2A4's statistics; every other column equals the default evaluation's; the default
    folder is not touched."""
    from rsqr.ptq import Calibration, quantized_forward
    monkeypatch.setattr(P, "N_BN", 2)
    args, nets = tiny
    stu = lambda **kw: argparse.Namespace(**{**vars(args), "model": "student", **kw})
    tea = lambda **kw: argparse.Namespace(**{**vars(args), "model": "teacher", **kw})
    P.select(stu()); P.extract(stu())                                 # default, eval_qw/
    base = P._eval_root(args)
    mapped = dict(eval_dir="eval_bn", bn_from=["w2a8=w2a4"])
    root = P._eval_root(argparse.Namespace(**{**vars(args), **mapped}))
    assert root == P._root(args) / "eval_bn"
    with pytest.raises(SystemExit):                                   # teacher: no private BN
        P.select(tea(**mapped))
    P.select(tea(eval_dir="eval_bn")); P.extract(tea(eval_dir="eval_bn"))
    P.select(stu(**mapped))
    with pytest.raises(SystemExit):                                   # mismatch with selection
        P.extract(stu(eval_dir="eval_bn"))
    P.extract(stu(**mapped))

    sel = json.load(open(root / "selection.student.json"))
    assert sel["bn_from"] == {"w2a8": "w2a4"}
    cal = lambda r, c: Calibration.load(str(r / "calib" / f"student.{c}.npz"))
    same = lambda a, b: all(np.array_equal(a.hists[k].counts, b.hists[k].counts)
                            for k in a.hists)
    # Histograms: W2 weights, FP activations; with W2A4's statistics w2a8 records exactly
    # what w2a4 does, and no longer what the default w2a8 did.
    assert same(cal(root, "w2a8"), cal(root, "w2a4"))
    assert not same(cal(root, "w2a8"), cal(base, "w2a8"))

    z, z0 = np.load(root / "features" / "student.npz"), np.load(base / "features" / "student.npz")
    for k in ("fp", "w8a8", "w4a4", "w2a4"):
        assert np.array_equal(z[f"X_{k}"], z0[f"X_{k}"]), k
    assert not np.allclose(z["X_w2a8"], z0["X_w2a8"], atol=1e-3)
    prov = json.load(open(root / "features" / "student.json"))
    assert prov["bn_from"] == {"w2a8": "w2a4"} and "w2a8: w2a4's private statistics" in prov["bn"]

    # The w2a8 rows are a direct forward at (2, 8) with W2A4's statistics.
    net = copy.deepcopy(nets["student"])
    P.bn_from(net, {(2, 8): (2, 4)})
    vols = [x for x, _ in P._loader(P._lists(args)["val"][:4], args, 4)][0]
    with torch.no_grad():
        pbn.Cell.now = (2, 8)
        with quantized_forward([net], P.qspec((2, 8), sel["cells"]["w2a8"]["clip"]),
                               cal(root, "w2a8"), exempt=P.EXEMPT,
                               exempt_bits=P.EXEMPT_BITS):
            ref = net(vols).numpy()
        pbn.Cell.now = None
    assert np.allclose(z["X_w2a8"][:4], ref, atol=1e-5)

    P.probe(argparse.Namespace(**{**vars(args), "eval_dir": "eval_bn"}))
    md = (root / "summary.md").read_text()
    assert "w2a8 evaluated with w2a4's statistics" in md.splitlines()[0]
    assert not (base / "probe_results.csv").exists()                  # default folder untouched


# ── bnstats: private statistics estimated after training ───────────────────

def _with_observers(tiny, monkeypatch, captured=None):
    """The tiny student's checkpoint with trained-looking observers (seeded through the
    training quantizer), train scans in the lists, and (if `captured`) a hook on every
    private BN that records (cell, input) during forwards."""
    from rsqr.ptq import attach_observers
    args, nets = tiny
    monkeypatch.setattr(P, "N_BN", 2)
    P.patch_fit()
    net = copy.deepcopy(nets["student"])
    obs = attach_observers(net)
    lists = P._lists(args)
    xs = [x for x, _ in P._loader(lists["val"][:16], args, 8)]
    from rsqr.ptq import QuantSpec
    with torch.no_grad():
        for x in xs:                    # seeded at FP as rsqr.fit does, then one QAT update
            with rf._static_quantized_forward([net], QuantSpec(w_bits=None, a_bits=None),
                                              calibration=None, observers=obs,
                                              update_observers=True):
                net(x)
        with rf._quant_ctx(net, 2, 4, obs, update_observers=True, exempt=P.EXEMPT,
                           exempt_bits=P.EXEMPT_BITS):
            net(xs[0])
        pbn.Cell.now = None
    ck = args.out + "/train/checkpoint_best.pt"
    torch.save({"epoch": -1, "student": nets["student"].state_dict(),
                "observers": rf._observer_state(obs)}, ck)
    monkeypatch.setattr(P, "_lists", lambda a: {**lists, "train": lists["val"] + lists["test"]})
    if captured is not None:
        def load(m, root, dev):
            n = copy.deepcopy(nets[m])
            for name, mod in n.named_modules():
                if isinstance(mod, pbn.PrivateBN):
                    mod.register_forward_pre_hook(
                        lambda mod_, inp, name=name: captured.append(
                            (name, pbn.Cell.now, mod_.training, inp[0].detach().clone())))
            return n
        monkeypatch.setattr(P, "load", load)
    return args, nets, ck


def test_bnstats_is_a_momentum_average_of_the_batches_from_published(tiny, monkeypatch):
    """Per cell: start at the published statistics, then one momentum-0.1 update per batch
    of 8 with the batch's mean and (unbiased) variance of the BN's input, in train mode,
    under the cell's quantizer. Same scans for every cell; weights, observers and the
    checkpoint unchanged."""
    from bbc.extract import sha256
    captured, served = [], []
    args, nets, ck = _with_observers(tiny, monkeypatch, captured)
    sha0 = sha256(ck)
    orig_loader = P._loader

    def spy(names, a, batch_size=1):
        served.append(list(names))
        return orig_loader(names, a, batch_size)
    monkeypatch.setattr(P, "_loader", spy)
    a = argparse.Namespace(**{**vars(args), "cells": ["w8a8", "w4a4"], "updates": 3})
    P.bnstats(a)
    z = torch.load(P._root(args) / "train" / "bnstats.pt", weights_only=True)
    js = json.load(open(P._root(args) / "train" / "bnstats.json"))
    assert set(z["cells"]) == {"w8a8", "w4a4"} and z["updates"] == 3 and len(z["scans"]) == 24
    assert js["scans"] == z["scans"] and set(z["scans"]) <= set(P._lists(args)["train"])
    assert sha256(ck) == sha0
    pub = {n: (m.running_mean, m.running_var) for n, m in P._private_bns(nets["student"])}
    for c in [(8, 8), (4, 4)]:
        for name, (pm, pv) in pub.items():
            rows = [x for n, cell, tr, x in captured if n == name and cell == c]
            assert len(rows) == 3
            assert all(tr for n, cell, tr, _ in captured if n == name and cell == c)
            m, v = pm.clone(), pv.clone()
            for x in rows:
                dims = [0] + list(range(2, x.dim()))
                m = 0.9 * m + 0.1 * x.mean(dims)
                v = 0.9 * v + 0.1 * x.var(dims, unbiased=True)
            em, ev = z["cells"][P.key(c)][name]
            assert torch.allclose(em, m, atol=1e-5) and torch.allclose(ev, v, atol=1e-5)
            assert not torch.allclose(ev, pv, atol=1e-4)
    # the same scans, in the same order, in every cell
    assert served == [z["scans"], z["scans"]]
    d = js["distances"]["w4a4"]
    assert set(d) == {"to_trained_same_cell", "to_trained_w2a4", "to_published",
                      "trained_to_published", "wall_s"}
    assert pbn.Cell.now is None
    with pytest.raises(SystemExit):                                   # no overwrite
        P.bnstats(a)


def test_eval_with_estimated_statistics(tiny, monkeypatch):
    """--bn-from w8a8=estimated: the cell runs with the bnstats estimate; extract refuses a
    bnstats.pt other than the one the selection used."""
    args, nets, ck = _with_observers(tiny, monkeypatch)
    P.bnstats(argparse.Namespace(**{**vars(args), "cells": ["w8a8"], "updates": 2}))
    f = P._root(args) / "train" / "bnstats.pt"
    est = torch.load(f, weights_only=True)["cells"]
    net = copy.deepcopy(nets["student"])
    P.bn_from(net, P.parse_bn_from(["w8a8=estimated"]), est)
    for name, m in P._private_bns(net):
        assert torch.equal(m.stats((8, 8))[1], est["w8a8"][name][1])
        assert torch.equal(m.stats((4, 4))[1], P._private_bns(nets["student"])[0][1].stats((4, 4))[1]
                           if name == "1" else m.stats((4, 4))[1])
    stu = argparse.Namespace(**{**vars(args), "model": "student", "eval_dir": "eval_est",
                                "bn_from": ["w8a8=estimated"]})
    with pytest.raises(SystemExit):                                   # w4a4 not estimated
        P._bn_from_args(argparse.Namespace(**{**vars(stu), "bn_from": ["w4a4=estimated"]}),
                        "student")
    P.select(stu)
    sel = json.load(open(P._eval_root(stu) / "selection.student.json"))
    assert sel["bn_from"] == {"w8a8": "estimated"} and len(sel["bn_file_sha256"]) == 64
    z = torch.load(f, weights_only=True)
    z["updates"] += 1
    torch.save(z, f)                                                  # a different file
    with pytest.raises(SystemExit):
        P.extract(stu)


def test_extract_with_observer_ranges(tiny, monkeypatch):
    """--ranges observers: no select; every cell runs with the checkpoint's
    observer ranges, frozen, and the cell's BN statistics (here with --bn-from
    w8a8=estimated, as the fixed student is run); fp is the model as is. The provenance names
    the range source; the teacher is refused; a calibrated selection in the same folder is
    refused; probe and report run with the teacher calibrated beside it."""
    from bbc.extract import sha256
    from rsqr.ptq import QuantSpec, quantized_forward
    args, nets, ck = _with_observers(tiny, monkeypatch)
    P.bnstats(argparse.Namespace(**{**vars(args), "cells": ["w8a8"], "updates": 2}))
    sha0 = sha256(ck)
    ed, mp = "eval_obs", ["w8a8=estimated"]

    def a(m, **k):
        return argparse.Namespace(**{**vars(args), "model": m, "eval_dir": ed, **k})
    with pytest.raises(SystemExit):                                   # no trained observers
        P.extract(a("teacher", ranges="observers"))
    P.select(a("teacher"))
    P.extract(a("teacher"))
    P.extract(a("student", ranges="observers", bn_from=mp))
    root = P._eval_root(a("student"))
    assert not (root / "selection.student.json").exists()
    assert not list((root / "calib").glob("student.*"))
    assert sha256(ck) == sha0
    prov = json.load(open(root / "features" / "student.json"))
    assert prov["activation_ranges"].startswith("observers")
    assert prov["calibration"] is None and prov["histograms"] is None
    assert prov["observers"]["sha256"] == sha0 and prov["observers"]["percentile"] == 99.9
    assert prov["bn_from"] == {"w8a8": "estimated"} and len(prov["bn_file_sha256"]) == 64

    z = np.load(root / "features" / "student.npz")
    vols = [x for x, _ in P._loader(P._lists(args)["val"][:4], args, 4)][0]
    net = copy.deepcopy(nets["student"])
    est = torch.load(P._root(args) / "train" / "bnstats.pt", weights_only=True)["cells"]
    P.bn_from(net, P.parse_bn_from(mp), est)
    obs = P.restore_observers(net, torch.load(ck, weights_only=True)["observers"])
    with torch.no_grad():
        pbn.Cell.now = None
        assert np.allclose(z["X_fp"][:4], net(vols).numpy(), atol=1e-5)
        for c in P.EVAL_CELLS:
            pbn.Cell.now = c
            spec = QuantSpec(w_bits=c[0], a_bits=c[1], w_policy="mse", a_policy="percentile")
            with quantized_forward([net], spec, None, observers=obs, exempt=P.EXEMPT,
                                   exempt_bits=P.EXEMPT_BITS):
                ref = net(vols).numpy()
            pbn.Cell.now = None
            assert np.allclose(z[f"X_{P.key(c)}"][:4], ref, atol=1e-5), c
    assert not np.allclose(z["X_w2a4"][:4], z["X_fp"][:4], atol=1e-3)

    P.probe(argparse.Namespace(**{**vars(args), "eval_dir": ed}))
    md = (root / "summary.md").read_text()
    assert "activation ranges from training" in md.splitlines()[0]
    assert "w8a8 evaluated with" in md.splitlines()[0]
    assert "training observers" in md and "Activation clip" in md     # teacher's clip table

    (root / "features" / "student.npz").unlink()                      # no mixing in one folder
    (root / "selection.student.json").write_text("{}")
    with pytest.raises(SystemExit):
        P.extract(a("student", ranges="observers", bn_from=mp))


def test_report_names_a_run_without_weight_updates(tiny):
    args, _ = tiny
    st = {"status": "completed", "batch": 8, "steps": 8, "n_train": 64, "lr": 1e-5,
          "w_policy": "mse", "workers": 0, "wall_s": 10, "w_grid": [2, 8], "a_grid": [4, 8],
          "weight_updates": "none", "optimizer_steps_skipped": 8,
          "weights_unchanged": {"returned": True, "saved": True},
          "cell_draws": {"w2a4": 3, "w8a8": 5}}
    json.dump(st, open(P._root(args) / "train" / "status.json", "w"))
    P.report(argparse.Namespace(**{**vars(args), "models": list(P.MODELS), "compare": None}))
    md = (P._eval_root(args) / "summary.md").read_text()
    assert md.startswith("# Published Merlin vs the same weights run through RSQR training "
                         "without weight updates")
    assert "8 steps skipped" in md and "returned / saved: True / True" in md
    assert "w8a8 5 (59.0%), w4a4 0 (100.0%), w2a8 0 (100.0%), w2a4 3 (72.9%)" in md
    assert "lr 1e-05" not in md and "this run's network" in md


def test_report_lists_draws_of_a_student_run(tiny):
    """A normal (sampled) student run reports its draws per evaluation cell too, with the
    share of the published statistics left, (1 - momentum)^draws."""
    args, _ = tiny
    st = {"status": "completed", "batch": 8, "steps": 8, "n_train": 64, "lr": 1e-5,
          "w_policy": "mse", "workers": 0, "wall_s": 10, "w_grid": [2, 8], "a_grid": [4, 8],
          "cell_draws": {"w2a4": 2, "w8a8": 6, "w4a4": 0, "w2a8": 0}, "bn_momentum": 0.1}
    json.dump(st, open(P._root(args) / "train" / "status.json", "w"))
    P.report(argparse.Namespace(**{**vars(args), "models": list(P.MODELS), "compare": None}))
    md = (P._eval_root(args) / "summary.md").read_text()
    assert "w8a8 6 (53.1%), w4a4 0 (100.0%), w2a8 0 (100.0%), w2a4 2 (81.0%)" in md
    assert "over all 4 cells drawn: 0 to 6" in md and "this run's network" not in md


def test_count_draws_counts_optimizer_steps_with_accumulation():
    """Pillar-0 (ACCUM 8): a draw is held for 8 micro-batches; count_draws counts it once."""
    import random
    P.configure("pillar0")
    P.ACCUM, P.WORLD = 8, 1                    # accumulation (no backbone uses it now)
    P.patch_fit()
    random.seed(3)
    with P.count_draws(P.ACCUM) as d:
        smp = rf.BitWidthSampler((2, 3), (4, 5))
        got = [smp.sample() for _ in range(8 * 10)]
    assert rf.BitWidthSampler is not None and sum(d.values()) == 10 and len(d) == 4
    steps = [got[i] for i in range(0, 80, 8)]
    assert all(got[i] == got[i - i % 8] for i in range(80))          # held per step
    assert d == {P.key(c): steps.count(c) for c in smp.configs}


# ── the package path (rsqr.fit(bn="private", w_clip="mse"), rsqr.quantized) ──────

def _addon_run(out, cells, seed_random=5):
    """The add-on's training path: private BN added before fit, fit's quantizer patched."""
    import random
    m = _net()
    pbn.add_private_bn(m, cells)
    P.patch_fit()
    random.seed(seed_random)
    try:
        return rf.fit(m, _Vols(32, 0), w_bits=(2, 3), a_bits=(4, 5), lr=1e-2, batch_size=4,
                      n_train=32, max_steps=8, val_every=4, val_window=3,
                      val_dataset=_Vols(16, 1), early_stopping=False, output_dir=str(out),
                      device=torch.device("cpu"), num_workers=0, exempt=("0",))
    finally:
        rf._quant_ctx = ORIG_QUANT_CTX
        rf._OBS_INIT_BATCHES = ORIG_OBS


def _package_run(out, seed_random=5):
    """The same training through the package alone: no patch, published torch BNs in."""
    import random
    assert rf._quant_ctx is ORIG_QUANT_CTX
    random.seed(seed_random)
    return rf.fit(_net(), _Vols(32, 0), w_bits=(2, 3), a_bits=(4, 5), lr=1e-2, batch_size=4,
                  n_train=32, max_steps=8, val_every=4, val_dataset=_Vols(16, 1),
                  bn="private", w_clip="mse", checkpoint="final", output_dir=str(out),
                  device=torch.device("cpu"), num_workers=0, exempt=("0",))


def test_package_training_equals_addon_training(tmp_path):
    """Same seeded bit draws: the package path trains the bitwise-same student (weights,
    every private statistic) with the same final observer ranges as the add-on's patch."""
    cells = [(2, 4), (2, 5), (3, 4), (3, 5)]
    a = _addon_run(tmp_path / "a", cells)
    b = _package_run(tmp_path / "b")
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa) == set(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    ca = torch.load(tmp_path / "a" / "checkpoint_best.pt", weights_only=True)
    cb = torch.load(tmp_path / "b" / "checkpoint_best.pt", weights_only=True)
    assert ca["epoch"] == cb["epoch"] == -1
    assert ca["observers"] == cb["observers"]
    moved = [c for c in cells if not torch.equal(
        sb[f"1.var_{P.key(c)}"], _net().state_dict()["1.running_var"])]
    assert moved                                   # the comparison is not of untrained nets


def test_package_quantized_equals_addon_extract(tmp_path):
    """rsqr.load_student + rsqr.quantized give bitwise the features of `extract --ranges
    observers` (restored observers, the cell's private statistics, MSE weight clip, the
    exempt stem at 8 bit), at fp and at every grid cell."""
    import rsqr
    from rsqr.ptq import QuantSpec, quantized_forward
    cells = [(2, 4), (2, 5), (3, 4), (3, 5)]
    _package_run(tmp_path)
    path = tmp_path / "checkpoint_best.pt"
    ck = torch.load(path, weights_only=True)
    net = _net()
    pbn.add_private_bn(net, cells)
    net.load_state_dict(ck["student"], strict=True)
    net.eval()
    obs = P.restore_observers(net, ck["observers"])
    st = rsqr.load_student(_net(), path)
    x = _Vols(6, 7).x
    wcache = {}
    with torch.no_grad():
        assert torch.equal(net(x), st(x))
        for c in cells:
            spec = QuantSpec(w_bits=c[0], a_bits=c[1], w_policy=P.W_POLICY,
                             a_policy="percentile",
                             a_percentile=float(ck["observers"]["percentile"]))
            pbn.Cell.now = c
            try:
                with quantized_forward([net], spec, None, observers=obs,
                                       weight_range_cache=wcache, exempt=("0",),
                                       exempt_bits=P.EXEMPT_BITS):
                    want = net(x)
            finally:
                pbn.Cell.now = None
            with rsqr.quantized(st, *c):
                got = st(x)
            assert torch.equal(want, got), c


# ── observers with attention sites (Pillar-0) ─────────────────────────────

class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp, self.qkv, self.out = nn.Linear(6, 16), nn.Linear(16, 48), nn.Linear(16, 4)

    def forward(self, x):                                       # x [B, T, 6]
        q, k, v = self.qkv(self.inp(x)).chunk(3, dim=-1)
        sh = lambda z: z.reshape(z.shape[0], z.shape[1], 2, 8).transpose(1, 2)  # noqa: E731
        a = torch.nn.functional.scaled_dot_product_attention(sh(q), sh(k), sh(v))
        return self.out(a.transpose(1, 2).reshape(x.shape[0], x.shape[1], 16).mean(1))


def test_restore_observers_brings_back_attention_sites():
    """Pillar-0's checkpoints hold one observer per attention site part (created by the
    training's seeding pass, not by attach_observers). Restored, the quantized forward is
    the one the training observers give, bit for bit; a malformed key is refused."""
    import copy
    from rsqr.ptq import QuantSpec, attach_observers, quantized_forward
    torch.manual_seed(0)
    net, x = _Attn().eval(), torch.randn(3, 10, 6)
    obs = attach_observers(net)
    with torch.no_grad(), quantized_forward([net], QuantSpec(), observers=obs,
                                            update_observers=True):
        net(x)                                                  # the FP seeding pass
    state = rf._observer_state(obs)
    assert {k.rsplit("::", 1)[1] for k in state["ranges"] if "::" in k} == {"q", "k", "v", "p"}
    net2 = copy.deepcopy(net)
    got = P.restore_observers(net2, state)
    assert set(got) == set(state["ranges"])
    spec = QuantSpec(w_bits=4, a_bits=4, w_policy="mse")
    with torch.no_grad():
        with quantized_forward([net], spec, observers=obs):
            a = net(x)
        with quantized_forward([net2], spec, observers=got):
            b = net2(x)
    assert torch.equal(a, b)
    bad = {**state, "ranges": {**state["ranges"], "sdpa#0[x]::z": {"lo": 0.0, "hi": 1.0}}}
    with pytest.raises(SystemExit, match="unexpected observer keys"):
        P.restore_observers(copy.deepcopy(net), bad)


# ── a student trained under another setup, evaluated at this setup's cells ─

def _build_tiny(teacher):
    def build(m, cells=None):
        n = copy.deepcopy(teacher)
        if m == "student":
            pbn.add_private_bn(n, P.GRID_CELLS if cells is None else cells)
        return n
    return build


def test_load_student_trained_under_another_setup(tmp_path, monkeypatch):
    """The main-grid fixed-W2A4 student loaded under low_1pass: its own cells as saved
    (the main-only ones kept too), low_1pass cells it lacks at the published statistics and
    listed in absent_cells. A student of the active setup still loads strictly."""
    teacher = _net(0)
    monkeypatch.setattr(P, "build", _build_tiny(teacher))
    student = P.build("student")                                     # main grid, 35 cells
    with torch.no_grad():
        for m in student.modules():
            if isinstance(m, pbn.PrivateBN):
                for c in m.cells:
                    m.stats(c)[1].mul_(1 + 0.01 * c[0] + 0.001 * c[1])
    (tmp_path / "train").mkdir()
    torch.save({"epoch": -1, "student": student.state_dict()},
               tmp_path / "train" / "checkpoint_best.pt")
    assert P.load("student", tmp_path, "cpu").absent_cells == []
    P.configure_setup("low_1pass")
    net = P.load("student", tmp_path, "cpu")
    absent = [(2, 2), (2, 3), (3, 2), (3, 3), (4, 2), (4, 3)]
    assert sorted(net.absent_cells) == absent
    for (_, a), (_, b) in zip(P._private_bns(net), P._private_bns(student)):
        assert set(a.cells) == set(P.GRID_CELLS) | set(b.cells)
        for c in b.cells:
            assert all(torch.equal(x, y) for x, y in zip(a.stats(c), b.stats(c)))
        for c in absent:
            assert torch.equal(a.stats(c)[0], b.running_mean)
            assert torch.equal(a.stats(c)[1], b.running_var)
    P.configure_setup("main")


def test_require_stats_refuses_absent_cells_without_estimates():
    P.configure_setup("low_1pass")
    net = nn.Identity()
    net.absent_cells = [(2, 2), (3, 3), (4, 2)]
    every = {c: P.ESTIMATED for c in [(2, 2), (3, 3), (4, 2)]}
    P._require_stats(net, every)
    P._require_stats(net, {**every, (4, 4): P.ESTIMATED})
    with pytest.raises(SystemExit):                       # w4a2 would run on published stats
        P._require_stats(net, {(2, 2): P.ESTIMATED, (3, 3): P.ESTIMATED})
    with pytest.raises(SystemExit):                       # copying an absent cell's stats
        P._require_stats(net, {**every, (2, 4): (2, 2)})
    net.absent_cells = []
    P._require_stats(net, {})


def test_report_of_a_student_trained_under_another_setup(tiny):
    """status.json of a main-setup fixed-W2A4 run, report under low_1pass: the title and a
    line say so, and no validation table (its es scans are main's)."""
    args, _ = tiny
    st = {"status": "completed", "batch": 8, "steps": 8, "n_train": 64, "lr": 1e-5,
          "w_policy": "mse", "workers": 0, "wall_s": 10, "w_grid": [2, 2], "a_grid": [4, 4]}
    json.dump(st, open(P._root(args) / "train" / "status.json", "w"))
    json.dump({"loss_curve": [{"epoch": 0, "step": 0, "val_loss": 0.5}]},
              open(P._root(args) / "train" / "results.json", "w"))
    P.configure_setup("low_1pass")
    P.report(argparse.Namespace(**{**vars(args), "models": list(P.MODELS), "compare": None}))
    md = (P._eval_root(args) / "summary.md").read_text()
    assert md.splitlines()[0].endswith("; trained under setup main, evaluated at setup "
                                       "low_1pass's cells, trained at fixed W2A4")
    assert "Trained under setup main (training log: that run's summary)" in md
    assert "Per validation round" not in md and "| 0 | 0 | 0.5000" not in md
    P.configure_setup("main")
    P.report(argparse.Namespace(**{**vars(args), "models": list(P.MODELS), "compare": None}))
    md = (P._eval_root(args) / "summary.md").read_text()
    assert "Trained under setup" not in md and "Per validation round" in md

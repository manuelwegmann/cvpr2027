"""CPU tests of the low-bit private-BN add-on. From addons/privbn_lowbit:

    PYTHONPATH=.:../bn_pilot:../backbone_compare:../backbone_compare/.pylib:../.. \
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

import bn_pilot as bp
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
    yield
    P.configure("merlin")
    P.StepSampler.watch = ()
    bp.Cell.now = None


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
        seen.append((spec, kw, bp.Cell.now))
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
            seen.append(bp.Cell.now)

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(rf, "_static_quantized_forward", lambda *a, **k: Inner())
    P.patch_fit()
    P.patch_fit()                                     # idempotent
    assert rf._quant_ctx._privbn_lowbit
    bp.Cell.now = None
    with rf._quant_ctx(None, 3, 5, {}, False):
        assert bp.Cell.now == (3, 5)
    assert seen == [(3, 5)] and bp.Cell.now is None
    with pytest.raises(ValueError):
        with rf._quant_ctx(None, 2, 4, {}, False):
            raise ValueError
    assert bp.Cell.now is None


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
    bp.add_private_bn(m, cells)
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
    assert bp.Cell.now is None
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
    bp.add_private_bn(m, cells)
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



def test_no_weight_updates_through_fit(tmp_path):
    """train --no-weight-updates: rsqr.fit runs as training does (the same scans in the same
    order, the same cell draws for the same `random` state, every optimizer step reached),
    the drawn cells' private statistics and the observer ranges move, and no weight changes:
    the returned and the saved network keep the input's parameters bitwise, and the FP
    features stay the teacher's. A normal run beside it does change the weights. Both
    patches are undone afterwards."""
    import random
    cells = [(2, 4), (2, 5), (3, 4), (3, 5)]
    P.patch_fit()

    def run(out, no_upd):
        m = _net()
        bp.add_private_bn(m, cells)
        ref = {k: p.detach().clone() for k, p in m.named_parameters()}
        bufs = _bufs(m)
        seen = []

        def hook(mod, inp):                  # training forwards only; copied into fit's student
            if torch.is_grad_enabled() and mod.training:
                seen.append((bp.Cell.now, float(inp[0].sum())))
        m.register_forward_pre_hook(hook)
        random.seed(5)
        with (P.no_weight_updates() if no_upd else contextlib.nullcontext({})) as rec:
            s = rf.fit(m, _Vols(32, 0), w_bits=(2, 3), a_bits=(4, 5), lr=1e-2, batch_size=4,
                       n_train=32, max_steps=8, val_every=4, val_window=3,
                       val_dataset=_Vols(16, 1), early_stopping=False, output_dir=str(out),
                       device=torch.device("cpu"), num_workers=0, exempt=("0",))
        return s, ref, bufs, seen, rec

    s0, ref0, _, seen0, _ = run(tmp_path / "a", False)
    s1, ref1, bufs1, seen1, rec = run(tmp_path / "b", True)
    assert torch.optim.Adam is ORIG_ADAM and rf.BitWidthSampler is ORIG_SAMPLER
    assert len(seen1) == 8 and seen1 == seen0          # same scans, order and cells
    assert rec["optimizer_steps"] == 8
    assert rec["cells"] == dict(collections.Counter(P.key(c) for c, _ in seen1))
    assert any(not torch.equal(p, ref0[k]) for k, p in s0.named_parameters())
    assert P._weights_unchanged(s1, ref1, tmp_path / "b" / "checkpoint_best.pt") == \
        {"returned": True, "saved": True}
    after = _bufs(s1)
    for k in ("1.running_mean", "1.running_var", "4.running_var"):
        assert torch.equal(after[k], bufs1[k]), "published statistics must not move"
    moved = {k.split(".")[1].split("_")[1] for k in bufs1 if not torch.equal(bufs1[k], after[k])}
    assert moved == set(rec["cells"])                  # exactly the drawn cells' statistics
    res = json.load(open(tmp_path / "b" / "results.json"))
    assert res["observer_curve"][-1]["hi_median"] != res["observer_curve"][0]["hi_median"]
    assert all(abs(r["val_fp_cos_centred"] - 1) < 1e-6 for r in res["loss_curve"])
    assert torch.load(tmp_path / "b" / "checkpoint_best.pt", weights_only=True)["epoch"] == -1


def test_no_weight_updates_needs_private_bn(tmp_path):
    P.configure("pillar0")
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
    bp.add_private_bn(student, P.GRID_CELLS)
    with torch.no_grad():
        for p in student.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
        for mod in student.modules():               # give the eval cells their own stats
            if isinstance(mod, bp.PrivateBN):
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
        bp.Cell.now = None
        assert np.allclose(z["X_fp"][:4], net(vols).numpy(), atol=1e-5)
        c = (2, 4)
        sel = json.load(open(root / "selection.student.json"))["cells"]["w2a4"]["clip"]
        cal = Calibration.load(str(root / "calib" / "student.w2a4.npz"))
        bp.Cell.now = c
        with quantized_forward([net], P.qspec(c, sel), cal, exempt=P.EXEMPT,
                               exempt_bits=P.EXEMPT_BITS):
            ref = net(vols).numpy()
        bp.Cell.now = None
    assert np.allclose(z["X_w2a4"][:4], ref, atol=1e-5)
    assert not np.allclose(z["X_w2a4"][:4], z["X_fp"][:4], atol=1e-3)


def test_histograms_recorded_with_the_cells_quantized_weights(tiny):
    """The saved histograms equal a calibrate() pass inside a weight-only quantized_forward
    at that cell (Cell.now set), and differ from the FP-weight pass the first full run used.
    That pass gave the trained student constant features at w <= 4 (2026-11-18)."""
    from rsqr.ptq import Calibration, calibrate, quantized_forward, QuantSpec
    args, nets = tiny
    a = argparse.Namespace(**{**vars(args), "model": "student"})
    P.select(a)
    assert bp.Cell.now is None
    net = nets["student"]
    xs = [x for x, _ in P._loader(P._lists(args)["calib"], args)]
    c = (2, 4)
    saved = Calibration.load(str(P._eval_root(args) / "calib" / "student.w2a4.npz"))
    with torch.no_grad():
        bp.Cell.now = c
        with quantized_forward([net], QuantSpec(w_bits=2, a_bits=None, w_policy="mse"), None,
                               exempt=P.EXEMPT, exempt_bits=P.EXEMPT_BITS):
            ref = calibrate(net, [(x,) for x in xs], n_batches=-1)
        fpw = calibrate(net, [(x,) for x in xs], n_batches=-1)
        bp.Cell.now = None
    assert set(saved.hists) == set(ref.hists)
    for k in ref.hists:
        assert np.allclose(saved.hists[k].counts, ref.hists[k].counts)
        assert saved.hists[k].lo == pytest.approx(ref.hists[k].lo)
        assert saved.hists[k].hi == pytest.approx(ref.hists[k].hi)
    first_conv = next(k for k in ref.hists)          # its input is the scan itself
    later = [k for k in ref.hists if k != first_conv]
    assert any(not np.allclose(saved.hists[k].counts, fpw.hists[k].counts) for k in later)
    # record_histograms restores whatever cell was set before it.
    bp.Cell.now = (8, 8)
    P.record_histograms(net, c, xs[:1], torch.device("cpu"))
    assert bp.Cell.now == (8, 8)


# ── Pillar-0: batch 1 x 8 accumulated, one cell per step, cached MSE ranges ──

def test_pillar0_config_keeps_merlins_step_arithmetic():
    P.configure("pillar0")
    assert P.BACKBONE == "pillar0" and P.BATCH == 1 and P.ACCUM == 8
    assert P.BATCH * P.ACCUM == P.EFFECTIVE_BATCH == 8
    assert 15175 // (P.BATCH * P.ACCUM) == 1896 and 1896 * 8 == 15168
    assert P.N_ES == 280 and P.OBS_SEED_SCANS == 256
    assert not P.PRIVATE_BN and P.WCACHE and P.N_BN == 8
    assert "visual.patch_embeds.abdomen_ct.conv_down.0" in P.EXEMPT
    assert P.EXEMPT_BITS == 8 and P.EVAL_BATCH == 1
    P.configure("merlin")
    assert (P.BATCH, P.ACCUM, P.EXEMPT, P.WCACHE) == (8, 1, ("i3.conv1",), False)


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
            seen.append(bp.Cell.now)
    net.register_forward_pre_hook(hook)
    return seen


def _fit_tiny(tmp_path, monkeypatch, wcache, seed=0):
    import random
    m = _net()
    P.configure("pillar0")
    P.EXEMPT = ("0",)
    P.BATCH, P.ACCUM, P.WCACHE = 2, 3, wcache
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
    assert not any(isinstance(m, bp.PrivateBN) for m in s.modules())
    bns = [m for m in s.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    assert len(bns) == 8
    st, ss = t.state_dict(), s.state_dict()
    assert st.keys() == ss.keys() and all(torch.equal(st[k], ss[k]) for k in st)
    names = [n for n, m in s.named_modules() if isinstance(m, QUANTIZABLE)]
    for pat in P.EXEMPT:
        assert any(fnmatch(n, pat) for n in names), pat
    with pytest.raises(SystemExit):
        P.build("other")


# ── the real Merlin ────────────────────────────────────────────────────────

def test_merlin_student_has_35_private_cells_and_starts_as_published():
    pytest.importorskip("monai")
    pub, st = P.build("teacher"), P.build("student")
    pbns = [m for m in st.modules() if isinstance(m, bp.PrivateBN)]
    assert len(pbns) == 155 and all(len(m.cells) == 35 for m in pbns)
    x = torch.rand(1, 1, 32, 32, 16)
    with torch.no_grad():
        a = pub(x)
        assert torch.allclose(st(x), a, rtol=1e-4, atol=1e-6)
        bp.Cell.now = (2, 4)
        assert torch.allclose(st(x), a, rtol=1e-4, atol=1e-6)


# ── --bn-from: a cell evaluated with another cell's private statistics ─────

def test_parse_bn_from():
    assert P.parse_bn_from(None) == {}
    assert P.parse_bn_from(["w2a8=w2a4"]) == {(2, 8): (2, 4)}
    assert P.parse_bn_from(["w8a8=published", "w2a8=w2a4", "w4a4=estimated"]) == \
        {(8, 8): "published", (2, 8): (2, 4), (4, 4): "estimated"}
    for bad in (["w2a8"], ["w2a8=w2a8"], ["w3a5=w2a4"], ["w2a8=w9a4"],
                ["w2a8=w2a4", "w2a8=w3a4"], ["w8a8=fp"], ["w8a8=published", "w8a8=w2a4"]):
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
    P.configure("pillar0")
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
        bp.Cell.now = (2, 8)
        with quantized_forward([net], P.qspec((2, 8), sel["cells"]["w2a8"]["clip"]),
                               cal(root, "w2a8"), exempt=P.EXEMPT,
                               exempt_bits=P.EXEMPT_BITS):
            ref = net(vols).numpy()
        bp.Cell.now = None
    assert np.allclose(z["X_w2a8"][:4], ref, atol=1e-5)

    P.probe(argparse.Namespace(**{**vars(args), "eval_dir": "eval_bn"}))
    md = (root / "summary.md").read_text()
    assert "w2a8 evaluated with w2a4's statistics" in md.splitlines()[0]
    assert not (base / "probe_results.csv").exists()                  # default folder untouched


def test_bn_from_published(tiny, monkeypatch):
    """--bn-from w8a8=published w4a4=published: those cells normalise with the published
    statistics (as the FP pass and an untrained private cell do); w2a8/w2a4 are unchanged."""
    monkeypatch.setattr(P, "N_BN", 2)
    args, nets = tiny
    net = copy.deepcopy(nets["student"])
    before = _bufs(net)
    P.bn_from(net, P.parse_bn_from(["w8a8=published", "w4a4=published"]))
    after = _bufs(net)
    for k, v in after.items():
        cell = k.rsplit("_", 1)[-1]
        if cell in ("w8a8", "w4a4"):
            pub = k.rsplit(".", 1)[0] + (".running_mean" if ".mean_" in k else ".running_var")
            assert torch.equal(v, before[pub]) and not torch.equal(v, before[k]), k
        else:
            assert torch.equal(v, before[k]), k

    mapped = dict(eval_dir="eval_pub", bn_from=["w8a8=published", "w4a4=published"])
    stu = argparse.Namespace(**{**vars(args), "model": "student", **mapped})
    P.select(stu)
    P.extract(stu)
    root = P._eval_root(stu)
    assert json.load(open(root / "selection.student.json"))["bn_from"] == \
        {"w8a8": "published", "w4a4": "published"}
    prov = json.load(open(root / "features" / "student.json"))
    assert "w8a8: the published statistics" in prov["bn"]
    P.select(argparse.Namespace(**{**vars(args), "model": "teacher", "eval_dir": "eval_pub"}))
    P.extract(argparse.Namespace(**{**vars(args), "model": "teacher", "eval_dir": "eval_pub"}))
    P.probe(argparse.Namespace(**{**vars(args), "eval_dir": "eval_pub"}))
    md = (root / "summary.md").read_text().splitlines()
    assert "w8a8 evaluated with the published statistics" in md[0]
    assert "w4a4 column uses the published BN statistics" in md[2]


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
        bp.Cell.now = None
    ck = args.out + "/train/checkpoint_best.pt"
    torch.save({"epoch": -1, "student": nets["student"].state_dict(),
                "observers": rf._observer_state(obs)}, ck)
    monkeypatch.setattr(P, "_lists", lambda a: {**lists, "train": lists["val"] + lists["test"]})
    if captured is not None:
        def load(m, root, dev):
            n = copy.deepcopy(nets[m])
            for name, mod in n.named_modules():
                if isinstance(mod, bp.PrivateBN):
                    mod.register_forward_pre_hook(
                        lambda mod_, inp, name=name: captured.append(
                            (name, bp.Cell.now, mod_.training, inp[0].detach().clone())))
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
    assert bp.Cell.now is None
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
    """--ranges observers (2026-11-25): no select; every cell runs with the checkpoint's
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
        bp.Cell.now = None
        assert np.allclose(z["X_fp"][:4], net(vols).numpy(), atol=1e-5)
        for c in P.EVAL_CELLS:
            bp.Cell.now = c
            spec = QuantSpec(w_bits=c[0], a_bits=c[1], w_policy="mse", a_policy="percentile")
            with quantized_forward([net], spec, None, observers=obs, exempt=P.EXEMPT,
                                   exempt_bits=P.EXEMPT_BITS):
                ref = net(vols).numpy()
            bp.Cell.now = None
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


# ── teacher_est: the teacher with estimated private statistics (2026-11-24) ─

def test_fit_seed_scans_are_the_scans_fit_seeds_its_observers_on(tmp_path, monkeypatch):
    """fit_seed_scans repeats rsqr.fit's subset, shuffle and seeding batches: the list is
    the one a real fit call hands _init_observers, in its order."""
    seen = []
    orig = rf._init_observers

    def spy(student, loader, observers, device, use_amp, n_batches, **kw):
        batches = []
        for i, b in enumerate(loader):       # one iterator, as the original makes
            if i >= n_batches:
                break
            batches.append(b)
        sub = loader.dataset.subset_idx
        seen.extend(sub[int(p)] for _, pos in batches for p in pos)
        return orig(student, batches, observers, device, use_amp, n_batches, **kw)
    monkeypatch.setattr(rf, "_init_observers", spy)
    monkeypatch.setattr(rf, "_OBS_INIT_BATCHES", 3)
    m = _net()
    bp.add_private_bn(m, [(2, 4)])
    P.patch_fit()
    monkeypatch.setattr(rf, "_OBS_INIT_BATCHES", 3)        # patch_fit sets 256 // 8
    rf.fit(m, _Vols(40, 0), w_bits=(2, 2), a_bits=(4, 4), lr=1e-2, batch_size=4,
           n_train=36, max_steps=2, val_every=2, val_window=3, val_dataset=_Vols(4, 1),
           early_stopping=False, output_dir=str(tmp_path), device=torch.device("cpu"),
           num_workers=0, exempt=("0",), seed=P.SEED)
    names = [f"n{i:02d}" for i in range(40)]
    assert len(seen) == 12
    assert P.fit_seed_scans(names, 36, seed=P.SEED, batch=4, n_batches=3) == \
        [names[i] for i in seen]
    assert P.fit_seed_scans(names, 36, seed=P.SEED + 1, batch=4, n_batches=3) != \
        [names[i] for i in seen]


def _teacher_est(tiny, monkeypatch, captured=None):
    """The tiny teacher with private BN as teacher_est (load), train scans in the lists,
    a fake training results.json with a round-0 observer summary, and (if `captured`) a
    hook on every private BN recording (name, cell, training, input)."""
    args, nets = tiny
    monkeypatch.setattr(P, "N_BN", 2)
    monkeypatch.setattr(P, "OBS_SEED_SCANS", 16)
    te = copy.deepcopy(nets["teacher"])
    bp.add_private_bn(te, P.GRID_CELLS)
    nets[P.TEACHER_EST] = te.eval()
    lists = P._lists(args)
    monkeypatch.setattr(P, "_lists", lambda a: {**lists, "train": lists["val"] + lists["test"]})

    def load(m, root, dev):
        n = copy.deepcopy(nets[m])
        if captured is not None and m == P.TEACHER_EST:
            for name, mod in n.named_modules():
                if isinstance(mod, bp.PrivateBN):
                    mod.register_forward_pre_hook(
                        lambda mod_, inp, name=name: captured.append(
                            (name, bp.Cell.now, mod_.training, inp[0].detach().clone())))
        return n
    monkeypatch.setattr(P, "load", load)
    ref = tmp = P._root(args) / "results_ref.json"
    json.dump({"observer_curve": [{"epoch": 0, "n_ready": 2, "lo_median": 0.0,
                                   "hi_median": 1.0, "hi_max": 2.0, "lo_min": 0.0}]},
              open(tmp, "w"))
    a = argparse.Namespace(**{**vars(args), "model": P.TEACHER_EST, "obs_ref": str(ref)})
    return a, nets


def test_bnstats_teacher_est_seeds_observers_as_fit_and_averages_from_published(
        tiny, monkeypatch):
    from rsqr.ptq import QuantSpec, attach_observers
    captured = []
    a, nets = _teacher_est(tiny, monkeypatch, captured)
    a = argparse.Namespace(**{**vars(a), "cells": ["w8a8", "w2a4"], "updates": 2})
    with pytest.raises(SystemExit):                                   # needs --obs-ref
        P.bnstats(argparse.Namespace(**{**vars(a), "obs_ref": None}))
    P.patch_fit()
    P.bnstats(a)
    root = P._root(a)
    assert not (root / "train" / "bnstats.pt").exists()
    z = torch.load(root / "bnstats" / "bnstats.pt", weights_only=True)
    js = json.load(open(root / "bnstats" / "bnstats.json"))
    assert z["model"] == js["model"] == P.TEACHER_EST and set(z["cells"]) == {"w8a8", "w2a4"}
    train = P._lists(a)["train"]
    seed_names = P.fit_seed_scans(train, (len(train) // 8) * 8)
    assert js["observer_seed_scans"] == seed_names and len(seed_names) == 16
    assert js["observer_summary_training_round0"]["hi_median"] == 1.0
    assert js["weights"] == "published" and "checkpoint" not in js
    assert set(js["distances"]["w8a8"]) == {"to_published", "wall_s"}
    # the observers are fit's seeding on those scans, at FP, frozen afterwards
    net = copy.deepcopy(nets[P.TEACHER_EST])
    obs = attach_observers(net)
    with torch.no_grad():
        for x, _ in P._loader(seed_names, a, P.BATCH):
            with rf._static_quantized_forward([net], QuantSpec(w_bits=None, a_bits=None),
                                              calibration=None, observers=obs,
                                              update_observers=True, exempt=P.EXEMPT,
                                              exempt_bits=P.EXEMPT_BITS):
                net(x)
    assert js["observer_summary"] == rf._observer_summary(obs)
    # estimates: momentum averages from the published statistics, in train mode
    pub = {n: (m.running_mean, m.running_var) for n, m in P._private_bns(nets[P.TEACHER_EST])}
    for c in [(8, 8), (2, 4)]:
        for name, (pm, pv) in pub.items():
            rows = [(tr, x) for n, cell, tr, x in captured if n == name and cell == c]
            assert len(rows) == 2 and all(tr for tr, _ in rows)
            m, v = pm.clone(), pv.clone()
            for _, x in rows:
                dims = [0] + list(range(2, x.dim()))
                m = 0.9 * m + 0.1 * x.mean(dims)
                v = 0.9 * v + 0.1 * x.var(dims, unbiased=True)
            em, ev = z["cells"][P.key(c)][name]
            assert torch.allclose(em, m, atol=1e-5) and torch.allclose(ev, v, atol=1e-5)
    # the FP seeding passes ran with Cell.now None (published statistics)
    assert any(cell is None and not tr for _, cell, tr, _ in captured)
    assert bp.Cell.now is None


def test_teacher_est_bn_from_rules(tiny, monkeypatch):
    a, nets = _teacher_est(tiny, monkeypatch)
    P.patch_fit()
    P.bnstats(argparse.Namespace(**{**vars(a), "cells": ["w8a8", "w4a4", "w2a8", "w2a4"],
                                    "updates": 1}))
    full = [f"{P.key(c)}=estimated" for c in P.EVAL_CELLS]
    mp, mp_k, est, info = P._bn_from_args(argparse.Namespace(**{**vars(a), "bn_from": full}),
                                          P.TEACHER_EST)
    assert mp_k == {P.key(c): "estimated" for c in P.EVAL_CELLS}
    assert info["bn_file"].endswith("bnstats/bnstats.pt")
    for bad in (full[:3], None, ["w8a8=published", *full[1:]]):
        with pytest.raises(SystemExit):
            P._bn_from_args(argparse.Namespace(**{**vars(a), "bn_from": bad}), P.TEACHER_EST)
    with pytest.raises(SystemExit):                                   # never the teacher
        P._bn_from_args(argparse.Namespace(**{**vars(a), "bn_from": full}), "teacher")
    # a student's bnstats.pt is refused for teacher_est
    f = P._root(a) / "bnstats" / "bnstats.pt"
    z = torch.load(f, weights_only=True)
    z["model"] = "student"
    torch.save(z, f)
    with pytest.raises(SystemExit):
        P._bn_from_args(argparse.Namespace(**{**vars(a), "bn_from": full}), P.TEACHER_EST)


def test_teacher_est_select_extract_probe_report(tiny, monkeypatch):
    import pandas as pd
    a, nets = _teacher_est(tiny, monkeypatch)
    P.patch_fit()
    P.bnstats(argparse.Namespace(**{**vars(a), "cells": [P.key(c) for c in P.EVAL_CELLS],
                                    "updates": 2}))
    full = [f"{P.key(c)}=estimated" for c in P.EVAL_CELLS]
    for m, bf in (("teacher", None), (P.TEACHER_EST, full)):
        ns = argparse.Namespace(**{**vars(a), "model": m, "bn_from": bf})
        P.select(ns)
        P.extract(ns)
    eroot = P._eval_root(a)
    sel = json.load(open(eroot / f"selection.{P.TEACHER_EST}.json"))
    assert sel["bn_from"] == {P.key(c): "estimated" for c in P.EVAL_CELLS}
    zt = np.load(eroot / "features" / "teacher.npz")
    ze = np.load(eroot / "features" / f"{P.TEACHER_EST}.npz")
    assert np.array_equal(zt["X_fp"], ze["X_fp"])                     # fp: published BN
    assert not np.allclose(zt["X_w2a4"], ze["X_w2a4"])
    fj = json.load(open(eroot / "features" / f"{P.TEACHER_EST}.json"))
    assert "student_checkpoint" not in fj and "estimated" in fj["bn"]
    # a stand-in for a student run's probe results: this run's teacher rows, plus
    # teacher_est's rows relabelled as the student
    pa = argparse.Namespace(**{**vars(a), "models": ["teacher", P.TEACHER_EST], "jobs": 1,
                               "compare": None})
    P.probe(pa)
    r = pd.read_csv(eroot / "probe_results.csv")
    assert set(r.model) == {"teacher", P.TEACHER_EST}
    fake = r.copy()
    fake["model"] = fake.model.replace({P.TEACHER_EST: "student"})
    fake.loc[fake.model == "student", "auroc"] += 0.01
    fake.to_csv(P._root(a) / "other.csv", index=False)
    P.report(argparse.Namespace(**{**vars(pa), "compare": [f"S={P._root(a) / 'other.csv'}"]}))
    md = (eroot / "summary.md").read_text()
    assert md.startswith("# Published Merlin vs the same weights")
    assert "## Estimated statistics" in md and "training run, round 0" in md
    assert "against the teacher's (published statistics, same weights): largest |difference| 0." in md
    assert "Teacher_est − teacher at the same cell" in md
    assert "## Beside the students" in md and "| S |" in md
    assert "+0.010 / " in md                                          # student − teacher_est
    assert "S 0." in md                                               # teacher check: 0
    with pytest.raises(SystemExit):
        P._models(argparse.Namespace(models=["student", P.TEACHER_EST]))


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
    assert "w8a8 5, w4a4 0, w2a8 0, w2a4 3" in md and "lr 1e-05" not in md

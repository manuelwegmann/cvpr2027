"""Step mode of `rsqr.fit` (METHOD A4/C2b/C5, Pillar-0 2026-11-11).

The promises: exactly `max_steps` optimizer steps; the cosine over `max_steps`, stepped
after every optimizer step (reaching 0 at the last); validation after every `val_every`
steps, the last round possibly short; training crosses pass boundaries in a seeded order
that sees every scan once per pass; early stopping and checkpoint selection count rounds;
the epoch mode is untouched when neither knob is given.
"""

import json
import math
import os
import sys

import pytest
import torch
from torch.utils.data import Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib                                                         # noqa: E402

F = importlib.import_module("rsqr.fit")    # the module; `rsqr.fit` the attribute is the function
from test_finetune import tb                                           # noqa: E402,F401

LR = 1e-3


class _Count:
    """`_probe` that records every optimizer step it is told about."""
    def __init__(self):
        self.steps, self.total = [], None

    def setup(self, ctx):
        self.total = ctx.total_steps
        return range(1, 10 ** 6)

    def __call__(self, step):
        self.steps.append(step)


def _fit(tb, out, *, n_train=60, max_steps=40, val_every=15, accum=1, probe=None, **kw):
    ds = tb.build_dataset()
    return F.fit(tb.build_model(None).eval(), Subset(ds, list(range(200, 200 + n_train))),
                 val_dataset=Subset(ds, list(range(40))), w_bits=(4, 5), a_bits=(4, 5),
                 batch_size=4, accum_steps=accum, lr=LR, max_steps=max_steps,
                 val_every=val_every, num_workers=0, output_dir=str(out), seed=3,
                 _probe=probe, **kw)


def _res(out):
    return json.loads((out / "results.json").read_text())


def _cos(step, total):
    return 0.5 * LR * (1 + math.cos(math.pi * step / total))


def test_step_mode_runs_exactly_max_steps_with_a_per_step_cosine(tmp_path, tb):
    p = _Count()
    _fit(tb, tmp_path, probe=p, early_stopping=False)
    assert p.total == 40 and p.steps == list(range(0, 41))      # 0 = before any update
    res = _res(tmp_path)
    curve = [r for r in res["loss_curve"] if r["epoch"] > 0]
    # Rounds of 15, 15 and a short 10; the LR after each round is the cosine at that step.
    assert [r["step"] for r in curve] == [15, 30, 40]
    for r in curve:
        assert r["lr"] == pytest.approx(_cos(r["step"], 40), abs=1e-12)
    assert curve[-1]["lr"] == pytest.approx(0.0, abs=1e-12)
    assert (res["lr_schedule"], res["max_steps"], res["val_every"], res["n_rounds"]) == (
        "per_step", 40, 15, 3)
    assert res["epochs"] is None and res["provenance"]["config"]["epochs"] is None
    assert res["provenance"]["config"]["max_steps"] == 40


def test_step_mode_crosses_passes_without_a_break(tmp_path, tb):
    """60 scans at batch 4 = 15 steps a pass: 40 steps are 2 full passes and 2/3 of a third."""
    _fit(tb, tmp_path, early_stopping=False)
    curve = [r for r in _res(tmp_path)["loss_curve"] if r["epoch"] > 0]
    assert [r["passes"] for r in curve] == [1, 2, 3]


def test_accumulation_counts_optimizer_steps_not_micro_batches(tmp_path, tb):
    p = _Count()
    _fit(tb, tmp_path, max_steps=12, val_every=5, accum=3, probe=p, early_stopping=False)
    assert p.steps[-1] == 12 and p.total == 12
    curve = [r for r in _res(tmp_path)["loss_curve"] if r["epoch"] > 0]
    assert [r["step"] for r in curve] == [5, 10, 12]
    assert curve[-1]["lr"] == pytest.approx(0.0, abs=1e-12)


def test_pass_order_sees_every_position_once_per_pass_and_is_seeded():
    def draws(seed):
        o = F._PassOrder(10, torch.Generator().manual_seed(seed))
        return [o.take(k) for k in (4, 7, 9, 10)], o.passes
    (a, passes), (b, _) = draws(5), draws(5)
    assert a == b and draws(6)[0] != a
    flat = sum(a, [])
    assert len(flat) == 30 and passes == 3
    for i in range(3):
        assert sorted(flat[10 * i:10 * (i + 1)]) == list(range(10))


def test_early_stopping_counts_rounds_and_keeps_the_middle_round(tmp_path, tb, monkeypatch):
    """Scripted validation losses: the best 3-round window is rounds 2-4, so round 3 is kept;
    rounds 5, 6, 7 bring no new best, so with patience 3 training stops after round 7."""
    losses = iter([1.0, 0.9, 0.5, 0.4, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    monkeypatch.setattr(F, "_validate_epoch", lambda *a, **k: next(losses))
    p = _Count()
    _fit(tb, tmp_path, max_steps=100, val_every=10, probe=p, val_window=3, patience=3)
    res = _res(tmp_path)
    rounds = [r["epoch"] for r in res["loss_curve"] if r["epoch"] > 0]
    assert rounds == list(range(1, 8))
    assert res["best_epoch"] == 3 and p.steps[-1] == 70
    ck = torch.load(tmp_path / "checkpoint_best.pt", weights_only=False)
    assert ck["epoch"] == 3


@pytest.mark.parametrize("kw, match", [
    ({"max_steps": 10, "val_every": None}, "go together"),
    ({"max_steps": None, "val_every": 5}, "go together"),
    ({"max_steps": 10, "val_every": 11}, "val_every <= max_steps"),
    ({"max_steps": 10, "val_every": 0}, "val_every <= max_steps"),
])
def test_step_mode_refuses_half_or_inconsistent_settings(tmp_path, tb, kw, match):
    with pytest.raises(ValueError, match=match):
        _fit(tb, tmp_path, **kw)


def test_epoch_mode_is_unchanged_when_no_step_knob_is_given(tmp_path, tb):
    """Per-epoch cosine over `epochs`, and no step keys in the provenance config."""
    ds = tb.build_dataset()
    F.fit(tb.build_model(None).eval(), Subset(ds, list(range(200, 260))),
          val_dataset=Subset(ds, list(range(40))), w_bits=(4, 5), a_bits=(4, 5),
          batch_size=4, lr=LR, epochs=2, num_workers=0, output_dir=str(tmp_path), seed=3,
          early_stopping=False)
    res = _res(tmp_path)
    assert res["lr_schedule"] == "per_epoch" and res["max_steps"] is None
    assert "max_steps" not in res["provenance"]["config"]
    assert all("step" not in r for r in res["loss_curve"])


def test_train_passes_the_step_budget_and_refuses_half_of_it(tmp_path, monkeypatch, tb):
    import rsqr
    from rsqr_eval import train
    from test_official_split import _official_tiny_split, _train_argv
    p, _ = _official_tiny_split(tmp_path, tb)
    seen = {}
    monkeypatch.setattr(rsqr, "fit", lambda model, ds, **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", _train_argv(p, tmp_path / "s", "--max-steps", "36540",
                                                 "--val-every", "3654", "--patience", "3"))
    train.main()
    assert (seen["max_steps"], seen["val_every"], seen["patience"]) == (36540, 3654, 3)
    monkeypatch.setattr(sys, "argv", _train_argv(p, tmp_path / "t", "--max-steps", "10"))
    with pytest.raises(SystemExit, match="go together"):
        train.main()


# ── review additions (each caught a surviving planted bug) ──────────────────
def _record(monkeypatch):
    """Wrap `_train_steps`: record the cache positions trained on and the LR after every
    optimizer step."""
    rec = {"pos": [], "lr": []}
    orig = F._train_steps

    def wrapped(student, loader, n_steps, optimizer, *a, **k):
        class L:
            def __iter__(self):
                for x, pos in loader:
                    rec["pos"].extend(int(p) for p in pos)
                    yield x, pos

            def __len__(self):
                return len(loader)
        user = k.get("on_step")

        def on_step():
            rec["lr"].append(optimizer.param_groups[0]["lr"])
            if user is not None:
                user()
        k["on_step"] = on_step
        return orig(student, L(), n_steps, optimizer, *a, **k)
    monkeypatch.setattr(F, "_train_steps", wrapped)
    return rec


class _Ctx:
    def setup(self, ctx):
        self.train_pos = set(ctx.train_pos.tolist())
        self.val_pos = set(ctx.probe_pos.tolist())
        return ()

    def __call__(self, step):
        pass


@pytest.mark.parametrize("accum", [1, 3])
def test_lr_after_every_optimizer_step_is_the_cosine_over_max_steps(tmp_path, tb,
                                                                   monkeypatch, accum):
    """Every step, not just round boundaries: catches a scheduler stepped per micro-batch
    (with accum 3 it lands on 0 again at 3 x T_max, so the end value alone cannot see it)."""
    rec = _record(monkeypatch)
    ds = tb.build_dataset()
    F.fit(tb.build_model(None).eval(), Subset(ds, list(range(200, 260))),
          val_dataset=Subset(ds, list(range(40))), w_bits=(4, 5), a_bits=(4, 5),
          batch_size=4, accum_steps=accum, lr=LR, max_steps=12, val_every=5,
          num_workers=0, output_dir=str(tmp_path), seed=3, early_stopping=False)
    want = [0.5 * LR * (1 + math.cos(math.pi * k / 12)) for k in range(1, 13)]
    assert rec["lr"] == pytest.approx(want, abs=1e-12)


def test_consecutive_passes_use_different_permutations():
    o = F._PassOrder(50, torch.Generator().manual_seed(0))
    p1, p2, p3 = o.take(50), o.take(50), o.take(50)
    assert sorted(p1) == sorted(p2) == sorted(p3) == list(range(50))
    assert p1 != p2 and p2 != p3


def test_step_mode_without_val_dataset_trains_only_on_train_positions(tmp_path, tb,
                                                                      monkeypatch):
    """val_frac mode: the slice positions index into train_pos, so a full pass is exactly
    the train positions and never touches a validation position."""
    rec = _record(monkeypatch)
    ctx = _Ctx()
    ds = tb.build_dataset()
    F.fit(tb.build_model(None).eval(), Subset(ds, list(range(0, 200))), val_frac=0.5,
          w_bits=(4, 5), a_bits=(4, 5), batch_size=4, lr=LR, max_steps=30, val_every=30,
          num_workers=0, output_dir=str(tmp_path), seed=3, early_stopping=False,
          _probe=ctx)
    assert len(ctx.train_pos) == 100 and not (ctx.train_pos & ctx.val_pos)
    first_pass = rec["pos"][:100]
    assert set(first_pass) == ctx.train_pos
    assert not (set(rec["pos"]) & ctx.val_pos)


def test_accumulated_step_is_the_mean_gradient(tmp_path, tb, monkeypatch):
    """One optimizer step of 3 accumulated micro-batches of 2 moves the weights exactly like
    one step on the batch of 6 (same positions: the pass order is drawn in samples). Plain
    SGD, no fake quantization and a perturbed teacher cache make the gradient a pure function
    of the positions; Adam would hide a gradient scale. A missing 1/accum triples the step."""
    import contextlib
    monkeypatch.setattr(torch.optim, "Adam", lambda p, lr: torch.optim.SGD(p, lr=lr))
    monkeypatch.setattr(F, "_quant_ctx", lambda *a, **k: contextlib.nullcontext())
    orig = F._cache_teacher_features

    def noisy(*a, **k):
        z = orig(*a, **k)
        return z + 0.3 * torch.randn(z.shape, generator=torch.Generator().manual_seed(0))
    monkeypatch.setattr(F, "_cache_teacher_features", noisy)
    ds = tb.build_dataset()
    w0 = {k: v.clone() for k, v in tb.build_model(None).state_dict().items()}

    def delta(bs, accum, sub):
        s = F.fit(tb.build_model(None).eval(), Subset(ds, list(range(100, 400))),
                  val_dataset=Subset(ds, list(range(30))), w_bits=(8, 8), a_bits=(8, 8),
                  batch_size=bs, accum_steps=accum, lr=0.1, max_steps=1, val_every=1,
                  val_window=1, num_workers=0, output_dir=str(tmp_path / sub), seed=3,
                  early_stopping=False)
        return torch.cat([(v.cpu() - w0[k]).flatten() for k, v in s.state_dict().items()])
    d_acc, d_ref = delta(2, 3, "acc"), delta(6, 1, "ref")
    assert d_ref.norm() > 0
    assert torch.allclose(d_acc, d_ref, rtol=1e-4, atol=1e-7)

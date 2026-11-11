"""Tests for the training loop, focused on what the paper runs depend on.

These are CPU smoke tests on a tiny model: that training runs, that the
caller's model is genuinely left alone, that the teacher cache is safe to reuse, and that
the artifacts carry what the analysis later reads out of them.
"""

import importlib
import json

import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from rsqr.fit import fit


class _Feats(Dataset):
    """Minimal dataset honouring the RSQR contract: item[0] is the model input."""

    def __init__(self, n=64, dim=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, dim, generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], 0


def _model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))


def _fit(tmp_path, **kw):
    # A 4-cell grid and batch size 2: validation needs a batch per cell (C5).
    kw.setdefault("w_bits", (4, 5))
    kw.setdefault("a_bits", (4, 5))
    kw.setdefault("epochs", 2)
    kw.setdefault("batch_size", 2)
    kw.setdefault("device", torch.device("cpu"))
    kw.setdefault("output_dir", str(tmp_path))
    return fit(_model(), _Feats(), **kw)


def _results(tmp_path):
    return json.loads((tmp_path / "results.json").read_text())


def test_fit_runs(tmp_path):
    student = _fit(tmp_path)
    assert isinstance(student, nn.Module)
    out = student(torch.randn(4, 16))
    assert out.shape == (4, 8) and torch.isfinite(out).all()


@pytest.mark.parametrize("workers", [0, 2])
def test_loader_memory_knobs_reach_every_loader_and_results(tmp_path, monkeypatch, workers):
    """prefetch_factor goes to all three loaders (teacher cache, train, val) when there are
    workers, and is left out without them (PyTorch refuses it there); pin_memory is honoured
    and recorded as applied (on CPU never pinned)."""
    import sys
    fit_mod = sys.modules["rsqr.fit"]
    seen = []
    real = fit_mod.DataLoader

    def spy(*a, **kw):
        seen.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(fit_mod, "DataLoader", spy)
    _fit(tmp_path, epochs=1, num_workers=workers, prefetch_factor=1, pin_memory=False)
    assert len(seen) == 3
    for kw in seen:
        assert kw["num_workers"] == workers and kw["pin_memory"] is False
        assert kw.get("prefetch_factor") == (1 if workers else None)
        # the hang guard goes wherever there is a worker to hang (fit.LOADER_TIMEOUT)
        assert kw.get("timeout") == (fit_mod.LOADER_TIMEOUT if workers else None)
    r = _results(tmp_path)
    assert (r["prefetch_factor"], r["pin_memory"]) == (1, False)
    assert r["loader_timeout"] == (fit_mod.LOADER_TIMEOUT if workers else None)
    assert fit_mod.LOADER_TIMEOUT == 600.0


class _Stalls(_Feats):
    """A worker that stalls far beyond the timeout on one sample: what a deadlocked
    fork()ed worker looks like to the main process. Bounded (20 s, one sample) so that,
    should the guard ever be lost, this test fails in about a minute instead of hanging."""

    def __getitem__(self, i):
        if i == 0:
            import time
            time.sleep(20)
        return super().__getitem__(i)


def test_a_hung_worker_fails_the_run_instead_of_holding_it(tmp_path):
    import time
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        fit(_model(), _Stalls(), w_bits=(4, 5), a_bits=(4, 5), epochs=1, batch_size=2,
            device=torch.device("cpu"), output_dir=str(tmp_path), num_workers=1,
            loader_timeout=2)
    assert time.monotonic() - t0 < 15                 # raised at ~2 s, not after the stall


@pytest.mark.parametrize("bad", [-1, float("nan")])
def test_a_negative_or_nan_loader_timeout_is_refused(bad):
    with pytest.raises(ValueError, match="loader_timeout"):
        fit(_model(), _Feats(), loader_timeout=bad)


def test_caller_model_is_left_untouched(tmp_path):
    """RSQR trains a deepcopy; mutating the caller's model would be a silent side effect."""
    model = _model()
    before = [p.detach().clone() for p in model.parameters()]
    fit(model, _Feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=2, batch_size=2,
        device=torch.device("cpu"), output_dir=str(tmp_path))
    for p, b in zip(model.parameters(), before):
        assert torch.equal(p, b)


def test_early_stopping_disabled_runs_the_full_budget(tmp_path):
    """The paper runs use a fixed budget so the cosine LR schedule completes and all
    students get identical treatment."""
    _fit(tmp_path, epochs=6, early_stopping=False)
    assert [r["epoch"] for r in _results(tmp_path)["loss_curve"]] == list(range(7))


def test_observer_curve_is_recorded_for_auditing_range_drift(tmp_path):
    _fit(tmp_path, epochs=3)
    curve = _results(tmp_path)["observer_curve"]
    assert [r["epoch"] for r in curve] == [0, 1, 2, 3]     # epoch 0 = as seeded
    assert {"epoch", "n_ready", "lo_median", "hi_median"} <= set(curve[0])
    assert curve[0]["n_ready"] > 0


def test_provenance_is_embedded(tmp_path):
    _fit(tmp_path, epochs=2)
    prov = _results(tmp_path)["provenance"]
    assert prov["config_hash"] and prov["versions"]["torch"]
    assert prov["seeds"]["rsqr_split"] == 42


# ── teacher cache ──────────────────────────────────────────────────────────

def test_teacher_cache_is_written_then_reused(tmp_path):
    cache = tmp_path / "teacher.pt"
    _fit(tmp_path, teacher_cache_path=str(cache))
    assert cache.exists()
    first = torch.load(cache, weights_only=True).clone()

    # Second run must load it rather than recompute, and the contents must not change.
    _fit(tmp_path, teacher_cache_path=str(cache))
    assert torch.equal(torch.load(cache, weights_only=True), first)


def test_teacher_cache_matches_a_freshly_computed_one(tmp_path):
    """A stale cache would silently train every student against the wrong targets, so the
    reuse path has to produce exactly what the compute path does."""
    cache = tmp_path / "teacher.pt"
    _fit(tmp_path, teacher_cache_path=str(cache))
    cached = torch.load(cache, weights_only=True)

    teacher = _model().eval()
    ds = _Feats()
    import numpy as np
    idx = np.random.default_rng(42).permutation(len(ds))[:len(ds)]
    with torch.no_grad():
        expected = torch.cat([teacher(ds[int(i)][0].unsqueeze(0)) for i in idx])
    assert torch.allclose(cached, expected, atol=1e-6)


def test_mismatched_teacher_cache_raises_rather_than_training_on_wrong_targets(tmp_path):
    cache = tmp_path / "teacher.pt"
    _fit(tmp_path, teacher_cache_path=str(cache), n_train=64)
    with pytest.raises(ValueError, match="teacher cache"):
        _fit(tmp_path, teacher_cache_path=str(cache), n_train=32, batch_size=1)


# ── gradient accumulation ──────────────────────────────────────────────────────

class _FixedSampler:
    """Sampler stub pinning one (w, a) config, so accumulation can be compared against a
    real batch without the per-micro-batch config draw making the two runs differ."""

    def __init__(self, cfg=(8, 8)):
        self.cfg = cfg

    def sample(self):
        return self.cfg


def _accum_step(n, batch_size, accum_steps):
    """Run one _train_epoch over `n` samples and return the resulting parameters."""
    from torch.utils.data import DataLoader

    from rsqr.fit import _Aligned, _init_observers, _make_collate, _quant_ctx, _train_epoch
    from rsqr.ptq import attach_observers

    torch.manual_seed(0)
    data = _Feats(n=n)
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    # Teacher targets: an arbitrary but fixed [n, 8] matrix, matched by cache position.
    cache = torch.randn(n, 8, generator=torch.Generator().manual_seed(1))

    def loader(bs):
        return DataLoader(_Aligned(data, list(range(n)), list(range(n))),
                          batch_size=bs, shuffle=False, num_workers=0,
                          collate_fn=_make_collate(None))

    # Ranges seeded on the same single batch in both runs, then pinned by momentum 1.0:
    # the training forward still observes every micro-batch, but the EMA cannot move.
    observers = attach_observers(model, momentum=1.0)
    _init_observers(model, loader(n), observers, torch.device("cpu"), use_amp=False,
                    n_batches=1)
    seeded = {k: o.state() for k, o in observers.items()}
    assert all(o.ready for o in observers.values())
    # The training cell must quantize both sides, or the equivalence below would hold
    # trivially: dropping either half has to change the output.
    x = next(iter(loader(n)))[0]
    with torch.no_grad():
        def forward(w, a):
            with _quant_ctx(model, w, a, observers, update_observers=False):
                return model(x)
        both, w_only, a_only = forward(8, 8), forward(8, None), forward(None, 8)
    assert not torch.equal(both, w_only), "activations were not quantized"
    assert not torch.equal(both, a_only), "weights were not quantized"
    _train_epoch(model, loader(batch_size), opt, _FixedSampler(), cache,
                 torch.device("cpu"), use_amp=False,
                 observers=observers, accum_steps=accum_steps)
    assert {k: o.state() for k, o in observers.items()} == seeded
    return [p.detach().clone() for p in model.parameters()]


def test_accumulated_update_matches_the_equivalent_real_batch():
    """8 micro-batches of 1 accumulated must move the weights exactly as one batch of 8.

    This is the property the 1/window scaling exists to hold: without it the accumulated
    gradient is 8x too large. The cell is quantized on both sides, but with the activation
    ranges pinned the forward is elementwise in the batch, so any difference is the
    accumulation arithmetic and nothing else.
    """
    accumulated = _accum_step(n=8, batch_size=1, accum_steps=8)
    real_batch = _accum_step(n=8, batch_size=8, accum_steps=1)
    for a, b in zip(accumulated, real_batch):
        assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()


def test_accum_steps_divides_the_optimizer_steps_per_epoch():
    """The cost of the knob, asserted so it cannot be forgotten: fewer updates per epoch,
    with a short trailing window still getting its own step (5 batches, accum 2 -> 3)."""
    from torch.utils.data import DataLoader

    from rsqr.fit import _Aligned, _init_observers, _make_collate, _train_epoch
    from rsqr.ptq import attach_observers

    class _Counting(torch.optim.SGD):
        n_steps = 0

        def step(self, *a, **kw):
            _Counting.n_steps += 1
            return super().step(*a, **kw)

    for n, accum, expected in [(8, 1, 8), (8, 8, 1), (5, 2, 3)]:
        _Counting.n_steps = 0
        data, model = _Feats(n=n), _model()
        loader = DataLoader(_Aligned(data, list(range(n)), list(range(n))),
                            batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=_make_collate(None))
        # Seeded first, as rsqr.fit does: a quantized layer without a range now raises.
        observers = attach_observers(model)
        _init_observers(model, loader, observers, torch.device("cpu"), use_amp=False,
                        n_batches=1)
        _train_epoch(model, loader, _Counting(model.parameters(), lr=0.1), _FixedSampler(),
                     torch.randn(n, 8), torch.device("cpu"), use_amp=False,
                     observers=observers, accum_steps=accum)
        assert _Counting.n_steps == expected, (n, accum, _Counting.n_steps)


def test_accum_steps_is_recorded_and_validated(tmp_path):
    student = _fit(tmp_path, batch_size=2, accum_steps=4)
    assert isinstance(student, nn.Module)
    assert _results(tmp_path)["accum_steps"] == 4
    with pytest.raises(ValueError, match="accum_steps"):
        _fit(tmp_path, accum_steps=0)


def test_weight_only_training_is_refused_before_any_work(tmp_path):
    with pytest.raises(ValueError, match="a_bits"):
        _fit(tmp_path / "out", a_bits=None)
    assert not (tmp_path / "out").exists()


# ── frozen BatchNorm, and the guards that catch a scale runaway ────────────────
#
# Frozen BatchNorm is what killed Merlin (job 9345): with the buffers held constant the
# network's function stops being invariant to the scale of every preceding conv weight,
# and because the cosine loss is itself scale-invariant, the overall-gain direction becomes
# a flat direction of the objective. Measured on the real backbone: x4.8e13 activation
# growth and an overflowed feature norm inside 150 optimizer steps, with the loss still
# reading 0.02 throughout. These tests pin the freezing and the two guards that catch it.

def _bn_model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32), nn.GELU(),
                         nn.Linear(32, 8))


def _bn_feats():
    """80 samples -> 72 train / 8 val, both exact multiples of batch_size=2.

    BatchNorm1d raises on a trailing batch of one, which is a fixture artifact and not a
    backbone concern: Merlin's BatchNorm2d normalises 5D input, so a batch of one still
    has spatial extent to estimate from.
    """
    return _Feats(n=80)


def _bn_modes(model):
    return [m.training for m in model.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def test_batchnorm_is_frozen(tmp_path):
    s = fit(_bn_model(), _bn_feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=2, batch_size=2,
            device=torch.device("cpu"), output_dir=str(tmp_path))
    assert _bn_modes(s) == [False]
    r = _results(tmp_path)
    assert r["n_bn"] == 1


def test_batchnorm_stays_frozen_during_training_forwards(tmp_path):
    """The mode that matters is the one during a *training* forward.

    Not the mode of the returned module: `_validate_epoch` ends with `student.eval()`, so
    fit() always hands back an eval-mode model. Observed with a hook instead, and only on
    forwards that ran under grad -- validation is `no_grad`.
    """
    model = _bn_model()
    seen = set()

    def hook(mod, _inp):
        if torch.is_grad_enabled():
            seen.add(mod.training)

    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.register_forward_pre_hook(hook)

    fit(model, _bn_feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=2, batch_size=2,
        device=torch.device("cpu"), output_dir=str(tmp_path))
    assert seen == {False}, f"BatchNorm training-mode during fit was {seen}"


def test_frozen_batchnorm_leaves_the_running_stats_untouched(tmp_path):
    """Frozen BN must leave the buffers exactly as they started -- that is the whole point
    of freezing, and a regression here would silently reintroduce the drift the fold exists
    to prevent.
    """
    before = _bn_model().state_dict()["1.running_mean"].clone()
    frozen = fit(_bn_model(), _bn_feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=2,
                 batch_size=2, device=torch.device("cpu"), output_dir=str(tmp_path))
    assert torch.equal(frozen.state_dict()["1.running_mean"].cpu(), before)


def test_a_model_without_batchnorm_reports_none(tmp_path):
    """A folded T* has no BatchNorm; freezing is then a no-op."""
    fit(_model(), _Feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=2, batch_size=2,
        device=torch.device("cpu"), output_dir=str(tmp_path))
    assert _results(tmp_path)["n_bn"] == 0


def test_non_finite_loss_aborts_instead_of_burning_the_budget(tmp_path):
    """Job 9345 ran 17 further epochs, then a 2.5 h extract, on a model already NaN."""
    class _Exploder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))
            self.k = 1.0

        def forward(self, x):
            self.k *= 1e30          # overflow within a couple of batches
            return self.net(x) * self.k

    with pytest.raises(RuntimeError, match="non-finite loss"):
        fit(_Exploder(), _Feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=3, batch_size=2,
            device=torch.device("cpu"), output_dir=str(tmp_path))


def test_observer_drift_abort_fires_on_a_runaway(tmp_path, monkeypatch):
    """The early warning: ranges leaving their FP-seeded band, while the loss looks fine.

    A healthy run barely moves (Pillar-0 1.0x over 20 epochs, STL-10 ViT 1.02-1.09 over
    50), so the threshold is nowhere near anything a working run does.
    """
    import sys
    F = sys.modules["rsqr.fit"]   # `rsqr.fit` the attribute is the re-exported function

    class _Grower(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))
            self.k = 1.0

        def forward(self, x):
            self.k *= 2.0           # large, finite: the loss never goes non-finite
            return self.net(x * self.k)

    monkeypatch.setattr(F, "_OBS_INIT_BATCHES", 2)
    with pytest.raises(RuntimeError, match="activation ranges have grown"):
        fit(_Grower(), _Feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=3, batch_size=2,
            device=torch.device("cpu"), output_dir=str(tmp_path))


def test_guards_do_not_fire_on_a_healthy_run(tmp_path):
    """The thresholds must not be near normal training, or they are worse than useless."""
    fit(_bn_model(), _bn_feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=4, batch_size=2,
        device=torch.device("cpu"), output_dir=str(tmp_path))
    assert (tmp_path / "results.json").exists()


# ── epoch 0, full-precision fidelity, per-epoch results ───────────────────────

def test_epoch0_is_the_untrained_student_and_an_exact_copy_of_the_teacher(tmp_path):
    """The plumbing invariant: before any update, with no BatchNorm to diverge, the student
    IS the teacher, so its FP features must match the cached ones exactly. Anything less
    means cache rows are misaligned with val scans, or eval mode differs from caching."""
    _fit(tmp_path, epochs=2)
    r0 = _results(tmp_path)["loss_curve"][0]
    assert r0["epoch"] == 0 and r0["train_loss"] is None
    assert r0["val_fp_cos"] == pytest.approx(1.0, abs=1e-5)
    assert r0["val_fp_cos_centred"] == pytest.approx(1.0, abs=1e-5)


def test_every_epoch_records_fp_fidelity(tmp_path):
    _fit(tmp_path, epochs=3)
    for row in _results(tmp_path)["loss_curve"]:
        assert {"val_fp_cos", "val_fp_cos_centred"} <= set(row)


def test_epoch0_stays_out_of_checkpoint_selection(tmp_path):
    """First full window is epochs 1-3, so the centred pick is epoch 2. Epoch 0 entering the
    window would shift it to 1."""
    _fit(tmp_path, epochs=3, early_stopping=False)
    assert _results(tmp_path)["best_epoch"] == 2


@pytest.mark.parametrize("epochs", [2, 6])          # 2: no full window; 6: restored best
def test_only_the_final_results_json_is_marked_completed(tmp_path, monkeypatch, epochs):
    """A run killed at the wall clock leaves an incremental results.json behind; only the
    write after the loop says the run finished (chain scripts reuse a student on that)."""
    import sys
    F = sys.modules["rsqr.fit"]
    marks, real = [], F._write_results

    def spy(out, epoch, avg, loss_curve, meta):
        marks.append(meta.get("completed"))
        return real(out, epoch, avg, loss_curve, meta)

    monkeypatch.setattr(F, "_write_results", spy)
    _fit(tmp_path, epochs=epochs, early_stopping=False)
    assert _results(tmp_path)["completed"] is True
    assert not any(marks[:-1]) if epochs == 6 else not any(marks)


def test_results_json_is_written_after_every_epoch(tmp_path, monkeypatch):
    import sys
    F = sys.modules["rsqr.fit"]
    lengths, real = [], F._write_results

    def spy(out, epoch, avg, loss_curve, meta):
        lengths.append(len(loss_curve))
        return real(out, epoch, avg, loss_curve, meta)

    monkeypatch.setattr(F, "_write_results", spy)
    _fit(tmp_path, epochs=4, early_stopping=False)
    assert set(range(1, 6)) <= set(lengths), f"results.json writes saw curves {lengths}"


def test_nothing_before_training_moves_the_batchnorm_buffers(tmp_path):
    """Seeding, epoch-0 validation and the FP readout all run before step 0. Any of them
    putting BatchNorm in train mode would move the running statistics, and the student
    would no longer start as a copy of the teacher."""
    model = _bn_model()
    before = {k: v.clone() for k, v in model.state_dict().items() if "running" in k}
    student = fit(model, _bn_feats(), w_bits=(4, 5), a_bits=(4, 5), epochs=0,
                  batch_size=2, device=torch.device("cpu"), output_dir=str(tmp_path))
    after = student.state_dict()
    for k, v in before.items():
        assert torch.equal(after[k].cpu(), v), f"{k} moved before any training step"
    assert [r["epoch"] for r in _results(tmp_path)["loss_curve"]] == [0]


# ── METHOD C1b, C4, C5, C7 and the probe's precision ──────────────────────────

def test_the_bit_width_draw_is_iid_uniform():
    """C1b: each micro-batch draws a cell uniformly, independently of earlier draws. The
    archive's without-replacement rounds would hold every cell exactly once per round."""
    import random
    from collections import Counter

    from rsqr.fit import BitWidthSampler
    s = BitWidthSampler((4, 8), (4, 8))
    state = random.getstate()
    random.seed(0)
    try:
        draws = [s.sample() for _ in range(2500)]
    finally:
        random.setstate(state)
    rounds = [draws[i:i + 25] for i in range(0, 2500, 25)]
    assert any(len(set(r)) < 25 for r in rounds), "draws come in without-replacement rounds"
    counts = Counter(draws)
    assert set(counts) == set(s.configs)
    assert all(abs(c - 100) < 40 for c in counts.values())    # ~4 binomial s.d.


def test_selection_window_and_patience_are_parameters(tmp_path, monkeypatch):
    """C5: the checkpoint is the middle epoch of the best `val_window`-epoch average, and
    the run stops after `patience` full windows without a new best. The scripted
    validation losses make the trajectory exact. With a 2-epoch window: averages over
    epochs 1-2 0.45, 2-3 0.35 (best; the "middle" of an even window is its later epoch, 3),
    3-4 0.375, 4-5 0.475 -> two misses, stop after epoch 5. The archive's hard-coded
    3-epoch window would stop after epoch 6 with best average 0.383."""
    fitmod = importlib.import_module("rsqr.fit")      # `rsqr.fit` is the function
    losses = iter([0.9, 0.5, 0.4, 0.3, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9])  # epoch 0 first
    monkeypatch.setattr(fitmod, "_validate_epoch", lambda *a, **k: next(losses))
    _fit(tmp_path, epochs=9, val_window=2, patience=2)
    res = _results(tmp_path)
    assert [e["epoch"] for e in res["loss_curve"]] == list(range(6))
    assert res["best_epoch"] == 3 and res["best_avg_val"] == pytest.approx(0.35)
    assert (res["val_window"], res["patience"]) == (2, 2)
    cfg = res["provenance"]["config"]
    assert (cfg["val_window"], cfg["patience"], cfg["early_stopping"]) == (2, 2, True)
    ck = torch.load(tmp_path / "checkpoint_best.pt", weights_only=False)
    assert ck["epoch"] == 3


def test_the_checkpoint_carries_the_observers_of_the_selected_epoch(tmp_path, monkeypatch):
    import numpy as np

    fitmod = importlib.import_module("rsqr.fit")
    losses = iter([0.9, 0.5, 0.4, 0.3, 0.4, 0.5, 0.6, 0.7])
    monkeypatch.setattr(fitmod, "_validate_epoch", lambda *a, **k: next(losses))
    _fit(tmp_path, epochs=6, val_window=3, patience=2, lr=1e-2)
    res = _results(tmp_path)
    obs = torch.load(tmp_path / "checkpoint_best.pt", weights_only=False)["observers"]
    assert obs["percentile"] == 99.9 and obs["momentum"] == 0.99
    his = [r["hi"] for r in obs["ranges"].values()]
    curve = {e["epoch"]: e["hi_median"] for e in res["observer_curve"]}
    assert float(np.median(his)) == pytest.approx(curve[3])
    assert curve[3] != curve[6]                      # so the check above is not vacuous


def test_too_few_validation_batches_for_the_grid_are_refused(tmp_path, monkeypatch):
    """C5: validation evaluates batch i at cell i % n_cells, so fewer batches than cells
    leaves cells unvalidated. Refused before the teacher pass, which costs an hour on CT."""
    def no_teacher_pass(*a, **k):
        raise AssertionError("the teacher pass ran before the check")
    monkeypatch.setattr(importlib.import_module("rsqr.fit"), "_cache_teacher_features",
                        no_teacher_pass)
    with pytest.raises(ValueError, match="never be validated"):
        _fit(tmp_path, w_bits=(4, 8), a_bits=(4, 8), batch_size=8)


def test_the_validation_batch_rule_sits_exactly_at_one_batch_per_cell(tmp_path):
    """64 samples -> 7 validation rows. At batch_size 2 that is 4 batches for the 4
    cells (allowed); at batch_size 4 it is 2 batches (refused). Counting rows instead of
    batches, or `<=`, would get one of the two wrong."""
    _fit(tmp_path / "ok", epochs=1, batch_size=2)
    with pytest.raises(ValueError, match="2 validation batches"):
        _fit(tmp_path / "no", epochs=1, batch_size=4)


def test_bad_window_or_patience_is_refused(tmp_path):
    for kw in (dict(val_window=0), dict(patience=0)):
        with pytest.raises(ValueError, match="val_window and patience"):
            _fit(tmp_path, **kw)


class _DropPath(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.drop_prob = p


class DropPath(_DropPath):
    """Named like timm's, which is what the check keys on."""


class _FloatAttnDrop(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.attn_drop = p


@pytest.mark.parametrize("layer,active", [
    (nn.Dropout(0.1), True), (nn.Dropout(0.0), False), (nn.Dropout2d(0.2), True),
    (DropPath(0.1), True), (DropPath(0.0), False),
    (_FloatAttnDrop(0.1), True), (_FloatAttnDrop(0.0), False),
    pytest.param("sd0.1", True, id="torchvision-StochasticDepth-0.1"),
    pytest.param("sd0.0", False, id="torchvision-StochasticDepth-0.0")])
def test_active_dropout_or_stochastic_depth_is_found(layer, active):
    from rsqr.fit import _active_stochastic_layers
    if isinstance(layer, str):
        ops = pytest.importorskip("torchvision.ops")
        layer = ops.StochasticDepth(float(layer[2:]), "row")
    m = nn.Sequential(nn.Linear(16, 8), layer)
    assert _active_stochastic_layers(m) == (["1"] if active else [])


def test_fit_refuses_a_student_with_active_dropout(tmp_path):
    """C4: train() mode against an eval-mode teacher cache would match a random function."""
    model = nn.Sequential(nn.Linear(16, 32), nn.Dropout(0.1), nn.Linear(32, 8))
    with pytest.raises(ValueError, match="stochastic-depth"):
        fit(model, _Feats(), w_bits=(4, 5), a_bits=(4, 5), batch_size=2,
            device=torch.device("cpu"), output_dir=str(tmp_path))


def test_the_teacher_cache_key_includes_the_precision(tmp_path):
    """C7: bf16 and fp32 teacher features differ, so a cache from one is not the target set
    of a run in the other, and is refused like any other mismatch."""
    from rsqr.fit import _key_path, _teacher_cache_key
    k = dict(caller_key="t", seed=42, n_dataset=64, subset_idx=list(range(64)))
    assert _teacher_cache_key(**k, precision="bf16") != _teacher_cache_key(**k, precision="fp32")

    cache = tmp_path / "cache" / "teacher.pt"
    _fit(tmp_path / "a", teacher_cache_path=str(cache))         # CPU: fp32
    res = _results(tmp_path / "a")
    assert res["teacher_cache_precision"] == "fp32"
    stored0 = _key_path(cache).read_text().strip()
    assert res["teacher_cache_key"] == stored0
    stored = _key_path(cache).read_text().strip()
    _key_path(cache).write_text(stored.replace(stored, "0" * len(stored)) + "\n")
    with pytest.raises(ValueError, match="written for key"):
        _fit(tmp_path / "b", teacher_cache_path=str(cache))


def test_the_drift_summary_leaves_out_the_attention_probabilities():
    from types import SimpleNamespace

    from rsqr.fit import _observer_summary
    obs = {"a": SimpleNamespace(ready=True, lo=-1.0, hi=4.0),
           "b": SimpleNamespace(ready=True, lo=-2.0, hi=6.0),
           "sdpa#0[h1q2k2d4]::p": SimpleNamespace(ready=True, lo=0.0, hi=0.9),
           "sdpa#0[h1q2k2d4]::q": SimpleNamespace(ready=True, lo=-3.0, hi=8.0)}
    s = _observer_summary(obs)
    assert s["n_ready"] == 3 and s["hi_median"] == 6.0


def test_the_probe_runs_in_fp32_even_when_training_uses_amp(monkeypatch):
    """B8 / open question 7: the decomposition's values are a figure, so its forwards run
    in fp32 whatever training runs in."""
    from rsqr.fit import _Aligned, _make_collate, _probe_context

    def no_autocast(*a, **k):
        raise AssertionError("the probe entered autocast")
    monkeypatch.setattr(torch.amp, "autocast", no_autocast)
    model = _model().eval()
    ds = _Feats(n=8)
    ctx = _probe_context(model, ds, list(range(8)), [0, 1, 2, 3, 4, 5], [6, 7],
                         torch.zeros(8, 8), 4, _make_collate(None), torch.device("cpu"),
                         True, {}, (), 8, 10)
    assert ctx.forward(None, None).dtype == torch.float32


def test_the_no_window_path_also_saves_the_observers(tmp_path):
    """Fewer epochs than the window: the final student is returned and saved, and its
    checkpoint carries the observers like a selected one."""
    _fit(tmp_path, epochs=1)
    ck = torch.load(tmp_path / "checkpoint_best.pt", weights_only=False)
    assert ck["observers"]["ranges"] and ck["observers"]["percentile"] == 99.9


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 autocast needs CUDA")
def test_a_cuda_run_keys_its_teacher_cache_as_bf16(tmp_path):
    _fit(tmp_path, device=torch.device("cuda"))
    assert _results(tmp_path)["teacher_cache_precision"] == "bf16"


def test_train_cli_defaults_follow_the_method():
    """C5 early stopping on with window 3 / patience 5 (decided 2026-11-09); F1 the
    decomposition on the holdout; 4 dataloader workers unless asked. (The pass-through to
    rsqr.fit is the train.py end-to-end test's job.)"""
    from rsqr_eval.train import build_parser
    base = ["--model", "x", "--split", "s.json", "--out", "o", "--seed", "1"]
    args = build_parser().parse_args(base)
    assert args.early_stopping is True and (args.val_window, args.patience) == (3, 5)
    assert args.workers == 4
    assert args.decomp_probe == "holdout"
    assert build_parser().parse_args(base + ["--no-early-stopping"]).early_stopping is False


def test_train_requires_the_replicate_seed():
    """METHOD C8: no default seed (the archive's 42 silently reproduced pre-replication
    runs)."""
    from rsqr_eval.train import build_parser
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--model", "x", "--split", "s.json", "--out", "o"])

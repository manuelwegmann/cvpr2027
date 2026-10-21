"""Tests for the training loop, focused on what the paper runs depend on.

These are CPU smoke tests on a tiny model: that both quantizer paths train, that the
caller's model is genuinely left alone, that the teacher cache is safe to reuse, and that
the artifacts carry what the analysis later reads out of them.
"""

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
    kw.setdefault("w_bits", (4, 8))
    kw.setdefault("a_bits", (4, 8))
    kw.setdefault("epochs", 2)
    kw.setdefault("batch_size", 8)
    kw.setdefault("device", torch.device("cpu"))
    kw.setdefault("output_dir", str(tmp_path))
    return fit(_model(), _Feats(), **kw)


def _results(tmp_path):
    return json.loads((tmp_path / "results.json").read_text())


@pytest.mark.parametrize("quantizer", ["observer", "dynamic"])
def test_fit_runs_on_both_quantizer_paths(tmp_path, quantizer):
    student = _fit(tmp_path, quantizer=quantizer)
    assert isinstance(student, nn.Module)
    out = student(torch.randn(4, 16))
    assert out.shape == (4, 8) and torch.isfinite(out).all()
    assert _results(tmp_path)["quantizer"] == quantizer


def test_caller_model_is_left_untouched(tmp_path):
    """RSQR trains a deepcopy; mutating the caller's model would be a silent side effect."""
    model = _model()
    before = [p.detach().clone() for p in model.parameters()]
    fit(model, _Feats(), epochs=2, batch_size=8, device=torch.device("cpu"),
        output_dir=str(tmp_path))
    for p, b in zip(model.parameters(), before):
        assert torch.equal(p, b)


def test_bad_quantizer_is_rejected_before_any_work(tmp_path):
    with pytest.raises(ValueError, match="quantizer must be"):
        _fit(tmp_path, quantizer="percentile")


def test_early_stopping_disabled_runs_the_full_budget(tmp_path):
    """The paper runs use a fixed budget so the cosine LR schedule completes and all
    students get identical treatment."""
    _fit(tmp_path, epochs=6, early_stopping=False)
    assert [r["epoch"] for r in _results(tmp_path)["loss_curve"]] == list(range(7))


def test_observer_curve_is_recorded_for_auditing_range_drift(tmp_path):
    _fit(tmp_path, epochs=3, quantizer="observer")
    curve = _results(tmp_path)["observer_curve"]
    assert [r["epoch"] for r in curve] == [0, 1, 2, 3]     # epoch 0 = as seeded
    assert {"epoch", "n_ready", "lo_median", "hi_median"} <= set(curve[0])
    assert curve[0]["n_ready"] > 0


def test_dynamic_path_records_no_observer_curve(tmp_path):
    _fit(tmp_path, epochs=2, quantizer="dynamic")
    assert _results(tmp_path)["observer_curve"] == []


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
        _fit(tmp_path, teacher_cache_path=str(cache), n_train=32)


# ── gradient accumulation ──────────────────────────────────────────────────────

class _FixedSampler:
    """Sampler stub pinning one (w, a) config, so accumulation can be compared against a
    real batch without the per-micro-batch config draw making the two runs differ."""

    def __init__(self, cfg=(8, None)):
        self.cfg = cfg

    def sample(self):
        return self.cfg


def _accum_step(n, batch_size, accum_steps):
    """Run one _train_epoch over `n` samples and return the resulting parameters."""
    from torch.utils.data import DataLoader

    from rsqr.fit import _Aligned, _make_collate, _train_epoch

    torch.manual_seed(0)
    data = _Feats(n=n)
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    # Teacher targets: an arbitrary but fixed [n, 8] matrix, matched by cache position.
    cache = torch.randn(n, 8, generator=torch.Generator().manual_seed(1))
    loader = DataLoader(_Aligned(data, list(range(n)), list(range(n))),
                        batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=_make_collate(None))
    _train_epoch(model, loader, opt, _FixedSampler(), cache,
                 torch.device("cpu"), use_amp=False, freeze_bn=False, observers=None,
                 accum_steps=accum_steps)
    return [p.detach().clone() for p in model.parameters()]


def test_accumulated_update_matches_the_equivalent_real_batch():
    """8 micro-batches of 1 accumulated must move the weights exactly as one batch of 8.

    This is the property the 1/window scaling exists to hold: without it the accumulated
    gradient is 8x too large. Weight-only quantization keeps the forward batch-independent,
    so any difference is the accumulation arithmetic and nothing else.
    """
    accumulated = _accum_step(n=8, batch_size=1, accum_steps=8)
    real_batch = _accum_step(n=8, batch_size=8, accum_steps=1)
    for a, b in zip(accumulated, real_batch):
        assert torch.allclose(a, b, atol=1e-6), (a - b).abs().max()


def test_accum_steps_divides_the_optimizer_steps_per_epoch():
    """The cost of the knob, asserted so it cannot be forgotten: fewer updates per epoch,
    with a short trailing window still getting its own step (5 batches, accum 2 -> 3)."""
    from torch.utils.data import DataLoader

    from rsqr.fit import _Aligned, _make_collate, _train_epoch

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
        _train_epoch(model, loader, _Counting(model.parameters(), lr=0.1), _FixedSampler(),
                     torch.randn(n, 8), torch.device("cpu"), use_amp=False,
                     freeze_bn=False, observers=None, accum_steps=accum)
        assert _Counting.n_steps == expected, (n, accum, _Counting.n_steps)


def test_accum_steps_is_recorded_and_validated(tmp_path):
    student = _fit(tmp_path, batch_size=2, accum_steps=4)
    assert isinstance(student, nn.Module)
    assert _results(tmp_path)["accum_steps"] == 4
    with pytest.raises(ValueError, match="accum_steps"):
        _fit(tmp_path, accum_steps=0)


# ── BatchNorm mode, and the guards that catch a scale runaway ──────────────────
#
# Frozen BatchNorm is what killed Merlin (job 9345): with the buffers held constant the
# network's function stops being invariant to the scale of every preceding conv weight,
# and because the cosine loss is itself scale-invariant, the overall-gain direction becomes
# a flat direction of the objective. Measured on the real backbone: x4.8e13 activation
# growth and an overflowed feature norm inside 150 optimizer steps, with the loss still
# reading 0.02 throughout. These tests pin the knob and the two guards that now catch it.

def _bn_model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 32), nn.BatchNorm1d(32), nn.GELU(),
                         nn.Linear(32, 8))


def _bn_feats():
    """80 samples -> 72 train / 8 val, both exact multiples of batch_size=8.

    BatchNorm1d raises on a trailing batch of one, which is a fixture artifact and not a
    backbone concern: Merlin's BatchNorm2d normalises 5D input, so a batch of one still
    has spatial extent to estimate from.
    """
    return _Feats(n=80)


def _bn_modes(model):
    return [m.training for m in model.modules()
            if isinstance(m, nn.modules.batchnorm._BatchNorm)]


def test_batchnorm_is_frozen_by_default(tmp_path):
    """The locked default. Every backbone before Merlin trained under it."""
    s = fit(_bn_model(), _bn_feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=2, batch_size=8,
            device=torch.device("cpu"), output_dir=str(tmp_path))
    assert _bn_modes(s) == [False]
    r = _results(tmp_path)
    assert r["freeze_bn"] is True and r["bn_is_frozen"] is True and r["n_bn"] == 1


@pytest.mark.parametrize("freeze,expected", [(True, {False}), (False, {True})])
def test_batchnorm_mode_during_training_follows_the_knob(tmp_path, freeze, expected):
    """The mode that matters is the one during a *training* forward.

    Not the mode of the returned module: `_validate_epoch` ends with `student.eval()`, so
    fit() always hands back an eval-mode model regardless of the knob. Observed with a
    hook instead, and only on forwards that ran under grad -- validation is `no_grad`.
    """
    model = _bn_model()
    seen = set()

    def hook(mod, _inp):
        if torch.is_grad_enabled():
            seen.add(mod.training)

    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.register_forward_pre_hook(hook)

    fit(model, _bn_feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=2, batch_size=8,
        device=torch.device("cpu"), output_dir=str(tmp_path), freeze_bn=freeze)
    assert seen == expected, f"BatchNorm training-mode during fit was {seen}"
    r = _results(tmp_path)
    assert r["freeze_bn"] is freeze and r["bn_is_frozen"] is freeze


def test_running_stats_move_only_when_batchnorm_is_live(tmp_path):
    """The property that does the anchoring: live BN normalises by *batch* statistics.

    Frozen BN must leave the buffers exactly as they started -- that is the whole point of
    freezing, and a regression here would silently reintroduce the drift the fold exists to
    prevent.
    """
    before = _bn_model().state_dict()["1.running_mean"].clone()
    frozen = fit(_bn_model(), _bn_feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=2,
                 batch_size=8, device=torch.device("cpu"),
                 output_dir=str(tmp_path / "a"), freeze_bn=True)
    live = fit(_bn_model(), _bn_feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=2,
               batch_size=8, device=torch.device("cpu"),
               output_dir=str(tmp_path / "b"), freeze_bn=False)
    assert torch.equal(frozen.state_dict()["1.running_mean"].cpu(), before)
    assert not torch.allclose(live.state_dict()["1.running_mean"].cpu(), before)


def test_a_model_without_batchnorm_is_unaffected_by_the_knob(tmp_path):
    """A folded T* has no BatchNorm, so the request is moot -- but it must not be reported
    as having trained with BN live."""
    fit(_model(), _Feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=2, batch_size=8,
        device=torch.device("cpu"), output_dir=str(tmp_path), freeze_bn=False)
    r = _results(tmp_path)
    assert r["n_bn"] == 0 and r["bn_is_frozen"] is False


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
        fit(_Exploder(), _Feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=3, batch_size=8,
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
        fit(_Grower(), _Feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=3, batch_size=8,
            device=torch.device("cpu"), output_dir=str(tmp_path))


def test_guards_do_not_fire_on_a_healthy_run(tmp_path):
    """The thresholds must not be near normal training, or they are worse than useless."""
    fit(_bn_model(), _bn_feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=4, batch_size=8,
        device=torch.device("cpu"), output_dir=str(tmp_path), freeze_bn=False)
    assert (tmp_path / "results.json").exists()


@pytest.mark.parametrize("freeze", [True, False])
def test_validation_is_told_the_batchnorm_state(tmp_path, monkeypatch, freeze):
    """With BN live, val must not switch to running statistics behind the observers.

    Measured on Merlin, eval-mode activations sit a median 11.3x above train-mode ones
    (p90 19.5x, 152/155 layers over 2x), so validating in eval mode would quantize one
    function against the other's ranges. Val picks checkpoint_best.pt.

    The wiring is what is asserted. A forward hook cannot test this: `fit` deepcopies the
    caller's model into teacher and student, deepcopy carries hooks across, and the
    eval-mode teacher's caching pass then shows up in the same record as the student's.
    """
    import sys
    F = sys.modules["rsqr.fit"]
    seen = []
    real = F._bn_batch_stats

    def spy(student, bn_is_frozen):
        seen.append(bn_is_frozen)
        return real(student, bn_is_frozen)

    monkeypatch.setattr(F, "_bn_batch_stats", spy)
    fit(_bn_model(), _bn_feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=2, batch_size=8,
        device=torch.device("cpu"), output_dir=str(tmp_path), freeze_bn=freeze)
    # Seeding, epoch-0 validation and each epoch's validation all pass through it, and
    # every one must be told the same, correct BatchNorm state.
    assert len(seen) >= 3 and set(seen) == {freeze}, f"saw bn_is_frozen={seen}"


def test_validation_does_not_leak_into_the_running_buffers(tmp_path):
    """Train-mode BatchNorm updates its buffers even under no_grad, so validating in
    train mode without momentum=0 would fold the val split into the student's own
    statistics."""
    import sys
    F = sys.modules["rsqr.fit"]

    model = _bn_model()
    bn = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)][0]
    bn.running_mean.fill_(3.0)
    before = bn.running_mean.clone()
    with F._bn_batch_stats(model, bn_is_frozen=False):
        assert bn.training and bn.momentum == 0.0
        model(torch.randn(8, 16))
    assert torch.equal(bn.running_mean, before), "validation moved the running buffers"
    assert bn.momentum == 0.1, "momentum was not restored"


def test_frozen_batchnorm_validation_is_unchanged(tmp_path):
    """The default path must be untouched: BN stays in eval mode throughout."""
    import sys
    F = sys.modules["rsqr.fit"]

    model = _bn_model()
    bn = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)][0]
    bn.eval()
    with F._bn_batch_stats(model, bn_is_frozen=True):
        assert not bn.training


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
    """Seeding, epoch-0 validation and the FP readout all run before step 0. On a BN-live
    run, any of them leaving momentum at its default would move the running statistics,
    and the student would no longer start as a copy of the teacher."""
    model = _bn_model()
    before = {k: v.clone() for k, v in model.state_dict().items() if "running" in k}
    student = fit(model, _bn_feats(), w_bits=(4, 8), a_bits=(4, 8), epochs=0,
                  batch_size=8, device=torch.device("cpu"), output_dir=str(tmp_path),
                  freeze_bn=False)
    after = student.state_dict()
    for k, v in before.items():
        assert torch.equal(after[k].cpu(), v), f"{k} moved before any training step"
    assert [r["epoch"] for r in _results(tmp_path)["loss_curve"]] == [0]

"""Folding published BatchNorm statistics must be exact, and the spread gate must fire.

Both halves of the Merlin failure of 2026-09-01 are covered here: `fold_batchnorm(stats=None)`
is the escape hatch that run needs, and `_spread` is the statistic that would have caught the
collapse before a 5h40m extract was spent on it.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from rsqr.ptq import collect_bn_stats, fold_batchnorm
from rsqr_eval import splits
from rsqr_eval.extract import _spread


class Net(nn.Module):
    """Conv-BN-ReLU x3, deep enough that a variance error compounds visibly."""

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv3d(1, 8, 3, padding=1, bias=False), nn.BatchNorm3d(8)
        self.conv2, self.bn2 = nn.Conv3d(8, 8, 3, padding=1, bias=False), nn.BatchNorm3d(8)
        self.conv3, self.bn3 = nn.Conv3d(8, 8, 3, padding=1, bias=False), nn.BatchNorm3d(8)

    def forward(self, x):
        for c, b in ((self.conv1, self.bn1), (self.conv2, self.bn2), (self.conv3, self.bn3)):
            x = torch.relu(b(c(x)))
        return x.mean(dim=(2, 3, 4))


def _model(seed=0):
    torch.manual_seed(seed)
    m = Net().eval()
    for bn in (m.bn1, m.bn2, m.bn3):          # published stats: not the identity default
        bn.running_mean.normal_(0.0, 0.2)
        bn.running_var.uniform_(0.5, 1.5)
        bn.weight.data.uniform_(0.8, 1.2)
        bn.bias.data.normal_(0.0, 0.1)
    return m


def _data(n=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    # Per-sample scale, which is what makes population variance differ from PyTorch's
    # per-batch average -- the mechanism behind the Merlin collapse.
    x = torch.randn(n, 1, 6, 8, 8, generator=g)
    return x * torch.empty(n, 1, 1, 1, 1).uniform_(0.3, 3.0, generator=g)


def test_fold_published_is_exact():
    m, x = _model(), _data()
    with torch.no_grad():
        before = m(x)
    assert fold_batchnorm(m) == 3
    assert not [b for b in m.modules() if isinstance(b, nn.modules.batchnorm._BatchNorm)]
    with torch.no_grad():
        after = m(x)
    assert torch.allclose(before, after, atol=1e-5), (before - after).abs().max()


def test_population_and_per_batch_variance_agree():
    """Rules out the estimator as the explanation for the Merlin collapse.

    `collect_bn_stats` accumulates population moments rather than averaging per-batch
    variances, and the tempting story is that the difference (the between-sample spread of
    the channel means) is what inflated Merlin's variances 30x. It is not: a batch's own
    variance already contains that spread, so for randomly drawn batches the two estimators
    agree to ~1e-3. The real gap is between the checkpoint's shipped statistics and the
    data's, which is why the fix is `--bn-stats published` and not a better estimator.
    """
    m, x = _model(), _data(n=32)
    batches = [x[i:i + 4] for i in range(0, len(x), 4)]
    pop = collect_bn_stats(m, [(b,) for b in batches])
    _install(m, pop)              # the inputs the sequential statistics were measured on

    acts = {}
    hs = [bn.register_forward_pre_hook(
              lambda _m, i, n=n: acts.setdefault(n, []).append(i[0].detach()))
          for n, bn in (("bn1", m.bn1), ("bn2", m.bn2), ("bn3", m.bn3))]
    with torch.no_grad():
        for b in batches:
            m(b)
    for h in hs:
        h.remove()

    for name in ("bn1", "bn2", "bn3"):
        per_batch = torch.stack([a.var(dim=(0, 2, 3, 4), unbiased=False)
                                 for a in acts[name]]).mean(0)
        ratio = float((pop[name][1] / per_batch).median())
        assert abs(ratio - 1.0) < 0.05, (name, ratio)


def _install(m, stats):
    for n, (mean, var) in stats.items():
        bn = dict(m.named_modules())[n]
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)


def _bn_input(m, name, x):
    """One BatchNorm's input on all of `x` in one full forward."""
    got = {}
    bn = dict(m.named_modules())[name]
    h = bn.register_forward_pre_hook(lambda _m, i: got.__setitem__("x", i[0].detach()))
    with torch.no_grad():
        m(x)
    h.remove()
    return got["x"]


def _moments(a):
    dims = [0] + list(range(2, a.dim()))
    return a.double().mean(dim=dims).float(), a.double().var(dim=dims, unbiased=False).float()


def _sequential_reference(m, x, order=("bn1", "bn2", "bn3")):
    """Ground truth for sequential recalibration, computed the slow obvious way on a copy:
    for each layer in turn, a full forward over all scans with every upstream layer already
    holding its new statistics, then install this layer's."""
    import copy
    m = copy.deepcopy(m)
    want = {}
    for n in order:
        want[n] = _moments(_bn_input(m, n, x))
        _install(m, {n: want[n]})
    return want


@pytest.mark.parametrize("bs", [1, 4, 16])
def test_collect_bn_stats_is_the_population_moments_at_any_batch_size(bs):
    """What T* folds. At batch size 1 a per-batch variance average never sees the spread of
    the channel means across scans; merging moments does, so every batch size must give the
    moments of all scans pooled, layer by layer with the new statistics upstream."""
    m, x = _model(), _data(n=16)
    want = _sequential_reference(m, x)
    got = collect_bn_stats(m, [(x[i:i + bs],) for i in range(0, 16, bs)])
    for n in want:
        assert torch.allclose(got[n][0], want[n][0], rtol=1e-4, atol=1e-5), n
        assert torch.allclose(got[n][1], want[n][1], rtol=1e-4, atol=1e-5), n


def test_collect_bn_stats_leaves_buffers_and_modes_alone():
    """Collecting on a model left in train mode must not let the BatchNorms update their own
    running statistics (the pretrained values G0 measures against), and must hand each
    module back in the mode it arrived in."""
    m, x = _model(), _data(n=8)
    m.train()
    m.bn2.eval()
    before = {n: (b.running_mean.clone(), b.running_var.clone(), b.num_batches_tracked.clone())
              for n, b in (("bn1", m.bn1), ("bn2", m.bn2), ("bn3", m.bn3))}
    collect_bn_stats(m, [(x,)])
    for n, b in (("bn1", m.bn1), ("bn2", m.bn2), ("bn3", m.bn3)):
        assert torch.equal(b.running_mean, before[n][0]), n
        assert torch.equal(b.running_var, before[n][1]), n
        assert torch.equal(b.num_batches_tracked, before[n][2]), n
    assert m.bn1.training and not m.bn2.training and m.bn3.training


def test_collect_bn_stats_reduces_every_axis_but_channels_on_2d_input():
    """The fixtures above are 3D; the STL-10 ResNet18 is 2D."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv2d(3, 5, 3), nn.BatchNorm2d(5)).eval()
    x = torch.randn(6, 3, 8, 8) * 2 + 1
    mean, var = collect_bn_stats(m, [(x[:3],), (x[3:],)])["1"]
    a = m[0](x).detach()
    assert torch.allclose(mean, a.mean(dim=(0, 2, 3)), atol=1e-5)
    assert torch.allclose(var, a.var(dim=(0, 2, 3), unbiased=False), atol=1e-4)


def test_collect_bn_stats_stops_after_n_batches():
    m, x = _model(), _data(n=16)
    batches = [(x[i:i + 4],) for i in range(0, 16, 4)]
    capped = collect_bn_stats(m, batches, n_batches=2)
    first_two = collect_bn_stats(m, batches[:2])
    every = collect_bn_stats(m, batches)
    for n in first_two:
        assert torch.equal(capped[n][1], first_two[n][1]), n
        assert not torch.allclose(capped[n][1], every[n][1]), n


def test_collect_bn_stats_is_a_fixed_point_once_installed():
    """The defining property of a correct recalibration: with the returned statistics
    installed, every BatchNorm's input on the calibration data has exactly those moments.
    A one-pass collection (all layers measured with the old statistics upstream) fails
    this for every layer after the first."""
    m, x = _model(), _data(n=16)
    stats = collect_bn_stats(m, [(x[i:i + 4],) for i in range(0, 16, 4)])
    _install(m, stats)
    for n in ("bn1", "bn2", "bn3"):
        mean, var = _moments(_bn_input(m, n, x))
        assert torch.allclose(stats[n][0], mean, rtol=1e-4, atol=1e-5), n
        assert torch.allclose(stats[n][1], var, rtol=1e-4, atol=1e-5), n


def test_one_pass_collection_would_differ_downstream():
    """Guards the fixture: if upstream statistics did not change downstream inputs, the
    sequential tests above could not tell the two procedures apart."""
    m, x = _model(), _data(n=16)
    seq = _sequential_reference(m, x)
    one_pass = {n: _moments(_bn_input(m, n, x)) for n in ("bn1", "bn2", "bn3")}
    assert torch.allclose(seq["bn1"][1], one_pass["bn1"][1], rtol=1e-4)
    for n in ("bn2", "bn3"):
        assert not torch.allclose(seq[n][1], one_pass[n][1], rtol=1e-2), n


class _Reordered(nn.Module):
    """Registered b-then-a, called a-then-b; a tail that only the order pass may reach."""

    def __init__(self):
        super().__init__()
        self.conv_b, self.bn_b = nn.Conv3d(4, 4, 3, padding=1, bias=False), nn.BatchNorm3d(4)
        self.conv_a, self.bn_a = nn.Conv3d(1, 4, 3, padding=1, bias=False), nn.BatchNorm3d(4)
        self.tail = nn.Linear(4, 2)
        self.tail_calls = 0

    def forward(self, x):
        x = torch.relu(self.bn_a(self.conv_a(x)))
        x = torch.relu(self.bn_b(self.conv_b(x)))
        self.tail_calls += 1
        return self.tail(x.mean(dim=(2, 3, 4)))


def _reordered():
    torch.manual_seed(0)
    m = _Reordered().eval()
    for bn in (m.bn_a, m.bn_b):
        bn.running_mean.normal_(0.0, 0.3)
        bn.running_var.uniform_(0.3, 2.0)
    return m


def test_collect_bn_stats_follows_execution_order_and_stops_early():
    from rsqr.ptq import bn_call_order
    m, x = _reordered(), _data(n=8)
    assert list(dict(m.named_modules()).keys()).index("bn_b") < \
        list(dict(m.named_modules()).keys()).index("bn_a")
    assert bn_call_order(m, x[:1]) == ["bn_a", "bn_b"]
    want = _sequential_reference(m, x, order=("bn_a", "bn_b"))
    m.tail_calls = 0
    got = collect_bn_stats(m, [(x[:4],), (x[4:],)])
    for n in ("bn_a", "bn_b"):
        assert torch.allclose(got[n][1], want[n][1], rtol=1e-4, atol=1e-5), n
    assert m.tail_calls == 1          # the order pass only; every collection pass stopped early


def test_collect_bn_stats_is_not_swallowed_by_a_models_except_exception():
    class Guarded(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = _reordered()

        def forward(self, x):
            try:
                return self.inner(x)
            except Exception:                       # noqa: BLE001  the case under test
                return torch.zeros(len(x), 2)

    m, x = Guarded().eval(), _data(n=8)
    got = collect_bn_stats(m, [(x,)])
    want = _sequential_reference(m.inner, x, order=("bn_a", "bn_b"))
    assert torch.allclose(got["inner.bn_b"][1], want["bn_b"][1], rtol=1e-4, atol=1e-5)
    assert m.inner.tail_calls == 1    # the order pass only


def test_collect_bn_stats_refuses_a_shared_batchnorm():
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv, self.bn = nn.Conv3d(1, 1, 3, padding=1), nn.BatchNorm3d(1)

        def forward(self, x):
            return self.bn(self.conv(self.bn(x)))

    with pytest.raises(RuntimeError, match="more than once"):
        collect_bn_stats(Shared().eval(), [(_data(n=2),)])


def test_collect_bn_stats_variance_survives_a_large_mean():
    """E[x^2] - E[x]^2 in float32 cancels catastrophically when the mean dwarfs the spread
    (here 1e3 vs 1e-2); the merged float64 estimate must not."""
    torch.manual_seed(0)
    m = nn.Sequential(nn.Identity(), nn.BatchNorm3d(2)).eval()
    x = 1000.0 + 0.01 * torch.randn(8, 2, 6, 8, 8)
    _, var = collect_bn_stats(m, [(x[i:i + 2],) for i in range(0, 8, 2)])["1"]
    want = x.double().var(dim=(0, 2, 3, 4), unbiased=False).float()
    assert torch.allclose(var, want, rtol=1e-2), (var, want)


def test_g0_fires_where_g2_passes():
    """The Merlin failure in miniature, in the gates' own terms.

    Folding statistics whose variance is far above the checkpoint's shrinks every
    activation until the folded biases dominate and the output stops depending on the
    input. G2 compares the fold against the same statistics unfolded, so it sees exact
    algebra and passes; only a comparison against the pretrained model catches it.
    """
    m, x = _model(), _data()
    with torch.no_grad():
        base = m(x).double().numpy()

    stats = {n: (bn.running_mean.clone(), bn.running_var * 400.0)
             for n, bn in (("bn1", m.bn1), ("bn2", m.bn2), ("bn3", m.bn3))}
    for n, bn in (("bn1", m.bn1), ("bn2", m.bn2), ("bn3", m.bn3)):
        bn.running_mean.copy_(stats[n][0])
        bn.running_var.copy_(stats[n][1])
    with torch.no_grad():                      # G2's reference: unfolded, same statistics
        ref = m(x).double().numpy()

    assert fold_batchnorm(m, stats=stats) == 3
    with torch.no_grad():
        got = m(x).double().numpy()

    g2 = float(np.abs(got - ref).max() / np.abs(ref).max())
    assert g2 < 1e-5, g2                       # G2 passes: the fold is exact
    assert _spread(got) < 0.2 * _spread(base)  # G0 fails: the representation is gone


def test_fold_rejects_incomplete_stats():
    """A `stats` dict missing a layer used to fold that layer's pretrained buffers instead."""
    m = _model()
    with pytest.raises(RuntimeError, match="absent from it"):
        fold_batchnorm(m, stats={"bn1": (m.bn1.running_mean, m.bn1.running_var)})


def test_spread_separates_a_working_model_from_a_constant_one():
    m, x = _model(), _data()
    with torch.no_grad():
        f = m(x).double().numpy()
    assert _spread(f) > 1e-2

    constant = np.repeat(f.mean(0, keepdims=True), len(f), axis=0)
    assert _spread(constant) < 1e-6
    # A near-constant teacher still scores ~1 on every cosine in the table, which is why
    # spread is the column that has to carry this.
    nearly = constant + 1e-4 * (f - f.mean(0))
    assert _spread(nearly) < 0.2 * _spread(f)


def test_fold_bn_stage_runs_end_to_end_with_published_stats(tmp_path, monkeypatch, capsys):
    """Exercise `rsqr_eval.fold_bn.main` itself on CPU, gates and all.

    Stage 0 is a 1h A100 job whose new code (G0, the `--bn-stats published` branch) would
    otherwise first execute there. A NameError in the branch that skips G1 costs a node
    allocation to discover; here it costs a second.
    """
    import json
    import sys
    import types

    from torch.utils.data import Dataset

    from rsqr.ptq import fold_batchnorm as _fold
    from rsqr_eval import fold_bn

    x = _data(n=12)

    class DS(Dataset):
        def __len__(self):
            return len(x)

        def __getitem__(self, i):
            return x[i], 0

    mod = types.ModuleType("rsqr_eval.models.smoke_bn")
    mod.build_model = lambda checkpoint=None: _model()
    mod.build_dataset = DS
    mod.sample_name = lambda ds, i: f"scan{i:03d}"
    mod.fold_batchnorm = _fold
    monkeypatch.setitem(sys.modules, "rsqr_eval.models.smoke_bn", mod)

    out = tmp_path / "T"
    out.mkdir()
    names = [f"scan{i:03d}" for i in range(12)]
    splits.write_ptq_split({
        "source_split": "synthetic", "seed": 0, "n_dataset": 12,
        "holdout_names": names[:4], "calib_names": names[4:8],
        "dev_names": names[8:10], "train_names": names[10:]}, str(out / "ptq_split.json"))

    monkeypatch.setattr(sys, "argv", [
        "fold_bn", "--model", "smoke_bn", "--split", str(out / "ptq_split.json"),
        "--out", str(out), "--bn-stats", "published", "--gate-scans", "2",
        "--batch-size", "2", "--allow-cpu"])
    fold_bn.main()

    log = capsys.readouterr().out
    assert "G0 pretrained reference" in log
    assert "--bn-stats published" in log
    assert "G1 collecting" not in log            # skipped, not crashed

    meta = json.loads((out / "T_star.json").read_text())
    assert meta["bn_stats"] == "published"
    assert meta["gate_g1_worst_ratio"] is None
    # Published stats fold exactly, so T* is the pretrained model: same spread, cosine 1.
    assert meta["gate_g0_fold_spread"] == pytest.approx(meta["gate_g0_base_spread"], rel=1e-4)
    assert meta["gate_g0_centred_cos_to_pretrained"] == pytest.approx(1.0, abs=1e-5)

    state = torch.load(out / "T_star.pt", map_location="cpu", weights_only=False)
    assert not any(k.endswith("running_mean") for k in state)


def test_fold_bn_stage_still_runs_the_recalibrated_default(tmp_path, monkeypatch, capsys):
    """The default path, which Pillar-0's T* uses and which must keep working.

    The fixture's published statistics are replaced by ones measured on the very data the
    stage will recalibrate against, so recalibration is a near no-op: G1 runs, G0 reports a
    ratio of ~1 and does not fire. That isolates "the recalibrated branch executes" from
    "recalibration happens to be safe on this fixture".
    """
    import json
    import sys
    import types

    from torch.utils.data import Dataset

    from rsqr.ptq import collect_bn_stats as _collect, fold_batchnorm as _fold
    from rsqr_eval import fold_bn

    x = _data(n=12)

    def build():
        m = _model()
        for n, (mean, var) in _collect(m, [(x,)]).items():
            bn = dict(m.named_modules())[n]
            bn.running_mean.copy_(mean)
            bn.running_var.copy_(var)
        return m

    class DS(Dataset):
        def __len__(self):
            return len(x)

        def __getitem__(self, i):
            return x[i], 0

    mod = types.ModuleType("rsqr_eval.models.smoke_bn2")
    mod.build_model = lambda checkpoint=None: build()
    mod.build_dataset = DS
    mod.sample_name = lambda ds, i: f"scan{i:03d}"
    mod.fold_batchnorm = _fold
    monkeypatch.setitem(sys.modules, "rsqr_eval.models.smoke_bn2", mod)

    out = tmp_path / "T"
    out.mkdir()
    names = [f"scan{i:03d}" for i in range(12)]
    splits.write_ptq_split({
        "source_split": "synthetic", "seed": 0, "n_dataset": 12,
        "holdout_names": names[:4], "calib_names": names[4:8],
        "dev_names": names[8:10], "train_names": names[10:]}, str(out / "ptq_split.json"))

    monkeypatch.setattr(sys, "argv", [
        "fold_bn", "--model", "smoke_bn2", "--split", str(out / "ptq_split.json"),
        "--out", str(out), "--gate-scans", "2", "--batch-size", "2", "--allow-cpu"])
    fold_bn.main()

    log = capsys.readouterr().out
    assert "G1 collecting" in log and "G0 pretrained reference" in log
    meta = json.loads((out / "T_star.json").read_text())
    assert meta["bn_stats"] == "recalibrated"
    assert meta["gate_g1_worst_ratio"] is not None
    assert meta["gate_g0_fold_spread"] > 0.5 * meta["gate_g0_base_spread"]

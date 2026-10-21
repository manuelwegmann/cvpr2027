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
    (out / "ptq_split.json").write_text(json.dumps({
        "source_split": "synthetic", "seed": 0, "n_dataset": 12,
        "holdout_names": names[:4], "calib_names": names[4:8],
        "dev_names": names[8:10], "train_names": names[10:]}))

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
    (out / "ptq_split.json").write_text(json.dumps({
        "source_split": "synthetic", "seed": 0, "n_dataset": 12,
        "holdout_names": names[:4], "calib_names": names[4:8],
        "dev_names": names[8:10], "train_names": names[10:]}))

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

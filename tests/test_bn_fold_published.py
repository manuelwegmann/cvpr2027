"""Folding BatchNorm statistics into the convolutions (`rsqr.ptq.fold_batchnorm`) and the
feature-spread statistic (`rsqr_eval.extract._spread`).

Folding the published statistics must be exact algebra. Folding statistics far from the
published ones can collapse the representation while the fold itself is still exact, and
only a comparison of feature spread against the unfolded model shows it.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from rsqr.ptq import fold_batchnorm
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
    # per-batch average.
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


def test_an_exact_fold_can_still_collapse_the_features():
    """Folding statistics whose variance is far above the checkpoint's shrinks every
    activation until the folded biases dominate and the output stops depending on the
    input. Against the same statistics unfolded the fold is exact; only the spread against
    the published model shows the collapse.
    """
    m, x = _model(), _data()
    with torch.no_grad():
        base = m(x).double().numpy()

    stats = {n: (bn.running_mean.clone(), bn.running_var * 400.0)
             for n, bn in (("bn1", m.bn1), ("bn2", m.bn2), ("bn3", m.bn3))}
    for n, bn in (("bn1", m.bn1), ("bn2", m.bn2), ("bn3", m.bn3)):
        bn.running_mean.copy_(stats[n][0])
        bn.running_var.copy_(stats[n][1])
    with torch.no_grad():                      # reference: unfolded, same statistics
        ref = m(x).double().numpy()

    assert fold_batchnorm(m, stats=stats) == 3
    with torch.no_grad():
        got = m(x).double().numpy()

    rel = float(np.abs(got - ref).max() / np.abs(ref).max())
    assert rel < 1e-5, rel                     # the fold is exact
    assert _spread(got) < 0.2 * _spread(base)  # but the representation is gone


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


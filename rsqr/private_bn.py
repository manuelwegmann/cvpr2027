"""Private BatchNorm: one set of BN running statistics per bit-width cell (switchable BN,
as in SP-Nets, Guerra et al. 2020, and Any-Precision DNNs, Yu et al. 2021).

    PrivateBN          a BN with one set of running statistics per cell (w, a)
    add_private_bn     swap every torch BN in a model for a PrivateBN, in place
    Cell.now           the cell of the quantized pass running now; None = full precision

`rsqr.fit(..., bn="private")` adds these to the student, and the quantized contexts of
`rsqr.fit` and `rsqr.quantized` set `Cell.now`. A model without BatchNorm is unaffected.
"""

import re

import torch.nn as nn
import torch.nn.functional as F

from . import dist as _dist


class Cell:
    """The (w, a) of the quantized pass running now; None outside one (FP passes)."""
    now = None


def _key(cell):
    return f"w{cell[0]}a{cell[1]}"


_STAT_KEY = re.compile(r"\.mean_w(\d+)a(\d+)$")


class PrivateBN(nn.Module):
    """A BatchNorm with one set of running statistics per cell (switchable BN).

    - FP pass (Cell.now is None): the published statistics, never updated.
    - Quantized pass, train mode: normalise with the batch's statistics (gradients flow
      through them) and update this cell's running statistics with the BN's momentum.
    - Quantized pass, eval mode: this cell's running statistics.

    Not a torch BatchNorm subclass on purpose: rsqr.fit puts every torch BN in eval mode
    each step; this one follows the student's train/eval mode like an ordinary BN.
    gamma and beta are the published ones, shared by all cells and frozen."""

    def __init__(self, bn: nn.modules.batchnorm._BatchNorm, cells):
        super().__init__()
        if bn.running_mean is None or bn.running_var is None:
            raise ValueError("private BN needs a BatchNorm with running statistics "
                             "(track_running_stats=True)")
        self.eps = bn.eps
        self.momentum = 0.1 if bn.momentum is None else bn.momentum
        if bn.affine:
            self.weight = nn.Parameter(bn.weight.detach().clone(), requires_grad=False)
            self.bias = nn.Parameter(bn.bias.detach().clone(), requires_grad=False)
        else:
            self.weight = self.bias = None
        self.register_buffer("running_mean", bn.running_mean.detach().clone())
        self.register_buffer("running_var", bn.running_var.detach().clone())
        self.cells = [tuple(c) for c in cells]
        for c in self.cells:
            self.register_buffer(f"mean_{_key(c)}", bn.running_mean.detach().clone())
            self.register_buffer(f"var_{_key(c)}", bn.running_var.detach().clone())

    def stats(self, cell):
        return getattr(self, f"mean_{_key(cell)}"), getattr(self, f"var_{_key(cell)}")

    def forward(self, x):
        c = Cell.now
        if c is None:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight,
                                self.bias, False, 0.0, self.eps)
        if tuple(c) not in self.cells:
            raise RuntimeError(f"[private_bn] no private BN statistics for cell {c}")
        mean, var = self.stats(c)
        if self.training and _dist.enabled():
            # Several GPUs computing one batch (METHOD §3): the batch's statistics are those
            # of the whole batch across the ranks, and the cell's running statistics get
            # one update per step, as with the whole batch on one GPU.
            return _dist.sync_batch_norm(x, self.weight, self.bias, mean, var, self.eps,
                                         self.momentum)
        return F.batch_norm(x, mean, var, self.weight, self.bias, self.training,
                            self.momentum, self.eps)


def add_private_bn(model: nn.Module, cells) -> int:
    """Replace every torch BN in `model` by a PrivateBN over `cells`; returns how many."""
    n = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                new = PrivateBN(child, cells)
                new.train(child.training)                     # keep the model's mode
                setattr(mod, name, new)                       # same key: order unchanged
                n += 1
    return n


def cells_in(state_dict) -> list:
    """The cells a saved student holds private statistics for (from its buffer names),
    sorted; [] for a student without private BN."""
    found = {(int(m.group(1)), int(m.group(2)))
             for k in state_dict if (m := _STAT_KEY.search(k))}
    return sorted(found)

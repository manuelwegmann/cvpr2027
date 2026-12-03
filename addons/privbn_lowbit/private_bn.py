"""Private BatchNorm: one set of BN running statistics per bit-width cell (switchable BN,
as in SP-Nets, Guerra et al. 2020, and Any-Precision DNNs, Yu et al. 2021).

    PrivateBN          a BN with one set of running statistics per cell (w, a)
    add_private_bn     swap every torch BN in a model for a PrivateBN, in place
    Cell.now           the cell of the quantized pass running now; None = full precision
    stage_of, STAGES   which Merlin stage a module name belongs to
    no_block_checkpoint, quiet, merlin_paths   Merlin process-level helpers
"""

import torch.nn as nn
import torch.nn.functional as F

STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


def quiet():
    """Silence the MONAI messages every data-loader worker repeats (inherited by forks)."""
    import logging
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning,
                            message=r"monai\.transforms\.spatial\.dictionary Orientationd")
    warnings.filterwarnings("ignore", category=UserWarning, message=r"NvImgCodecPydicomReader")
    logging.getLogger("monai.data.nvimgcodec_pydicom_plugin").setLevel(logging.ERROR)


def no_block_checkpoint():
    """merlin-vlm checkpoints every residual block whenever its input requires grad. The
    recompute then runs after fit has left the quantized context, i.e. in FP. Off."""
    import types
    from bbc.models import _merlin_i3res as M
    M.checkpoint = types.SimpleNamespace(checkpoint=lambda fn, *a, **_k: fn(*a))


def merlin_paths():
    """Merlin scan name -> volume path, from the scan index."""
    from rsqr_eval.data import merlin_index
    idx = merlin_index.build()
    return dict(zip(idx.names, (s[0] for s in idx.samples)))


class Cell:
    """The (w, a) of the quantized pass running now; None outside one (FP passes)."""
    now = None


def _key(cell):
    return f"w{cell[0]}a{cell[1]}"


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
        self.eps = bn.eps
        self.momentum = 0.1 if bn.momentum is None else bn.momentum
        self.weight = nn.Parameter(bn.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(bn.bias.detach().clone(), requires_grad=False)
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
        return F.batch_norm(x, mean, var, self.weight, self.bias, self.training,
                            self.momentum, self.eps)


def add_private_bn(model: nn.Module, cells) -> int:
    """Replace every torch BN in `model` by a PrivateBN over `cells`; returns how many."""
    n = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            # Any torch BN: Merlin's are BatchNorm2d with the 3-D input check swapped in.
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                new = PrivateBN(child, cells)
                new.train(child.training)                     # keep the model's mode
                setattr(mod, name, new)                       # same key: order unchanged
                n += 1
    return n


def stage_of(name: str) -> str:
    for s in STAGES[1:]:
        if f".{s}." in f".{name}":
            return s
    return "stem"

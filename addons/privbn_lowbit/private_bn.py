"""Private BatchNorm for the add-on: the package's PrivateBN (one set of BN running
statistics per bit-width cell, rsqr.private_bn) plus the Merlin helpers.

    PrivateBN          a BN with one set of running statistics per cell (w, a)
    add_private_bn     swap every torch BN in a model for a PrivateBN, in place
    Cell.now           the cell of the quantized pass running now; None = full precision
    stage_of, STAGES   which Merlin stage a module name belongs to
    no_block_checkpoint, quiet, merlin_paths   Merlin process-level helpers
"""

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


# PrivateBN, add_private_bn and Cell live in the rsqr package (rsqr.fit(bn="private")).
# Re-exported here so there is one Cell for rsqr.fit's quantized contexts and this add-on.
from rsqr.private_bn import Cell, PrivateBN, _key, add_private_bn  # noqa: E402,F401


def stage_of(name: str) -> str:
    for s in STAGES[1:]:
        if f".{s}." in f".{name}":
            return s
    return "stem"

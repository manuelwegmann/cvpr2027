"""stl10 + resnet18: thin adapter over rsqr_eval.models._vision.

See that module for why the ViT comes from timm rather than torchvision, and for the
naming/label conventions. Everything dataset- or architecture-specific lives there so the
four adapters stay interchangeable.
"""

from rsqr_eval.models import _vision

DATASET = "stl10"
ARCH = "resnet18"
FEAT_DIM = _vision.feature_dim(ARCH)
IMAGE_SIZE = (_vision.IMG_SIZE, _vision.IMG_SIZE)
IN_CHANS = 3

# The stem sees the input image itself, so quantizing its input activation at 4 bits would
# reduce the picture to 16 grey levels before the model runs -- data degradation, not model
# quantization. Same reasoning as Pillar-0's conv_down.0. The classifier head is already
# removed, so there is no last layer to exempt.
HIGH_PRECISION_LAYERS = ("net.conv1",) if ARCH == "resnet18" else ("net.patch_embed.proj",)
HIGH_PRECISION_BITS = 8


def build_model(checkpoint=None):
    import torch
    m = _vision.build_backbone(ARCH)
    if checkpoint is not None:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = blob["student"] if isinstance(blob, dict) and "student" in blob else blob
        import torch.nn as nn
        bn_t = nn.modules.batchnorm._BatchNorm
        if (any(isinstance(x, bn_t) for x in m.modules())
                and not any(k.endswith("running_mean") for k in state)):
            fold_batchnorm(m)
        m.load_state_dict(state)
    return m


def build_dataset():
    return _vision.build_dataset(DATASET)


def sample_name(dataset, i):
    return _vision.sample_name(DATASET, dataset, i)


def build_labels(names):
    return _vision.build_labels(DATASET, names)


def write_split(path):
    return _vision.write_split(DATASET, path)


def fold_batchnorm(model, stats=None):
    from rsqr_eval.models.pillar0 import fold_batchnorm as _fold
    return _fold(model, stats)

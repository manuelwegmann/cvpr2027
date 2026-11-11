"""Merlin (Blankemeier et al., Nature 2026): the image tower of the released CLIP checkpoint.

Weights: hf stanfordmimi/Merlin @ 66dd075, file
`i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt` (the one
`Merlin(ImageEmbedding=True)` loads). Only `encode_image.i3_resnet.*` is used; the text
tower is never built.

Features: the 2048-d global average pool after the last ResNet stage, i.e. exactly what
`Merlin(ImageEmbedding=True)` returns (before the phenotype classifier and the 512-d
contrastive head).

Preprocessing: merlin-vlm 0.0.7 `merlin/data/monai_transforms.py`, transcribed transform
for transform (RAS, 1.5 x 1.5 x 3 mm bilinear, HU [-1000, 1000] -> [0, 1] clipped, pad and
centre-crop to 224 x 224 x 160). The model reads the last axis (160, superior-inferior) as
its "time" axis, as in the original forward.

Merlin was trained on Merlin's train split (validation split for selection), which is why
the comparison only ever uses the official test split (README).
"""

import copy

import torch
import torch.nn as nn

from rsqr_eval.data import paths

from bbc.models import Backbone

CKPT = (paths.root() / "checkpoints" / "Merlin"
        / "i3_resnet_clinical_longformer_best_clip_04-02-2024_23-21-36_epoch_99.pt")
FEAT_DIM = 2048
ROI = (224, 224, 160)
_PREFIX = "encode_image.i3_resnet."

_TRANSFORMS = None


def _transforms():
    global _TRANSFORMS
    if _TRANSFORMS is None:
        from monai.transforms import (CenterSpatialCropd, Compose, EnsureChannelFirstd,
                                      LoadImaged, Orientationd, ScaleIntensityRanged,
                                      Spacingd, SpatialPadd, ToTensord)
        # Verbatim from merlin-vlm 0.0.7 merlin/data/monai_transforms.py (ImageTransforms).
        _TRANSFORMS = Compose([
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            Orientationd(keys=["image"], axcodes="RAS"),
            Spacingd(keys=["image"], pixdim=(1.5, 1.5, 3), mode=("bilinear")),
            ScaleIntensityRanged(keys=["image"], a_min=-1000, a_max=1000, b_min=0.0,
                                 b_max=1.0, clip=True),
            SpatialPadd(keys=["image"], spatial_size=list(ROI)),
            CenterSpatialCropd(roi_size=list(ROI), keys=["image"]),
            ToTensord(keys=["image"]),
        ])
    return _TRANSFORMS


def preprocess(path: str) -> torch.Tensor:
    """One NIfTI path -> [1, 224, 224, 160] float32 in [0, 1]."""
    from rsqr_eval._io import with_retry
    out = with_retry(lambda: _transforms()({"image": str(path)}), path)["image"]
    t = out.as_tensor() if hasattr(out, "as_tensor") else torch.as_tensor(out)
    t = t.float().contiguous()
    assert tuple(t.shape) == (1, *ROI), tuple(t.shape)
    return t


class MerlinImageEncoder(nn.Module):
    """`I3ResNet.forward` with `ImageEmbedding=True`, minus the gradient checkpointing
    (inference only) and with a plain [B, 2048] output instead of [1, B, 2048]."""

    def __init__(self, i3):
        super().__init__()
        self.i3 = i3

    def forward(self, x):
        m = self.i3
        x = x.permute(0, 1, 4, 2, 3)
        x = torch.cat((x, x, x), dim=1)
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        x = m.layer4(m.layer3(m.layer2(m.layer1(x))))
        return m.avgpool(x).flatten(1)


def architecture():
    """The I3ResNet exactly as merlin-vlm's ImageEncoder builds it, with untrained 2-D
    weights (torchvision's resnet152(weights=None) instead of its ImageNet download)."""
    import torchvision
    from bbc.models._merlin_i3res import I3ResNet
    return I3ResNet(copy.deepcopy(torchvision.models.resnet152(weights=None)),
                    class_nb=1692, conv_class=True, ImageEmbedding=True)


def build() -> nn.Module:
    i3 = architecture()
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)
    sub = {k[len(_PREFIX):]: v for k, v in sd.items() if k.startswith(_PREFIX)}
    i3.load_state_dict(sub, strict=True)
    return MerlinImageEncoder(i3).float().eval()


SPEC = Backbone(
    name="merlin",
    feat_dim=FEAT_DIM,
    build=build,
    preprocess=preprocess,
    checkpoint=str(CKPT),
    source="hf stanfordmimi/Merlin @ 66dd07585de79e4d8d70d67806da88f3ccaa5a0c",
    features="I3ResNet-152 global average pool (2048-d), = Merlin(ImageEmbedding=True)",
    preprocessing="merlin-vlm 0.0.7 MONAI ImageTransforms: RAS, 1.5x1.5x3 mm, "
                  "HU[-1000,1000]->[0,1], pad/crop 224x224x160",
)

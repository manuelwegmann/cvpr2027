"""Shared factory for image-classification backbones (STL-10 / CIFAR-10).

The CT adapters each carry their own model-specific quirks; these do not, so the four
concrete adapters (`{stl10,cifar10}_{resnet18,vit_b16}`) are ten lines each over this file.
Adding a dataset means adding a `_DATASETS` entry, not a new pipeline.

Two decisions here are not free choices and are recorded rather than buried.

**ViT comes from timm, not torchvision.** qit used `torchvision.models.vit_b_16`, whose
`nn.MultiheadAttention` stores the QKV projection as a raw `in_proj_weight` Parameter rather
than an `nn.Linear`. Measured: that hides **21.23M of 85.80M parameters (25% of the model)**
from `rsqr.ptq`, which patches module types. Worse, torchvision's MHA does not route through
`F.scaled_dot_product_attention` at all -- 0 calls in a forward -- so the attention
quantization added for Pillar-0 would not reach it either, and *none* of the attention
arithmetic would be quantized. timm's `vit_base_patch16_224` uses `qkv = nn.Linear(768, 2304)`
and issues 12 SDPA calls, giving **99.8% parameter coverage and every matmul quantized**.
The cost is that the teacher's weights differ from qit's, so absolute accuracy is not
directly comparable to the published +0.406; that number was in any case measured with a
quarter of the model unquantized, since qit's own quantizer patched only Linear/Conv2d/Conv3d.

**The transform matches qit exactly** (`Resize(224)` + ImageNet normalization) so the teacher
sees the same inputs it did there, and STL-10's 96x96 / CIFAR-10's 32x32 both upsample to the
224 the ImageNet backbones expect.

Names are `"{split}_{index:05d}"`, which is what the split file and the label table are keyed
by. `build_dataset()` concatenates the labelled splits in a fixed order so an index maps to a
stable name regardless of which split it came from.
"""

from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset
from torchvision import datasets, transforms

DATA_DIR = "/home/nlr950/Dir/qit/data"
IMG_SIZE = 224

# Identical to qit's `_TRANSFORM`, so the teacher sees what it saw there.
TRANSFORM = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# split order is fixed: `test` first so holdout names sort ahead of fit names, and so a
# reader of split.json can see at a glance which pool a name belongs to.
_DATASETS = {
    "stl10": {
        "root": f"{DATA_DIR}/stl10",
        "splits": ["test", "train"],          # 8000 probe / 5000 fit
        "classes": ["airplane", "bird", "car", "cat", "deer",
                    "dog", "horse", "monkey", "ship", "truck"],
        "ctor": lambda root, sp: datasets.STL10(root, split=sp, download=False,
                                                transform=TRANSFORM),
    },
    "cifar10": {
        "root": f"{DATA_DIR}/cifar10",
        "splits": ["test", "train"],          # 10000 probe / 50000 fit
        "classes": ["airplane", "automobile", "bird", "cat", "deer",
                    "dog", "frog", "horse", "ship", "truck"],
        "ctor": lambda root, sp: datasets.CIFAR10(root, train=(sp == "train"),
                                                  download=False, transform=TRANSFORM),
    },
}


class _Features(nn.Module):
    """Wraps a classifier so `model(x)` returns its penultimate `[B, D]` features.

    The head is removed rather than ignored, because `quantized_forward` patches every
    Linear it can reach and a live classifier head would be quantized as if it were part of
    the representation -- which it is not, since the probe is fitted afterwards on FP.
    """

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_backbone(arch: str) -> nn.Module:
    if arch == "resnet18":
        from torchvision import models
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        return _Features(m)
    if arch == "vit_b16":
        return _Features(assert_fused_attention(_timm_vit_with_torchvision_weights()))
    raise ValueError(f"unknown arch {arch!r}")


def assert_fused_attention(model: nn.Module) -> nn.Module:
    """Every timm attention block must call `F.scaled_dot_product_attention` (METHOD B1b).

    timm decides once, at build time, from `use_fused_attn()`: with `TIMM_FUSED_ATTN=0` or
    in export mode a block computes `q @ kᵀ -> softmax -> @ v` by hand instead, which
    `rsqr.ptq` cannot patch. The coverage guard would refuse that at the first quantized
    forward; this says why at build time.
    """
    off = [n for n, m in model.named_modules()
           if hasattr(m, "fused_attn") and not m.fused_attn]
    if off:
        raise RuntimeError(f"{len(off)} attention block(s) built without fused attention "
                           f"(e.g. {off[0]!r}): their matmuls would bypass the quantizer. "
                           f"Unset TIMM_FUSED_ATTN / leave export mode.")
    return model


def _timm_vit_with_torchvision_weights() -> nn.Module:
    """timm's ViT-B/16 module structure carrying torchvision's IMAGENET1K_V1 weights.

    The two are the *same architecture* -- 12 blocks, 768 dim, 12 heads, MLP ratio 4, class
    token, learned position embeddings, pre-norm, GELU, qkv bias, 86.57M parameters -- and
    torchvision's `in_proj_weight [2304, 768]` is exactly timm's `qkv.weight`, one linear
    producing concatenated Q, K and V. Only the packaging differs, and the packaging is what
    `rsqr.ptq` sees: a bare Parameter is invisible to a module-type quantizer, an nn.Linear
    is not.

    Taking timm's own pretrained tag would have changed the experiment, not just the
    plumbing. Its default is `augreg2_in21k_ft_in1k` -- ImageNet-21k pretraining fine-tuned
    to 1k, ~85% top-1 against torchvision's 81.07% -- and it expects 0.5/0.5 input
    normalization rather than ImageNet statistics, so reusing qit's transform with it would
    have fed the model out-of-distribution inputs. That is the Pillar-0 preprocessing trap,
    which manufactures apparent quantization headroom.

    Remapping instead keeps qit's exact teacher. Verified: 0 missing / 0 unexpected keys,
    logit max abs diff 5.4e-06, cosine 1.00000000, 100% argmax agreement with the
    torchvision model. The gate below re-checks it at build time rather than trusting this
    comment.
    """
    import timm
    from torchvision import models
    tv = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1).eval()
    tm = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=1000)
    s, d = tv.state_dict(), {}
    d["cls_token"] = s["class_token"]
    d["pos_embed"] = s["encoder.pos_embedding"]
    d["patch_embed.proj.weight"] = s["conv_proj.weight"]
    d["patch_embed.proj.bias"] = s["conv_proj.bias"]
    d["norm.weight"] = s["encoder.ln.weight"]
    d["norm.bias"] = s["encoder.ln.bias"]
    d["head.weight"] = s["heads.head.weight"]
    d["head.bias"] = s["heads.head.bias"]
    for i in range(len(tm.blocks)):
        p, q = f"encoder.layers.encoder_layer_{i}", f"blocks.{i}"
        for a, b in (("ln_1", "norm1"), ("ln_2", "norm2")):
            d[f"{q}.{b}.weight"] = s[f"{p}.{a}.weight"]
            d[f"{q}.{b}.bias"] = s[f"{p}.{a}.bias"]
        d[f"{q}.attn.qkv.weight"] = s[f"{p}.self_attention.in_proj_weight"]
        d[f"{q}.attn.qkv.bias"] = s[f"{p}.self_attention.in_proj_bias"]
        d[f"{q}.attn.proj.weight"] = s[f"{p}.self_attention.out_proj.weight"]
        d[f"{q}.attn.proj.bias"] = s[f"{p}.self_attention.out_proj.bias"]
        d[f"{q}.mlp.fc1.weight"] = s[f"{p}.mlp.0.weight"]
        d[f"{q}.mlp.fc1.bias"] = s[f"{p}.mlp.0.bias"]
        d[f"{q}.mlp.fc2.weight"] = s[f"{p}.mlp.3.weight"]
        d[f"{q}.mlp.fc2.bias"] = s[f"{p}.mlp.3.bias"]
    missing, unexpected = tm.load_state_dict(d, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"ViT remap incomplete: missing={missing} unexpected={unexpected}")

    # Equivalence gate. A silently wrong remap would look like a slightly different model,
    # which is exactly the failure mode this whole re-run exists to eliminate.
    with torch.no_grad():
        x = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
        cos = float(nn.functional.cosine_similarity(tv(x), tm.eval()(x), dim=-1).mean())
    if 1 - cos > 1e-6:
        raise RuntimeError(f"ViT remap failed its equivalence gate: cosine {cos:.8f}")

    tm.reset_classifier(0)          # drop the head; features come out of the pooled token
    return tm


def feature_dim(arch: str) -> int:
    return {"resnet18": 512, "vit_b16": 768}[arch]


def build_dataset(dataset: str):
    return ConcatDataset(_splits(dataset))


# Constructing a torchvision split reads the whole array from disk, and `extract` asks for
# `sample_name` once per sample -- so an uncached lookup is O(N) dataset loads and hangs.
_CACHE: dict = {}


def _splits(dataset: str):
    if dataset not in _CACHE:
        spec = _DATASETS[dataset]
        _CACHE[dataset] = [spec["ctor"](spec["root"], sp) for sp in spec["splits"]]
    return _CACHE[dataset]


def _index_names(dataset: str) -> List[str]:
    key = f"names::{dataset}"
    if key not in _CACHE:
        spec = _DATASETS[dataset]
        names = []
        for sp, d in zip(spec["splits"], _splits(dataset)):
            names += [f"{sp}_{i:05d}" for i in range(len(d))]
        _CACHE[key] = names
    return _CACHE[key]


def sample_name(dataset: str, ds, i: int) -> str:
    return _index_names(dataset)[i]


def build_labels(dataset: str, names: List[str]) -> Tuple["object", List[str]]:
    """One-vs-rest label matrix over the 10 classes, aligned to `names`.

    Ten classes become ten binary "conditions", which lets the existing per-condition
    machinery -- nested-CV probes, shared folds, paired scan-level bootstrap -- run
    unchanged. There is no missing-label state here, so nothing is ever -1; every entry is
    a real 1 or 0, unlike the CT tables where -1 marks "not mentioned in the report".
    """
    import numpy as np
    spec = _DATASETS[dataset]
    y = np.array(_targets(dataset))
    order = {n: i for i, n in enumerate(_index_names(dataset))}
    idx = np.array([order[n] for n in names])
    y = y[idx]
    lab = np.zeros((len(names), len(spec["classes"])), dtype=np.int8)
    lab[np.arange(len(names)), y] = 1
    return lab, list(spec["classes"])


def _targets(dataset: str) -> List[int]:
    """Targets without decoding images -- torchvision exposes them as an attribute."""
    out = []
    for d in _splits(dataset):
        t = d.labels if hasattr(d, "labels") else d.targets
        out += [int(v) for v in t]
    return out


def write_split(dataset: str, path: str) -> dict:
    """Base split.json: the `test` split is the probe holdout, `train` is the fit pool.

    Written by name, never by index, for the same reason the CT splits are: a dataset that
    ever discovered a different number of samples would otherwise shift the partition
    silently.
    """
    import json
    spec = _DATASETS[dataset]
    names = _index_names(dataset)
    holdout = [n for n in names if n.startswith("test_")]
    fit = [n for n in names if n.startswith("train_")]
    blob = {"dataset": dataset, "n_dataset": len(names),
            "holdout_names": holdout, "fit_names": fit}
    with open(path, "w") as fh:
        json.dump(blob, fh)
    return blob

"""Pillar-0 AbdomenCT vision tower (YalaLab/Pillar0-AbdomenCT).

Atlas vision encoder aligned to Qwen3-Embedding-8B by asymmetric contrastive pretraining.
Same shape of problem as CT-CLIP: take the image tower, never instantiate the text side.

Verified against the downloaded checkpoint:

- `model.visual` is 79.4M of the 93.1M parameters, and **99.7% of those sit in layers
  rsqr.ptq can quantize** (252 Linear + 9 Conv3d). Attention is built from ordinary Linear
  layers rather than a fused flash kernel, so quantization coverage is near-complete — the
  concern that motivated checking this does not apply here.
- The text tower is a `CacheTextEncoder`: a small MLP over *precomputed* embeddings. The 8B
  Qwen model is never constructed or downloaded.
- `deepcopy` works, which `rsqr.fit` requires (frozen teacher + trainable student).
- Input is fixed at **384^3 with 11 channels** and the output is **[B, 1152]**, l2-normed.
  96^3 and 192^3 both fail, so the size is not negotiable.

The 11 channels are HU windows of one volume ("multiwindow" in the checkpoint name), so the
disk read is a single scan; the channels are derived in preprocessing.

Two integration details that are not obvious from the model card:

1. **The vision tower takes a dict**, `{"abdomen_ct": tensor}`, because the backbone is
   multimodal and selects its patch embedding by key. `RSQR` feeds a bare tensor, so the
   wrapper below adapts it — the same job `CTCLIPImageTower` does for CT-CLIP.
2. **The published `config.json` targets transformers 4.53** and fails under 5.x inside
   `AutoModel.from_pretrained` (`all_tied_weights_keys` no longer exists). The model is
   therefore constructed directly and the weights loaded by hand, which also avoids pinning
   the whole project to an old transformers. Checkpoint keys carry a `model.` prefix the
   inner module does not expect; stripping it loads 0-missing / 0-unexpected.
"""

import glob
import importlib
import json
import os
import sys

import torch
import torch.nn as nn

REPO = os.environ.get("PILLAR0_DIR",
                      "/home/nlr950/Dir/rsqr/checkpoints/Pillar0-AbdomenCT")
MODALITY = "abdomen_ct"
IMAGE_SIZE = (384, 384, 384)
IN_CHANS = 11
FEAT_DIM = 1152

# Reuse the CT-CLIP scan list so both backbones see the same scans under the same names;
# only the preprocessing differs.
from rsqr_eval.models import ctclip as _ctclip   # noqa: E402


def _remote_modules():
    """Import the checkpoint's own modeling code.

    transformers materializes `trust_remote_code` modules as a package under
    ~/.cache/huggingface/modules; importing from there keeps the relative imports inside
    those files working, which they do not if the checkpoint directory is imported directly.
    """
    sys.path.insert(0, os.path.expanduser("~/.cache/huggingface/modules"))
    hits = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/modules/transformers_modules/*/*/modeling_clip_mmatlas.py"))
    if not hits:
        # Nothing cached yet: let transformers fetch and materialize it, then retry.
        from transformers import AutoConfig
        AutoConfig.from_pretrained(REPO, trust_remote_code=True)
        hits = glob.glob(os.path.expanduser(
            "~/.cache/huggingface/modules/transformers_modules/*/*/modeling_clip_mmatlas.py"))
    pkg = hits[0].split("transformers_modules/")[1].rsplit("/", 1)[0].replace("/", ".")
    return (importlib.import_module(f"transformers_modules.{pkg}.modeling_clip_mmatlas"),
            importlib.import_module(f"transformers_modules.{pkg}.config_clip_mmatlas"))


class Pillar0ImageTower(nn.Module):
    """Volume in, [B, 1152] l2-normed embedding out.

    Holds only the vision tower, so `quantized_forward` reaches exactly the layers the
    experiment is about and nothing else.
    """

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # (B, 11, 384, 384, 384) -> the backbone picks its patch embed by modality key.
        feats = self.visual({MODALITY: image})
        return torch.nn.functional.normalize(feats, dim=-1)


def assert_sdpa_path() -> None:
    """Pillar-0's attention must take its `F.scaled_dot_product_attention` call (B1b).

    `multimodal_msa.py` (both copies) calls it only when `mask is None` and at least one of
    the four `torch.backends.cuda.*_sdp_enabled()` flags is on; otherwise it computes
    `q @ kᵀ -> softmax -> @ v` by hand, which `rsqr.ptq` cannot patch. A mask sends it
    down that path too; the coverage guard refuses the hand-written path at the first
    quantized forward, whichever way it is reached. This catches the flags at build time.
    """
    b = torch.backends.cuda
    if not (b.flash_sdp_enabled() or b.cudnn_sdp_enabled() or b.mem_efficient_sdp_enabled()
            or b.math_sdp_enabled()):
        raise RuntimeError("every torch SDP backend is disabled, so Pillar-0's attention "
                           "would take its hand-written path, which bypasses the quantizer")


def build_model(checkpoint=None) -> nn.Module:
    assert_sdpa_path()
    modeling, config_mod = _remote_modules()

    blob = json.load(open(os.path.join(REPO, "config.json")))
    cfg = config_mod.CLIPMultimodalAtlasConfig()
    cfg.embed_dim = blob["embed_dim"]
    cfg.vision_cfg = blob["vision_cfg"]
    cfg.text_cfg = blob["text_cfg"]
    cfg.model_kwargs = blob.get("model_kwargs", {})

    full = modeling.CLIPMultimodalAtlas(cfg)
    from safetensors.torch import load_file
    sd = load_file(os.path.join(REPO, "model.safetensors"))
    missing, unexpected = full.model.load_state_dict(
        {k[len("model."):] if k.startswith("model.") else k: v for k, v in sd.items()},
        strict=False)
    real_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if real_missing:
        raise RuntimeError(f"Pillar-0 weights missing {len(real_missing)} tensors, "
                           f"e.g. {real_missing[:3]}")

    model = Pillar0ImageTower(full.model.visual)

    if checkpoint is not None:
        blob_ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = blob_ck["student"] if isinstance(blob_ck, dict) and "student" in blob_ck \
            else blob_ck
        # A BatchNorm-folded checkpoint carries no BatchNorm buffers and its convs all have
        # a bias, so the freshly built model has to be folded before the keys line up.
        # Detected from the state dict rather than passed as a flag, because student
        # checkpoints are written by `rsqr.fit`, which knows nothing about folding.
        bn_t = nn.modules.batchnorm._BatchNorm
        if (any(isinstance(m, bn_t) for m in model.modules())
                and not any(k.endswith("running_mean") for k in state)):
            fold_batchnorm(model)
        model.load_state_dict(state)
    return model


# ── preprocessing ──────────────────────────────────────────────────────────
#
# RECONSTRUCTED, NOT OFFICIAL. Pillar-0's real preprocessing lives in
# `rad-vision-engine/configs/ct_abdomen.yaml`, and that repository is not published:
# github.com/{YalaLab,yalalab}/rad-vision-engine both 404 while pillar-pretrain resolves,
# and it is absent from PyPI. The paper (arXiv:2511.17803, §A.0.2) gives the *structure* —
# "a small set of anatomically motivated window presets (e.g. lung, soft tissue,
# mediastinum, bone)", each "clipped to the specified window width and level, linearly
# rescaled to [0,1], and treated as a separate channel" — but states no numeric values, and
# neither do the checkpoint files.
#
# So these eleven are standard clinical abdomen-pelvis presets chosen to span the
# diagnostic HU range without near-duplicates. They are a guess at the model's training
# distribution, and every Pillar-0 number carries that caveat until the real config appears.
#
# The guard against a silently-wrong guess is `validate_preprocessing()` below: if the
# reconstruction is wrong the features are out of distribution, and a wrong preprocessing
# can masquerade as either a weak model or a model with lots of quantization headroom —
# the second being exactly the signal this project is hunting for. Treat the FP-probe
# check as a gate, not a footnote.
WINDOWS = [                       # (name, level, width)
    ("lung",         -600, 1500),
    ("fat",          -100,  250),
    ("soft_tissue",    40,  400),
    ("liver",          60,  150),
    ("mediastinum",    50,  350),
    ("angio",         100,  700),
    ("spine_soft",     50,  250),
    ("bone",          400, 1800),
    ("wide",            0, 2000),
    ("kidney",         40,  300),
    ("subdural_like",  75,  215),
]
assert len(WINDOWS) == IN_CHANS

TARGET_SPACING = 1.5   # mm isotropic; pillar-pretrain caches to "merlin_cache_1.5mm"


def _to_windows(vol: torch.Tensor) -> torch.Tensor:
    """[D,H,W] HU -> [11,D,H,W] in [0,1], one channel per preset."""
    out = torch.empty((len(WINDOWS), *vol.shape), dtype=torch.float32)
    for i, (_, level, width) in enumerate(WINDOWS):
        lo, hi = level - width / 2.0, level + width / 2.0
        out[i] = ((vol.clamp(lo, hi) - lo) / (hi - lo))
    return out


def _resample_and_fit(vol: torch.Tensor, spacing) -> torch.Tensor:
    """Resample to TARGET_SPACING isotropic, then centre crop/pad to IMAGE_SIZE."""
    import torch.nn.functional as F
    scale = [float(s) / TARGET_SPACING for s in spacing]
    new = [max(1, int(round(n * s))) for n, s in zip(vol.shape, scale)]
    vol = F.interpolate(vol[None, None], size=new, mode="trilinear",
                        align_corners=False)[0, 0]
    for axis, target in enumerate(IMAGE_SIZE):
        n = vol.shape[axis]
        if n > target:                                   # centre crop
            start = (n - target) // 2
            vol = vol.narrow(axis, start, target)
        elif n < target:                                 # centre pad with air
            before = (target - n) // 2
            pad = [0] * 6
            pad[(2 - axis) * 2] = before
            pad[(2 - axis) * 2 + 1] = target - n - before
            vol = F.pad(vol[None, None], pad, value=-1000.0)[0, 0]
    return vol


class _Pillar0Dataset(torch.utils.data.Dataset):
    """Merlin scans read as raw HU and preprocessed for Pillar-0.

    The scan list and names come from CT-CLIP's dataset index so both backbones see exactly
    the same scans under the same names — the shared split and label table are matched by
    name. Only the pixel pipeline differs, which is the point.
    """

    def __init__(self, index):
        self._index = index          # CTReportDatasetinfer, used only for paths/names

    @property
    def samples(self):
        """Expose the underlying scan index so naming works through the wrapper.

        `sample_name` reads `dataset.samples[i][0]`; without this the wrapper hides it and
        every split lookup fails.
        """
        return self._index.samples

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        import nibabel as nib
        from rsqr_eval._io import with_retry
        path = self._index.samples[i][0]

        # Open AND read inside the retry: nibabel loads lazily, so the voxels come off
        # disk in get_fdata, which can fail on the flaky mount just like the open.
        def read():
            img = nib.as_closest_canonical(nib.load(path))
            return img.get_fdata(dtype="float32"), img.header.get_zooms()[:3]
        data, spacing = with_retry(read, path)
        vol = torch.from_numpy(data)
        vol = _resample_and_fit(vol, spacing)
        return _to_windows(vol), 0


def build_dataset():
    return _Pillar0Dataset(_ctclip.build_dataset())


def sample_name(dataset, i: int) -> str:
    return _ctclip.sample_name(dataset, i)


# ── BatchNorm folding ──────────────────────────────────────────────────────
#
# Pillar-0 carries 8 BatchNorm3d layers, all in the abdomen patch-embed stem. At eval a
# BatchNorm is a fixed per-channel affine map, `y = a*x + b` with `a = gamma/sqrt(var+eps)`
# and `b = beta - a*mean`, and every one of the 8 sits *immediately* after a Conv3d. So the
# pair collapses into a single convolution and the BatchNorm can be deleted outright.
#
# Why this matters here rather than being an optimisation: the statistics are a *mutable
# buffer*. Recalibrating them on target data is worth +0.053 AUROC on this model (the
# pretrained values come from UCSF, the evaluation data from Merlin), but it also means a
# model can be in one of several states -- pretrained, recalibrated-at-FP, recalibrated-
# under-quantization -- and applying different states to teacher and student silently
# compared two different models. Folding removes the state: afterwards there are only
# weights. Train and eval cannot drift apart because there is nothing left to drift.
#
# Folding is numerically free for this quantizer, which is why it costs nothing to adopt.
# It scales output channel c of W by a_c; symmetric *per-output-channel* weight
# quantization derives a separate scale per channel, so that factor is absorbed exactly
# into the channel's quant scale and the rounding pattern is untouched (measured: 8e-08
# relative, i.e. float noise). A single scale shared across channels could not absorb it
# -- 1.4e-01 -- so the exactness rests on the weight scale being per output channel.

# Folding now lives in rsqr.ptq, generalised over Conv1d/2d/3d and over the naming
# conventions of both this backbone and torchvision's ResNet. Re-exported so the
# adapter contract is unchanged for callers.
from rsqr.ptq import fold_batchnorm, conv_bn_pairs as _conv_bn_pairs  # noqa: E402,F401


# ── layers held at higher precision ────────────────────────────────────────
#
# Names verified from a real forward (job 696), not guessed.
#
# `conv_down.0` is the first executed layer, so **its input activation is the input image**.
# Quantizing that at 4 bits reduces an 11-channel CT volume to 16 grey levels before the
# model sees it -- data degradation dressed up as quantization damage, and a confound that
# points the wrong way (it would inflate the teacher's apparent loss). Nearly every low-bit
# paper keeps the network input at 8 bits for this reason.
#
# `cpb_mlp` maps grid *coordinates* to positional embeddings and memoizes the result in
# `RelativePosEmb.posemb` -- but only in eval mode: `RelativePosEmb.forward` clears the memo
# whenever `self.training` is true. So at EVALUATION it executes on calibration batch 1 (FP)
# and never again, i.e. it is effectively FP and frozen; during student TRAINING it is
# recomputed every step, quantized at HIGH_PRECISION_BITS, and trained. PROTOCOL.md §6.1.
#
# The final Linear is deliberately NOT here. The "keep the last layer at 8 bits" convention
# protects the mapping from features to task outputs, and this model has no classifier --
# we cut it, and the probe is fitted afterwards on FP features. The last executed Linear is
# `atlas_models.2.blocks.7.blocks.0.mlp.fc2`, the second Linear of the final block's MLP and
# structurally identical to 35 others; exempting it would leave one block partly quantized
# for no defensible reason.
#
# Note that no layer *output* is quantized anywhere: weights and input activations are, and
# the output is computed in full precision from them. The [B, 1152] features compared
# against the FP teacher are therefore full-precision values from a quantized network.
HIGH_PRECISION_LAYERS = (
    "visual.patch_embeds.abdomen_ct.conv_down.0",   # stem: its input is the image
    "*cpb_mlp*",                                    # positional embeddings, memoized
)
HIGH_PRECISION_BITS = 8

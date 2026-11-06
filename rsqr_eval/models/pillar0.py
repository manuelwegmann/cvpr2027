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
disk read is a single scan; the channels are derived in preprocessing, which is the OFFICIAL
pipeline (rave + pillar-pretrain, METHOD A7): see the preprocessing section below.

Two integration details that are not obvious from the model card:

1. **The vision tower takes a dict**, `{"abdomen_ct": tensor}`, because the backbone is
   multimodal and selects its patch embedding by key. `RSQR` feeds a bare tensor, so the
   wrapper below adapts it.
2. **The published `config.json` targets transformers 4.53** and fails under 5.x inside
   `AutoModel.from_pretrained` (`all_tied_weights_keys` no longer exists). The model is
   therefore constructed directly and the weights loaded by hand, which also avoids pinning
   the whole project to an old transformers. Checkpoint keys carry a `model.` prefix the
   inner module does not expect; stripping it loads 0-missing / 0-unexpected.
"""

import importlib
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn

from rsqr_eval.data import merlin_index, paths   # noqa: E402

REPO = str(paths.pillar0_checkpoint())
MODALITY = "abdomen_ct"
IMAGE_SIZE = (384, 384, 384)
IN_CHANS = 11
FEAT_DIM = 1152

_REMOTE_PKG = "_pillar0_remote"


def _remote_modules():
    """Import the checkpoint's own modeling code straight from the checkpoint folder.

    The folder is registered as a package, so the relative imports inside its files work
    without transformers materializing a copy under ~/.cache (the archive did that; the
    cached copy was byte-identical to the folder's, checked 2026-11-04).
    """
    if _REMOTE_PKG not in sys.modules:
        if not os.path.exists(os.path.join(REPO, "modeling_clip_mmatlas.py")):
            raise SystemExit(f"[pillar0] no model code in {REPO} (see data/README.md)")
        pkg = types.ModuleType(_REMOTE_PKG)
        pkg.__path__ = [REPO]
        sys.modules[_REMOTE_PKG] = pkg
    # No __pycache__ in the data folder: code never writes under data/ (data/README.md).
    was, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        return (importlib.import_module(f"{_REMOTE_PKG}.modeling_clip_mmatlas"),
                importlib.import_module(f"{_REMOTE_PKG}.config_clip_mmatlas"))
    finally:
        sys.dont_write_bytecode = was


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


# ── preprocessing: OFFICIAL (rave + pillar-pretrain), METHOD A7 ─────────────
#
# Decided 2026-11-05: every Pillar-0 result uses the official pipeline. The archive's own
# reconstruction (eleven guessed clinical windows over nibabel RAS arrays, [0, 1], -1000 HU
# padding) fed the model axes and windows it was not trained on and is gone; the archive
# keeps it. This section is the archive's `pillar0_rave.py`, verified there on 2026-11-03/04
# (fold G0 passed, full r2 holdout extracted), with only the scan index changed to ours.
# Nothing is reconstructed that does not have to be: rave's own CT processor and windowing
# functions are *executed*, and the few steps that live in pillar-pretrain's trainer are
# transcribed with the source line cited.
#
# Pinned sources
#     rave            YalaLab/rave            20adeb873021c864e9410fae8898b0c8da309769 (2025-12-10)
#     pillar-pretrain YalaLab/pillar-pretrain ab06083ac0d3706017780fb3e3facd23c4fbd0cd (2025-11-20)
#     rate-evals      YalaLab/rate-evals      main @ 2026-05-19 (the code behind the paper's Merlin AUROCs)
#
# The recipe follows the training path, except for the final normalisation (see below):
#     1. `sitk.ReadImage`, array order (Z, Y, X), no reorientation   rave CTProcessor (NIfTI input)
#     2. resample to 1.5 mm isotropic, linear, outside = 0           rave CTProcessor._resample_volume
#     3. cast to int16; centre crop/pad H,W to 384 with the volume
#        minimum; slice selection 2048 = no Z crop                   rave CTProcessor._process_volume,
#                                                                    configs/ct_abdomen.yaml @ release
#     --  steps 1-3 are `CTProcessor._process_volume`, called as is, not copied ------------
#     4. the HEVC cache round trip: HU clipped to [-1024, 3071] and   vision_engine/video_exporter.py
#        stored at 10 bits (~4 HU per level). The deterministic part   _encode_volume_as_video,
#        is reproduced; the codec's own noise (x265, crf 6) is not,    utils/data_loader.py decode
#        and the 16->10->16-bit conversions are ffmpeg's, assumed to
#        be truncation then bit replication (uncertain to one level).
#     5. pad Z to 384 with -1024 (centred), centre crop if larger    trainer `load_rve_volume`
#     6. flip along Z ("to match UCSF orientation")                 trainer; rate-evals rve_dataset.py:335
#     7. the 11 windows of `rve.get_available_windows("CT")`, via
#        `rve.apply_windowing`, in that order, each in [0, 1];
#        min-max per volume                                         trainer `apply_merlin_gpu_transforms`;
#                                                                   rate-evals `batch_apply_ct_windowing`
#
# **No (x - 0.289) / 0.198 afterwards.** pillar-pretrain's config applies it, rate-evals (the
# code behind the paper's Merlin numbers) does not (`apply_normalization: false`), and the
# released weights side with rate-evals, measured rather than argued: the first BatchNorm sits
# behind a linear convolution of the input, so its published running statistics describe the
# input the model was trained on. On two scans (archive, 2026-11-03) the un-normalised windows
# put that layer's input mean 0.19-0.24 published s.d. from the stored mean (variance ratio
# 0.5-0.6); normalised, 5.3-5.7 s.d. (variance ratio 12-16), and the normalised version made
# `fold_bn` collapse T* (archive job 1022, G0 spread ratio 0.054). `python -m
# rsqr_eval.preproc_view` repeats that check; run it whenever this section changes.
#
# Why 1.5 mm and not the 1.25 in today's configs: rate-evals reads `merlin_cache_1.5mm`, the
# pretraining README writes that directory, and rave's own default was 1.5 mm at its release
# commit (cf26556, 2025-11-20); 1.25 arrived in 461292b on 2025-12-10.
#
# Where rate-evals departs from the trainer and is NOT followed: it pads Z with -1 HU instead
# of -1024 (`configs/dataset/abd_ct_merlin.yaml`). -1024 is air and is what the trainer pads
# with.
#
# rave is installed without its declared dependencies (scripts/setup_env.sh); the ones its CT
# path imports are pinned in requirements.txt. Set ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 in
# jobs: ITK sizes its thread pool from the node, not the cpuset.

RAVE_COMMIT = "20adeb873021c864e9410fae8898b0c8da309769"
PRETRAIN_COMMIT = "ab06083ac0d3706017780fb3e3facd23c4fbd0cd"

SPACING = 1.5                         # mm isotropic, see above
TARGET_SLICES = IMAGE_SIZE[0]         # 384
RELEASE_SLICE_SELECTION = 2048        # rave configs/ct_abdomen.yaml: never crops abdomen CT
HU_MIN, HU_MAX = -1024, 3071          # exporter HU map (configs/exporters/video_hevc.yaml)
Z_PAD_VALUE = -1024.0                 # pillar0_merlin_abd_ct_384.yaml medcsv_pad_value


def _rave():
    try:
        import rve
        from vision_engine.core.config import Config
        from vision_engine.processing.ct_processor import CTProcessor
        import SimpleITK as sitk
    except ImportError as exc:
        raise ImportError(
            "Pillar-0's official preprocessing needs rave and SimpleITK in the venv: "
            "scripts/setup_env.sh installs both (METHOD A7)") from exc
    return rve, Config, CTProcessor, sitk


def _processor():
    """The official CT processor, configured as rave's `configs/ct_abdomen.yaml` at release."""
    _, Config, CTProcessor, _ = _rave()
    cfg = Config(modality="CT", anatomy="abdomen", processing={
        "crop_pad": {"size": [IMAGE_SIZE[1], IMAGE_SIZE[2]]},
        "resampling": {"target_spacing": [SPACING] * 3},
        "conversion_backend": "sitk",
        "slice_selection": {"enabled": True, "slices": RELEASE_SLICE_SELECTION},
    }, exporter={"compression": "hevc"})
    # Config refuses no exporter, but the processor never touches it, and the wheel does not
    # ship rave's configs/ directory, so the yaml's `exporter_config: video_hevc` cannot be
    # named here. Step 4 below stands in for the exporter.
    return CTProcessor(cfg)


def hevc_roundtrip(vol: np.ndarray) -> np.ndarray:
    """int16 HU -> the HU the trainer reads back from rave's 10-bit cache (step 4)."""
    span = float(HU_MAX - HU_MIN)
    hu = np.clip(vol.astype(np.float32), HU_MIN, HU_MAX)
    u16 = ((hu - HU_MIN) * 65535.0 / span).astype(np.uint16)     # exporter, truncating
    v10 = u16 >> 6                                                # gray16le -> yuv420p10le
    v16 = (v10 << 6) | (v10 >> 4)                                 # decoder back to gray16le
    return (v16.astype(np.float32) / 65535.0 * span + HU_MIN).astype(np.int16)


def _z_fit(vol: torch.Tensor) -> torch.Tensor:
    """Pad (-1024, centred) or centre-crop Z to 384. Trainer `load_rve_volume`, mode 'center'."""
    n = vol.shape[0]
    if n < TARGET_SLICES:
        diff = TARGET_SLICES - n
        before = diff // 2
        vol = torch.nn.functional.pad(vol[None, None].float(),
                                      (0, 0, 0, 0, before, diff - before),
                                      mode="constant", value=Z_PAD_VALUE)[0, 0]
    elif n > TARGET_SLICES:
        start = (n - TARGET_SLICES) // 2
        vol = vol[start:start + TARGET_SLICES]
    return vol


def to_channels(vol_hu: torch.Tensor) -> torch.Tensor:
    """[384,384,384] HU (after step 5) -> [11,384,384,384], steps 6-7, via rave's functions."""
    rve = _rave()[0]
    vol = torch.flip(vol_hu.float(), dims=[0])
    windows = rve.get_available_windows("CT")
    assert len(windows) == IN_CHANS, windows
    out = torch.empty((len(windows), *vol.shape), dtype=torch.float32)
    for i, w in enumerate(windows):
        out[i] = rve.apply_windowing(vol, w, "CT")
    return out


def preprocess(path: str) -> torch.Tensor:
    """One NIfTI path -> the [11,384,384,384] tensor the model is fed."""
    sitk = _rave()[3]
    from rsqr_eval._io import with_retry

    # sitk.ReadImage reads the voxels eagerly, so one retry covers the open and the read.
    # SimpleITK reports EVERY failed read as RuntimeError (a missing file included), and
    # with_retry retries only OSError, so it is re-raised as one: without this the NFS
    # retry would never fire on this path (the archive's official adapter had that gap).
    def read():
        try:
            return sitk.ReadImage(str(path))
        except RuntimeError as exc:
            raise OSError(f"SimpleITK could not read {path}: {exc}") from exc
    img = with_retry(read, path)
    vol = _processor()._process_volume(img, np.array(img.GetSpacing()))  # steps 2-3, official
    vol = torch.from_numpy(hevc_roundtrip(vol).astype(np.float32))        # step 4
    vol = _z_fit(vol)                                                     # step 5
    assert tuple(vol.shape) == IMAGE_SIZE, tuple(vol.shape)
    return to_channels(vol)                                               # steps 6-7


class _Pillar0Dataset(torch.utils.data.Dataset):
    """Merlin scans (`rsqr_eval.data.merlin_index`) through the official preprocessing."""

    def __init__(self, index):
        self._index = index

    @property
    def samples(self):
        """The scan index's (path,) rows; `sample_name` reads `dataset.samples[i][0]`."""
        return self._index.samples

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        return preprocess(self._index.samples[i][0]), 0


def build_dataset():
    """The official preprocessing over the Merlin scan index (`rsqr_eval.data.merlin_index`)."""
    return _Pillar0Dataset(merlin_index.build())


def sample_name(dataset, i: int) -> str:
    """The scan's study id: its file name without `.nii.gz` / `.nii`."""
    return merlin_index.volume_name(os.path.basename(dataset.samples[i][0]))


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
# recomputed every step, quantized at HIGH_PRECISION_BITS, and trained. METHOD B6.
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

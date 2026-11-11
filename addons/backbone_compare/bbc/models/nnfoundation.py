"""nnFoundation (Harsy et al., arXiv 2609.26924): the released CNN and ViT encoders.

Weights (public, CC-BY-SA-4.0), each `checkpoint_final.pth` = {"network_weights": the full
MAE state dict, "nnssl_adaptation_plan", "citations"}:
    MIC-DKFZ/nnFoundationCNN @ f443c09  ResEnc-L U-Net (nnssl `get_res_enc_l`), 32-320 ch
    MIC-DKFZ/nnFoundationViT @ c691f21  PrimusX = EvaMAE encoder: 8^3 patches, 1056-d,
                                        depth 40, 16 heads, abs + 3-D rotary pos. embed.
Only the encoder is kept (the paper transfers encoders only); the MAE decoder is dropped.
The CNN is loaded strict into the full U-Net first, so every encoder key is checked.

Features (the paper says only "pooled image embeddings derived from encoder features",
pool "avg"; it does not name the layer):
    CNN  global average pool of the last encoder stage (bottleneck), 320-d
    ViT  mean over all 13,824 patch tokens after the encoder's final LayerNorm, 1056-d

Preprocessing: the paper's MERLIN protocol (Sec. 4.6, "resize" field of view, the only one
it used on MERLIN), with one stated substitute:
    1. SimpleITK read, array order (z, y, x), no reorientation       nnssl SimpleITKIO,
                                                                     transpose = identity
    2. z-score over the whole volume, no clipping                    plan: ZScoreNormalization,
                                                                     use_mask_for_norm false
    3. crop to the bounding box of the body, expanded by 4 %         paper: TotalSegmentator
       (largest connected component of HU > -500, found on a         foreground union; this
       2x-subsampled grid; margin 2 % of the extent per side)        is the cheap stand-in
    4. trilinear resize of the crop to 192^3                         paper: "resize mode"
The paper resamples to 1 mm before cropping; resizing the crop straight to 192^3 is the
same up to one extra interpolation, so that step is skipped.

timm compatibility: dynamic_network_architectures' Eva pins timm < 1.0.23 because newer
timm sizes RotaryEmbeddingCat's cached table for 2-D grids, which breaks the 3-D RoPE here.
`RopeCat3D` is timm 1.0.22's cached-table path (table = `build_rotary_pos_embed`, unchanged
between the two versions), so the project keeps its pinned timm 1.0.28. Checked against
timm 1.0.22 for the full 24^3 table and a small Eva forward (tests/ + README).
"""

import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rsqr_eval.data import paths

from bbc.models import Backbone

PATCH = (192, 192, 192)
BODY_HU = -500.0
MARGIN = 0.04              # total, split evenly over both sides of each axis
CNN_DIR = paths.root() / "checkpoints" / "nnFoundationCNN"
VIT_DIR = paths.root() / "checkpoints" / "nnFoundationViT"


# ── preprocessing (shared) ─────────────────────────────────────────────────

def body_bbox(hu: np.ndarray, threshold: float = BODY_HU, margin: float = MARGIN,
              step: int = 2):
    """Slices of the largest connected component of `hu > threshold`, expanded by `margin`
    of each axis' extent (half per side). The whole volume if nothing is above threshold."""
    from scipy import ndimage
    mask = hu[::step, ::step, ::step] > threshold
    lab, n = ndimage.label(mask)
    if n == 0:
        return tuple(slice(0, s) for s in hu.shape)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    sl = ndimage.find_objects((lab == int(sizes.argmax())).astype(np.uint8))[0]
    out = []
    for s, full in zip(sl, hu.shape):
        lo, hi = s.start * step, min(full, s.stop * step)
        pad = int(round(margin / 2 * (hi - lo)))
        out.append(slice(max(0, lo - pad), min(full, hi + pad)))
    return tuple(out)


def preprocess(path: str) -> torch.Tensor:
    """One NIfTI path -> [1, 192, 192, 192] float32."""
    import SimpleITK as sitk
    from rsqr_eval._io import with_retry

    def read():
        try:
            return sitk.ReadImage(str(path))
        except RuntimeError as exc:      # SimpleITK reports every failed read this way
            raise OSError(f"SimpleITK could not read {path}: {exc}") from exc
    hu = sitk.GetArrayFromImage(with_retry(read, path)).astype(np.float32)   # (z, y, x)
    z = (hu - hu.mean()) / max(float(hu.std()), 1e-8)
    crop = np.ascontiguousarray(z[body_bbox(hu)])
    t = torch.from_numpy(crop)[None, None]
    return F.interpolate(t, size=PATCH, mode="trilinear", align_corners=False)[0]


def _weights(d) -> dict:
    ck = torch.load(d / "checkpoint_final.pth", map_location="cpu", weights_only=True)
    return ck["network_weights"]


# ── CNN ────────────────────────────────────────────────────────────────────

class CNNEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        return self.encoder(x)[-1].mean(dim=(2, 3, 4))


def cnn_architecture():
    """nnssl `architecture_registry.get_res_enc_l(1, 1)`, the plan's "ResEncL"."""
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
    n = 6
    return ResidualEncoderUNet(
        input_channels=1, n_stages=n, features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=nn.Conv3d, kernel_sizes=[[3, 3, 3]] * n,
        strides=[[1, 1, 1]] + [[2, 2, 2]] * (n - 1), n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
        num_classes=1, n_conv_per_stage_decoder=[1, 1, 1, 1, 1], conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, deep_supervision=False)


def build_cnn() -> nn.Module:
    plan = json.load(open(CNN_DIR / "adaptation_plan.json"))["architecture_plans"]
    assert plan["arch_class_name"] == "ResEncL" and plan["arch_kwargs"] is None, plan
    net = cnn_architecture()
    net.load_state_dict(_weights(CNN_DIR), strict=True)
    return CNNEncoder(net.encoder).float().eval()


# ── ViT ────────────────────────────────────────────────────────────────────

class RopeCat3D(nn.Module):
    """timm 1.0.22 `RotaryEmbeddingCat` with `feat_shape` given: one cached table."""

    def __init__(self, dim, max_res=224, temperature=10000, in_pixels=True,
                 linear_bands=False, feat_shape=None, ref_feat_shape=None,
                 grid_offset=0., grid_indexing="ij"):
        super().__init__()
        from timm.layers.pos_embed_sincos import build_rotary_pos_embed
        assert feat_shape is not None
        emb = build_rotary_pos_embed(
            feat_shape=feat_shape, dim=dim, max_res=max_res, temperature=temperature,
            linear_bands=linear_bands, in_pixels=in_pixels, ref_feat_shape=ref_feat_shape,
            grid_offset=grid_offset, grid_indexing=grid_indexing)
        self.register_buffer("pos_embed", torch.cat(emb, -1), persistent=False)

    def get_embed(self, shape=None):
        assert shape is None
        return self.pos_embed


class ViTEncoder(nn.Module):
    """EvaMAE's encoder half (nnssl evaMAE_module): PatchEmbed -> Eva -> token mean."""

    def __init__(self, embed_dim=1056, patch=(8, 8, 8), depth=40, heads=16,
                 input_shape=PATCH, init_values=0.1, scale_attn_inner=True):
        super().__init__()
        from dynamic_network_architectures.building_blocks.eva import Eva
        from dynamic_network_architectures.building_blocks.patch_encode_decode import \
            PatchEmbed
        self.down_projection = PatchEmbed(patch, 1, embed_dim)
        # Inference: patch dropout, drop path and attention dropout off (the plan's 0.8 /
        # 0.2 / 0 are pretraining-time and inactive in eval anyway; 0 makes it explicit).
        self.eva = Eva(embed_dim=embed_dim, depth=depth, num_heads=heads,
                       ref_feat_shape=tuple(s // p for s, p in zip(input_shape, patch)),
                       num_reg_tokens=0, use_rot_pos_emb=True, use_abs_pos_emb=True,
                       mlp_ratio=4 * 2 / 3, drop_path_rate=0.0, patch_drop_rate=0.0,
                       proj_drop_rate=0.0, attn_drop_rate=0.0, rope_impl=RopeCat3D,
                       init_values=init_values, scale_attn_inner=scale_attn_inner)

    def forward(self, x):
        x = self.down_projection(x)                     # [B, C, 24, 24, 24]
        x = x.flatten(2).transpose(1, 2).contiguous()   # 'b c w h d -> b (w h d) c'
        x, _ = self.eva(x)
        return x.mean(dim=1)


def build_vit() -> nn.Module:
    kw = json.load(open(VIT_DIR / "adaptation_plan.json"))["architecture_plans"]
    assert kw["arch_class_name"] == "PrimusX", kw
    a = kw["arch_kwargs"]
    assert (a["embed_dim"], tuple(a["patch_embed_size"]), a["encoder_eva_depth"],
            a["encoder_eva_numheads"], tuple(a["input_shape"]), a["init_values"],
            a["scale_attn_inner"]) == (1056, (8, 8, 8), 40, 16, PATCH, 0.1, True), a
    net = ViTEncoder()
    w = _weights(VIT_DIR)
    enc = {k: v for k, v in w.items() if k.startswith(("down_projection.", "eva."))}
    dropped = sorted({k.split(".")[0] for k in w if k not in enc})
    assert dropped == ["decoder", "mask_token", "up_projection"], dropped
    net.load_state_dict(enc, strict=True)
    return net.float().eval()


CNN_SPEC = Backbone(
    name="nnfoundation_cnn", feat_dim=320, build=build_cnn, preprocess=preprocess,
    checkpoint=str(CNN_DIR / "checkpoint_final.pth"),
    source="hf MIC-DKFZ/nnFoundationCNN @ f443c09319988e833b3d9589bf95909e4443d7b2",
    features="ResEnc-L encoder, global average pool of the last stage (320-d)",
    preprocessing="SimpleITK (z,y,x); z-score whole volume; body bbox (HU>-500, largest CC) "
                  "+4%; trilinear resize to 192^3",
)
VIT_SPEC = Backbone(
    name="nnfoundation_vit", feat_dim=1056, build=build_vit, preprocess=preprocess,
    checkpoint=str(VIT_DIR / "checkpoint_final.pth"),
    source="hf MIC-DKFZ/nnFoundationViT @ c691f2115140458ec64017712eb8ebbc8dde6ae4",
    features="PrimusX/EVA encoder, mean of the 13,824 patch tokens after the final norm "
             "(1056-d)",
    preprocessing="SimpleITK (z,y,x); z-score whole volume; body bbox (HU>-500, largest CC) "
                  "+4%; trilinear resize to 192^3",
)

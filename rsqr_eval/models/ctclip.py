"""CT-CLIP image tower on the Merlin CT scans.

Only the image half is ever instantiated — volume in, [B, 512] l2-normed latent out, the
same vector zero-shot classification compares against text latents. The text encoder is
never built, so the "multi-input models are out of scope" limit does not bite here.

Two model-specific traps, both handled in `build_model`:

1. **The VectorQuantize codebook is an EMA-updated buffer, not a parameter.** It drifts on
   every `.train()` forward, and RSQR's automatic freezing only covers BatchNorm, of which
   this model has none — so `bn_frozen=0` in the log gives no signal either way. Freezing it
   with `vq.eval()` is NOT the fix: in eval the VQ output is a plain buffer lookup with no
   grad_fn, which silently disconnects all 25.9M CTViT parameters from training and leaves
   only `to_visual_latent` learning, while the loss still falls convincingly. Setting
   `decay = 1.0` zeroes the EMA update and keeps the straight-through path live.
2. **Three Linears never execute.** `to_patch_emb_first_frame` and `to_pixels_first_frame`
   have their call sites commented out (`ctvit.py:382-385`), and `to_pixels` sits in
   `decode()`, which `return_encoded_tokens=True` returns before reaching. They are
   registered but dead, which is why `rsqr.ptq` fails on execution rather than registration.

The repo hardcodes `device=torch.device('cuda')` in ~10 places (`ctvit.py`,
`attention.py`), so there is no CPU path even for smoke tests.
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.environ.get("CTCLIP_DIR", "/home/nlr950/Dir/CT-CLIP")
CHECKPOINT = f"{REPO}/checkpoints/CT-CLIP_v2.pt"
DATA_DIR = f"{REPO}/data/merlin_data"
REPORTS = f"{REPO}/data/reports_final.xlsx"
METADATA = f"{REPO}/data/metadata.csv"
LABELS = f"{REPO}/data/zero_shot_findings_disease_cls.csv"

# CT-CLIP's published image-tower geometry (matches scripts/run_zero_shot.py).
CTVIT_KWARGS = dict(dim=512, codebook_size=8192, image_size=480, patch_size=20,
                    temporal_patch_size=10, spatial_depth=4, temporal_depth=4,
                    dim_head=32, heads=8)
DIM_IMAGE = 294912   # 24 * 24 * 512 — CTViT tokens after mean-over-time + flatten
DIM_LATENT = 512


class CTCLIPImageTower(nn.Module):
    """CT-CLIP's image path, extracted verbatim from CTCLIP.forward.

    Input  : (B, 1, 240, 480, 480) float32 CT volumes.
    Output : (B, 512) l2-normed image latents.
    """

    def __init__(self, visual_transformer: nn.Module, to_visual_latent: nn.Module):
        super().__init__()
        self.visual_transformer = visual_transformer
        self.to_visual_latent = to_visual_latent
        self.visual_transformer.vq._codebook.decay = 1.0   # see module docstring

    def forward(self, image):
        tokens = self.visual_transformer(image, return_encoded_tokens=True)
        tokens = tokens.mean(dim=1)                    # mean over the temporal axis
        tokens = tokens.view(tokens.shape[0], -1)      # -> (B, 294912)
        return F.normalize(self.to_visual_latent(tokens), dim=-1)


def _assert_codebook_frozen(model: nn.Module) -> None:
    cb = model.visual_transformer.vq._codebook
    assert cb.decay == 1.0, f"VQ codebook not frozen (decay={cb.decay})"
    assert not isinstance(cb.embed, nn.Parameter), "codebook is a Parameter, not a buffer"


def build_model(checkpoint=None) -> nn.Module:
    """Pretrained image tower; `checkpoint` optionally loads an RSQR student on top."""
    # Do NOT put CT-CLIP's repo root on sys.path: it contains directories named
    # `transformer_maskgit` and `ct_clip` that shadow the pip-installed packages of the
    # same name, and the shadowing copies are namespace packages with no CTViT in them.
    # Both are installed editable, so the plain import is the working one.
    from transformer_maskgit import CTViT

    visual = CTViT(**CTVIT_KWARGS)
    proj = nn.Linear(DIM_IMAGE, DIM_LATENT, bias=False)

    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    visual_sd = {k[len("visual_transformer."):]: v
                 for k, v in sd.items() if k.startswith("visual_transformer.")}
    missing, unexpected = visual.load_state_dict(visual_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"CTViT state_dict mismatch: missing={list(missing)} "
                           f"unexpected={list(unexpected)}")
    proj.load_state_dict({"weight": sd["to_visual_latent.weight"]})

    model = CTCLIPImageTower(visual, proj)

    if checkpoint is not None:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = blob["student"] if isinstance(blob, dict) and "student" in blob else blob
        model.load_state_dict(state)

    _assert_codebook_frozen(model)
    return model


def build_dataset():
    """CTReportDatasetinfer over the Merlin scans; item[0] is the volume."""
    sys.path.insert(0, f"{REPO}/scripts")
    from data_inference_nii import CTReportDatasetinfer
    return CTReportDatasetinfer(data_folder=DATA_DIR, reports_file=REPORTS,
                                meta_file=METADATA, labels=LABELS)


def sample_name(dataset, i: int) -> str:
    """Volume name for dataset index i.

    Must agree with every other backbone's naming — the split file and label table are
    shared and matched by name.
    """
    return os.path.basename(dataset.samples[i][0]).replace(".nii.gz", "").replace(".nii", "")

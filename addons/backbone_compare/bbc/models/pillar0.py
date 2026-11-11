"""Pillar-0: the project's own adapter, used unchanged (official rave preprocessing,
METHOD A7; published weights at the pinned revision; [1, 1152] l2-normed CLIP embedding)."""

from rsqr_eval.models import pillar0 as _p0

from bbc.models import Backbone


def build():
    return _p0.build_model(None).float().eval()


SPEC = Backbone(
    name="pillar0",
    feat_dim=_p0.FEAT_DIM,
    build=build,
    preprocess=_p0.preprocess,
    checkpoint=f"{_p0.REPO}/model.safetensors",
    source="hf YalaLab/Pillar0-AbdomenCT @ d73d111 (data/checksums.sha256)",
    features="vision tower output: the l2-normed 1152-d image embedding",
    preprocessing="rsqr_eval.models.pillar0.preprocess: official rave pipeline, 1.5 mm, "
                  "384^3, 11 HU windows (METHOD A7)",
)

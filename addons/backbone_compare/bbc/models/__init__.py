"""The four backbones behind one small contract.

    spec = bbc.models.get(name)
    spec.build()          -> nn.Module in eval mode, float32; forward [1, C, *S] -> [1, D]
    spec.preprocess(path) -> the [C, *S] float32 tensor that model is fed (no batch dim)

Each backbone gets its OWN published preprocessing; nothing is harmonized, because the
question is how well each released model does when used as its authors intended.

The randomly initialized counterpart of every backbone is made the same way for all four:
`rsqr_eval.extract.randomize(spec.build(), seed)` (the project's floor-net rule: every
module's own `reset_parameters()`, BatchNorm running statistics included, and bare
parameters such as positional embeddings re-drawn from a scale-matched normal). One rule
for all four, so the four "random" rows differ by architecture only.
"""

from dataclasses import dataclass
from typing import Callable, Dict

import torch.nn as nn


@dataclass(frozen=True)
class Backbone:
    name: str
    feat_dim: int
    build: Callable[[], nn.Module]
    preprocess: Callable[[str], "object"]
    checkpoint: str            # path of the weights file (for provenance + checksum)
    source: str                # where the weights come from, pinned
    features: str              # which activation is the feature vector
    preprocessing: str         # one-line summary, for the provenance file


def _registry() -> Dict[str, Backbone]:
    from bbc.models import merlin, nnfoundation, pillar0
    return {b.name: b for b in (pillar0.SPEC, merlin.SPEC, nnfoundation.CNN_SPEC,
                                nnfoundation.VIT_SPEC)}


NAMES = ("pillar0", "merlin", "nnfoundation_cnn", "nnfoundation_vit")


def get(name: str) -> Backbone:
    if name not in NAMES:
        raise SystemExit(f"[bbc] unknown model {name!r}; have {', '.join(NAMES)}")
    return _registry()[name]

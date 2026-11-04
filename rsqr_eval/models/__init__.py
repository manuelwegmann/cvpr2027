"""One small module per backbone. Two functions each.

    build_model(checkpoint=None) -> nn.Module   # forward: one tensor in, [B, D] out
    build_dataset()             -> Dataset      # dataset[i][0] is the model input

That is the whole contract. Everything downstream — PTQ calibration, policy search,
probing, tables, plots — works on an `[N, D]` matrix and a label table, so it never needs to
know which backbone produced them.

Three things a `build_model` must get right, because they are assumptions of the method
rather than of the plumbing:

1. **It returns only what should be quantized.** There is no separate "which layers" hook;
   `quantized_forward` patches every Linear/Conv2d/Conv3d it can reach. Merlin's wrapper
   holds just the image encoder, which is exactly why no hook is needed.
2. **Single input.** `fit()` feeds `dataset[i][0]` and nothing else, so a model needing
   image + text ids + mask does not fit without changing the training loop.
3. **Any health check belongs inside it.** Pillar-0's attention must take its SDPA path
   (`pillar0.assert_sdpa_path`) and timm's ViT its fused attention
   (`_vision.assert_fused_attention`); those asserts live in the adapters, not in a generic
   hook that would have to know such things exist.

Sample names must agree across backbones — the split file and the label table are shared and
matched by name, so a model that names scans differently would silently misalign. Asserted
at load time by `rsqr_eval.data.sample_names`, not assumed.
"""

import importlib
from typing import List

# Namespaced under rsqr_eval rather than a top-level `models/` on purpose: both ../qit and
# the CT-CLIP checkout contain a directory of that name, and CLAUDE.md already records
# same-named directories shadowing installed packages on this project.


def load(name: str):
    """Import a backbone module by short name (`pillar0`, `stl10_resnet18`) or dotted path."""
    path = name if "." in name else f"{__name__}.{name}"
    try:
        module = importlib.import_module(path)
    except ImportError as exc:
        raise ImportError(
            f"no backbone {name!r} (tried {path!r}). Available: {', '.join(available())}"
        ) from exc
    for fn in ("build_model", "build_dataset"):
        if not hasattr(module, fn):
            raise AttributeError(f"backbone {path!r} defines no {fn}()")
    return module


def available() -> List[str]:
    import pkgutil
    from pathlib import Path
    return sorted(m.name for m in pkgutil.iter_modules([str(Path(__file__).parent)])
                  if not m.name.startswith("_"))

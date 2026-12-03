"""The figure look, in one place: palette, markers, config order, framing and captions.

Two rules the drawing follows:

  * **Identity never rests on colour alone.** Every series carries a marker as well, and the
    teacher is additionally dashed. A greyscale print and a red-green colour vision
    deficiency both survive it.
  * **Colour follows the entity, not its position.** `assign_colors` builds one dict keyed
    by model name from the full roster, so dropping a series from one figure cannot repaint
    the survivors in another.
"""

import textwrap
from typing import Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

# Categorical slots 1-4 of the validated default palette, in fixed order, never cycled.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#8a8985"
SURFACE, GRID = "#fcfcfb", "#e5e4e0"
MARKERS = ["o", "s", "^", "D", "v", "P"]

# Grouped by activation bits (fp > 8 > 6 > 4 > 3 > 2), then weight bits within each group,
# which is how degradation orders on these towers. It is ONLY an ordering: callers append
# anything unlisted, so an unknown config is never silently lost (`spectrum.CONFIG_ORDER`
# is this list).
CONFIG_ORDER = ["fp",
                "w8afp", "w4afp", "w2afp",
                "w8a8", "w4a8", "w2a8",
                "w6a6", "w4a6",
                "w8a4", "w4a4", "w3a4", "w2a4",
                "w4a3", "w3a3",
                "w4a2", "w2a2"]

# The teacher is a reference line, not a competitor: grey and dashed so the eye reads the
# students against it rather than treating it as one series among equals.
TEACHER_COLOR, TEACHER_DASH = INK_MUTED, (0, (5, 3))


def assign_colors(models: Sequence[str], teacher: str) -> Dict[str, str]:
    """Stable colour per model, teacher grey, students in fixed palette order."""
    out, i = {}, 0
    for m in models:
        if m == teacher:
            out[m] = TEACHER_COLOR
        else:
            out[m] = PALETTE[i % len(PALETTE)]
            i += 1
    return out


def _frame(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=12, pad=12, loc="left")
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)


def _wrap(caption):
    """Wrap by hand: matplotlib's `wrap=True` wraps at the FIGURE edge, not at the margin,
    so a long caption runs its last word into the border and looks clipped.

    The reserved fraction is computed from the WRAPPED line count and applied before
    `tight_layout`, because a fixed reserve that fits a two-line caption lets a three-line
    one climb over the x tick labels.
    """
    if not caption:
        return "", 0.0
    text = textwrap.fill(caption, 108)
    return text, 0.035 * (text.count("\n") + 1) + 0.022


def _finish(fig, path, caption, h_pad=None):
    """`h_pad` (in font-size units) separates stacked panels: `tight_layout` recomputes
    `hspace` from scratch, so a gap set at subplot-creation time does not survive it and has
    to be asked for here."""
    text, reserve = _wrap(caption)
    fig.tight_layout(rect=(0, reserve, 1, 1), h_pad=h_pad)
    if text:
        fig.text(0.5, 0.012, text, ha="center", va="bottom", color=INK_MUTED, fontsize=8)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)

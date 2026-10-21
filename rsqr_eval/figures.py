"""The figure look, in one place.

Every analysis entry point draws the same three figures over different grids, so the
drawing lives here and the entry points supply only the data, the ordering and the caption.
The STL-10 figures were originally produced by a script that never made it into the repo —
nothing in the tree referenced `fig1_accuracy`/`fig2_did`/`fig3_fidelity` and they had to be
regenerated from memory. One imported implementation is what stops that happening again.

Two rules the drawing enforces rather than leaves to the caller:

  * **Identity never rests on colour alone.** Every series carries a marker as well, and the
    teacher is additionally dashed. A greyscale print and a red-green colour vision
    deficiency both survive it.
  * **Colour follows the entity, not its position.** The caller passes a `colors` dict keyed
    by model name, built once from the full roster. Dropping a series from one figure then
    cannot repaint the survivors in another, which would make two figures in the same
    document silently disagree about who is who.
"""

import textwrap
from typing import Dict, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

# Categorical slots 1-4 of the validated default palette, in fixed order, never cycled.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, INK_MUTED = "#0b0b0b", "#52514e", "#8a8985"
SURFACE, GRID = "#fcfcfb", "#e5e4e0"
MARKERS = ["o", "s", "^", "D", "v", "P"]

# Grouped by activation bits (fp > 8 > 6 > 4 > 3 > 2), then weight bits within each group,
# which is how degradation actually orders on these towers. It is ONLY an ordering: callers
# append anything unlisted rather than dropping it, so an unknown config is mis-placed but
# never silently lost. `embed.py` and `spectrum.py` predate this and keep identical local
# copies; new code should use this one.
CONFIG_ORDER = ["fp",
                "w8afp", "w4afp", "w2afp",
                "w8a8", "w4a8", "w2a8",
                "w6a6", "w4a6",
                "w8a4", "w4a4", "w3a4", "w2a4",
                "w4a3",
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


def series_lines(pivot, *, title, ylabel, path, colors, teacher=None, caption=None,
                 hline=None, hline_label="", yerr=None, hline_force=False,
                 annotate=(), annotate_fmt="{:.0f}%", legend_loc="best", labels=None):
    """One line per model across the config grid — figures 1 and 3.

    `pivot` is indexed by model and its columns are the configs already in plot order;
    ordering is the caller's business because it differs per job type.

    `annotate` names columns whose points get their value written beside them, in the
    series' colour (`annotate_fmt`); `labels` renames series in the legend only.

    `hline_force` stretches the y-range to include `hline`. Off by default for the reason
    given below; on for a reference the figure is ABOUT (a random-init floor), where
    leaving it off the axis would hide the comparison the caption promises.
    """
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURFACE)
    x = np.arange(len(pivot.columns))
    mi = 0
    for name in pivot.index:
        is_t = (name == teacher)
        e = None
        if yerr is not None and name in yerr.index:
            e = yerr.loc[name].reindex(pivot.columns).to_numpy(dtype=float)
        ax.errorbar(x, pivot.loc[name].to_numpy(), yerr=e, color=colors[name],
                    linewidth=2.0 if not is_t else 1.8,
                    linestyle=TEACHER_DASH if is_t else "-",
                    marker="o" if is_t else MARKERS[mi % len(MARKERS)], markersize=5.5,
                    markerfacecolor=SURFACE if is_t else colors[name],
                    markeredgecolor=colors[name], markeredgewidth=1.4,
                    # Thin caps: the bars are an aid to reading the points, not the
                    # subject of the figure, and heavy caps at four overlapping series
                    # turn into a thicket.
                    elinewidth=1.0, capsize=3, capthick=1.0,
                    label=(labels or {}).get(name,
                                             f"{name} (reference)" if is_t else name),
                    zorder=3)
        for c in annotate:
            if c in pivot.columns and np.isfinite(pivot.loc[name, c]):
                j = list(pivot.columns).index(c)
                ax.annotate(annotate_fmt.format(pivot.loc[name, c]),
                            (x[j], pivot.loc[name, c]), xytext=(9, 0),
                            textcoords="offset points", va="center", fontsize=9.5,
                            color=colors[name] if not is_t else INK_2, zorder=4)
        if not is_t:
            mi += 1

    # The y-range is set by the DATA, then the reference line is drawn only if it happens
    # to fall inside it. Expanding the axis to reach a chance line at 0.50 when every series
    # sits near 0.80 spends 60% of the plot on empty space and flattens the differences the
    # figure exists to show.
    vals = pivot.to_numpy(dtype=float)
    if yerr is not None:
        e = yerr.reindex(index=pivot.index, columns=pivot.columns).to_numpy(dtype=float)
        e = np.nan_to_num(e)
        vals = np.concatenate([vals - e, vals + e])
    vals = vals[np.isfinite(vals)]
    if hline_force and hline is not None:
        vals = np.append(vals, hline)
    if len(vals):
        lo, hi = float(vals.min()), float(vals.max())
        pad = max((hi - lo) * 0.12, 1e-3)
        ax.set_ylim(lo - pad, hi + pad)
        if hline is not None and lo - pad <= hline <= hi + pad:
            ax.axhline(hline, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
                       zorder=1)
            ax.annotate(hline_label, (x[0], hline), xytext=(0, 5),
                        textcoords="offset points", color=INK_MUTED, fontsize=8,
                        va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.columns, rotation=0)
    ax.set_xlim(-0.35, len(x) - 0.65)
    _frame(ax, title, ylabel)
    ax.legend(frameon=False, labelcolor=INK_2, fontsize=9, loc=legend_loc)
    _finish(fig, path, caption)


def band_lines(panels, *, title, xlabel, ylabel, path, colors, teacher=None, caption=None,
               logx=True, hline=None, hline_label="", ncol=None):
    """Curves over a continuous axis (k), one panel per config, mean line ± a band.

    `panels` is an ordered `{panel title: {model: (x, mean, sd)}}`; `sd` may be None or
    all-NaN (a single run), in which case no band is drawn -- so the same call serves one
    seed and five. The band is whatever the caller says it is; the caption must name it.
    Panels share the y-axis so a config's curves are read against the others'.
    """
    n = max(len(panels), 1)
    ncol = ncol or min(n, 3)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.9 * nrow + 0.6),
                             squeeze=False, sharey=True, facecolor=SURFACE)
    flat = [axes[i // ncol][i % ncol] for i in range(nrow * ncol)]
    for ax in flat[n:]:
        ax.set_visible(False)
    for ax, (ptitle, series) in zip(flat, panels.items()):
        mi = 0
        for name, (x, m, s) in series.items():
            is_t = (name == teacher)
            x, m = np.asarray(x, float), np.asarray(m, float)
            # A marker per point only while points are sparse (a k grid); on a dense
            # per-component curve they merge into a thick smear.
            mk = (("o" if is_t else MARKERS[mi % len(MARKERS)]) if len(x) <= 40 else None)
            ax.plot(x, m, color=colors[name], linewidth=1.8 if is_t else 2.0,
                    linestyle=TEACHER_DASH if is_t else "-",
                    marker=mk, markersize=4.5,
                    markerfacecolor=SURFACE if is_t else colors[name],
                    markeredgecolor=colors[name], markeredgewidth=1.2,
                    label=f"{name} (reference)" if is_t else name, zorder=3)
            if s is not None and np.isfinite(np.asarray(s, float)).any():
                s = np.nan_to_num(np.asarray(s, float))
                ax.fill_between(x, m - s, m + s, color=colors[name], alpha=0.16,
                                linewidth=0, zorder=2)
            if not is_t:
                mi += 1
        if hline is not None:
            ax.axhline(hline, color=INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
                       zorder=1, label=hline_label or None)
        if logx:
            ax.set_xscale("log")
        _frame(ax, ptitle, ylabel if ax in flat[::ncol] else "")
        ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    handles, labels = flat[0].get_legend_handles_labels()
    fig.suptitle(title, color=INK, fontsize=12.5, x=0.012, ha="left")
    fig.legend(handles, labels, loc="upper right", frameon=False, fontsize=9,
               labelcolor=INK_2, ncol=len(labels))
    text, reserve = _wrap(caption)
    fig.tight_layout(rect=(0, reserve, 1, 0.93))
    if text:
        fig.text(0.5, 0.012, text, ha="center", va="bottom", color=INK_MUTED, fontsize=8)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def did_bars(table, *, title, ylabel, path, colors, caption=None):
    """Grouped bars, one group per config and one bar per student — figure 2.

    `table` is indexed by student and its columns are the non-fp configs in plot order. The
    teacher is absent by construction: it is the thing every bar is measured against, and a
    zero-height bar for it would invite reading it as a null result rather than as the
    definition of zero. The zero line is drawn instead.
    """
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURFACE)
    n = max(len(table.index), 1)
    width = 0.8 / n
    x = np.arange(len(table.columns))

    for i, name in enumerate(table.index):
        ax.bar(x + (i - (n - 1) / 2) * width, table.loc[name].to_numpy(), width * 0.92,
               color=colors[name], label=name, zorder=3)

    ax.axhline(0.0, color=INK_2, linewidth=1.0, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(table.columns, rotation=0)
    _frame(ax, title, ylabel)
    ax.legend(frameon=False, labelcolor=INK_2, fontsize=9, loc="best")
    _finish(fig, path, caption)


def scatter_panels(coords, rows, cols, y, *, title, path,
                   names=("negative", "positive")):
    """A grid of 2-D scatters, one panel per (model, config), coloured by a binary label.

    `coords` maps `(model, config)` to an `[n, 2]` array whose rows correspond to `y`, which
    is 0/1. Panels are laid out with `rows` down the side and `cols` across the top.

    Two marks, not more. The class under inspection is the categorical orange; everything
    else is neutral grey, because it is context rather than a competing series -- which also
    keeps the figure to one colour pair that separates under every colour vision deficiency,
    something no ten-hue scatter palette manages. The highlighted class is drawn last, over
    the grey, and carries a different marker as well as a different colour, so identity never
    rests on colour alone.

    The axes carry no ticks and no numbers on purpose. These coordinates come out of an
    embedding fitted independently per panel, so their orientation, scale and origin are
    arbitrary; drawing an axis would invite reading a position, which means nothing here.
    Only the within-panel arrangement of the two classes does. `set_aspect("equal")` for the
    same reason -- an auto aspect would stretch each panel differently and manufacture
    apparent structure.
    """
    fig, axes = plt.subplots(len(rows), len(cols),
                             figsize=(2.35 * len(cols) + 0.9, 2.5 * len(rows) + 1.2),
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    pos = y == 1

    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            ax = axes[i][j]
            ax.set_facecolor(SURFACE)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID)
            P = coords.get((r, c))
            if P is None:
                ax.text(0.5, 0.5, "absent", ha="center", va="center", fontsize=8,
                        color=INK_MUTED, transform=ax.transAxes)
                continue
            ax.scatter(P[~pos, 0], P[~pos, 1], s=7, marker="o", c=INK_MUTED, alpha=0.5,
                       linewidths=0, zorder=2)
            ax.scatter(P[pos, 0], P[pos, 1], s=13, marker="^", c=PALETTE[1], alpha=0.85,
                       linewidths=0, zorder=3)
            ax.set_aspect("equal", adjustable="datalim")
            if i == 0:
                ax.set_title(c, fontsize=10, color=INK, pad=6)
            if j == 0:
                ax.set_ylabel(r, fontsize=10, color=INK_2, labelpad=8)

    h = fig.get_size_inches()[1]
    handles = [plt.Line2D([], [], marker="o", ls="", color=INK_MUTED, markersize=5,
                          label=f"{names[0]} (n={int((~pos).sum())})"),
               plt.Line2D([], [], marker="^", ls="", color=PALETTE[1], markersize=6,
                          label=f"{names[1]} (n={int(pos.sum())})")]
    fig.legend(handles=handles, frameon=False, labelcolor=INK_2, fontsize=9,
               loc="upper right", ncol=2, bbox_to_anchor=(0.995, 1 - 0.06 / h))
    # Header offsets are in INCHES converted to figure fraction, not fixed fractions: the
    # grid is 2 rows here and 6 columns there, so a fraction that clears the title on one
    # figure prints the legend straight through it on another.
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left", y=1 - 0.15 / h)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.55 / h))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


# Ten mutually exclusive classes need ten identities, and ten hues do not separate under a
# colour vision deficiency on a dense scatter -- the validated palette caps at three for
# all-pairs scatter work. So identity runs on TWO channels: five hue
# families and two lightness steps within each. Two classes sharing a hue family are far
# apart in lightness, which also survives greyscale and every CVD, and adjacent legend
# entries always differ in hue. Every class is a dot: shape was a third channel briefly,
# but at a 7pt mark a circle and a triangle are the same dot, so it bought nothing while
# making the map look as though the shape encoded something.
CLASS_MID = ["#2a78d6", "#eb6834", "#1baf7a", "#7b6ce0", "#e87ba4"]
CLASS_DEEP = ["#10305c", "#8c3b12", "#0b5c3e", "#382a86", "#a82f63"]
CLASS_MARKER = "o"


def class_style(i: int):
    """Colour and marker for class `i`, keyed by its index in the FULL class list.

    Keyed by index, never by position in whatever subset is being drawn, so dropping a
    class from one figure cannot repaint the survivors in another.
    """
    step = (i // len(CLASS_MID)) % 2
    return [CLASS_MID, CLASS_DEEP][step][i % len(CLASS_MID)], CLASS_MARKER


def scatter_panels_classes(coords, rows, cols, y, class_names, *, title, path,
                           show=None):
    """The same grid as `scatter_panels`, coloured by a multiclass label.

    `y` holds class indices into `class_names`; `show` optionally restricts which classes
    are coloured, the rest falling to neutral grey (drawn first, underneath). See
    `class_style` for why identity is colour AND shape here.

    Axes carry no ticks for the reason given in `scatter_panels`: each panel is an
    independent embedding, so a position means nothing across panels.
    """
    shown = [i for i, n in enumerate(class_names) if show is None or n in show]
    fig, axes = plt.subplots(len(rows), len(cols),
                             figsize=(2.35 * len(cols) + 0.9, 2.5 * len(rows) + 1.5),
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    rest = ~np.isin(y, shown)

    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            ax = axes[i][j]
            ax.set_facecolor(SURFACE)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID)
            P = coords.get((r, c))
            if P is None:
                ax.text(0.5, 0.5, "absent", ha="center", va="center", fontsize=8,
                        color=INK_MUTED, transform=ax.transAxes)
                continue
            if rest.any():
                ax.scatter(P[rest, 0], P[rest, 1], s=5, marker="o", c=INK_MUTED,
                           alpha=0.35, linewidths=0, zorder=2)
            for k in shown:
                m = y == k
                colour, marker = class_style(k)
                ax.scatter(P[m, 0], P[m, 1], s=7, marker=marker, c=colour, alpha=0.75,
                           linewidths=0, zorder=3)
            ax.set_aspect("equal", adjustable="datalim")
            if i == 0:
                ax.set_title(c, fontsize=10, color=INK, pad=6)
            if j == 0:
                ax.set_ylabel(r, fontsize=10, color=INK_2, labelpad=8)

    handles = []
    for k in shown:
        colour, marker = class_style(k)
        handles.append(plt.Line2D([], [], marker=marker, ls="", color=colour, markersize=6,
                                  label=f"{class_names[k]} (n={int((y == k).sum())})"))
    if rest.any():
        handles.append(plt.Line2D([], [], marker="o", ls="", color=INK_MUTED, markersize=5,
                                  label=f"other ({int(rest.sum())})"))
    # Title and legend are stacked, not side by side: a ten-entry legend is as wide as the
    # figure, so putting it on the title's line collides as soon as the grid is narrow.
    # All offsets are inches over the figure height, because that height varies with the
    # number of rows while the text does not.
    h = fig.get_size_inches()[1]
    ncol = min(len(handles), 6)
    legend_h = 0.24 * -(-len(handles) // ncol) + 0.08
    fig.legend(handles=handles, frameon=False, labelcolor=INK_2, fontsize=9,
               loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, 1 - 0.42 / h))
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left", y=1 - 0.15 / h)
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.42 + legend_h) / h))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def transfer_panels(frozen, refit, sd, order, reference, ylabel, path,
                    show_refit_line=True, show_err=True):
    """Frozen beside refit, and the gap between them.

    The gap is the actual measurement. `frozen` alone conflates two things -- a cell can
    score badly because its class information is gone, or because the information is intact
    and the geometry moved under it -- and only the comparison against a probe REFIT on the
    same cell separates them. So the left panel carries both (solid = transferred, dashed =
    refit) and the right panel carries `refit - frozen` on its own axis, which is where the
    teacher-vs-student difference actually shows up: a model whose geometry survived
    quantization has the two curves on top of each other and a flat gap near zero.

    `show_refit_line` / `show_err` strip the dashed refit overlay and the fold-SD error bars
    from the LEFT panel only, for slides where the frozen curves alone are the point. The
    right panel is unaffected -- it *is* the gap, so it needs `refit` either way. Both
    default to the full figure, so the pipeline's own output is unchanged.
    """
    models = list(frozen.index)
    colors = assign_colors(models, reference)
    x = np.arange(len(order))
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    fig.patch.set_facecolor(SURFACE)

    for ax in (axL, axR):
        ax.set_facecolor(SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK_MUTED, labelsize=8)
        ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(order)
        ax.set_xlim(-0.35, len(order) - 0.65)

    for m in models:
        c, is_t = colors[m], (m == reference)
        e = sd.loc[m].to_numpy(float) if (show_err and m in sd.index) else None
        axL.errorbar(x, frozen.loc[m].to_numpy(float), yerr=e, color=c, lw=2.0, ls="-",
                     marker="o", markersize=4.5, markerfacecolor=SURFACE if is_t else c,
                     elinewidth=1.0, capsize=3, label=m, zorder=3)
        if refit is not None and m in refit.index:
            if show_refit_line:
                axL.plot(x, refit.loc[m].to_numpy(float), color=c, lw=1.2,
                         ls=(0, (2, 2)), alpha=0.85, zorder=2)
            axR.plot(x, (refit.loc[m] - frozen.loc[m]).to_numpy(float), color=c, lw=2.0,
                     ls="-", marker="o", markersize=4.5,
                     markerfacecolor=SURFACE if is_t else c, label=m, zorder=3)

    axL.set_title("Probe transferred (solid) vs refit (dotted)" if show_refit_line
                  else "Probe transferred from the reference basis", fontsize=11,
                  color=INK)
    axL.set_ylabel(ylabel, fontsize=9, color=INK_2)
    leg = axL.legend(fontsize=8, loc="lower left", framealpha=1.0,
                     facecolor=SURFACE, edgecolor="none")
    leg.set_zorder(5)

    axR.set_title("Refit - Transferred", fontsize=11, color=INK)
    axR.set_ylabel(f"{ylabel} recovered by refitting", fontsize=9, color=INK_2)

    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

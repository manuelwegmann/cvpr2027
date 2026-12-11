"""Marginal distributions of individual feature dimensions, teacher against student.

Every other figure in this pipeline reduces a cell to a geometry statistic -- `agreement.csv`
(cosine/CKA/var_kept), `spectrum.py` (rho per principal component), `subspace.py`
(probes on the top-k teacher-FP components). None of them ever shows the raw quantity:
what the numbers in one coordinate of the final embedding actually look like, and how
quantization moves them. That is all this stage does.

It is **descriptive** -- no endpoint, no label. It answers "what does the damage look like", not "is
it significant". Floor nets (the `floor_models` stamp) are left out.

`marginals_summary.csv` reduces the panels to two numbers per (model, config), median shift
and SD ratio against the model's own FP (`summarize_marginals`), which can be averaged
across replicates; the densities themselves stay per replicate.

## Figures

**`marginals_density_grid.<fmt>`** -- the paper figure and the standard one: one row per
config (`--grid-configs`, default W4A4 then W2A4), one column per top-variance dimension
(`--grid-dims`, default 5), the config in bold at the left of its row, no title (it goes in
the caption), x-range shared down each column. Sized for a two-column paper's text width.

**`marginals_density_<config>.png`** -- four curves per panel:

    teacher FP      teacher <config>      student FP      student <config>

**`marginals_density_consistency_<model>.png`** -- one model across FP and several configs,
which is the within-model question the four-curve figure cannot isolate. See below.

## Any set of models against any reference cell

The four-curve figure is the default of a general one: `--reference MODEL:CONFIG` (default
`<teacher>:fp`) ranks the dimensions, is drawn solid grey in every panel, and is the unit
of the shift columns; `--models` lists the models drawn at each config (default teacher and
student); `--no-fp` drops each model's own FP curve; `--name MODEL=LABEL` renames a model in
the legend and CSVs. `marginals_summary_reference.csv` gives median shift / SD ratio against
that reference for every (model, config) -- the reading to use when a model's own FP is not
its baseline (next section). E.g. Merlin, two students at every quantized config against
teacher FP (features from `addons/privbn_lowbit/export_features.py`):

    --reference teacher:fp --models sampled noupdate --no-fp --configs all

## Read within a model, not across models

The comparison that carries the result is each model against **its own** FP, not against the
teacher's. Fine-tuning displaces the student before a single bit is dropped, and on Pillar-0
that drift is systematic rather than scatter: `student_FP - teacher_FP` is positive on
**10 of 10** of the drawn dimensions, a median 0.18 SD. Referenced to own FP at w4a4:

                          median shift    SD ratio
    teacher                   0.41          0.83
    student (s_lr3e-5)        0.21          1.00

So the teacher moves about twice as far *and* narrows by 17%, while the student moves half
as far and keeps its width exactly. Colour encodes the model and dash encodes
quantization -- FP is the solid reference each dashed curve departs from -- so the two
pairs group by colour, but the eye still has to do the pairing, which is the whole reason
the consistency figure exists.

That grouping is easy to misread, and was: referencing all four curves to teacher FP folds
fine-tuning drift and quantization damage into one number and makes it look as though three
curves cluster while the quantized teacher walks off. They do not. Two pairs, offset from
each other.

## Density only, and what a KDE does to width

The histogram rendering was dropped at the user's request. One consequence to carry: a KDE
integrates to 1, so a **narrower** distribution is drawn **taller**. The teacher's w4a4
curve on Pillar-0 has an SD ratio of 0.83 and therefore a peak ~20% higher than its own FP
curve for that reason alone; at w2a4 the ratio is 0.19 and the peak is ~5x higher. That is
geometry of the estimator, not extra mass. Height differences between curves of visibly
different width should be read as width, not as concentration.

The panel's x-range is the full extent of all curves, never a percentile clip: a tail
artifact trimmed off the axis is one the figure was built to find.

## Scale: curves must be commensurable to share an axis

Raw feature values, one x-axis per panel, no normalization anywhere. That only works while
the models being drawn live at the same scale, and on STL-10 they do not always: in
`runs/stl10/resnet18_lowbit`, `s_w28a28` has mean row norm **530** against the teacher's
**27**, so overlaying them puts the teacher in a spike at the origin. `s_w48a48` (26.58) is
commensurable. A warning fires when the drawn series' scales differ by more than 5x rather
than emitting a useless figure in silence.

## What the dimension selection does and does not do

Dimensions are ranked by variance in the reference (teacher FP) cell, and the top `--n-dims`
are drawn -- including in the consistency figure, so the two figures are comparable panel
for panel. "The dimensions with the most variation" is accurate; "the dimensions that carry
the representation" is not:

    Pillar-0 (D=1152)   top-10 = 7.5% of total variance, dim[10] = 0.38 x dim[0]
    STL-10 ViT (D=768)  top-10 = 3.0% of total variance, dim[10] = 0.76 x dim[0]

Two consequences, measured on Pillar-0 teacher/`s_lr3e-5` at w4a4, in teacher-FP SD units:

                        all 1152 dims    top-10 only
    teacher fp->w4a4        0.660           0.410
    student fp->w4a4        0.475           0.208
    ratio                   1.39x           1.97x

**The high-variance dimensions are the stable ones** -- they move about 40% less than the
median dimension -- so these panels understate how far quantization moves the embedding
overall, and they widen the apparent teacher-student gap. The sign of the comparison is the
same either way; its size is not. The variance share is printed to stdout on every run and
written to the CSV, since it no longer has a caption to live in.
"""

import argparse
import os
import sys
from typing import List, NamedTuple

import numpy as np
from scipy.stats import gaussian_kde

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

from rsqr_eval import _slurm, figures                 # noqa: E402
from rsqr_eval._analysis import open_features                 # noqa: E402

QUANT_DASH = (0, (5, 3))
GRID_POINTS = 512
# Preferred configs for the consistency figure, in degradation order: an 8-bit cell that
# should be near-lossless, a 4-bit cell, and a cell just below a [4, 8] training range.
# Any absent from the file are skipped.
CONSISTENCY_PREF = ["w8a8", "w4a4", "w3a4"]
# Inches of header reserved above the panels for the title and the legend. Absolute rather
# than fractional so the spacing does not change with the number of rows.
HEADER_IN = 1.05


class Cell(NamedTuple):
    model: str
    config: str
    scheme: str
    key: str


class Series(NamedTuple):
    label: str
    values: np.ndarray            # [n, n_dims], already restricted to the drawn dimensions
    color: str
    dashed: bool


def is_dashed(config: str) -> bool:
    """Full precision is the solid reference line; quantized cells are dashed.

    The convention was the other way round and it read backwards to everyone who looked at
    it: a dashed line is naturally the departure from a baseline, not the baseline. FP is
    what every other curve in the panel is being compared against, so FP is solid.
    """
    return config != "fp"


def load_cells(z) -> List[Cell]:
    """Parse the `cells` index the extract stage writes, keeping its order."""
    return [Cell(*str(c).split("|")) for c in z["cells"]]


def pick_cell(cells: List[Cell], model: str, config: str, scheme: str = None) -> Cell:
    """The one cell for (model, config), disambiguated by scheme when several exist.

    A quantized config can carry more than one PTQ scheme in the same file. Rather than
    silently taking the first, prefer `ptq_best` -- the honest baseline the rest of the
    analysis uses -- and refuse if the choice is still ambiguous, so a figure never quietly
    compares a student's best PTQ against a teacher's under some other scheme.
    """
    hits = [c for c in cells if c.model == model and c.config == config
            and (scheme is None or c.scheme == scheme)]
    if not hits:
        have = sorted({(c.model, c.config, c.scheme) for c in cells if c.model == model})
        sys.exit(f"[marginals] no cell for model={model!r} config={config!r}"
                 f"{'' if scheme is None else f' scheme={scheme!r}'}; "
                 f"this model has {have}")
    if len(hits) > 1:
        best = [c for c in hits if c.scheme == "ptq_best"]
        if len(best) != 1:
            sys.exit(f"[marginals] {model}/{config} is ambiguous across schemes "
                     f"{[c.scheme for c in hits]}; pass --scheme")
        return best[0]
    return hits[0]


def top_dims(X_ref: np.ndarray, n_dims: int):
    """Indices of the highest-variance dimensions of the reference cell, and their share."""
    v = X_ref.var(0)
    order = np.argsort(v)[::-1][:n_dims]
    return order, float(v[order].sum() / max(v.sum(), 1e-30))


def check_commensurable(series: List[Series], factor: float = 5.0):
    """Warn when the drawn series do not share a scale.

    They share one x-axis per panel, so a model whose features are an order of magnitude
    larger takes the whole range and flattens every other curve into the origin. Real here,
    not hypothetical: STL-10's `s_w28a28` carries row norms ~20x the teacher's.
    """
    scale = {s.label: float(np.median(s.values.std(0))) for s in series}
    lo, hi = min(scale.values()), max(scale.values())
    if hi > factor * max(lo, 1e-30):
        print(f"[marginals] WARNING: the drawn series differ in scale by "
              f"{hi / max(lo, 1e-30):.0f}x, so one will dominate every shared x-axis and "
              f"the rest will collapse toward the origin. Typical per-dimension SD: "
              + ", ".join(f"{k} {v:.3g}" for k, v in scale.items()))
        return False
    return True


def density(col: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Gaussian KDE on a grid, tolerating a collapsed dimension.

    A quantized cell can in principle map a dimension to one value, and `gaussian_kde`
    raises on the singular covariance that produces; draw it as the spike it is.
    """
    if col.std() <= 0:
        ys = np.zeros_like(xs)
        ys[np.argmin(np.abs(xs - col[0]))] = 1.0
        return ys
    return gaussian_kde(col)(xs)


def panel_grid(n_panels: int, ncol: int):
    """A figure sized for `n_panels` panels, with a fixed header and unused axes hidden."""
    nrow = int(np.ceil(n_panels / ncol))
    height = 2.9 * nrow + HEADER_IN
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, height), squeeze=False)
    fig.patch.set_facecolor(figures.SURFACE)
    flat = [axes[i // ncol][i % ncol] for i in range(nrow * ncol)]
    for ax in flat[n_panels:]:
        ax.set_visible(False)
    return fig, flat[:n_panels], height


def style(ax, title):
    ax.set_facecolor(figures.SURFACE)
    ax.set_title(title, fontsize=9.5, color=figures.INK, loc="left", pad=6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(figures.GRID)
    ax.tick_params(colors=figures.INK_MUTED, labelsize=8)
    ax.grid(True, color=figures.GRID, lw=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def draw(series: List[Series], dims, titles, *, path: str, title: str, ncol: int):
    """One density panel per dimension, legend above the panels.

    The legend sits in the figure header rather than inside a panel: at four or more curves
    an in-axes legend covers the very overlap the figure is about, and picking a "free"
    corner is guesswork that changes with the data. Every series is in it once, taken from
    the first panel, which is the only one that labels its lines.

    All series share the panel's x-range -- they are being compared, so they must -- and
    that range is the full extent of the union, with no percentile trimming.
    """
    fig, axes, height = panel_grid(len(dims), ncol)
    for j, ax in enumerate(axes):
        cols = [s.values[:, j] for s in series]
        lo = min(float(c.min()) for c in cols)
        hi = max(float(c.max()) for c in cols)
        if hi <= lo:
            hi = lo + 1e-9
        xs = np.linspace(lo, hi, GRID_POINTS)
        style(ax, titles[j])
        for s, col in zip(series, cols):
            ax.plot(xs, density(col, xs), lw=1.6, color=s.color,
                    linestyle=QUANT_DASH if s.dashed else "solid",
                    label=s.label if j == 0 else None)
        ax.set_xlim(lo, hi)
        if j % ncol == 0:
            ax.set_ylabel("density", fontsize=8.5, color=figures.INK_2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=12.5, color=figures.INK, x=0.012, ha="left",
                 y=1 - 0.30 / height)
    fig.legend(handles, labels, loc="upper center", ncol=len(series), frameon=False,
               fontsize=9, labelcolor=figures.INK_2,
               bbox_to_anchor=(0.5, 1 - 0.62 / height))
    fig.tight_layout(rect=(0, 0, 1, 1 - HEADER_IN / height))
    fig.savefig(path, facecolor=figures.SURFACE, bbox_inches="tight")
    plt.close(fig)


def display_config(config: str) -> str:
    """How a config is written in the paper: `w2a4` -> `W2A4`, `fp` -> `FP`."""
    return config.upper()


def draw_grid(rows, dims, *, path: str, ncol_legend: int = None):
    """The paper figure: one row per config, one column per dimension, no title.

    `rows` is a list of (config, [Series]) with the same series order in every row. The
    config is printed in bold at the left of its row, so the legend names only the models
    and the figure needs no header: what it shows goes in the caption. Every column is one
    dimension, so the x-range is shared down the column (the union of both rows, no
    percentile clip) and the rows can be compared panel by panel; the y-axis is not
    shared, since a narrower curve is drawn taller (see the module docstring).

    Sized for the full text width of a two-column paper (7 in) with 7 pt type, so it can
    be included at width=\\textwidth without rescaling the fonts.
    """
    nrow, ncol = len(rows), len(dims)
    fs = 7
    legend_in = 0.20
    height = 1.30 * nrow + legend_in
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.0, height), squeeze=False)
    fig.patch.set_facecolor("white")
    for j in range(ncol):
        cols = [[s.values[:, j] for s in ser] for _, ser in rows]
        lo = min(float(c.min()) for cs in cols for c in cs)
        hi = max(float(c.max()) for cs in cols for c in cs)
        if hi <= lo:
            hi = lo + 1e-9
        xs = np.linspace(lo, hi, GRID_POINTS)
        for i, (_, ser) in enumerate(rows):
            ax = axes[i][j]
            ax.set_facecolor("white")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(figures.INK_MUTED)
                ax.spines[sp].set_linewidth(0.6)
            ax.tick_params(colors=figures.INK_2, labelsize=fs - 1, length=2, width=0.6,
                           pad=1.5)
            ax.grid(True, color=figures.GRID, lw=0.4)
            ax.set_axisbelow(True)
            for s, col in zip(ser, cols[i]):
                ax.plot(xs, density(col, xs), lw=1.0, color=s.color,
                        linestyle=QUANT_DASH if s.dashed else "solid",
                        label=s.label if (i, j) == (0, 0) else None)
            ax.set_xlim(lo, hi)
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(f"dim {int(dims[j])}", fontsize=fs, color=figures.INK, pad=3)
            if j == 0:
                ax.set_ylabel("density", fontsize=fs, color=figures.INK_2, labelpad=2)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol_legend or len(handles),
               frameon=False, fontsize=fs, handlelength=2.4, columnspacing=1.6,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0.035, 0, 1, 1 - legend_in / height), w_pad=0.6, h_pad=0.6)

    # The bold config label sits left of everything the first column draws (tick labels
    # and the y label), measured after layout rather than guessed as an offset.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for i, (config, _) in enumerate(rows):
        ax = axes[i][0]
        left = inv.transform(ax.get_tightbbox(renderer).p0)[0]
        box = ax.get_position()
        fig.text(left - 0.006, (box.y0 + box.y1) / 2, display_config(config),
                 rotation=90, ha="right", va="center", fontsize=fs + 1.5,
                 fontweight="bold", color=figures.INK)
    fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)


class Band(NamedTuple):
    label: str
    reps: list                    # one [n_i, n_dims] array per replicate
    color: str
    dashed: bool


def draw_bands(bands: List[Band], dims, titles, *, path: str, title: str, ncol: int):
    """`draw`, across replicates: per panel, each series' KDE is evaluated per replicate on
    ONE shared grid and drawn as the mean with a +/- s.d. band over replicates.

    The grid spans the full extent of every replicate of every series (no percentile clip,
    as in `draw`). Averaging densities is only meaningful because the dimensions are the
    same coordinates in every replicate; the caller checks that before calling this.
    """
    fig, axes, height = panel_grid(len(dims), ncol)
    for j, ax in enumerate(axes):
        cols = [[r[:, j] for r in b.reps] for b in bands]
        lo = min(float(c.min()) for cs in cols for c in cs)
        hi = max(float(c.max()) for cs in cols for c in cs)
        if hi <= lo:
            hi = lo + 1e-9
        xs = np.linspace(lo, hi, GRID_POINTS)
        style(ax, titles[j])
        for b, cs in zip(bands, cols):
            ys = np.stack([density(c, xs) for c in cs])
            m = ys.mean(0)
            ax.plot(xs, m, lw=1.6, color=b.color,
                    linestyle=QUANT_DASH if b.dashed else "solid",
                    label=b.label if j == 0 else None)
            if len(cs) > 1:
                s = ys.std(0, ddof=1)
                ax.fill_between(xs, np.maximum(m - s, 0), m + s, color=b.color,
                                alpha=0.15, linewidth=0)
        ax.set_xlim(lo, hi)
        if j % ncol == 0:
            ax.set_ylabel("density", fontsize=8.5, color=figures.INK_2)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=12.5, color=figures.INK, x=0.012, ha="left",
                 y=1 - 0.30 / height)
    fig.legend(handles, labels, loc="upper center", ncol=len(bands), frameon=False,
               fontsize=9, labelcolor=figures.INK_2,
               bbox_to_anchor=(0.5, 1 - 0.62 / height))
    fig.tight_layout(rect=(0, 0, 1, 1 - HEADER_IN / height))
    fig.savefig(path, facecolor=figures.SURFACE, bbox_inches="tight")
    plt.close(fig)


def summary_table(series: List[Series], dims, ref_sd, share: float):
    """Per-dimension mean and SD for every series, plus the shift in reference-SD units.

    Raw displacements are unreadable across dimensions of different scale, so the table
    standardizes where the figure deliberately does not -- it is the one place that costs
    nothing. `var_share` repeats the selection's variance share on every row: with the
    caption gone, the CSV is where it survives.
    """
    import pandas as pd
    rows = []
    for j, d in enumerate(dims):
        row = {"var_rank": j + 1, "dim": int(d), "var_share_top": share}
        ref = series[0].values[:, j].mean()
        for s in series:
            col = s.values[:, j]
            row[f"{s.label}:mean"] = float(col.mean())
            row[f"{s.label}:sd"] = float(col.std())
            row[f"{s.label}:shift_sd"] = float((col.mean() - ref) / max(ref_sd[j], 1e-30))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_marginals(z, cells: List[Cell], models, dims, scheme=None):
    """The docstring's "median shift / SD ratio" table, per (model, config), vs OWN FP.

    For every model with an FP cell and every config it holds, over the drawn dimensions
    (the reference's top-variance ones, so the table and the panels describe the same
    coordinates): the median over dimensions of |mean_cfg - mean_fp| / sd_fp and of
    sd_cfg / sd_fp, both in the model's OWN FP units. Own FP, not teacher FP, because the
    within-model reading is the one that carries the result (see the module docstring);
    the FP row is written too (0 and 1 by construction) so a plot over configs starts from
    its reference. This is the scalar that can be averaged across seeds -- the density
    panels cannot, since each replicate's T* ranks its own dimensions.
    """
    import pandas as pd
    order = {c: i for i, c in enumerate(figures.CONFIG_ORDER)}
    rows = []
    for m in models:
        if not any(c.model == m and c.config == "fp" for c in cells):
            continue
        fp = z[pick_cell(cells, m, "fp", None).key].astype(np.float64)[:, dims]
        mu0, sd0 = fp.mean(0), np.maximum(fp.std(0), 1e-30)
        cfgs = list(dict.fromkeys(c.config for c in cells if c.model == m))
        cfgs.sort(key=lambda c: order.get(c, len(order)))
        for cfg in cfgs:
            X = (fp if cfg == "fp" else
                 z[pick_cell(cells, m, cfg, scheme).key].astype(np.float64)[:, dims])
            rows.append({"model": m, "config": cfg,
                         "median_abs_shift_own_sd":
                             float(np.median(np.abs(X.mean(0) - mu0) / sd0)),
                         "median_sd_ratio_own": float(np.median(X.std(0) / sd0)),
                         "n_dims": len(dims)})
    return pd.DataFrame(rows)


def summarize_vs_reference(z, cells: List[Cell], models, dims, R: np.ndarray, ref_label: str,
                           scheme=None):
    """`summarize_marginals`, but in the units of ONE reference cell for every model.

    The own-FP reading is the right one when each model's FP is its natural baseline
    (Pillar-0). It is the wrong one when a model's FP is not what it is deployed as -- an
    RSQR student is trained to reproduce the teacher's FP features *under quantization*,
    and its own FP can sit further from the teacher than its quantized cells do (Merlin,
    2026-11-26: 0.60 vs 0.06 teacher-FP SD at w4a4). So this table measures every
    (model, config) against the reference the figure is drawn around: median over the
    drawn dimensions of |mean - mean_ref| / sd_ref and of sd / sd_ref.
    """
    import pandas as pd
    mu0, sd0 = R.mean(0), np.maximum(R.std(0), 1e-30)
    order = {c: i for i, c in enumerate(figures.CONFIG_ORDER)}
    rows = []
    for m in models:
        cfgs = list(dict.fromkeys(c.config for c in cells if c.model == m))
        cfgs.sort(key=lambda c: order.get(c, len(order)))
        for cfg in cfgs:
            X = z[pick_cell(cells, m, cfg, None if cfg == "fp" else scheme).key]
            X = X.astype(np.float64)[:, dims]
            rows.append({"model": m, "config": cfg, "reference": ref_label,
                         "median_abs_shift_ref_sd":
                             float(np.median(np.abs(X.mean(0) - mu0) / sd0)),
                         "median_sd_ratio_ref": float(np.median(X.std(0) / sd0)),
                         "n_dims": len(dims)})
    return pd.DataFrame(rows)


def parse_reference(spec, teacher):
    """`MODEL:CONFIG` -> (model, config); None -> the teacher's FP cell, the old default."""
    if spec is None:
        return teacher, "fp"
    model, sep, config = str(spec).rpartition(":")
    if not sep or not model or not config:
        sys.exit(f"[marginals] --reference {spec!r}: expected MODEL:CONFIG, e.g. teacher:fp")
    return model, config


def parse_names(pairs):
    """`MODEL=LABEL` pairs -> dict. Labels only rename; cells are still found by model key."""
    out = {}
    for s in pairs or ():
        model, sep, label = str(s).partition("=")
        if not sep or not model or not label:
            sys.exit(f"[marginals] --name {s!r}: expected MODEL=LABEL")
        out[model] = label
    return out


def model_colors(ref_model, models):
    """The reference's model is the muted grey it has always been; every other model takes
    a palette slot in the order it was asked for, so legend order and colour agree. With
    the default (teacher, student) that is exactly the old mapping."""
    out = {ref_model: figures.TEACHER_COLOR}
    rest = [m for m in models if m != ref_model]
    for i, m in enumerate(rest):
        out[m] = figures.PALETTE[i % len(figures.PALETTE)]
    return out


def comparison_cells(cells, ref_cell: Cell, models, config, scheme, with_fp=True):
    """The cells one figure draws, in legend order: the reference first, then per model its
    own FP cell (unless `with_fp` is off) and its `config` cell. A cell equal to the
    reference is not drawn twice. With the defaults (reference teacher:fp, models teacher
    and student) this is the original four: teacher fp, teacher <config>, student fp,
    student <config>."""
    out = [ref_cell]
    for m in models:
        want = ([pick_cell(cells, m, "fp", None)] if with_fp else []) + \
               [pick_cell(cells, m, config, None if config == "fp" else scheme)]
        out += [c for c in want if c not in out]
    return out


def resolve_configs(cells, models, asked, default):
    """Configs to draw the comparison figure at. `all` = every quantized config every drawn
    model holds, in plot order; nothing asked = the single `--config`."""
    if not asked:
        return [default]
    if list(asked) != ["all"]:
        return list(asked)
    common = set.intersection(*({c.config for c in cells if c.model == m} for m in models))
    common -= {"fp"}
    return ([c for c in figures.CONFIG_ORDER if c in common]
            + sorted(c for c in common if c not in figures.CONFIG_ORDER))


def resolve_consistency_configs(cells, model, asked):
    """Which configs the within-model figure spans: the asked-for ones, or the preferred
    three that this file actually holds, or whatever quantized cells exist."""
    if asked:
        return list(asked)
    have = [c.config for c in cells if c.model == model and c.config != "fp"]
    have = list(dict.fromkeys(have))
    pref = [c for c in CONSISTENCY_PREF if c in have]
    if len(pref) >= 2:
        return pref
    ordered = ([c for c in figures.CONFIG_ORDER if c in have]
               + [c for c in have if c not in figures.CONFIG_ORDER])
    return ordered[:3]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--features", required=True, help="features.npz from the extract stage")
    p.add_argument("--out", required=True)
    p.add_argument("--teacher", default="teacher",
                   help="model whose FP cell ranks the dimensions and anchors the figure")
    p.add_argument("--student", default=None,
                   help="default: the first non-teacher model in the file")
    p.add_argument("--reference", default=None, metavar="MODEL:CONFIG",
                   help="the cell that ranks the dimensions, anchors every panel (solid, "
                        "grey) and is the unit of the shift columns (default: <teacher>:fp)")
    p.add_argument("--models", nargs="+", default=None,
                   help="models drawn at each config, in legend order (default: --teacher "
                        "and --student)")
    p.add_argument("--no-fp", action="store_true",
                   help="draw only each model's quantized cell, not its own FP cell too")
    p.add_argument("--name", nargs="*", default=[], metavar="MODEL=LABEL",
                   help="legend/CSV label for a model (default: the model's key)")
    p.add_argument("--config", default="w4a4", help="the quantized config to compare at")
    p.add_argument("--configs", nargs="*", default=None,
                   help="several configs, one figure each; 'all' = every quantized config "
                        "all drawn models hold. Overrides --config.")
    p.add_argument("--scheme", default=None,
                   help="PTQ scheme, when the file holds more than one (default ptq_best)")
    p.add_argument("--n-dims", type=int, default=10)
    p.add_argument("--ncol", type=int, default=5)
    p.add_argument("--consistency-model", default=None,
                   help="model for the within-model figure (default: --student)")
    p.add_argument("--consistency-configs", nargs="*", default=None,
                   help=f"configs it spans, FP always included "
                        f"(default: {'/'.join(CONSISTENCY_PREF)} where present)")
    p.add_argument("--no-consistency", action="store_true",
                   help="skip the within-model figure")
    p.add_argument("--grid-configs", nargs="*", default=["w4a4", "w2a4"],
                   help="rows of the paper figure (marginals_density_grid), top to bottom; "
                        "configs no drawn model holds are skipped")
    p.add_argument("--grid-dims", type=int, default=5,
                   help="columns of the paper figure: the top-N variance dimensions")
    p.add_argument("--no-grid", action="store_true", help="skip the paper figure")
    p.add_argument("--label", default="",
                   help="figure title, e.g. 'Pillar-0'; the config is appended")
    p.add_argument("--format", default="png", choices=("png", "pdf"))
    _slurm.add_argument(p)
    args = p.parse_args(argv)
    if _slurm.handle(args, "marginals"):
        return

    z = open_features(args.features)
    # Floor nets are untrained controls, not models whose marginals are in
    # question: left out of everything here.
    floors = {str(f) for f in z["floor_models"]} if "floor_models" in z.files else set()
    cells = [c for c in load_cells(z) if c.model not in floors]
    present = list(dict.fromkeys(c.model for c in cells))
    ref_model, ref_config = parse_reference(args.reference, args.teacher)
    if args.models:
        models = list(dict.fromkeys(args.models))
        student = args.student or next((m for m in models if m != ref_model), None)
    else:
        student = args.student
        if student is None:
            rest = [m for m in present if m != args.teacher]
            if not rest:
                sys.exit(f"[marginals] no student model in the file; have {present}")
            student = rest[0]
            print(f"[marginals] --student not given, using {student!r} of {rest}")
        models = [args.teacher, student]
    for m in [ref_model, *models]:
        if m not in present:
            sys.exit(f"[marginals] model {m!r} absent; have {present}")
    names = parse_names(args.name)

    ref_cell = pick_cell(cells, ref_model, ref_config,
                         None if ref_config == "fp" else args.scheme)
    X_ref = z[ref_cell.key].astype(np.float64)
    n_dims = min(args.n_dims, X_ref.shape[1])
    dims, share = top_dims(X_ref, n_dims)
    ref_sd = X_ref[:, dims].std(0)
    n, D = X_ref.shape
    ref_label = f"{names.get(ref_model, ref_model)} {ref_config}"

    print(f"[marginals] {n} scans, D={D} | dimensions {list(map(int, dims))}")
    print(f"[marginals] top-{n_dims} carry {share:.1%} of {ref_label} variance "
          f"(a flat spectrum would give {n_dims / D:.1%})")

    os.makedirs(args.out, exist_ok=True)
    titles = [f"dim {int(d)}  ·  var rank {j + 1}" for j, d in enumerate(dims)]
    head = f"{args.label + ' ' if args.label else ''}final-embedding marginals"
    colors = model_colors(ref_model, models)

    for config in resolve_configs(cells, models, args.configs, args.config):
        chosen = comparison_cells(cells, ref_cell, models, config, args.scheme,
                                  with_fp=not args.no_fp)
        series = [Series(f"{names.get(c.model, c.model)} {c.config}",
                         z[c.key].astype(np.float64)[:, dims], colors[c.model],
                         c != ref_cell and is_dashed(c.config)) for c in chosen]
        check_commensurable(series)

        csv_path = os.path.join(args.out, f"marginals_{config}.csv")
        summary_table(series, dims, ref_sd, share).to_csv(csv_path, index=False)
        print(f"[marginals] wrote {csv_path}")
        path = os.path.join(args.out, f"marginals_density_{config}.{args.format}")
        draw(series, dims, titles, path=path, title=f"{head}, {config}", ncol=args.ncol)
        print(f"[marginals] wrote {path}")

    if not args.no_grid:
        # ── paper figure: configs as rows, top dimensions as columns ─────────────
        gdims, _ = top_dims(X_ref, min(args.grid_dims, D))
        held = set.intersection(*({c.config for c in cells if c.model == m}
                                  for m in models))
        gcfgs = [c for c in args.grid_configs if c in held]
        skipped = [c for c in args.grid_configs if c not in held]
        if skipped:
            print(f"[marginals] grid: skipping {skipped}, not held by every drawn model")
        rows = []
        for config in gcfgs:
            chosen = comparison_cells(cells, ref_cell, models, config, args.scheme,
                                      with_fp=not args.no_fp)
            # The row label carries the config, so a quantized curve is named by its
            # model alone; FP cells keep "FP" so the legend reads the same in every row.
            rows.append((config, [
                Series(names.get(c.model, c.model)
                       + ("" if c.config == config else f" {display_config(c.config)}"),
                       z[c.key].astype(np.float64)[:, gdims], colors[c.model],
                       c != ref_cell and is_dashed(c.config)) for c in chosen]))
        if rows:
            path = os.path.join(args.out, f"marginals_density_grid.{args.format}")
            draw_grid(rows, gdims, path=path)
            print(f"[marginals] wrote {path} (rows {gcfgs}, dims {list(map(int, gdims))})")

    summ = summarize_marginals(z, cells, present, dims, args.scheme)
    csv_path = os.path.join(args.out, "marginals_summary.csv")
    summ.to_csv(csv_path, index=False)
    print(f"[marginals] median over the top-{n_dims} dims, vs each model's OWN FP:")
    print(summ.round(3).to_string(index=False))
    print(f"[marginals] wrote {csv_path}")

    rsumm = summarize_vs_reference(z, cells, list(dict.fromkeys([ref_model, *models])),
                                   dims, X_ref[:, dims], ref_label, args.scheme)
    csv_path = os.path.join(args.out, "marginals_summary_reference.csv")
    rsumm.to_csv(csv_path, index=False)
    print(f"[marginals] median over the top-{n_dims} dims, vs the reference {ref_label}:")
    print(rsumm.round(3).to_string(index=False))
    print(f"[marginals] wrote {csv_path}")

    if args.no_consistency:
        return

    # ── within-model consistency: one model, FP against several configs ───────
    cmodel = args.consistency_model or student
    if cmodel not in present:
        sys.exit(f"[marginals] --consistency-model {cmodel!r} absent; have {present}")
    cfgs = resolve_consistency_configs(cells, cmodel, args.consistency_configs)
    if not cfgs:
        print(f"[marginals] no quantized configs for {cmodel}; skipping the "
              f"consistency figure")
        return
    picked = [pick_cell(cells, cmodel, "fp", None)] + [
        pick_cell(cells, cmodel, cfg, args.scheme) for cfg in cfgs]
    # FP is the muted solid reference and the configs take palette slots in the order
    # given, so severity reads left to right in the legend as well as on the panel.
    # Labelled by config alone: every series here is the same model, which the title
    # already names, so repeating it four times in the legend costs width and says nothing.
    cseries = [Series(c.config, z[c.key].astype(np.float64)[:, dims],
                      figures.TEACHER_COLOR if i == 0
                      else figures.PALETTE[(i - 1) % len(figures.PALETTE)],
                      is_dashed(c.config))
               for i, c in enumerate(picked)]
    check_commensurable(cseries)
    print(f"[marginals] consistency: {cmodel} across fp + {cfgs}")

    csv_path = os.path.join(args.out, f"marginals_consistency_{cmodel}.csv")
    summary_table(cseries, dims, ref_sd, share).to_csv(csv_path, index=False)
    print(f"[marginals] wrote {csv_path}")
    path = os.path.join(args.out,
                        f"marginals_density_consistency_{cmodel}.{args.format}")
    draw(cseries, dims, titles, path=path,
         title=f"{head}: {cmodel} across configs", ncol=args.ncol)
    print(f"[marginals] wrote {path}")


if __name__ == "__main__":
    main()

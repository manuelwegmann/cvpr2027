"""Figure: published Pillar-0 and Merlin under post-training quantization (test AUROC).

Reads <out>/quant/probe_results.csv (written by `python -m bbc.quant probe`) and writes
<out>/quant/quant_auroc.{pdf,png}. From addons/backbone_compare:

    python -m bbc.quant_figure --out runs/backbone_compare

(a) Mean test AUROC over the admitted conditions per precision, as columns from 0.5
    (chance). Pillar-0 was quantized at W4A4 only. No interval: conditions differ widely
    in difficulty, so an interval over conditions hides the paired change that (b) shows.
(b) Per-condition change from full precision (quantized - FP), one dot per condition; the
    bar and the tick label give the mean.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = {"pillar0": ("Pillar-0", "#2a78d6"), "merlin": ("Merlin", "#eb6834")}
ORDER = ["fp", "w4a4", "w3a3", "w2a4"]
LABEL = {"fp": "FP", "w4a4": "W4A4", "w3a3": "W3A3", "w2a4": "W2A4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEED = 0
CHANCE = 0.5


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelcolor=INK, width=0.6, length=3)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the backbone comparison's output folder")
    args = ap.parse_args(argv)
    qdir = Path(args.out) / "quant"
    r = pd.read_csv(qdir / "probe_results.csv")
    if r["error"].notna().any():
        raise SystemExit(f"[figure] {r['error'].notna().sum()} probe rows carry an error")
    a = r.pivot_table(index="condition", columns=["model", "precision"], values="auroc")
    n_cond = len(a)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelcolor": INK, "text.color": INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6),
                                   gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.32})

    # (a) mean AUROC per precision: grouped columns, Pillar-0 left of Merlin. A precision
    # only one model was run at gets a single, centred column. Columns start at 0.5
    # (chance), so their height is the AUROC above chance.
    w, gap = 0.42, 0.04
    for i, p in enumerate(ORDER):
        present = [m for m in MODELS if (m, p) in a.columns]
        for j, m in enumerate(present):
            name, col = MODELS[m]
            off = 0.0 if len(present) == 1 else (j - 0.5) * (w + gap)
            v = a[(m, p)].mean()
            ax1.bar(i + off, v - CHANCE, w, bottom=CHANCE, color=col, zorder=2,
                    label=name if p == "fp" else None)
            ax1.text(i + off, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6,
                     color=INK2)
    ax1.set_xticks(range(len(ORDER)), [LABEL[p] for p in ORDER])
    ax1.set_xlim(-0.6, len(ORDER) - 0.4)
    ax1.set_ylim(CHANCE, 1.0)
    ax1.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.2)
    ax1.set_ylabel(f"Test AUROC (mean of {n_cond} conditions)")
    ax1.set_title("(a) Mean AUROC", loc="left", fontsize=8, color=INK)
    style(ax1)

    # (b) per-condition change from FP
    groups = [("pillar0", "w4a4"), ("merlin", "w4a4"), ("merlin", "w3a3"), ("merlin", "w2a4")]
    for i, (m, p) in enumerate(groups):
        name, col = MODELS[m]
        d = (a[(m, p)] - a[(m, "fp")]).to_numpy()
        jit = np.random.default_rng(SEED + i).uniform(-0.18, 0.18, len(d))
        ax2.scatter(i + jit, d, s=14, color=col, alpha=0.75, edgecolor="white",
                    linewidth=0.5, zorder=3)
        ax2.hlines(d.mean(), i - 0.3, i + 0.3, color=INK, lw=1.5, zorder=4)
        # The mean, in a row above the dots (clear of every group).
        ax2.text(i, 0.045, f"{d.mean():+.3f}".replace("-", "\u2212"), ha="center",
                 va="bottom", fontsize=7, color=INK2)
    ax2.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax2.set_xticks(range(len(groups)), [f"{MODELS[m][0]}\n{LABEL[p]}" for m, p in groups])
    ax2.set_xlim(-0.5, len(groups) - 0.5)
    lo = min((a[(m, p)] - a[(m, "fp")]).min() for m, p in groups)
    ax2.set_ylim(lo - 0.02, 0.075)
    ax2.set_ylabel("AUROC change from FP")
    ax2.set_title("(b) Change from FP", loc="left", fontsize=8,
                  color=INK)
    style(ax2)

    for ext in ("pdf", "png"):
        fig.savefig(qdir / f"quant_auroc.{ext}", bbox_inches="tight", dpi=300)
    print(f"[figure] wrote {qdir / 'quant_auroc.pdf'} and .png ({n_cond} conditions)")


if __name__ == "__main__":
    main()

"""Paper version of the Merlin principal-subspace figure (rsqr_eval.subspace), as a PDF that
spans the text width at the top of a portrait A4 page.

Reads the CSVs `python -m rsqr_eval.subspace` already wrote; computes nothing new and leaves
`subspace.png` alone. Differences from `subspace.draw`:
  * no figure title, no panel titles and no footer text (the caption carries them);
  * (b) panels in the order w8a8, w4a4, w2a8, w2a4, in one row, left to right;
  * (b) legend reads "teacher" (the no-update teacher) and "PRoSD student".

    python addons/privbn_lowbit/plot_subspace_paper.py \
        [--report runs/privbn_lowbit_teacher_noupdate/subspace/report] [--out subspace_paper.pdf]
"""

import argparse
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.ticker import NullLocator             # noqa: E402

from rsqr_eval import figures                         # noqa: E402
from rsqr_eval.subspace import (                      # noqa: E402
    PCA, RAW, VAR_COLOR, VAR_DASH, log_rolling_median, mean_probes)

REPORT = "runs/privbn_lowbit_teacher_noupdate/subspace/report"
CONFIGS = ["w8a8", "w4a4", "w2a8", "w2a4"]
# Drawn in this order, so the student sits on top; legend lists the teacher first.
MODELS = [("noupdate", "teacher"), ("sampled", "PRoSD student")]
COLORS = {"sampled": figures.PALETTE[0], "noupdate": figures.PALETTE[1]}
TEXT_WIDTH_IN = 6.875                                  # CVPR \textwidth; A4 portrait fits it

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5})


def _frame(ax, ylabel, fs=7.5):
    ax.set_facecolor("white")
    ax.set_ylabel(ylabel, color=figures.INK_2, fontsize=fs)
    ax.grid(True, axis="y", color=figures.GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(figures.GRID)
    ax.tick_params(colors=figures.INK_MUTED, labelsize=6.5, length=2.5, pad=2)


def _log_k_axis(ax, ks, D, lo):
    ax.set_xscale("log")
    ax.set_xlim(lo, D * 1.15)
    ax.set_xticks(list(ks))
    ax.set_xticklabels([str(int(k)) for k in ks])
    ax.xaxis.set_minor_locator(NullLocator())
    for k in ks:
        ax.axvline(k, color=figures.GRID, lw=0.6, zorder=0)


def draw(mean, rho, path):
    ks = sorted(int(k) for k in mean[mean.probe == PCA].k)
    D = int(rho.k.max())
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 3.9), facecolor="white")
    outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.38,
                             left=0.10, right=0.905, top=0.99, bottom=0.085)

    # (a) teacher fp: probe on its top-k components; cumulative variance on the twin axis.
    ax = fig.add_subplot(outer[0])
    _frame(ax, "test AUROC,\nmean over conditions")
    pca = mean[mean.probe == PCA].sort_values("k")
    raw = mean[mean.probe == RAW]
    ax.plot(pca.k, pca.auc_mean, color=figures.INK_2, lw=1.4, marker="o", ms=3.5, zorder=3,
            label="top-k components")
    if not raw.empty:
        ax.axhline(float(raw.auc_mean.iloc[0]), color=figures.INK_MUTED, lw=1.0,
                   ls=(0, (2, 2)), label="unprojected features")
    _log_k_axis(ax, ks, D, ks[0] / 1.25)
    ax.set_xlabel("principal component k (log scale)", color=figures.INK_2, fontsize=7.5,
                  labelpad=2)
    ax2 = ax.twinx()
    ax2.plot(pca.k, pca.cum_var, color=VAR_COLOR, lw=1.2, ls=VAR_DASH, marker="s", ms=3,
             label="cumulative variance explained")
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("cumulative variance\nexplained", color=VAR_COLOR, fontsize=7.5)
    ax2.tick_params(axis="y", colors=VAR_COLOR, labelsize=6.5, length=2.5, pad=2)
    for side in ("top", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_color(VAR_COLOR)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="lower right", frameon=False)

    # (b) rho_k per config, one row.
    inner = outer[1].subgridspec(1, len(CONFIGS), wspace=0.12)
    axes = []
    for i, cfg in enumerate(CONFIGS):
        axb = fig.add_subplot(inner[0, i], sharey=axes[0] if axes else None)
        axes.append(axb)
        _frame(axb, r"$\rho_k$ vs teacher fp" if i == 0 else "")
        for m, label in MODELS:
            r = rho[(rho.model == m) & (rho.config == cfg)].sort_values("k")
            if r.empty:
                raise SystemExit(f"no rho rows for {m} at {cfg}")
            axb.scatter(r.k, r.rho, s=1.0, color=COLORS[m], alpha=0.18, linewidths=0,
                        zorder=2, rasterized=True)
            axb.plot(r.k, log_rolling_median(r.rho.to_numpy()), color=COLORS[m], lw=1.3,
                     zorder=3, label=label)
        axb.axhline(0, color=figures.INK_MUTED, lw=0.5, zorder=1)
        axb.set_ylim(-0.32, 1.02)
        _log_k_axis(axb, [10, 100, D], D, 0.9)
        for k in ks:
            axb.axvline(k, color=figures.GRID, lw=0.6, zorder=0)
        if i:
            axb.tick_params(labelleft=False)
    axes[0].legend(fontsize=6.5, loc="lower left", frameon=False, handlelength=1.6)
    fig.supxlabel("principal component k (log scale)", color=figures.INK_2, fontsize=7.5,
                  y=0.005)
    fig.align_ylabels([ax, axes[0]])
    fig.savefig(path, facecolor="white", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--report", default=REPORT)
    p.add_argument("--out", default="subspace_paper.pdf",
                   help="file name inside --report (or an absolute path)")
    args = p.parse_args(argv)
    mean = mean_probes(pd.read_csv(os.path.join(args.report, "subspace_probes.csv")))
    rho = pd.read_csv(os.path.join(args.report, "subspace_rho.csv"))
    path = os.path.join(args.report, args.out)
    draw(mean, rho, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

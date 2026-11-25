"""Figure: the private-BN pilot. Published Merlin and the two RSQR students, probe AUROC.

Reads <out>/eval/probe_results.csv (written by `python -m bn_pilot eval`) and writes
<out>/bn_pilot_auroc.{pdf,png}. From rsqr_gefion/:

    PYTHONPATH=addons/bn_pilot:addons/backbone_compare:addons/backbone_compare/.pylib:. \
      .venv/bin/python -m bn_figure --out runs/bn_pilot2

(a) Mean AUROC over the admitted conditions per model and precision, as columns from 0.5
    (chance). Only the published model is evaluated at FP (the students' FP is not part
    of the pilot's evaluation).
(b) Change from the published model at the same precision, per condition (dots) and mean
    (bar, number). Paired: every model and precision of a condition uses the same folds.

Evaluation as in the pilot: Merlin's official val scans not used for early stopping,
nested-CV linear probe, the training quantizer (README "Evaluation").
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bbc.quant_figure import CHANCE, INK, INK2, style

ARMS = {"published": ("Published", "#9a9893"), "shared": ("Shared BN", "#1baf7a"),
        "private": ("Private BN", "#6250d6")}
CELLS = ["fp", "w8a8", "w6a6", "w4a4"]
LABEL = {"fp": "FP", "w8a8": "W8A8", "w6a6": "W6A6", "w4a4": "W4A4"}
SEED = 0


def minus(s):
    return s.replace("-", "−")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the pilot's output folder")
    args = ap.parse_args(argv)
    out = Path(args.out)
    r = pd.read_csv(out / "eval" / "probe_results.csv")
    a = r.pivot_table(index="condition", columns=["model", "cell"], values="auroc")
    if a.isna().any().any():
        raise SystemExit("[figure] a (model, cell) is missing a condition; means would not pair")
    n_cond, n_scans = len(a), int((r.n_pos + r.n_neg).max())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelcolor": INK, "text.color": INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6),
                                   gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})

    # (a) mean AUROC: grouped columns per precision, value printed vertically above each.
    w, gap = 0.27, 0.03
    for i, c in enumerate(CELLS):
        present = [m for m in ARMS if (m, c) in a.columns]
        k = len(present)
        for j, m in enumerate(present):
            name, col = ARMS[m]
            off = (j - (k - 1) / 2) * (w + gap)
            v = a[(m, c)].mean()
            ax1.bar(i + off, v - CHANCE, w, bottom=CHANCE, color=col, zorder=2,
                    label=name if c == "w8a8" else None)
            ax1.text(i + off, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6,
                     color=INK2, rotation=90)
    ax1.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax1.set_xlim(-0.6, len(CELLS) - 0.4)
    ax1.set_ylim(CHANCE, 1.0)
    ax1.set_ylabel(f"AUROC (mean of {n_cond} conditions)")
    ax1.set_title("(a) Mean AUROC", loc="left", fontsize=8, color=INK)
    style(ax1)

    # (b) per-condition change from published at the same precision.
    qcells = [c for c in CELLS if c != "fp"]
    lo = 0.0
    for i, c in enumerate(qcells):
        for j, m in enumerate(("shared", "private")):
            name, col = ARMS[m]
            x0 = i + (j - 0.5) * 0.46
            d = (a[(m, c)] - a[("published", c)]).to_numpy()
            lo = min(lo, d.min())
            jit = np.random.default_rng(SEED + 10 * i + j).uniform(-0.09, 0.09, len(d))
            ax2.scatter(x0 + jit, d, s=12, color=col, alpha=0.8, edgecolor="white",
                        linewidth=0.5, zorder=3)
            ax2.hlines(d.mean(), x0 - 0.15, x0 + 0.15, color=INK, lw=1.5, zorder=4)
            ax2.text(x0, 0.985, minus(f"{d.mean():+.3f}"), ha="center", va="top",
                     fontsize=6, color=INK2, transform=ax2.get_xaxis_transform())
    ax2.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax2.set_xticks(range(len(qcells)), [LABEL[c] for c in qcells])
    ax2.set_xlim(-0.5, len(qcells) - 0.5)
    hi = max((a[(m, c)] - a[("published", c)]).max() for m in ("shared", "private")
             for c in qcells)
    span = hi - lo
    ax2.set_ylim(lo - 0.06 * span, hi + 0.16 * span)    # headroom for the mean row
    ax2.set_ylabel("AUROC change from published")
    ax2.set_title("(b) Change from published, same precision", loc="left", fontsize=8,
                  color=INK)
    style(ax2)

    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=3, fontsize=7, handlelength=1.2, columnspacing=1.5)

    for ext in ("pdf", "png"):
        fig.savefig(out / f"bn_pilot_auroc.{ext}", bbox_inches="tight", dpi=300)
    print(f"[figure] wrote {out / 'bn_pilot_auroc.pdf'} and .png "
          f"({n_cond} conditions, up to {n_scans} scans per condition)")


if __name__ == "__main__":
    main()

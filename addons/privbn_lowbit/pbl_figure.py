"""Figure: published Merlin vs the private-BN RSQR student, probe AUROC down to W2A4.

The layout and style of addons/bn_pilot/bn_figure.py. Reads
<out>/eval_qw/probe_results.csv (written by `python -m privbn_lowbit probe`) and writes
<out>/eval_qw/privbn_lowbit_auroc.{pdf,png}. From rsqr_gefion/:

    PYTHONPATH=addons/privbn_lowbit:addons/bn_pilot:addons/backbone_compare:addons/backbone_compare/.pylib:. \
      .venv/bin/python -m pbl_figure --out runs/privbn_lowbit

(a) Mean test AUROC over the admitted conditions per model and precision, as columns from
    0.5 (chance). Both models are evaluated at FP (the student with the published BN
    statistics).
(b) The student's change from the published model at the same precision, per condition
    (dots) and mean (bar, number). Paired: every model and precision of a condition uses
    the same folds.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bbc.quant_figure import CHANCE, INK, INK2, style

EVAL_DIR = "eval_qw"
ARMS = {"teacher": ("Published", "#9a9893"), "student": ("Private BN", "#6250d6")}
CELLS = ["fp", "w8a8", "w4a4", "w2a8", "w2a4"]
LABEL = {"fp": "FP", "w8a8": "W8A8", "w4a4": "W4A4", "w2a8": "W2A8", "w2a4": "W2A4"}
SEED = 0


def minus(s):
    return s.replace("-", "−")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the experiment's output folder")
    args = ap.parse_args(argv)
    out = Path(args.out) / EVAL_DIR
    r = pd.read_csv(out / "probe_results.csv")
    a = r.pivot_table(index="condition", columns=["model", "cell"], values="auroc")
    if a.isna().any().any():
        raise SystemExit("[figure] a (model, cell) is missing a condition; means would not pair")
    n_cond = len(a)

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
                    label=name if c == "fp" else None)
            ax1.text(i + off, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6,
                     color=INK2, rotation=90)
    ax1.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax1.set_xlim(-0.6, len(CELLS) - 0.4)
    ax1.set_ylim(CHANCE, 1.0)
    ax1.set_ylabel(f"AUROC (mean of {n_cond} conditions)")
    ax1.set_title("(a) Mean AUROC", loc="left", fontsize=8, color=INK)
    style(ax1)

    # (b) per-condition change from published at the same precision.
    name, col = ARMS["student"]
    lo, hi = 0.0, 0.0
    for i, c in enumerate(CELLS):
        d = (a[("student", c)] - a[("teacher", c)]).to_numpy()
        lo, hi = min(lo, d.min()), max(hi, d.max())
        jit = np.random.default_rng(SEED + 10 * i).uniform(-0.09, 0.09, len(d))
        ax2.scatter(i + jit, d, s=12, color=col, alpha=0.8, edgecolor="white",
                    linewidth=0.5, zorder=3)
        ax2.hlines(d.mean(), i - 0.15, i + 0.15, color=INK, lw=1.5, zorder=4)
        ax2.text(i, 0.985, minus(f"{d.mean():+.3f}"), ha="center", va="top",
                 fontsize=6, color=INK2, transform=ax2.get_xaxis_transform())
    ax2.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax2.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax2.set_xlim(-0.5, len(CELLS) - 0.5)
    span = hi - lo
    ax2.set_ylim(lo - 0.06 * span, hi + 0.16 * span)    # headroom for the mean row
    ax2.set_ylabel("AUROC change from published")
    ax2.set_title("(b) Change from published, same precision", loc="left", fontsize=8,
                  color=INK)
    style(ax2)

    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=len(ARMS), fontsize=7, handlelength=1.2, columnspacing=1.5)

    for ext in ("pdf", "png"):
        fig.savefig(out / f"privbn_lowbit_auroc.{ext}", bbox_inches="tight", dpi=300)
    print(f"[figure] wrote {out / 'privbn_lowbit_auroc.pdf'} and .png ({n_cond} conditions)")


if __name__ == "__main__":
    main()

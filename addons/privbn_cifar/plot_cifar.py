"""Figure: the RSQR student vs the teacher run through training without weight updates, on
CIFAR-10. The layout of addons/privbn_lowbit/plot_noupdate.py, with test top-1 accuracy
instead of AUROC and the 10 classes as the conditions.

(a) Test top-1 accuracy per model and precision, columns from chance (0.1).
(b) The student's change from the no-update teacher at the same precision: per class the
    change in test accuracy on that class (dots), and the mean over classes (bar, number
    above its cloud), which equals the top-1 change (1,000 test images per class).

From probe_results.csv alone (top1, acc_class0..9). No random-init floor: there is no
random-init ResNet-18 evaluation.

From rsqr_gefion/:

    PYTHONPATH=addons/backbone_compare:. \
      .venv/bin/python addons/privbn_cifar/plot_cifar.py --out runs/privbn_cifar10_e5
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bbc.quant_figure import INK, INK2, style

ARMS = {"noupdate": ("Teacher, no weight updates", "#9a9893"),
        "student": ("PRoSD, sampled bit widths", "#6250d6")}
CELLS = ["fp", "w8a8", "w4a4", "w2a8", "w2a4"]
LABEL = {"fp": "FP", "w8a8": "W8A8", "w4a4": "W4A4", "w2a8": "W2A8", "w2a4": "W2A4"}
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship",
           "truck"]
SEED = 0
CHANCE = 0.1                    # 10 balanced classes
FIGSIZE = (7.4, 2.7)


def minus(s):
    return s.replace("-", "−")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the run folder, e.g. runs/privbn_cifar10_e5")
    ev = Path(ap.parse_args().out) / "eval"
    pr = pd.read_csv(ev / "probe_results.csv")
    acc_cols = [f"acc_class{k}" for k in range(len(CLASSES))]
    a, top1 = {}, {}
    for m in ARMS:
        r = pr[pr.model == m].set_index("cell").loc[CELLS]
        a[m] = pd.DataFrame(r[acc_cols].to_numpy().T, index=CLASSES, columns=CELLS)
        top1[m] = r["top1"]
        if a[m].isna().any().any():
            raise SystemExit(f"[figure] {m}: a (cell, class) is missing")
        if not np.allclose(a[m].mean().to_numpy(), top1[m].to_numpy(), atol=1e-12):
            raise SystemExit(f"[figure] {m}: mean of per-class accuracy != top-1")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelcolor": INK, "text.color": INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE,
                                   gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})
    w, gap = 0.36, 0.03
    for i, c in enumerate(CELLS):
        for j, m in enumerate(ARMS):
            name, col = ARMS[m]
            off = (j - 0.5) * (w + gap)
            v = top1[m][c]
            ax1.bar(i + off, v - CHANCE, w, bottom=CHANCE, color=col, zorder=2,
                    label=name if i == 0 else None)
            ax1.text(i + off, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=5.5,
                     color=INK2, rotation=90)
    ax1.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax1.set_xlim(-0.6, len(CELLS) - 0.4)
    ax1.set_ylim(CHANCE, 1.0)
    ax1.set_ylabel("Test top-1 accuracy")
    ax1.set_title("(a) Top-1 accuracy", loc="left", fontsize=8, color=INK)
    style(ax1)

    lo, hi = 0.0, 0.0
    col = ARMS["student"][1]
    for i, c in enumerate(CELLS):
        d = (a["student"][c] - a["noupdate"][c]).to_numpy()
        lo, hi = min(lo, d.min()), max(hi, d.max())
        jit = np.random.default_rng(SEED + 10 * i).uniform(-0.12, 0.12, len(d))
        ax2.scatter(i + jit, d, s=11, color=col, alpha=0.85, edgecolor="white",
                    linewidth=0.5, zorder=3)
        ax2.hlines(d.mean(), i - 0.18, i + 0.18, color=INK, lw=1.4, zorder=4)
        ax2.text(i, 0.985, minus(f"{d.mean():+.3f}"), ha="center", va="top",
                 fontsize=6, color=INK2, transform=ax2.get_xaxis_transform())
    ax2.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax2.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax2.set_xlim(-0.5, len(CELLS) - 0.5)
    span = hi - lo
    ax2.set_ylim(lo - 0.06 * span, hi + 0.16 * span)
    ax2.set_ylabel("Accuracy change from teacher")
    ax2.set_title("(b) Change from teacher, same precision", loc="left", fontsize=8,
                  color=INK)
    style(ax2)

    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=len(h), fontsize=7, handlelength=1.2, columnspacing=1.5)
    stem = ev / "noupdate_vs_student_acc"
    for ext in ("pdf", "png"):
        fig.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=300)
    print(f"[figure] wrote {stem}.pdf and .png")
    print(pd.DataFrame({ARMS[k][0]: v for k, v in top1.items()}).T.round(4).to_string())
    d = {c: a["student"][c] - a["noupdate"][c] for c in CELLS}
    print("student − noupdate, classes higher: " +
          ", ".join(f"{c} {int((d[c] > 0).sum())}/{len(CLASSES)}" for c in CELLS))


if __name__ == "__main__":
    main()

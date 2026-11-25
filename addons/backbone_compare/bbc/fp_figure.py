"""Figure: the four published CT encoders at full precision against their random floors.

Reads <out>/probe_results.csv (written by `python -m bbc probe`; Merlin's official test
split, nested-CV probe) and writes <out>/fp_random_auroc.{pdf,png}. From
addons/backbone_compare:

    python -m bbc.fp_figure --out runs/backbone_compare

Per model, two columns: the published weights (solid) and the same network with random
weights (light), each the mean test AUROC over the admitted conditions. Columns start at
0.5 (chance). The tick label gives the gain, pretrained minus random. Models are ordered
by their pretrained AUROC. Pillar-0 and Merlin keep the colors of the quantization figure.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd

from bbc.quant_figure import CHANCE, INK, INK2, style

MODELS = {"merlin": ("Merlin", "#eb6834"), "pillar0": ("Pillar-0", "#2a78d6"),
          "nnfoundation_vit": ("nnFoundation-ViT", "#1baf7a"),
          "nnfoundation_cnn": ("nnFoundation-CNN", "#eda100")}
PRETRAINED, RANDOM = "pretrained", "random_s0"
TINT = 0.35                      # random-init column: the model color at 35 % on white


def tint(hex_color, a=TINT):
    r, g, b = mcolors.to_rgb(hex_color)
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the backbone comparison's output folder")
    args = ap.parse_args(argv)
    out = Path(args.out)
    r = pd.read_csv(out / "probe_results.csv")
    a = r.pivot_table(index="condition", columns=["model", "init"], values="auroc")
    missing = [(m, i) for m in MODELS for i in (PRETRAINED, RANDOM) if (m, i) not in a.columns]
    if missing:
        raise SystemExit(f"[figure] no results for {missing}")
    if a[[(m, i) for m in MODELS for i in (PRETRAINED, RANDOM)]].isna().any().any():
        raise SystemExit("[figure] a model is missing a condition; the means would not pair")
    n_cond = len(a)
    order = sorted(MODELS, key=lambda m: -a[(m, PRETRAINED)].mean())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelcolor": INK, "text.color": INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    w, gap = 0.38, 0.04
    ticks = []
    for i, m in enumerate(order):
        name, col = MODELS[m]
        pre, rnd = a[(m, PRETRAINED)].mean(), a[(m, RANDOM)].mean()
        for off, v, c in ((-(w + gap) / 2, pre, col), ((w + gap) / 2, rnd, tint(col))):
            ax.bar(i + off, v - CHANCE, w, bottom=CHANCE, color=c, zorder=2)
            ax.text(i + off, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=6,
                    color=INK2)
        ticks.append(f"{name}\ngain +{pre - rnd:.3f}")
    # Legend in neutral gray: solid = published weights, light = random weights.
    ax.bar(0, 0, 0, color="#52514e", label="Pretrained")
    ax.bar(0, 0, 0, color=tint("#52514e"), label="Random init")
    ax.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.2)
    ax.set_xticks(range(len(order)), ticks, fontsize=7)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_ylim(CHANCE, 1.0)
    ax.set_ylabel(f"Test AUROC (mean of {n_cond} conditions)")
    style(ax)

    for ext in ("pdf", "png"):
        fig.savefig(out / f"fp_random_auroc.{ext}", bbox_inches="tight", dpi=300)
    print(f"[figure] wrote {out / 'fp_random_auroc.pdf'} and .png ({n_cond} conditions)")


if __name__ == "__main__":
    main()

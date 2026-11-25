"""Figure: published Merlin vs both RSQR students with their training activation ranges.

The layout of pbl_figure.py, with the follow-up of README "Follow-up: activation ranges from
training" (2026-11-25) worked in. Both students use their checkpoint's training observers as
activation ranges (`extract --ranges observers`) and private BN per cell:

  sampled   trained private statistics at every cell,
            runs/privbn_lowbit/eval_qw_obs_ranges
  fixed     trained at W2A4 (own statistics there), statistics estimated after training at
            W8A8/W4A4/W2A8, runs/privbn_lowbit_fixed_w2a4/eval_qw_obs_ranges_estimated_bn
FP uses the published statistics for every model. The teacher is calibrated as in eval_qw/;
its rows of the two evaluations are checked to be identical.

(a) Mean test AUROC over the 21 conditions per model and precision, columns from 0.5.
(b) Each student's change from the published model at the same precision, per condition
    (dots) and mean (bar, number above its cloud). Paired: same folds per condition.

Writes runs/privbn_lowbit/eval_qw_obs_ranges/obs_ranges_auroc.{pdf,png}. From rsqr_gefion/:

    PYTHONPATH=addons/privbn_lowbit:addons/backbone_compare:addons/backbone_compare/.pylib:. \
      .venv/bin/python addons/privbn_lowbit/plot_obs_ranges.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bbc.quant_figure import CHANCE, INK, INK2, style

R = Path(__file__).resolve().parents[2] / "runs"
EVALS = {"sampled": R / "privbn_lowbit" / "eval_qw_obs_ranges",
         "fixed": R / "privbn_lowbit_fixed_w2a4" / "eval_qw_obs_ranges_estimated_bn"}
ARMS = {"teacher": ("Published", "#9a9893"),
        "sampled": ("RSQR, sampled bit widths", "#6250d6"),
        "fixed": ("RSQR, fixed W2A4", "#eb6834")}
CELLS = ["fp", "w8a8", "w4a4", "w2a8", "w2a4"]
LABEL = {"fp": "FP", "w8a8": "W8A8", "w4a4": "W4A4", "w2a8": "W2A8", "w2a4": "W2A4"}
OUT = EVALS["sampled"] / "obs_ranges_auroc"
SEED = 0


def minus(s):
    return s.replace("-", "−")


def load():
    t = {k: pd.read_csv(d / "probe_results.csv") for k, d in EVALS.items()}
    for k, df in t.items():
        if df["error"].notna().any():
            raise SystemExit(f"[figure] {k}: probe errors")
    piv = lambda df, m: df[df.model == m].pivot(index="condition", columns="cell",
                                                values="auroc")[CELLS]
    a = {"teacher": piv(t["sampled"], "teacher")}
    if not piv(t["fixed"], "teacher").equals(a["teacher"]):
        raise SystemExit("[figure] the teacher rows of the two evaluations differ")
    for k in EVALS:
        a[k] = piv(t[k], "student")
    for k, v in a.items():
        if v.isna().any().any() or set(v.index) != set(a["teacher"].index):
            raise SystemExit(f"[figure] {k}: a (cell, condition) is missing; means would not pair")
        a[k] = v.loc[a["teacher"].index]
    return a


def main():
    a = load()
    n_cond = len(a["teacher"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelcolor": INK, "text.color": INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.7),
                                   gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})

    # (a) mean AUROC: three columns per precision, value printed vertically above each.
    w, gap = 0.25, 0.025
    for i, c in enumerate(CELLS):
        for j, m in enumerate(ARMS):
            name, col = ARMS[m]
            off = (j - 1) * (w + gap)
            v = a[m][c].mean()
            ax1.bar(i + off, v - CHANCE, w, bottom=CHANCE, color=col, zorder=2,
                    label=name if c == "fp" else None)
            ax1.text(i + off, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=5.5,
                     color=INK2, rotation=90)
    ax1.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax1.set_xlim(-0.6, len(CELLS) - 0.4)
    ax1.set_ylim(CHANCE, 1.0)
    ax1.set_ylabel(f"AUROC (mean of {n_cond} conditions)")
    ax1.set_title("(a) Mean AUROC", loc="left", fontsize=8, color=INK)
    style(ax1)

    # (b) per-condition change from published at the same precision, one cloud per student.
    lo, hi = 0.0, 0.0
    for i, c in enumerate(CELLS):
        for j, m in enumerate(("sampled", "fixed")):
            col = ARMS[m][1]
            x0 = i + (j - 0.5) * 0.36
            d = (a[m][c] - a["teacher"][c]).to_numpy()
            lo, hi = min(lo, d.min()), max(hi, d.max())
            jit = np.random.default_rng(SEED + 10 * i + j).uniform(-0.07, 0.07, len(d))
            ax2.scatter(x0 + jit, d, s=10, color=col, alpha=0.85, edgecolor="white",
                        linewidth=0.5, zorder=3)
            ax2.hlines(d.mean(), x0 - 0.11, x0 + 0.11, color=INK, lw=1.4, zorder=4)
            ax2.text(x0, 0.985, minus(f"{d.mean():+.3f}"), ha="center", va="top",
                     fontsize=5.5, color=INK2, rotation=90,
                     transform=ax2.get_xaxis_transform())
    ax2.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax2.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax2.set_xlim(-0.5, len(CELLS) - 0.5)
    span = hi - lo
    ax2.set_ylim(lo - 0.06 * span, hi + 0.22 * span)    # headroom for the mean row
    ax2.set_ylabel("AUROC change from published")
    ax2.set_title("(b) Change from published, same precision", loc="left", fontsize=8,
                  color=INK)
    style(ax2)

    h, lab = ax1.get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=len(ARMS), fontsize=7, handlelength=1.2, columnspacing=1.5)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", bbox_inches="tight", dpi=300)
    print(f"[figure] wrote {OUT}.pdf and .png ({n_cond} conditions)")
    print(pd.DataFrame({ARMS[k][0]: v.mean() for k, v in a.items()}).T.round(3).to_string())


if __name__ == "__main__":
    main()

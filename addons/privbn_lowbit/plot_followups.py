"""Teacher vs sampled student vs fixed-W2A4 student with recalibrated BN (2026-11-24).

Fixed student: BN statistics re-estimated per cell after training (`bnstats`) at
W8A8/W4A4/W2A8, trained at W2A4. Reads the probe results of the five evaluations (all are
checked for consistent teacher rows) and writes
runs/privbn_lowbit_fixed_w2a4/followups_auroc.{png,pdf}. Mean = mean test AUROC over the
21 conditions.

  python addons/privbn_lowbit/plot_followups.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2] / "runs"
S, F = R / "privbn_lowbit", R / "privbn_lowbit_fixed_w2a4"
EVALS = {
    "sampled": S / "eval_qw",                          # trained private BN at every cell
    "sampled_pub": S / "eval_qw_w8a8w4a4_published",   # published BN at W8A8, W4A4
    "fixed_pub": F / "eval_qw",                        # published BN except W2A4 (trained)
    "fixed_w2a4bn": F / "eval_qw_w2a8_from_w2a4",      # W2A8 with W2A4's statistics
    "fixed_est": F / "eval_qw_estimated_bn",           # estimated private BN at W8A8/W4A4/W2A8
}
CELLS = ["fp", "w8a8", "w4a4", "w2a8", "w2a4"]
LAB = {c: c.upper() if c != "fp" else "FP" for c in CELLS}
GREY, VIOLET, ORANGE = "#9a9893", "#6250d6", "#eb6834"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
OUT = F / "followups_auroc"


def load():
    t = {k: pd.read_csv(d / "probe_results.csv") for k, d in EVALS.items()}
    for k, df in t.items():
        assert df["error"].isna().all(), k
        assert df.groupby(["model", "cell"]).size().eq(21).all(), k
    teach = [df[df.model == "teacher"].set_index(["cell", "condition"]).auroc for df in t.values()]
    assert all(np.array_equal(teach[0].sort_index(), x.sort_index()) for x in teach[1:])
    stud = {k: df[df.model == "student"].pivot(index="condition", columns="cell", values="auroc")
            for k, df in t.items()}
    teacher = t["sampled"][t["sampled"].model == "teacher"].pivot(
        index="condition", columns="cell", values="auroc")
    return teacher, stud


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    teacher, st = load()
    mt, ms, mf = teacher.mean(), st["sampled"].mean(), st["fixed_est"].mean()
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left"})
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(CELLS))
    w = 0.26
    series = [("Teacher (published BN)", mt, GREY),
              ("Sampled student (private BN per cell)", ms, VIOLET),
              ("Fixed-W2A4 student (recalibrated BN per cell)", mf, ORANGE)]
    for i, (lab, v, c) in enumerate(series):
        xs = x + (i - 1) * w
        ax.bar(xs, v[CELLS].values, w - 0.03, color=c, label=lab)
        for xx, vv in zip(xs, v[CELLS].values):
            ax.text(xx, vv + 0.005, f"{vv:.3f}", ha="center", va="bottom", rotation=90,
                    fontsize=8, color=INK2)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(x, [LAB[c] for c in CELLS])
    ax.set_ylabel("Test AUROC (mean of 21 conditions)")
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False,
              fontsize=8.5, handlelength=1.2, columnspacing=1.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=200, bbox_inches="tight")
    print(f"{OUT}.png")
    rows = {"teacher": mt, "sampled": ms, "fixed_recalibrated": mf}
    print(pd.DataFrame(rows).T[CELLS].round(4).to_string())


if __name__ == "__main__":
    main()

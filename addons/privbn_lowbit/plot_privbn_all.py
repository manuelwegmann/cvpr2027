"""Teacher, fixed-W2A4 student and sampled student, each with per-cell private BN (2026-11-25).

  teacher_est   published Merlin weights, BN statistics estimated per cell (`bnstats`),
                runs/privbn_lowbit_teacher_estbn/eval_qw
  fixed         trained at W2A4 (own statistics there), estimated at W8A8/W4A4/W2A8,
                runs/privbn_lowbit_fixed_w2a4/eval_qw_estimated_bn
  sampled       trained private statistics at every cell, runs/privbn_lowbit/eval_qw
FP uses the published statistics for all three. The published-BN teacher is drawn as a grey
dash per cell for reference. Mean = mean test AUROC over the 21 conditions. The teacher rows
of all three evaluations are checked to be identical. Writes
runs/privbn_lowbit_teacher_estbn/privbn_all_auroc.{png,pdf}.

  python addons/privbn_lowbit/plot_privbn_all.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[2] / "runs"
EVALS = {
    "teacher_est": (R / "privbn_lowbit_teacher_estbn" / "eval_qw", "teacher_est"),
    "fixed": (R / "privbn_lowbit_fixed_w2a4" / "eval_qw_estimated_bn", "student"),
    "sampled": (R / "privbn_lowbit" / "eval_qw", "student"),
}
CELLS = ["fp", "w8a8", "w4a4", "w2a8", "w2a4"]
LAB = {c: c.upper() if c != "fp" else "FP" for c in CELLS}
SERIES = [("teacher_est", "Teacher (private BN, estimated)", "#2a78d6"),
          ("fixed", "Fixed-W2A4 student (private BN; estimated off W2A4)", "#eb6834"),
          ("sampled", "Sampled student (private BN, trained)", "#6250d6")]
GREY, INK, INK2, GRID = "#9a9893", "#0b0b0b", "#52514e", "#e6e5e1"
OUT = R / "privbn_lowbit_teacher_estbn" / "privbn_all_auroc"


def load():
    t = {k: pd.read_csv(d / "probe_results.csv") for k, (d, _) in EVALS.items()}
    for k, df in t.items():
        assert df["error"].isna().all(), k
        assert df.groupby(["model", "cell"]).size().eq(21).all(), k
    teach = [df[df.model == "teacher"].set_index(["cell", "condition"]).auroc.sort_index()
             for df in t.values()]
    assert all(np.array_equal(teach[0], x) for x in teach[1:]), "teacher rows differ"
    piv = lambda df, m: df[df.model == m].pivot(index="condition", columns="cell", values="auroc")
    models = {k: piv(t[k], m) for k, (_, m) in EVALS.items()}
    models["teacher"] = piv(t["teacher_est"], "teacher")
    assert all(set(v.index) == set(models["teacher"].index) for v in models.values())
    return models


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    m = load()
    means = {k: v[CELLS].mean() for k, v in m.items()}
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(CELLS))
    w = 0.26
    for i, (k, lab, c) in enumerate(SERIES):
        xs = x + (i - 1) * w
        v = means[k].values
        ax.bar(xs, v - 0.5, w - 0.03, bottom=0.5, color=c, label=lab, zorder=2)
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 0.005, f"{vv:.3f}", ha="center", va="bottom", rotation=90,
                    fontsize=8, color=INK2, zorder=4,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
    pub = means["teacher"].values
    ax.hlines(pub, x - 1.5 * w, x + 1.5 * w, color=GREY, lw=1.6, ls=(0, (3, 2)), zorder=3,
              label="Teacher (published BN)")
    ax.set_ylim(0.5, 1.0)
    ax.set_xlim(-0.6, len(CELLS) - 0.4)
    ax.set_xticks(x, [LAB[c] for c in CELLS])
    ax.set_ylabel("Test AUROC (mean of 21 conditions)")
    style(ax)
    h, l = ax.get_legend_handles_labels()
    h, l = h[1:] + h[:1], l[1:] + l[:1]             # published reference last
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, frameon=False,
              fontsize=8.5, handlelength=1.6, columnspacing=1.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}.{ext}", dpi=200, bbox_inches="tight")
    print(f"{OUT}.png")
    print(pd.DataFrame(means).T[CELLS].round(4).to_string())


if __name__ == "__main__":
    main()

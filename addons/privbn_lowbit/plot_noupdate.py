"""Figure: the sampled RSQR student vs the teacher run through training without weight updates.

The layout of plot_obs_ranges.py, against the teacher run through training without weight
updates (`train --no-weight-updates`). Both models are evaluated the same way: private BN per cell formed during the (same) training loop, activation ranges from the
checkpoint's training observers (`extract --ranges observers`), FP with the published
statistics.

  teacher   published Merlin weights, statistics and ranges from the no-update run,
            runs/privbn_lowbit_teacher_noupdate/eval_qw_obs_ranges (model "student")
  sampled   runs/privbn_lowbit/eval_qw_obs_ranges (model "student")
The published teacher's rows of the two evaluations are checked to be identical (same folds).

(a) Mean test AUROC over the 21 conditions per model and precision, columns from 0.5. Shaded:
    below randomly initialised Merlin (backbone_compare's `random_s0`, FP, the same 21
    conditions and test scans; its probe is nested CV on the test split, not fit on val as
    here, so the floor is approximate).
(b) The student's change from the no-update teacher at the same precision, per condition
    (dots) and mean (bar, number above its cloud). Paired: same folds per condition.

Writes runs/privbn_lowbit_teacher_noupdate/eval_qw_obs_ranges/noupdate_vs_sampled_auroc.{pdf,png}.

--setup a2_1pass: the same figure for the a2_1pass student (w 2-8 x a 2-8, one pass) against
the teacher run through that training without weight updates, at fp and its 8 cells:
  teacher   runs/privbn_lowbit_a2_1pass_noupdate/eval_qw_obs_ranges (model "student")
  sampled   runs/privbn_lowbit_a2_1pass/eval_qw (model "student")
Writes runs/privbn_lowbit_a2_1pass_noupdate/eval_qw_obs_ranges/noupdate_vs_sampled_auroc.{pdf,png}.

--setup main3: the sampled student trained for 3 passes (main3) against the same student
trained for 1 pass (the main run) as the reference, at fp and the 4 main cells; (b) is the
3-pass student's change from the 1-pass one:
  reference runs/privbn_lowbit/eval_qw_obs_ranges (model "student")
  sampled   runs/privbn_lowbit_main3/eval_qw (model "student")
Writes runs/privbn_lowbit_main3/eval_qw/one_vs_three_passes_auroc.{pdf,png}.

--setup noupdate_main3: the main figure with the 3-pass student (main3) in place of the
1-pass one, against the same no-update teacher, at fp and the 4 main cells:
  teacher   runs/privbn_lowbit_teacher_noupdate/eval_qw_obs_ranges (model "student")
  sampled   runs/privbn_lowbit_main3/eval_qw (model "student")
Writes runs/privbn_lowbit_teacher_noupdate/eval_qw_obs_ranges/noupdate_vs_main3_auroc.{pdf,png}.

--setup ctrate: the same pair on CT-RATE (chest CT from another site, probes refit there),
the no-update teacher against the 3-pass student (main3), at W8A8, W4A4, W2A4 (no fp), both
from one evaluation:
  teacher   runs/privbn_lowbit_ctrate/quant (model "noupdate")
  sampled   runs/privbn_lowbit_ctrate/quant (model "main3")
No random-init floor in (a): there is no random-init Merlin evaluation on CT-RATE.
Writes runs/privbn_lowbit_ctrate/quant/noupdate_vs_main3_auroc.{pdf,png}.

--setup low_1pass_a2mirror: the low_1pass student (w 2-4 x a 2-4, one pass) against the
a2_1pass no-update teacher (statistics and ranges formed over w 2-8 x a 2-8; not this
setup's own mirror, which has not run), at fp and the 5 low_1pass cells:
  teacher   runs/privbn_lowbit_a2_1pass_noupdate/eval_qw_obs_ranges (model "student")
  sampled   runs/privbn_lowbit_low_1pass/eval_qw (model "student")
Writes runs/privbn_lowbit_low_1pass/eval_qw/a2noupdate_vs_low_1pass_auroc.{pdf,png}.

--setup main3_fixed: the fixed-W2A4 student (1 pass, every step at W2A4; W8A8/W4A4/W2A8
with statistics estimated after training, training ranges) against the 3-pass sampled
student (main3) as the reference, at fp and the 4 main cells; (b) is the fixed student's
change from main3:
  reference runs/privbn_lowbit_main3/eval_qw (model "student")
  sampled   runs/privbn_lowbit_fixed_w2a4/eval_qw_obs_ranges_estimated_bn (model "student")
Writes runs/privbn_lowbit_fixed_w2a4/eval_qw_obs_ranges_estimated_bn/main3_vs_fixed_w2a4_auroc.{pdf,png}.

--setup low_1pass_fixed_w2a2: the fixed-W2A2 student (1 pass, every step at W2A2; W4A4,
W2A4, W4A2, W3A3 with statistics estimated after training, training ranges) against the
low_1pass student (w 2-4 x a 2-4, 1 pass) as the reference, at fp and the 5 low_1pass
cells; (b) is the fixed student's change from low_1pass:
  reference runs/privbn_lowbit_low_1pass/eval_qw (model "student")
  sampled   runs/privbn_lowbit_fixed_w2a2/eval_qw_estimated_bn (model "student")
Writes runs/privbn_lowbit_fixed_w2a2/eval_qw_estimated_bn/low_1pass_vs_fixed_w2a2_auroc.{pdf,png}.

From rsqr_gefion/:

    PYTHONPATH=addons/privbn_lowbit:addons/backbone_compare:addons/backbone_compare/.pylib:. \
      .venv/bin/python addons/privbn_lowbit/plot_noupdate.py [--setup a2_1pass|main3|noupdate_main3|ctrate|low_1pass_a2mirror|main3_fixed|low_1pass_fixed_w2a2]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bbc.quant_figure import CHANCE, INK, INK2, style

R = Path(__file__).resolve().parents[2] / "runs"
EVALS = {"teacher": R / "privbn_lowbit_teacher_noupdate" / "eval_qw_obs_ranges",
         "sampled": R / "privbn_lowbit" / "eval_qw_obs_ranges"}
RANDOM = R / "backbone_compare" / "probe_results.csv"
ARMS = {"teacher": ("Teacher, no weight updates", "#9a9893"),
        "sampled": ("PRoSD, sampled bit widths", "#6250d6")}
CELLS = ["fp", "w8a8", "w4a4", "w2a8", "w2a4"]
LABEL = {"fp": "FP", "w8a8": "W8A8", "w4a4": "W4A4", "w2a8": "W2A8", "w2a4": "W2A4"}
OUT = EVALS["teacher"] / "noupdate_vs_sampled_auroc"
SEED = 0
FIGSIZE = (7.4, 2.7)
REF_WORD = "teacher"            # what (b) measures the change from
OUT_NAME = "noupdate_vs_sampled_auroc"
MODEL_OF = None                 # ctrate: {arm: model name} in one probe_results.csv
OUT_IN = "teacher"              # the arm whose folder the figure goes into

# --setup: which pair of runs. 'main' is the module defaults above.
SETUPS = {
    "a2_1pass": dict(
        EVALS={"teacher": R / "privbn_lowbit_a2_1pass_noupdate" / "eval_qw_obs_ranges",
               "sampled": R / "privbn_lowbit_a2_1pass" / "eval_qw"},
        ARMS={"teacher": ("Teacher, no weight updates", "#9a9893"),
              "sampled": ("PRoSD, sampled bit widths (w 2–8 × a 2–8)", "#6250d6")},
        CELLS=[*CELLS, "w8a2", "w4a2", "w2a2", "w3a3"],
        LABEL={**LABEL, "w8a2": "W8A2", "w4a2": "W4A2", "w2a2": "W2A2", "w3a3": "W3A3"},
        FIGSIZE=(11.0, 2.9)),
    "main3": dict(
        EVALS={"teacher": R / "privbn_lowbit" / "eval_qw_obs_ranges",
               "sampled": R / "privbn_lowbit_main3" / "eval_qw"},
        ARMS={"teacher": ("PRoSD, 1 pass (1,896 steps)", "#a99ee6"),
              "sampled": ("PRoSD, 3 passes (5,688 steps)", "#6250d6")},
        REF_WORD="1 pass", OUT_NAME="one_vs_three_passes_auroc"),
    "noupdate_main3": dict(
        EVALS={"teacher": R / "privbn_lowbit_teacher_noupdate" / "eval_qw_obs_ranges",
               "sampled": R / "privbn_lowbit_main3" / "eval_qw"},
        ARMS={"teacher": ("Teacher, no weight updates", "#9a9893"),
              "sampled": ("PRoSD, sampled bit widths (3 passes)", "#6250d6")},
        OUT_NAME="noupdate_vs_main3_auroc"),
    "ctrate": dict(
        EVALS={"teacher": R / "privbn_lowbit_ctrate" / "quant",
               "sampled": R / "privbn_lowbit_ctrate" / "quant"},
        MODEL_OF={"teacher": "noupdate", "sampled": "main3"},
        ARMS={"teacher": ("Teacher, no weight updates", "#9a9893"),
              "sampled": ("PRoSD, sampled bit widths (3 passes)", "#6250d6")},
        CELLS=["w8a8", "w4a4", "w2a4"], RANDOM=None, FIGSIZE=(5.6, 2.7),
        OUT_NAME="noupdate_vs_main3_auroc"),
    "low_1pass_a2mirror": dict(
        EVALS={"teacher": R / "privbn_lowbit_a2_1pass_noupdate" / "eval_qw_obs_ranges",
               "sampled": R / "privbn_lowbit_low_1pass" / "eval_qw"},
        ARMS={"teacher": ("Teacher, no weight updates (w 2–8 × a 2–8 run)", "#9a9893"),
              "sampled": ("PRoSD, sampled bit widths (w 2–4 × a 2–4)", "#6250d6")},
        CELLS=["fp", "w4a4", "w2a4", "w4a2", "w2a2", "w3a3"],
        LABEL={**LABEL, "w4a2": "W4A2", "w2a2": "W2A2", "w3a3": "W3A3"},
        FIGSIZE=(8.4, 2.8), OUT_IN="sampled", OUT_NAME="a2noupdate_vs_low_1pass_auroc"),
    "main3_fixed": dict(
        EVALS={"teacher": R / "privbn_lowbit_main3" / "eval_qw",
               "sampled": R / "privbn_lowbit_fixed_w2a4" / "eval_qw_obs_ranges_estimated_bn"},
        ARMS={"teacher": ("PRoSD, sampled bit widths (3 passes)", "#6250d6"),
              "sampled": ("PRoSD, fixed W2A4 (1 pass)", "#1f8a70")},
        REF_WORD="3-pass student", OUT_IN="sampled", OUT_NAME="main3_vs_fixed_w2a4_auroc"),
    "low_1pass_fixed_w2a2": dict(
        EVALS={"teacher": R / "privbn_lowbit_low_1pass" / "eval_qw",
               "sampled": R / "privbn_lowbit_fixed_w2a2" / "eval_qw_estimated_bn"},
        ARMS={"teacher": ("PRoSD, sampled bit widths (w 2–4 × a 2–4)", "#6250d6"),
              "sampled": ("PRoSD, fixed W2A2", "#1f8a70")},
        CELLS=["fp", "w4a4", "w2a4", "w4a2", "w2a2", "w3a3"],
        LABEL={**LABEL, "w4a2": "W4A2", "w2a2": "W2A2", "w3a3": "W3A3"},
        FIGSIZE=(8.4, 2.8), REF_WORD="sampled student", OUT_IN="sampled",
        OUT_NAME="low_1pass_vs_fixed_w2a2_auroc"),
}


def configure(setup):
    if setup == "main":
        return
    g = globals()
    g.update(SETUPS[setup])
    g["OUT"] = (EVALS["sampled"] if setup == "main3" else EVALS[OUT_IN]) / OUT_NAME


def minus(s):
    return s.replace("-", "−")


def load_one():
    """ctrate: both arms from one probe_results.csv (MODEL_OF), the same conditions."""
    df = pd.read_csv(EVALS["teacher"] / "probe_results.csv")
    if df["error"].notna().any():
        raise SystemExit("[figure] probe errors")
    a = {k: df[df.model == m].pivot(index="condition", columns="cell", values="auroc")[CELLS]
         for k, m in MODEL_OF.items()}
    idx = a["teacher"].index
    for k, v in a.items():
        if v.isna().any().any() or set(v.index) != set(idx):
            raise SystemExit(f"[figure] {k}: a (cell, condition) is missing; means would not pair")
        a[k] = v.loc[idx]
    return a


def load():
    if MODEL_OF:
        return load_one()
    t = {k: pd.read_csv(d / "probe_results.csv") for k, d in EVALS.items()}
    for k, df in t.items():
        if df["error"].notna().any():
            raise SystemExit(f"[figure] {k}: probe errors")
    piv = lambda df, m: df[df.model == m].pivot(index="condition", columns="cell",
                                                values="auroc")[CELLS]
    pub = piv(t["teacher"], "teacher")
    if not piv(t["sampled"], "teacher").loc[pub.index].equals(pub):
        raise SystemExit("[figure] the published teacher's rows of the two evaluations differ")
    a = {k: piv(t[k], "student") for k in EVALS}
    for k, v in a.items():
        if v.isna().any().any() or set(v.index) != set(pub.index):
            raise SystemExit(f"[figure] {k}: a (cell, condition) is missing; means would not pair")
        a[k] = v.loc[pub.index]
    return a


def random_floor(conds):
    b = pd.read_csv(RANDOM)
    b = b[(b.model == "merlin") & (b.init == "random_s0")].set_index("condition")
    if set(conds) - set(b.index) or b.loc[conds, "auroc"].isna().any():
        raise SystemExit("[figure] random-init Merlin lacks a condition of this evaluation")
    return float(b.loc[conds, "auroc"].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--setup", choices=("main", *SETUPS), default="main")
    configure(ap.parse_args().setup)
    a = load()
    floor = random_floor(list(a["teacher"].index)) if RANDOM else None
    n_cond = len(a["teacher"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelcolor": INK, "text.color": INK,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIGSIZE,
                                   gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})

    # (a) mean AUROC: two columns per precision, value printed vertically above each.
    w, gap = 0.36, 0.03
    for i, c in enumerate(CELLS):
        for j, m in enumerate(ARMS):
            name, col = ARMS[m]
            off = (j - 0.5) * (w + gap)
            v = a[m][c].mean()
            ax1.bar(i + off, v - CHANCE, w, bottom=CHANCE, color=col, zorder=2,
                    label=name if i == 0 else None)
            ax1.text(i + off, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=5.5,
                     color=INK2, rotation=90)
    if floor is not None:
        ax1.axhspan(CHANCE, floor, color="#d9d7d0", alpha=0.55, lw=0, zorder=3,
                    label=f"Below random-init Merlin ({floor:.3f})")
        ax1.axhline(floor, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax1.set_xticks(range(len(CELLS)), [LABEL[c] for c in CELLS])
    ax1.set_xlim(-0.6, len(CELLS) - 0.4)
    ax1.set_ylim(CHANCE, 1.0)
    ax1.set_ylabel(f"AUROC (mean of {n_cond} conditions)")
    ax1.set_title("(a) Mean AUROC", loc="left", fontsize=8, color=INK)
    style(ax1)

    # (b) per-condition change from the no-update teacher at the same precision.
    lo, hi = 0.0, 0.0
    col = ARMS["sampled"][1]
    for i, c in enumerate(CELLS):
        d = (a["sampled"][c] - a["teacher"][c]).to_numpy()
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
    ax2.set_ylim(lo - 0.06 * span, hi + 0.16 * span)    # headroom for the mean row
    ax2.set_ylabel(f"AUROC change from {REF_WORD}")
    ax2.set_title(f"(b) Change from {REF_WORD}, same precision", loc="left", fontsize=8,
                  color=INK)
    style(ax2)

    h, lab = ax1.get_legend_handles_labels()
    if floor is not None:
        h, lab = h[1:] + h[:1], lab[1:] + lab[:1]      # the models first, the floor last
    fig.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=len(h), fontsize=7, handlelength=1.2, columnspacing=1.5)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", bbox_inches="tight", dpi=300)
    print(f"[figure] wrote {OUT}.pdf and .png ({n_cond} conditions; random-init floor "
          f"{'none' if floor is None else f'{floor:.3f}'})")
    print(pd.DataFrame({ARMS[k][0]: v.mean() for k, v in a.items()}).T.round(3).to_string())


if __name__ == "__main__":
    main()

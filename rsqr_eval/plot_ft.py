"""Training trajectories for the QAT-initialization arm, one panel per bit-width.

    python -m rsqr_eval.plot_ft --runs 'runs/pillar0_ft/v3/qat_*' \
        --ceiling runs/pillar0_ft/v3/stage1 --out runs/pillar0_ft/v3/report/fig_training

Val AUROC (faint = each evaluation, solid = the moving average selection reads), plus the
two holdout points each run actually has -- the frozen head at step 0 (open) and the
selected checkpoint (filled).

What is NOT plotted, because the runs do not record it: holdout AUROC between those two
points, and train AUROC. Val (calib + dev) and holdout are different scan sets; they share
the AUROC axis because they are the same measure, not the same data.

The dashed line is the ceiling: Stage 1's full-precision finetune scored on the holdout.
Phase 1 (head only) is drawn at negative epochs so the backbone's training starts at 0.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _slurm                                   # noqa: E402

# Reference palette (dataviz skill, references/palette.md): categorical slots 1-2 and the
# light chart chrome. Identity is never carried by colour alone: legend + direct labels.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
ARM_COLOR = {"teacher": "#2a78d6", "student": "#eb6834"}
BACKBONE_NAME = {"pillar0": "Pillar-0", "merlin": "Merlin", "merlin_l2": "Merlin-l2",
                 "ctclip": "CT-CLIP"}


def arm_of(init):
    return "teacher" if "T_star" in init else "student"


def arm_label(init):
    if "T_star" in init:
        return "teacher (T*)"
    return f"RSQR student ({os.path.basename(os.path.dirname(init))})"


def load(d):
    r = json.load(open(os.path.join(d, "results.json")))
    spe = r["steps_per_epoch"]
    rows = []
    for t in r["trace"]:
        # phase 0 = step 0, phase 1 = head only (drawn in [-1, 0)), phase 2 = backbone
        if t["phase"] == 0:
            x = -1.0 if any(u["phase"] == 1 for u in r["trace"]) else 0.0
        elif t["phase"] == 1:
            x = -1.0 + t["step"] / spe
        else:
            x = t["step"] / spe
        rows.append({**t, "x": x})
    return r, rows, spe


def smooth(v, k):
    v = np.asarray([np.nan if a is None else a for a in v], float)
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        w = v[max(0, i - k + 1):i + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = w.mean()
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="finetune run dirs (globs ok)")
    ap.add_argument("--ceiling", default=None, help="Stage-1 FP run dir; drawn as the ceiling")
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--title", default=None)
    _slurm.add_argument(ap)
    args = ap.parse_args()
    if _slurm.handle(args, "plot_ft"):
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    dirs = sorted({d for p in args.runs for d in glob.glob(p)
                   if os.path.exists(os.path.join(d, "results.json"))})
    if not dirs:
        sys.exit(f"no runs matched {args.runs}")
    runs = [(d, *load(d)) for d in dirs]

    ceiling = None
    panels = []
    if args.ceiling:
        cr, crow, cspe = load(args.ceiling)
        ceiling = cr["holdout_auc_quant"]
        panels.append(("FP  (Stage 1, the ceiling)", [(args.ceiling, cr, crow, cspe)]))
    for cfg in sorted({r["config"] for _, r, _, _ in runs}, reverse=True):
        panels.append((cfg.upper(), [x for x in runs if x[1]["config"] == cfg]))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 4.9),
                             sharex=False, sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    cond = runs[0][1]["condition"]

    for col, (title, members) in enumerate(panels):
        ax = axes[0, col]
        style(ax)
        xmax = 0
        for d, r, rows, spe in members:
            arm, c = arm_of(r["init"]), ARM_COLOR[arm_of(r["init"])]
            x = np.array([t["x"] for t in rows])
            va = np.array([t["val_auc"] for t in rows])
            k = r["provenance"]["config"].get("window", 5)
            xmax = max(xmax, x.max())

            ax.plot(x, va, color=c, lw=0.8, alpha=0.30)
            ax.plot(x, smooth(va, k), color=c, lw=2.0, label=arm_label(r["init"]))

            # the two holdout points this run has
            ax.scatter([x[0]], [r["step0_holdout_auc"]], s=64, facecolor=SURFACE,
                       edgecolor=c, linewidth=2, zorder=5)
            bx = r["best_step"] / spe
            ax.scatter([bx], [r["holdout_auc_quant"]], s=64, color=c, zorder=6,
                       edgecolor=SURFACE, linewidth=2)
            ax.annotate(f"{r['holdout_auc_quant']:.3f}", (bx, r["holdout_auc_quant"]),
                        xytext=(6, 6 if arm == "student" else -12),
                        textcoords="offset points", fontsize=8, color=INK)
            ax.axvline(bx, color=c, lw=0.8, ls=":", alpha=0.7)


        ax.axvspan(-1, 0, color=GRID, alpha=0.5, lw=0)
        ax.set_xlim(-1.3, xmax + 0.3)
        if ceiling is not None:
            ax.axhline(ceiling, color=INK2, lw=1.2, ls="--")
            # Left end, above the line: the data sits below the ceiling there in every
            # panel, while the right end is where the selected-checkpoint labels land.
            ax.text(-1.25, ceiling + 0.002, f"FP ceiling {ceiling:.3f}", ha="left",
                    va="bottom", fontsize=8, color=INK2)
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=8)
        ax.set_xlabel("epochs of backbone training", fontsize=9, color=INK2)

    axes[0, 0].set_ylabel("AUROC", fontsize=9, color=INK2)

    ident = [Line2D([], [], color=ARM_COLOR["teacher"], lw=2, label="teacher (T*)"),
             Line2D([], [], color=ARM_COLOR["student"], lw=2, label="RSQR student")]
    enc = [Line2D([], [], color=INK2, lw=2, label="val AUROC, moving average (selection)"),
           Line2D([], [], color=INK2, lw=0.8, alpha=0.4, label="val AUROC, each evaluation"),
           Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=INK2,
                  markeredgewidth=2, markersize=8, label="holdout, frozen head (step 0)"),
           Line2D([], [], marker="o", ls="", color=INK2, markersize=8,
                  label="holdout, selected checkpoint"),
           Patch(facecolor=GRID, alpha=0.5, label="head-only phase")]
    fig.legend(handles=ident + enc, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.005), labelcolor=INK2)

    students = sorted({os.path.basename(os.path.dirname(r["init"]))
                       for _, r, _, _ in runs if arm_of(r["init"]) == "student"})
    sizes = {(r["n_train"], r["n_val"], r["n_test"]) for _, r, _, _ in runs}
    if len(sizes) != 1:
        sys.exit(f"runs disagree on split sizes {sizes}; they are not one comparison")
    n_tr, n_va, n_te = sizes.pop()
    model = runs[0][1]["provenance"]["config"].get("model", "")
    backbone = BACKBONE_NAME.get(model, model)
    fig.suptitle(args.title or
                 f"QAT teacher/student ({', '.join(students)}) — {backbone}, {cond} "
                 f"(train {n_tr}, val {n_va}, holdout {n_te})",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=160, facecolor=SURFACE)
    print(f"[plot_ft] wrote {args.out}.png / .pdf")


if __name__ == "__main__":
    main()

"""Figures for the QAT-initialization arm across seed replicates.

    python -m rsqr_eval.plot_ft_seeds --root runs/pillar0_seeds \
        --out runs/pillar0_seeds/ft_report

Two figures, in the visual language of `plot_ft` (the single-replicate pilot figure):

  fig_training_seeds   one panel per condition. Per arm: each replicate's smoothed val
                       AUROC (faint), their mean (bold, drawn only while every replicate
                       is still training), and the two holdout numbers each run has --
                       frozen head at step 0 (open) and the selected checkpoint (filled),
                       as mean +/- s.d. over replicates with each replicate's selected
                       point shown small. Dashed: the FP-finetune ceiling where one exists.
  fig_endpoint_seeds   student minus teacher holdout AUROC, at step 0 (frozen heads) and
                       after QAT, one line per replicate, mean +/- s.d. beside them.

Only replicates where BOTH arms finished are drawn, so every mean pairs the same runs.
Uncertainty is mean +/- s.d. over replicates (ddof=1), the project convention. Val (calib +
dev) and holdout are different scans that share the AUROC axis because they are the same
measure. EXPLORATORY arm, not pre-registered; the figures say so.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _slurm                                   # noqa: E402
from rsqr_eval.plot_ft import (ARM_COLOR, AXIS, GRID, INK, INK2,  # noqa: E402
                               MUTED, SURFACE, load, smooth, style)

CONDITION_LABEL = {"surgically_absent_gallbladder": "surgically absent gallbladder",
                   "renal_cyst": "renal cyst", "atelectasis": "atelectasis"}


def collect(root, config):
    """{condition: {"pairs": {rep: {arm: (r, rows, spe)}}, "ceiling": float|None,
    "missing": [rep...]}} for runs at `config`, complete pairs only."""
    out = {}
    for cdir in sorted(glob.glob(os.path.join(root, "r*", "ft", "*"))):
        cond, rep = os.path.basename(cdir), cdir.split(os.sep)[-3]
        if cond.startswith("stage0") or not os.path.isdir(cdir):
            continue
        c = out.setdefault(cond, {"pairs": {}, "ceiling": [], "missing": []})
        arms = {}
        for arm in ("teacher", "student"):
            d = os.path.join(cdir, f"qat_{config}_{arm}")
            if os.path.exists(os.path.join(d, "results.json")):
                arms[arm] = load(d)
        if len(arms) == 2:
            c["pairs"][rep] = arms
        else:
            c["missing"].append(rep)
        s1 = os.path.join(cdir, "stage1", "results.json")
        if os.path.exists(s1):
            c["ceiling"].append((rep, json.load(open(s1))["holdout_auc_quant"]))
    return out


def rep_key(r):
    return int(r[1:])


def sd(v):
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def draw_training(data, conds, config, out, title):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, len(conds), figsize=(4.9 * len(conds), 5.0), squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for col, cond in enumerate(conds):
        ax = axes[0, col]
        style(ax)
        pairs = data[cond]["pairs"]
        n = len(pairs)
        xmax, deltas = 0.0, []
        for arm in ("teacher", "student"):
            c = ARM_COLOR[arm]
            curves, frozen, sel_x, sel_y = [], [], [], []
            for rep in sorted(pairs, key=rep_key):
                r, rows, spe = pairs[rep][arm]
                x = np.array([t["x"] for t in rows])
                k = r["provenance"]["config"].get("window", 5)
                y = smooth([t["val_auc"] for t in rows], k)
                ax.plot(x, y, color=c, lw=0.8, alpha=0.28)
                curves.append((x, y))
                frozen.append(r["step0_holdout_auc"])
                sel_x.append(r["best_step"] / spe)
                sel_y.append(r["holdout_auc_quant"])
                xmax = max(xmax, x.max())
            # Mean curve only where every replicate still has data: past the first run's
            # end the mean would silently change membership and jump.
            end = min(x.max() for x, _ in curves)
            grid = np.linspace(-1.0, end, 400)
            m = np.mean([np.interp(grid, x, y) for x, y in curves], axis=0)
            ax.plot(grid, m, color=c, lw=2.2, zorder=4)

            off = -0.12 if arm == "teacher" else 0.12
            ax.errorbar([-1.0 + off], [np.mean(frozen)], yerr=[sd(frozen)], fmt="o",
                        ms=8, mfc=SURFACE, mec=c, mew=2, ecolor=c, elinewidth=1.4,
                        capsize=3, zorder=6)
            ax.scatter(sel_x, sel_y, s=18, color=c, alpha=0.45, zorder=5, lw=0)
            mx, my = float(np.mean(sel_x)), float(np.mean(sel_y))
            ax.errorbar([mx], [my], yerr=[sd(sel_y)], fmt="o", ms=8, color=c,
                        mec=SURFACE, mew=1.5, elinewidth=1.4, capsize=3, zorder=7)
            ax.annotate(f"{my:.3f}", (mx, my), xytext=(8, 7 if arm == "student" else -14),
                        textcoords="offset points", fontsize=8, color=INK)
            deltas = deltas or []
        d = [pairs[rp]["student"][0]["holdout_auc_quant"]
             - pairs[rp]["teacher"][0]["holdout_auc_quant"] for rp in pairs]
        # The ceiling's value goes in the title, not on the line: every spot along the
        # line is crossed by some replicate's curve in at least one panel.
        ceil, ceil_txt = data[cond]["ceiling"], ""
        if ceil:
            reps, vals = zip(*ceil)
            v = float(np.mean(vals))
            ax.axhline(v, color=INK2, lw=1.2, ls="--", zorder=2)
            ceil_txt = f"\nFP finetune ceiling {v:.3f} ({', '.join(reps)} only)"
        ax.axvspan(-1, 0, color=GRID, alpha=0.5, lw=0)
        ax.set_xlim(-1.35, xmax + 0.3)
        miss = data[cond]["missing"]
        ax.set_title(f"{CONDITION_LABEL.get(cond, cond)}\n"
                     f"Δ student − teacher {np.mean(d):+.3f} ± {sd(d):.3f}  (n={n}"
                     f"{'; pending ' + ', '.join(sorted(miss, key=rep_key)) if miss else ''})"
                     f"{ceil_txt}",
                     fontsize=10, color=INK, loc="left", pad=8)
        ax.set_xlabel("epochs of backbone training", fontsize=9, color=INK2)
    axes[0, 0].set_ylabel("AUROC", fontsize=9, color=INK2)

    ident = [Line2D([], [], color=ARM_COLOR["teacher"], lw=2.2, label="QAT from teacher (T*)"),
             Line2D([], [], color=ARM_COLOR["student"], lw=2.2, label="QAT from RSQR student")]
    enc = [Line2D([], [], color=INK2, lw=2.2, label="val AUROC, mean over replicates"),
           Line2D([], [], color=INK2, lw=0.8, alpha=0.4, label="val AUROC, each replicate"),
           Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK2, mew=2, ms=8,
                  label="holdout, frozen head (step 0), mean ± s.d."),
           Line2D([], [], marker="o", ls="", color=INK2, ms=8,
                  label="holdout, selected checkpoint, mean ± s.d."),
           Line2D([], [], marker="o", ls="", color=INK2, alpha=0.45, ms=5,
                  label="holdout, selected checkpoint, each replicate"),
           Line2D([], [], color=INK2, lw=1.2, ls="--", label="FP finetune ceiling (holdout)"),
           Patch(facecolor=GRID, alpha=0.5, label="head-only phase")]
    fig.legend(handles=ident + enc, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.005), labelcolor=INK2)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def draw_endpoint(data, conds, out, title):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(False, axis="x")
    for i, cond in enumerate(conds):
        pairs = data[cond]["pairs"]
        x0, x1 = 2 * i, 2 * i + 0.8
        g, d = [], []
        for rep in sorted(pairs, key=rep_key):
            (rt, _, _), (rs, _, _) = pairs[rep]["teacher"], pairs[rep]["student"]
            gi = rs["step0_holdout_auc"] - rt["step0_holdout_auc"]
            di = rs["holdout_auc_quant"] - rt["holdout_auc_quant"]
            g.append(gi)
            d.append(di)
            ax.plot([x0, x1], [gi, di], color=MUTED, lw=1.0, alpha=0.6, zorder=3)
            ax.scatter([x0, x1], [gi, di], s=16, color=MUTED, alpha=0.8, zorder=4, lw=0)
            ax.annotate(rep, (x1, di), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=MUTED, va="center")
        # Mean labels point AWAY from the replicate lines, so they never sit on a dot.
        for x, v, dx, ha in ((x0 - 0.22, g, -7, "right"), (x1 + 0.32, d, 7, "left")):
            ax.errorbar([x], [np.mean(v)], yerr=[sd(v)], fmt="o", ms=8, color=INK,
                        mec=SURFACE, mew=1.5, elinewidth=1.4, capsize=3, zorder=6)
            ax.annotate(f"{np.mean(v):+.3f}", (x, np.mean(v)), xytext=(dx, 0),
                        textcoords="offset points", fontsize=8, color=INK, ha=ha,
                        va="center")
        ax.text(x0 + 0.4, 1.0, f"{CONDITION_LABEL.get(cond, cond)}  (n={len(pairs)})",
                transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.axhline(0, color=AXIS, lw=1.2, zorder=1)
    ticks = [t for i in range(len(conds)) for t in (2 * i, 2 * i + 0.8)]
    ax.set_xticks(ticks, ["frozen head\n(step 0)", "after QAT"] * len(conds),
                  fontsize=8, color=INK2)
    ax.set_xlim(-0.75, 2 * len(conds) - 0.6)
    ax.set_ylabel("student − teacher holdout AUROC", fontsize=9, color=INK2)
    leg = [Line2D([], [], color=MUTED, lw=1.0, marker="o", ms=4, label="one replicate"),
           Line2D([], [], color=INK, ls="", marker="o", ms=8, label="mean ± s.d.")]
    fig.legend(handles=leg, frameon=False, fontsize=8, labelcolor=INK2, ncol=2,
               loc="lower center", bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="seeds directory holding rN/ft/")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--config", default="w4a4")
    ap.add_argument("--backbone", default="Pillar-0")
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
    if _slurm.handle(args, "plot_ft_seeds"):
        return

    import matplotlib
    matplotlib.use("Agg")

    data = collect(args.root, args.config)
    conds = [c for c in sorted(data) if data[c]["pairs"]]
    if not conds:
        sys.exit(f"no complete teacher/student pairs at {args.config} under {args.root}")
    n_total = sum(len(data[c]["pairs"]) for c in conds)
    n_missing = sum(len(data[c]["missing"]) for c in conds)
    status = (f"interim: {n_total} of {n_total + n_missing} replicate pairs"
              if n_missing else f"{n_total} replicate pairs")
    head = (f"QAT at {args.config.upper()} from the teacher vs from the RSQR student — "
            f"{args.backbone}, seed replicates ({status}; exploratory)")
    os.makedirs(args.out, exist_ok=True)
    draw_training(data, conds, args.config, os.path.join(args.out, "fig_training_seeds"),
                  head)
    draw_endpoint(data, conds, os.path.join(args.out, "fig_endpoint_seeds"),
                  f"Student − teacher holdout AUROC, before and after QAT at "
                  f"{args.config.upper()} — {args.backbone}\n({status}; exploratory)")
    print(f"[plot_ft_seeds] wrote fig_training_seeds / fig_endpoint_seeds (.png/.pdf) "
          f"to {args.out}")


if __name__ == "__main__":
    main()

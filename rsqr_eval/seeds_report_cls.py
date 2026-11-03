"""Cross-seed report for STL-10: the per-replicate analyses combined, descriptively.

    python -m rsqr_eval.seeds_report_cls \\
        --replicates runs/stl10_<backbone>/r{1,2,3,4,5}/grid \\
        --student s_rand --out runs/stl10_<backbone>/report --label "STL-10 ResNet18"

The multiclass sibling of `seeds_report`, as `analyze_cls` is of `analyze`. It reads what
the per-replicate stages already wrote -- no features are re-probed, so this is minutes on
a CPU:

    report/accuracy.csv                             analyze_cls      probes on PTQ features
    report/endpoints.csv                            analyze_cls      DiD and quantized gap
    report/spectrum/{spectrum,spectrum_summary}.csv spectrum         rho in the teacher-FP basis
    report/probe_rank_cls/probe_rank_cls_mean.csv   probe_rank_cls   probes on top-k PCs
    report/marginals/marginals_summary.csv          marginals        shift / SD ratio

A replicate or an arm that is missing is warned about and left out; `n` is printed beside
every number, so a partial report cannot pass for a complete one.

**Descriptive (METHOD F0, F2): mean +/- s.d. over replicates (ddof=1), everywhere, and
nothing else** -- no t-interval, no verdict, no "both required", no random-init floor or
signal retained. STL-10 is an ablation and support for theory, not a pre-registered test.
The quantities F2 names: DiD and the quantized gap (student - teacher) in top-1 accuracy at
w4a4 and w3a4, on the nested-C estimator (the swept one beside it), and rho@10 student -
teacher at W4A4.
"""

import argparse
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

from rsqr_eval import _slurm, figures
from rsqr_eval.seeds_report import (aggregate, caption_n, check, config_key, pivots,
                                    replicate_name, table)

ARMS = {
    "accuracy": "report/accuracy.csv",
    "endpoints": "report/endpoints.csv",
    "spectrum_summary": "report/spectrum/spectrum_summary.csv",
    "spectrum": "report/spectrum/spectrum.csv",
    "probe_rank_cls": "report/probe_rank_cls/probe_rank_cls_mean.csv",
    "marginals": "report/marginals/marginals_summary.csv",
}

# (metric, arm, value column, extra key beyond model/config), the shape seeds_report uses.
METRICS = [
    ("acc_nested", "accuracy", "acc_nested", None),
    ("acc", "accuracy", "acc", None),
    ("drop_from_own_fp_nested", "accuracy", "drop_from_own_fp_nested", None),
    ("did_nested", "ends", "did_nested", None),
    ("gap_nested", "ends", "gap_nested", None),
    ("did", "ends", "did", None),
    ("gap", "ends", "gap", None),
    ("rho_teacher_at_10", "spectrum_summary", "rho_teacher_at_10", None),
    ("rho_own_at_10", "spectrum_summary", "rho_own_at_10", None),
    ("rho_diff_at_10", "rho_diff", "rho_diff_at_10", None),
    ("rho_k", "spectrum", "rho_vs_teacher_fp", "k"),
    ("pc_probe_acc", "probe_rank_cls", "acc", "k"),
    ("marg_shift_own_sd", "marginals", "median_abs_shift_own_sd", None),
    ("marg_sd_ratio_own", "marginals", "median_sd_ratio_own", None),
]

DESCRIPTIVE = "Descriptive (METHOD F2)."


def load(dirs: List[str], models: List[str], scheme: str):
    """`{arm: long frame with a replicate column}` plus a list of what was missing.

    Rows are kept for `models` only (`student` for endpoints.csv) and, where a scheme
    column exists, for fp and `scheme` only.
    """
    frames: Dict[str, list] = {a: [] for a in ARMS}
    missing = []
    for d in dirs:
        rep = replicate_name(d)
        for arm, rel in ARMS.items():
            path = os.path.join(d, rel)
            if not os.path.exists(path):
                missing.append(f"{rep}: {arm} ({rel})")
                continue
            df = pd.read_csv(path)
            who = "student" if arm == "endpoints" else "model"
            df = df[df[who].isin(models)]
            if "scheme" in df.columns:
                df = df[df.scheme.isin(["fp", scheme])]
            df.insert(0, "replicate", rep)
            frames[arm].append(df)
    return {a: pd.concat(f, ignore_index=True) for a, f in frames.items() if f}, missing


def endpoint_arm(arms) -> Dict[str, pd.DataFrame]:
    """endpoints.csv (long) to one row per (replicate, student, config): did, gap,
    did_nested, gap_nested."""
    e = arms.get("endpoints")
    if e is None or e.empty:
        return {}
    e = e.assign(metric=e.endpoint + np.where(e.estimator == "nested", "_nested", ""))
    # pivot, not pivot_table: a duplicated row is an error, never silently averaged.
    wide = e.pivot(index=["replicate", "student", "config"], columns="metric",
                   values="value").reset_index().rename(columns={"student": "model"})
    wide.columns.name = None
    return {"ends": wide}


def rho_diff_arm(arms, teacher: str, student: str) -> Dict[str, pd.DataFrame]:
    """rho@10 (vs teacher FP) of the student minus the teacher's, per replicate and config:
    the geometry quantity F2 names at W4A4. Differenced within a replicate before averaging,
    so the s.d. is the spread of the difference, not of either term."""
    s = arms.get("spectrum_summary")
    if s is None or s.empty:
        return {}
    piv = s.pivot(index=["replicate", "config"], columns="model",
                  values="rho_teacher_at_10")
    if teacher not in piv.columns or student not in piv.columns:
        return {}
    d = (piv[student] - piv[teacher]).dropna().rename("rho_diff_at_10").reset_index()
    d.insert(1, "model", student)
    return {"rho_diff": d}


def endpoint_lines(agg, student: str, configs: List[str]) -> List[str]:
    """The F2 quantities, one line each: mean ± s.d. (n), nested first, swept beside."""
    def one(metric, cfg):
        r = agg[(agg.metric == metric) & (agg.model == student) & (agg.config == cfg)
                & agg.k.isna()]
        if r.empty:
            return "n/a"
        r = r.iloc[0]
        sd = f" ± {r['sd']:.4f}" if np.isfinite(r["sd"]) else ""
        return f"{r['mean']:+.4f}{sd} (n={int(r['n'])})"

    lines = []
    for cfg in configs:
        for name, m in (("DiD", "did"), ("quantized gap", "gap")):
            lines.append(f"  {name:>13s} at {cfg}: nested {one(m + '_nested', cfg)}   "
                         f"swept {one(m, cfg)}")
    lines.append(f"  rho@10 student - teacher at w4a4: {one('rho_diff_at_10', 'w4a4')}")
    return lines


def draw_all(agg, out, teacher, student, label, linear_max_k=200):
    models = [teacher, student]
    colors = figures.assign_colors(models, teacher)
    head = f"{label} - " if label else ""
    written = []

    def lines(metric, fname, title, ylabel, caption, hline=None, drop_fp=False):
        mean, sd = pivots(agg, metric, models)
        if mean is None:
            return
        if drop_fp:
            keep = [c for c in mean.columns if c != "fp"]
            mean, sd = mean[keep], sd[keep]
        path = os.path.join(out, fname)
        figures.series_lines(mean, title=head + title, ylabel=ylabel, path=path,
                             colors=colors, teacher=teacher,
                             caption=caption_n(agg, [metric], pilot=False) + DESCRIPTIVE + " "
                             + caption, hline=hline, yerr=sd)
        written.append(path)

    def bands(metric, fname, title, ylabel, caption):
        a = agg[(agg.metric == metric) & agg.model.isin(models)]
        if a.empty:
            return
        if (a.k > linear_max_k).any():
            # On a linear axis the k = D anchor squeezes every other point into the left of
            # the panel; drop it and say so.
            a = a[a.k <= linear_max_k]
            caption += (f" Shown up to k = {linear_max_k}; larger k is in "
                        f"seeds_summary.csv.")
        panels = {}
        for cfg in sorted(a.config.unique(), key=config_key):
            series = {}
            for m in models:
                s = a[(a.config == cfg) & (a.model == m)].sort_values("k")
                if not s.empty:
                    series[m] = (s.k.to_numpy(), s["mean"].to_numpy(), s.sd.to_numpy())
            panels[cfg] = series
        path = os.path.join(out, fname)
        figures.band_lines(panels, title=head + title, xlabel="k (teacher-FP PCs)",
                           ylabel=ylabel, path=path, colors=colors, teacher=teacher,
                           caption=caption_n(agg, [metric], pilot=False) + DESCRIPTIVE
                           + " " + caption, logx=False)
        written.append(path)

    lines("acc_nested", "fig_accuracy.png", "Probe top-1 accuracy on PTQ features",
          "top-1 accuracy (nested C)",
          "Multinomial probe, ptq_best, 5x5 CV with nested C within each replicate's "
          "holdout.")
    lines("drop_from_own_fp_nested", "fig_drop.png", "Accuracy lost to quantization",
          "drop from own FP top-1 (nested C)",
          "Positive = worse than the same model at FP.", hline=0.0, drop_fp=True)
    lines("rho_teacher_at_10", "fig_rho10.png", "Alignment with the teacher-FP top-10 PCs",
          "rho@10 vs teacher FP",
          "Mean per-image correlation with teacher-FP coordinates over its top-10 "
          "principal components.")
    bands("rho_k", "fig_rho_k.png", "Per-component alignment with teacher FP",
          "rho_k vs teacher FP",
          "Band = ± s.d. over replicates. Correlation of each cell's coordinate along "
          "teacher-FP PC k with the teacher's own.")
    bands("pc_probe_acc", "fig_pc_accuracy_k.png",
          "Probe top-1 accuracy inside the teacher-FP top-k subspace", "top-1 accuracy",
          "Band = ± s.d. over replicates. Probe refit on the leading k raw teacher-FP "
          "components; accuracy against k only, no retention.")
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replicates", nargs="+", required=True,
                   help="per-replicate grid directories (each holding features.npz and "
                        "report/)")
    p.add_argument("--out", required=True)
    p.add_argument("--teacher", default="teacher")
    p.add_argument("--student", required=True)
    p.add_argument("--scheme", default="ptq_best")
    p.add_argument("--endpoint-configs", default="w4a4,w3a4",
                   help="configs whose DiD and gap summary.txt leads with (METHOD F2)")
    p.add_argument("--label", default="")
    p.add_argument("--linear-max-k", type=int, default=200,
                   help="the k-curve figures stop here (linear axis)")
    _slurm.add_argument(p)
    args = p.parse_args(argv)
    if _slurm.handle(args, "seeds_report_cls"):
        return

    dirs = [d for d in args.replicates if os.path.isdir(d)]
    for d in sorted(set(args.replicates) - set(dirs)):
        print(f"[seeds_report_cls] WARNING: {d} does not exist; left out")
    if not dirs:
        sys.exit("[seeds_report_cls] no replicate directories")

    arms, missing = load(dirs, [args.teacher, args.student], args.scheme)
    ids = check(dirs, arms.get("accuracy"))
    for m in missing:
        print(f"[seeds_report_cls] missing {m}")
    arms.update(endpoint_arm(arms))
    arms.update(rho_diff_arm(arms, args.teacher, args.student))

    os.makedirs(args.out, exist_ok=True)
    for arm, df in arms.items():
        df.to_csv(os.path.join(args.out, f"seeds_{arm}.csv"), index=False)
    agg = aggregate(arms, METRICS)
    agg.to_csv(os.path.join(args.out, "seeds_summary.csv"), index=False)
    written = draw_all(agg, args.out, args.teacher, args.student, args.label,
                       args.linear_max_k)

    configs = [c.strip() for c in args.endpoint_configs.split(",") if c.strip()]
    L = [f"{args.label + ' ' if args.label else ''}cross-seed report (STL-10, descriptive)",
         f"replicates: {', '.join(replicate_name(d) for d in dirs)}"
         + (f"   split_ids: {ids}" if ids else ""),
         f"teacher={args.teacher}  student={args.student}  scheme={args.scheme}",
         "Every number: mean ± s.d. over replicates (ddof=1), n in parentheses. "
         "No interval, no verdict, no floor (METHOD F0, F2).", "",
         "F2 quantities (top-1 accuracy; positive favours the student):"]
    L += endpoint_lines(agg, args.student, configs)
    for title, metric in (
            ("Probe top-1 accuracy, NESTED C (primary estimator)", "acc_nested"),
            ("Probe top-1 accuracy, swept C (descriptive, optimistic)", "acc"),
            ("Drop from own FP, nested C", "drop_from_own_fp_nested"),
            ("rho@10 vs teacher FP", "rho_teacher_at_10"),
            ("rho@10 vs own FP", "rho_own_at_10"),
            ("Marginal |shift| / own-FP s.d. (median over top-10 dims)",
             "marg_shift_own_sd"),
            ("Marginal s.d. / own-FP s.d. (median over top-10 dims)", "marg_sd_ratio_own")):
        L += ["", title, table(agg, metric)]
    if missing:
        L += ["", "Missing (left out):"] + [f"  {m}" for m in missing]
    text = "\n".join(L)
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)
    print(f"\n[seeds_report_cls] wrote {args.out}: seeds_summary.csv, summary.txt, "
          f"{len(written)} figures")


if __name__ == "__main__":
    main()

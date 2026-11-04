"""Cross-seed report: the standard analyses of every replicate, combined into one set.

    python -m rsqr_eval.seeds_report \
        --replicates runs/pillar0_seeds/r{1,2,3,4,5}/grid \
        --student s_rand_lr3e-5 --out runs/pillar0_seeds/report --label Pillar-0

Reads what the per-replicate stages already wrote (`examples/pillar0_seeds_report.sh` runs
them) -- no features are re-probed and no endpoint is recomputed, so this is minutes on a
CPU and its numbers are the replicates' own:

    report/summary_by_cell.csv                      analyze          AUROC per cell
    report/endpoints.csv                            analyze          DiD and gap, with stats
    report/signal_retained.csv                      analyze          against the floor nets
    report/conditions.json                          analyze          conditions, floor nets
    report/spectrum/{spectrum,spectrum_summary}.csv spectrum         rho in the teacher-FP basis
    report/probe_rank_grid/probe_rank_grid_mean.csv probe_rank_grid  probes on top-k PCs
    report/marginals/marginals_summary.csv          marginals        shift / SD ratio

A replicate or an arm that is missing is warned about and left out; `n` is printed beside
every number, so a partial report cannot pass for a complete one.

**Uncertainty convention: mean +/- s.d. over replicates (ddof=1), everywhere** -- tables,
error bars and bands. Replicates are the unit: each is a full re-split and a re-trained
student, so their spread is partition-and-training noise. The exceptions are the three
pre-registered verdicts, each the two-sided 95% t-interval over replicates, printed in
`summary.txt` only:

  * METHOD D5, both required: the DiD and the quantized gap (student - teacher) at W4A4,
    on the nested-C AUROC averaged over the conditions. "Replicated" needs BOTH lower
    bounds > 0; each is also reported on its own. Each replicate's condition bootstrap,
    sign test and Wilcoxon (from its endpoints.csv) are quoted beside it, never pooled. The
    swept-C value is printed for reference and never enters a verdict.
  * METHOD D7: rho@10 at W4A4, student minus teacher. Read as "replicated iff the interval
    lies above 0" (student above teacher); an interval entirely below 0 also excludes 0 and
    is printed with its direction, but is not called replicated.
  * The secondary cell (D3b, w3a4) gets the same two endpoints and intervals, reported
    without a decision rule.

**The random-init floor (METHOD D6)** is each replicate's own: the floor nets extracted in
the same grid job, named in its conditions.json, and turned into signal retained by
`analyze` (signal_retained.csv). A replicate without floor nets is refused: the floor is
part of the standard chain, and there is no fallback.

The pilot (`runs/pillar0_paper`) is not a replicate and is never averaged in. The geometry
and marginal arms are descriptive (METHOD D7) apart from the one rho@10 endpoint.

**Density panels ARE averaged, after a check.** Each replicate has its own T*, so its
top-variance dimensions could in principle differ. Measured on r2-r5 they do not: the same
10 dimensions in all four and in the pilot, only adjacent ranks swapping. The panels are
the teacher-FP top-n by variance averaged over replicates; each replicate's own top-n is
compared against that set and any disagreement is printed. Per panel, each replicate's KDE
is evaluated on one shared grid and drawn as mean +/- s.d. (`marginals.draw_bands`). This
is the one step that reads `features.npz` beyond its split_id; `--no-densities` skips it.
"""

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

from rsqr_eval import _slurm, figures

ARMS = {
    "probes": "report/summary_by_cell.csv",
    "endpoints": "report/endpoints.csv",
    "signal": "report/signal_retained.csv",
    "spectrum_summary": "report/spectrum/spectrum_summary.csv",
    "spectrum": "report/spectrum/spectrum.csv",
    "probe_rank_grid": "report/probe_rank_grid/probe_rank_grid_mean.csv",
    "marginals": "report/marginals/marginals_summary.csv",
}

# (metric, arm, value column, extra key beyond model/config)
METRICS = [
    ("auc_nested_primary", "probes", "auc_nested", None),
    ("auc_primary", "probes", "auc_primary", None),
    ("drop_from_own_fp_nested", "drops", "drop_from_own_fp_nested", None),
    ("drop_from_own_fp", "probes", "drop_from_own_fp", None),
    ("did_nested", "ends", "did_nested", None),
    ("gap_nested", "ends", "gap_nested", None),
    ("did", "ends", "did", None),
    ("gap", "ends", "gap", None),
    ("signal_retained", "signal", "signal_retained", None),
    ("rho_teacher_at_10", "spectrum_summary", "rho_teacher_at_10", None),
    ("rho_own_at_10", "spectrum_summary", "rho_own_at_10", None),
    ("rho_diff_at_10", "rho_diff", "rho_diff_at_10", None),
    ("rho_k", "spectrum", "rho_vs_teacher_fp", "k"),
    ("pc_probe_auc", "probe_rank_grid", "auc_mean", "k"),
    ("pc_signal_retained", "pc_signal", "pc_signal_retained", "k"),
    ("marg_shift_own_sd", "marginals", "median_abs_shift_own_sd", None),
    ("marg_sd_ratio_own", "marginals", "median_sd_ratio_own", None),
]

DESCRIPTIVE = "Descriptive (METHOD D7)."
# The planned number of replicates. A verdict on fewer is printed as provisional. The
# Gefion n is OPEN (data talk); 5 is the archive's design.
PLANNED_REPLICATES = 5
FEATURES = ("features.npz",)
T_LEVEL = 0.95


def replicate_name(path: str) -> str:
    """`runs/pillar0_seeds/r2/grid` -> `r2`; any other directory -> its own name."""
    p = os.path.normpath(path)
    base = os.path.basename(p)
    return os.path.basename(os.path.dirname(p)) if base == "grid" else base


def config_key(c):
    order = {x: i for i, x in enumerate(figures.CONFIG_ORDER)}
    return order.get(c, len(order))


def load(dirs: List[str], models: List[str], scheme: str, arms: Dict[str, str] = None):
    """`{arm: long frame with a replicate column}` plus a list of what was missing.

    Rows are kept for `models` only (the `student` column of an endpoints.csv) and, where
    a scheme column exists, for fp and `scheme` only. `arms` defaults to `ARMS`;
    `seeds_report_cls` passes its own."""
    arms = ARMS if arms is None else arms
    frames: Dict[str, list] = {a: [] for a in arms}
    missing = []
    for d in dirs:
        rep = replicate_name(d)
        for arm, rel in arms.items():
            path = os.path.join(d, rel)
            if not os.path.exists(path):
                missing.append(f"{rep}: {arm} ({rel})")
                continue
            df = pd.read_csv(path)
            df = df[df["student" if arm == "endpoints" else "model"].isin(models)]
            if "scheme" in df.columns:
                df = df[df.scheme.isin(["fp", scheme])]
            df.insert(0, "replicate", rep)
            frames[arm].append(df)
    out = {a: pd.concat(f, ignore_index=True) for a, f in frames.items() if f}
    return out, missing


def check(dirs: List[str], probes: pd.DataFrame = None):
    """Refuse a combination that is not several independent replicates of one analysis.

    Pairwise-distinct split_ids (the same replicate passed twice would halve the s.d. and
    look like agreement), one condition set, one config grid.
    """
    ids, conds = {}, {}
    for d in dirs:
        rep = replicate_name(d)
        f = os.path.join(d, "features.npz")
        if not os.path.exists(f):
            sys.exit(f"[seeds_report] {rep} has no features.npz: its split_id is what makes "
                     f"it a distinct replicate (METHOD H)")
        from rsqr_eval._analysis import open_features
        ids[rep] = str(open_features(f)["split_id"])         # stamps required (METHOD H)
        c = os.path.join(d, "report", "conditions.json")
        if os.path.exists(c):
            with open(c) as fh:
                conds[rep] = tuple(json.load(fh)["selected"])
    names = [replicate_name(d) for d in dirs]
    dup = sorted({r for r in names if names.count(r) > 1})
    if dup:
        sys.exit(f"[seeds_report] replicate {dup} given more than once: the same replicate "
                 f"twice is not two replicates")
    seen: Dict[str, str] = {}
    for rep, sid in ids.items():
        if sid in seen:
            sys.exit(f"[seeds_report] {rep} and {seen[sid]} share split_id {sid}: the same "
                     f"replicate twice, not two replicates")
        seen[sid] = rep
    if len(set(conds.values())) > 1:
        sys.exit(f"[seeds_report] replicates were analysed on different condition sets: "
                 f"{ {r: len(c) for r, c in conds.items()} }")
    if probes is not None and not probes.empty:
        grids = probes.groupby("replicate").config.apply(lambda s: tuple(sorted(set(s))))
        if grids.nunique() > 1:
            sys.exit(f"[seeds_report] replicates hold different config grids: "
                     f"{grids.to_dict()}")
    return ids


def aggregate(arms: Dict[str, pd.DataFrame], metrics=METRICS) -> pd.DataFrame:
    """One row per (metric, model, config[, k]): mean, s.d. (ddof=1), n replicates.

    `metrics` is a list shaped like `METRICS`; `seeds_report_cls` passes its own."""
    rows = []
    for metric, arm, col, extra in metrics:
        if arm not in arms or col not in arms[arm].columns:
            continue
        keys = ["model", "config"] + ([extra] if extra else [])
        df = arms[arm].dropna(subset=[col])
        g = df.groupby(keys)[col]
        a = pd.DataFrame({"mean": g.mean(), "sd": g.std(ddof=1), "n": g.count(),
                          "replicates": g.apply(lambda s: ",".join(
                              df.loc[s.index, "replicate"]))}).reset_index()
        if extra is None:
            a["k"] = np.nan
        a.insert(0, "metric", metric)
        rows.append(a[["metric", "model", "config", "k", "mean", "sd", "n", "replicates"]])
    if not rows:
        return pd.DataFrame(columns=["metric", "model", "config", "k", "mean", "sd", "n",
                                     "replicates"])
    out = pd.concat(rows, ignore_index=True)
    out["_c"] = out.config.map(config_key)
    return out.sort_values(["metric", "model", "_c", "k"]).drop(columns="_c")


def t_interval(values, level=T_LEVEL):
    """Two-sided t-interval for a mean over replicates (PROTOCOL.md §8.2): df = n - 1."""
    from scipy import stats
    v = np.asarray(values, float)
    n = len(v)
    if n < 2:
        return float(v.mean()) if n else np.nan, np.nan, np.nan
    half = stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half)


def replicate_conditions(dirs: List[str]) -> List[str]:
    """The primary condition set (identical across replicates, enforced by `check`)."""
    for d in dirs:
        c = os.path.join(d, "report", "conditions.json")
        if os.path.exists(c):
            with open(c) as fh:
                return list(json.load(fh)["selected"])
    return []


def endpoint_arm(arms, value: str = "mean") -> Dict[str, pd.DataFrame]:
    """endpoints.csv (long: student, config, estimator, endpoint, `value`) to one row per
    (replicate, student, config): did, gap, did_nested, gap_nested. `pivot`, never
    `pivot_table`: a duplicated row is an error, not something to average."""
    e = arms.get("endpoints")
    if e is None or e.empty:
        return {}
    e = e.assign(metric=e.endpoint + np.where(e.estimator == "nested", "_nested", ""))
    dup = e[e.duplicated(["replicate", "student", "config", "metric"], keep=False)]
    if not dup.empty:
        sys.exit(f"[seeds_report] endpoints.csv repeats rows in replicate(s) "
                 f"{sorted(set(dup.replicate))}: one row per (student, config, estimator, "
                 f"endpoint) is expected")
    wide = e.pivot(index=["replicate", "student", "config"], columns="metric",
                   values=value).reset_index().rename(columns={"student": "model"})
    wide.columns.name = None
    return {"ends": wide}


def rho_diff_arm(arms, teacher: str, student: str) -> Dict[str, pd.DataFrame]:
    """rho@10 (vs teacher FP) of the student minus the teacher's, per replicate and config
    (METHOD D7: the pre-registered geometry endpoint at W4A4). Differenced within a
    replicate before averaging, so the s.d. is the spread of the difference, not of either
    term."""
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


def derived_arms(arms) -> Dict[str, pd.DataFrame]:
    """The nested drop from own FP (summary_by_cell carries only the swept one) and the
    PC-probe signal retained in percent (probe_rank_grid's `ret_mean`, already a ratio of
    means against the replicate's floor nets, METHOD D7)."""
    out = {}
    p = arms.get("probes")
    if p is not None and "auc_nested" in p.columns:
        rows = []
        for (rep, model), g in p.groupby(["replicate", "model"]):
            a = g.set_index("config").auc_nested
            if "fp" in a.index and np.isfinite(a["fp"]):
                for cfg, v in a.items():
                    if cfg != "fp" and np.isfinite(v):
                        rows.append(dict(replicate=rep, model=model, config=cfg,
                                         drop_from_own_fp_nested=float(a["fp"] - v)))
        if rows:
            out["drops"] = pd.DataFrame(rows)
    g = arms.get("probe_rank_grid")
    if g is not None and "ret_mean" in g.columns:
        d = g.dropna(subset=["ret_mean"])
        if not d.empty:
            out["pc_signal"] = d.assign(pc_signal_retained=100 * d.ret_mean)[
                ["replicate", "model", "config", "k", "pc_signal_retained"]]
    return out


def replicate_floors(dirs: List[str], signal: pd.DataFrame = None) -> Dict[str, dict]:
    """Each replicate's floor nets (conditions.json `floor_models`) and the floor AUROC
    and estimator its signal_retained.csv was computed against.

    Refuses a replicate analysed without floor nets (METHOD D6: they are part of every
    grid job; there is no fallback) and a set of replicates whose signal retained mixes
    the nested and the swept estimator.
    """
    out = {}
    for d in dirs:
        rep = replicate_name(d)
        c = os.path.join(d, "report", "conditions.json")
        if not os.path.exists(c):
            if any(os.path.exists(os.path.join(d, ARMS[a]))
                   for a in ("probes", "endpoints", "signal")):
                sys.exit(f"[seeds_report] {rep} has analyze outputs but no {c}: its "
                         f"condition set and floor nets cannot be checked (METHOD D6)")
            continue
        with open(c) as fh:
            floor_models = json.load(fh).get("floor_models") or []
        if not floor_models:
            sys.exit(f"[seeds_report] {rep} was analysed without floor nets ({c} names "
                     f"none). METHOD D6: every replicate's grid carries its own random-init "
                     f"nets; there is no fallback floor.")
        out[rep] = {"models": list(floor_models), "floor": np.nan, "estimator": None}
    if signal is not None and not signal.empty:
        for rep, g in signal.groupby("replicate"):
            if rep in out:
                out[rep]["floor"] = float(g.floor.iloc[0])
                out[rep]["estimator"] = str(g.estimator.iloc[0])
        est = {f["estimator"] for f in out.values() if f["estimator"]}
        if len(est) > 1:
            sys.exit(f"[seeds_report] signal retained mixes estimators across replicates "
                     f"({sorted(est)}); re-run analyze so every replicate has auc_nested")
    return out


def _interval_lines(v: np.ndarray, label: str):
    m, lo, hi = t_interval(v)
    n = len(v)
    lines = [f"  {label} across replicates: mean {m:+.4f}, s.d. "
             f"{(v.std(ddof=1) if n > 1 else float('nan')):.4f}, n={n}"]
    if n >= 2:
        lines.append(f"  {label} {T_LEVEL:.0%} t-interval (df={n - 1}): "
                     f"[{lo:+.4f}, {hi:+.4f}]")
    return lines, (m, lo, hi, n)


def endpoint_lines(arms, student: str, config: str, endpoint: str, name: str):
    """Per-replicate rows of one endpoint at one config from the replicates' own
    endpoints.csv -- nested mean, condition-bootstrap CI, wins, sign and Wilcoxon p, the
    swept mean beside it -- then the across-replicate interval on the nested means.
    Returns (lines, (mean, lo, hi, n)), the tuple None without nested rows."""
    e = arms.get("endpoints")
    sel = (None if e is None else
           e[(e.student == student) & (e.config == config) & (e.endpoint == endpoint)])
    nested = None if sel is None else sel[sel.estimator == "nested"]
    if nested is None or nested.empty:
        return [f"  ({name} at {config}: no nested estimate in report/endpoints.csv -- "
                f"re-run analyze with its stats on and {config} nested; no verdict)"], None
    swept = sel[sel.estimator == "swept"].set_index("replicate")["mean"]
    lines = []
    for _, r in nested.sort_values("replicate").iterrows():
        sw = swept.get(r.replicate)
        lines.append(f"  {r.replicate}  {name} {r['mean']:+.4f}   condition-bootstrap 95% CI "
                     f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]   wins {int(r.wins)}/{int(r.n)}   "
                     f"sign p={r.sign_p:.3g}   Wilcoxon p={r.wilcoxon_p:.3g}"
                     + (f"   (swept C: {sw:+.4f})" if sw is not None else ""))
    more, t = _interval_lines(nested.sort_values("replicate")["mean"].to_numpy(), name)
    return lines + more, t


def _provisional(n: int) -> str:
    return ("" if n >= PLANNED_REPLICATES
            else f"  -- PROVISIONAL, {n} of {PLANNED_REPLICATES} replicates")


def primary_lines(arms, student: str, config: str) -> List[str]:
    """METHOD D5: both endpoints at the primary cell, each with its own lower-bound call,
    then the conjunction ("both required")."""
    lines, calls, n_min = [], [], None
    for endpoint, name in (("did", "DiD"), ("gap", "GAP")):
        more, t = endpoint_lines(arms, student, config, endpoint, name)
        lines += more
        if t is None or t[3] < 2:
            calls.append(None)
            continue
        lines.append(f"  {name}: lower bound > 0: {'yes' if t[1] > 0 else 'no'}")
        calls.append(t[1] > 0)
        n_min = t[3] if n_min is None else min(n_min, t[3])
    if None in calls:
        lines.append("  both required: no verdict (an endpoint has fewer than 2 replicates)")
    else:
        call = "REPLICATED" if all(calls) else "NOT REPLICATED"
        lines.append(f"  both required (DiD AND gap lower bounds > 0): {call}"
                     f"{_provisional(n_min)}")
    return lines


def rho_lines(arms, config: str) -> List[str]:
    """METHOD D7: rho@10 student - teacher at `config`, replicated iff the 95% t-interval
    excludes 0. The direction is printed: an interval below 0 excludes 0 too, with the
    student BELOW the teacher."""
    d = arms.get("rho_diff")
    d = None if d is None else d[d.config == config].sort_values("replicate")
    if d is None or d.empty:
        return [f"  (no rho@10 for both models at {config} in spectrum_summary.csv; "
                f"no verdict)"]
    lines = [f"  {r.replicate}  rho@10 student - teacher {r.rho_diff_at_10:+.4f}"
             for _, r in d.iterrows()]
    more, (m, lo, hi, n) = _interval_lines(d.rho_diff_at_10.to_numpy(), "rho@10 diff")
    lines += more
    if n >= 2:
        call = ("REPLICATED (student above teacher)" if lo > 0 else
                "EXCLUDES 0 WITH THE STUDENT BELOW THE TEACHER" if hi < 0 else
                "NOT REPLICATED")
        lines.append(f"  interval excludes 0: {call}{_provisional(n)}")
    else:
        lines.append("  no verdict (fewer than 2 replicates)")
    return lines


def table(agg: pd.DataFrame, metric: str, digits=4) -> str:
    """model x config grid of 'mean ± s.d. (n)'."""
    a = agg[(agg.metric == metric) & agg.k.isna()]
    if a.empty:
        return "  (not available)"
    fmt = lambda r: (f"{r['mean']:.{digits}f} ± {r['sd']:.{digits}f} ({int(r['n'])})"
                     if np.isfinite(r["sd"]) else f"{r['mean']:.{digits}f} (1)")
    a = a.assign(cell=a.apply(fmt, axis=1))
    piv = a.pivot(index="model", columns="config", values="cell")
    piv = piv[sorted(piv.columns, key=config_key)]
    return piv.fillna("").to_string()


def caption_n(agg: pd.DataFrame, metrics, pilot: bool = True) -> str:
    """'Mean ± s.d. over seed replicates (n ...)'; `pilot=False` for a backbone that has no
    pilot run to exclude (STL-10)."""
    a = agg[agg.metric.isin(metrics)]
    if a.empty:
        return ""
    lo, hi = int(a.n.min()), int(a.n.max())
    reps = sorted({r for s in a.replicates for r in s.split(",")})
    n = f"n = {lo}" if lo == hi else f"n = {lo}-{hi}"
    return (f"Mean ± s.d. over seed replicates ({n}: {', '.join(reps)})"
            f"{'; pilot excluded' if pilot else ''}. "
            if hi > 1 else f"Single run ({', '.join(reps)}), no spread shown. ")


def pivots(agg, metric, models):
    a = agg[(agg.metric == metric) & agg.k.isna() & agg.model.isin(models)]
    if a.empty:
        return None, None
    mean = a.pivot(index="model", columns="config", values="mean")
    sd = a.pivot(index="model", columns="config", values="sd")
    cols = sorted(mean.columns, key=config_key)
    order = [m for m in models if m in mean.index]
    return mean.loc[order, cols], sd.loc[order, cols]


def draw_all(agg, out, teacher, student, label, n_cond, floor=None, floor_label="",
             pca_logx=False, linear_max_k=200, signal_note=""):
    models = [teacher, student]
    fl = floor[0] if floor else None
    fl_cap = (f" Horizontal line: {floor_label}." if floor else "")
    # On the retention figures the line drawn is teacher FP (100%), and the floor is what
    # 0% means -- so the floor is named, but not as "the horizontal line".
    fl_def = (f" Floor (0%): {floor_label}." if floor else "")
    colors = figures.assign_colors(models, teacher)
    head = f"{label} - " if label else ""
    conds = f"{n_cond} conditions"
    written = []

    def lines(metric, fname, title, ylabel, caption, hline=None, drop_fp=False,
              hline_label="", hline_force=False, **kw):
        mean, sd = pivots(agg, metric, models)
        if mean is None:
            return
        if drop_fp:
            keep = [c for c in mean.columns if c != "fp"]
            mean, sd = mean[keep], sd[keep]
        path = os.path.join(out, fname)
        t = title if kw.pop("no_head", False) else head + title
        figures.series_lines(mean, title=t, ylabel=ylabel, path=path,
                             colors=colors, teacher=teacher,
                             caption=caption_n(agg, [metric]) + caption,
                             hline=hline, hline_label=hline_label,
                             hline_force=hline_force, yerr=sd, **kw)
        written.append(path)

    lines("auc_nested_primary", "fig_auroc.png", "Probe AUROC on PTQ features",
          f"AUROC (nested C), mean over {conds}",
          "Refit probe, ptq_best, 5x5 CV with nested C within each replicate's holdout."
          + fl_cap,
          hline=fl, hline_label="random-init" if floor else "", hline_force=True)
    lines("signal_retained", "fig_signal_retained.png",
          f"Signal retention under quantization{' — ' + label if label else ''}, "
          f"all {conds}",
          "% of teacher-FP signal above random init retained",
          f"100 x (AUROC - floor) / (teacher FP AUROC - floor), means over the {conds}; "
          "100 = teacher FP (dashed line), 0 = an untrained network." + fl_def + signal_note,
          hline=100.0, hline_label="teacher full precision", annotate=("w4a4", "w3a4"),
          legend_loc="lower left", labels={teacher: f"teacher{' (' + label + ')' if label else ''}"},
          no_head=True)
    lines("drop_from_own_fp_nested", "fig_drop.png", "AUROC lost to quantization",
          "drop from own FP AUROC (nested C)", "Positive = worse than the same model at FP.",
          hline=0.0, drop_fp=True)
    lines("rho_teacher_at_10", "fig_rho10.png",
          "Alignment with the teacher-FP top-10 PCs", "rho@10 vs teacher FP",
          "Mean per-scan correlation with teacher-FP coordinates over its top-10 principal "
          "components. Student minus teacher at w4a4 is the pre-registered geometry "
          "endpoint (METHOD D7); its verdict is in summary.txt.")
    lines("rho_own_at_10", "fig_rho10_own.png",
          "Alignment with own-FP coordinates, top-10 teacher-FP PCs", "rho@10 vs own FP",
          DESCRIPTIVE + " Same basis, each model against its own FP: isolates what "
          "quantization did from fine-tuning drift.")
    lines("marg_shift_own_sd", "fig_marginals_shift.png",
          "Marginal shift under quantization", "median |shift| / own-FP s.d.",
          DESCRIPTIVE + " Median over the teacher-FP top-10 variance dimensions.",
          hline=0.0)
    lines("marg_sd_ratio_own", "fig_marginals_sd_ratio.png",
          "Marginal width under quantization", "median s.d. / own-FP s.d.",
          DESCRIPTIVE + " Median over the teacher-FP top-10 variance dimensions; "
          "1 = width preserved.", hline=1.0)

    def bands(metric, fname, title, ylabel, caption, hline=None, hline_label="",
              cap_k=False):
        a = agg[(agg.metric == metric) & agg.model.isin(models)]
        if a.empty:
            return
        if cap_k and not pca_logx and (a.k > linear_max_k).any():
            # On a linear axis the k = D anchor (1152) squeezes every other point into the
            # left sixth of the panel; drop it and say so.
            a = a[a.k <= linear_max_k]
            caption += (f" Shown up to k = {linear_max_k} on a linear axis; larger k is "
                        f"in seeds_summary.csv.")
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
                           caption=caption_n(agg, [metric]) + caption, hline=hline,
                           hline_label=hline_label, logx=pca_logx)
        written.append(path)

    bands("rho_k", "fig_rho_k.png", "Per-component alignment with teacher FP",
          "rho_k vs teacher FP",
          DESCRIPTIVE + " Band = ± s.d. over replicates. Correlation of each cell's "
          "coordinate along teacher-FP PC k with the teacher's own.", cap_k=True)
    bands("pc_probe_auc", "fig_pc_auroc_k.png",
          "Probe AUROC inside the teacher-FP top-k subspace", "AUROC, mean over conditions",
          DESCRIPTIVE + " Band = ± s.d. over replicates. Unscaled probe refit on the "
          "leading k raw teacher-FP components (a different estimator from the nested "
          "AUROC above, so no floor line is drawn here).", cap_k=True)
    bands("pc_signal_retained", "fig_pc_signal_retained_k.png",
          "Signal retained inside the teacher-FP top-k subspace",
          "% of teacher-FP signal above the floor nets",
          DESCRIPTIVE + " Band = ± s.d. over replicates. 100 x (AUROC_k - floor) / "
          "(teacher FP unprojected AUROC - floor), means over conditions, with the floor "
          "nets' unprojected probe as the floor (probe_rank_grid); dashed line = teacher "
          "FP on all dimensions.",
          hline=100.0, hline_label="teacher FP (all dims)", cap_k=True)
    return written


def densities(dirs, teacher, student, out, label, n_dims=10, ncol=5):
    """Marginal density panels across replicates, one figure per quantized config plus the
    student's within-model figure. Returns (written paths, notes for summary.txt)."""
    from rsqr_eval import marginals
    loaded = []
    for d in dirs:
        f = os.path.join(d, FEATURES[0])
        if os.path.exists(f):
            from rsqr_eval._analysis import open_features
            z = open_features(f)
            if "cells" in z.files:
                loaded.append((replicate_name(d), z, marginals.load_cells(z)))
    if not loaded:
        return [], ["  no features.npz found; density figures skipped"]

    def cell(z, cells, m, c):
        return z[marginals.pick_cell(cells, m, c, None if c == "fp" else "ptq_best").key]

    var = {rep: cell(z, cells, teacher, "fp").astype(np.float64).var(0)
           for rep, z, cells in loaded}
    mean_var = np.mean(np.stack(list(var.values())), 0)
    dims = np.argsort(mean_var)[::-1][:n_dims]
    notes = [f"  curves: mean KDE over replicates, band ± s.d. (n = {len(loaded)})",
             f"  dimensions (teacher-FP top-{n_dims} by variance, mean over replicates): "
             f"{list(map(int, dims))}"]
    for rep, v in var.items():
        own = set(np.argsort(v)[::-1][:n_dims].tolist())
        diff = own - set(dims.tolist())
        notes.append(f"  {rep}: own top-{n_dims} " + ("identical as a set" if not diff else
                     f"differs by {len(diff)}: has {sorted(diff)}"))

    def cfgs_of(model):
        sets = [{c.config for c in cells if c.model == model} for _, _, cells in loaded]
        both = set.intersection(*sets)
        return [c for c in figures.CONFIG_ORDER if c in both and c != "fp"]

    n = len(loaded)
    reps = ", ".join(r for r, _, _ in loaded)
    spread = f"mean ± s.d. over {n} replicates ({reps})" if n > 1 else f"single run ({reps})"
    head = f"{label + ' ' if label else ''}final-embedding marginals"
    titles = [f"dim {int(d)}  ·  var rank {j + 1}" for j, d in enumerate(dims)]
    written = []

    def band(m, c, lab, color):
        return marginals.Band(lab, [cell(z, cells, m, c).astype(np.float64)[:, dims]
                                    for _, z, cells in loaded], color, c != "fp")

    shared = [c for c in cfgs_of(teacher) if c in cfgs_of(student)]
    for cfg in shared:
        bands = [band(teacher, "fp", f"{teacher} fp", figures.TEACHER_COLOR),
                 band(teacher, cfg, f"{teacher} {cfg}", figures.TEACHER_COLOR),
                 band(student, "fp", f"{student} fp", figures.PALETTE[0]),
                 band(student, cfg, f"{student} {cfg}", figures.PALETTE[0])]
        path = os.path.join(out, f"fig_marginals_density_{cfg}.png")
        marginals.draw_bands(bands, dims, titles, path=path,
                             title=f"{head}, {cfg}", ncol=ncol)
        written.append(path)

    pref = [c for c in marginals.CONSISTENCY_PREF if c in cfgs_of(student)]
    if pref:
        bands = [band(student, "fp", "fp", figures.TEACHER_COLOR)] + [
            band(student, c, c, figures.PALETTE[i % len(figures.PALETTE)])
            for i, c in enumerate(pref)]
        path = os.path.join(out, f"fig_marginals_density_consistency_{student}.png")
        marginals.draw_bands(bands, dims, titles, path=path,
                             title=f"{head}: {student} across configs", ncol=ncol)
        written.append(path)
    return written, notes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--replicates", nargs="+", required=True,
                   help="per-replicate grid directories (each holding features.npz and "
                        "report/)")
    p.add_argument("--out", required=True)
    p.add_argument("--teacher", default="teacher")
    p.add_argument("--student", required=True)
    p.add_argument("--scheme", default="ptq_best")
    p.add_argument("--endpoint-config", default="w4a4")
    p.add_argument("--secondary-config", default="w3a4", help="METHOD D3b")
    p.add_argument("--label", default="")
    p.add_argument("--n-dims", type=int, default=10, help="density panels")
    p.add_argument("--pca-xscale", choices=("linear", "log"), default="linear",
                   help="x-axis (k) of the PCA figures")
    p.add_argument("--linear-max-k", type=int, default=200,
                   help="on a linear k axis, drop the probe points beyond this (the k = D "
                        "anchor), which would otherwise squeeze the rest")
    p.add_argument("--no-densities", action="store_true",
                   help="skip the density figures (the only step reading features)")
    _slurm.add_argument(p)
    args = p.parse_args(argv)
    if _slurm.handle(args, "seeds_report"):
        return

    dirs = [d for d in args.replicates if os.path.isdir(d)]
    for d in sorted(set(args.replicates) - set(dirs)):
        print(f"[seeds_report] WARNING: {d} does not exist; left out")
    if not dirs:
        sys.exit("[seeds_report] no replicate directories")

    arms, missing = load(dirs, [args.teacher, args.student], args.scheme)
    probes = arms.get("probes")
    if probes is not None:
        absent = [m for m in (args.teacher, args.student) if m not in set(probes.model)]
        if absent:
            sys.exit(f"[seeds_report] {absent} not in any replicate's summary_by_cell.csv "
                     f"(check --teacher / --student)")
    ids = check(dirs, probes)
    for m in missing:
        print(f"[seeds_report] missing {m}")
    conds = replicate_conditions(dirs)
    floors = replicate_floors(dirs, arms.get("signal"))
    arms.update(endpoint_arm(arms))
    arms.update(rho_diff_arm(arms, args.teacher, args.student))
    arms.update(derived_arms(arms))

    # The AUROC figure plots the nested AUROC, so its floor line is the nested floor, and
    # only when every replicate's signal retained was computed on it.
    measured = [f for f in floors.values() if np.isfinite(f["floor"])]
    floor, floor_label = None, ""
    if measured and all(f["estimator"] == "auc_nested" for f in measured):
        v = np.array([f["floor"] for f in measured])
        floor = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan, len(v))
        floor_label = (f"random-init floor nets, per replicate ({len(v)} holdouts): mean "
                       f"nested AUROC {floor[0]:.4f}")
    floor_lines = [f"  {rep}: {f['floor']:.4f} ({f['estimator']}), floor nets "
                   f"{', '.join(f['models'])}" if np.isfinite(f["floor"]) else
                   f"  {rep}: floor nets {', '.join(f['models'])}; no signal_retained.csv"
                   for rep, f in floors.items()]

    os.makedirs(args.out, exist_ok=True)
    for arm, df in arms.items():
        df.to_csv(os.path.join(args.out, f"seeds_{arm}.csv"), index=False)
    agg = aggregate(arms)
    agg.to_csv(os.path.join(args.out, "seeds_summary.csv"), index=False)
    est = {f["estimator"] for f in floors.values() if f["estimator"]}
    signal_note = ("" if est <= {"auc_nested"} else
                   " On SWEPT AUROC: analyze fell back because not every cell carried "
                   "auc_nested.")
    written = draw_all(agg, args.out, args.teacher, args.student, args.label, len(conds),
                       floor, floor_label, pca_logx=args.pca_xscale == "log",
                       linear_max_k=args.linear_max_k, signal_note=signal_note)
    dens, dens_notes = ([], []) if args.no_densities else densities(
        dirs, args.teacher, args.student, args.out, args.label, args.n_dims)
    written += dens

    nc = f"{len(conds)} conditions"
    L = [f"{args.label + ' ' if args.label else ''}cross-seed report",
         f"replicates: {', '.join(replicate_name(d) for d in dirs)}"
         + (f"   split_ids: {ids}" if ids else ""),
         f"teacher={args.teacher}  student={args.student}  scheme={args.scheme}",
         "Every number: mean ± s.d. over replicates (ddof=1), n in parentheses. "
         "Pilot excluded. Absolute AUROC is optimistic (masked -1 labels leave an easier "
         "population); the differences between models on the same scans are not.", ""]
    sections = [
        (f"Probe AUROC, {nc}, NESTED C (primary estimator)", "auc_nested_primary", 4),
        ("DiD on nested AUROC = teacher drop - student drop (positive favours the student)",
         "did_nested", 4),
        ("Quantized gap on nested AUROC = student - teacher (positive favours the student)",
         "gap_nested", 4),
        ("AUROC drop from own FP, nested C", "drop_from_own_fp_nested", 4),
        ("Signal retained, % of teacher FP above the random-init floor (METHOD D6)"
         + (", on SWEPT AUROC (analyze fell back: not every cell had auc_nested)"
            if signal_note else ""), "signal_retained", 1),
        (f"Probe AUROC, {nc}, swept C (descriptive, optimistic)", "auc_primary", 4),
        ("AUROC drop from own FP, swept C", "drop_from_own_fp", 4),
        ("DiD on swept AUROC (descriptive)", "did", 4),
        ("Quantized gap on swept AUROC (descriptive)", "gap", 4),
        ("rho@10 vs teacher FP", "rho_teacher_at_10", 3),
        (f"rho@10 vs own FP -- {DESCRIPTIVE}", "rho_own_at_10", 3),
        (f"marginals, median |shift| / own-FP s.d. -- {DESCRIPTIVE}",
         "marg_shift_own_sd", 3),
        (f"marginals, median s.d. ratio vs own FP -- {DESCRIPTIVE}",
         "marg_sd_ratio_own", 3),
    ]
    for title, metric, digits in sections:
        L += [f"=== {title} ===", table(agg, metric, digits), ""]
    ret = agg[agg.metric == "pc_signal_retained"]
    if not ret.empty:
        ret = ret.assign(k=ret.k.astype(int), cell=ret.apply(
            lambda r: f"{r['mean']:.1f}±{r['sd']:.1f}" if np.isfinite(r["sd"])
            else f"{r['mean']:.1f}", axis=1))
        piv = ret.pivot_table(index=["config", "model"], columns="k", values="cell",
                              aggfunc="first")
        piv = piv.reindex(sorted(piv.index, key=lambda i: (config_key(i[0]), i[1])))
        L += [f"=== signal retained (% of teacher FP above the floor nets) in the teacher-FP "
              f"top-k subspace -- {DESCRIPTIVE} ===", piv.to_string(), ""]

    L += [f"=== METHOD D5 primary endpoints at {args.endpoint_config}, nested AUROC: DiD AND "
          f"quantized gap, both required ===",
          *primary_lines(arms, args.student, args.endpoint_config), "",
          f"=== METHOD D7 geometry endpoint: rho@10 student - teacher at "
          f"{args.endpoint_config} ===",
          *rho_lines(arms, args.endpoint_config), "",
          f"=== D3b secondary cell {args.secondary_config}, nested AUROC: reported, no "
          f"decision rule ==="]
    for endpoint, name in (("did", "DiD"), ("gap", "GAP")):
        L += endpoint_lines(arms, args.student, args.secondary_config, endpoint, name)[0]
    L += ["", "=== random-init floor (METHOD D6, per replicate) ===",
          *(floor_lines or ["  none (no report/conditions.json)"]), ""]
    if dens_notes:
        L += [f"=== density panels -- {DESCRIPTIVE} ===", *dens_notes, ""]
    if missing:
        L += ["=== missing inputs ===", *[f"  {m}" for m in missing], ""]
    L += ["=== figures ===", *[f"  {w}" for w in written]]

    text = "\n".join(L)
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

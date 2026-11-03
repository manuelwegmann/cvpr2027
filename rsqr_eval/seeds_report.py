"""Cross-seed report: the standard analyses of every replicate, combined into one set.

    python -m rsqr_eval.seeds_report \
        --replicates runs/pillar0_seeds/r{1,2,3,4,5}/grid \
        --student s_rand_lr3e-5 --out runs/pillar0_seeds/report --label Pillar-0

Reads what the per-replicate stages already wrote (`examples/pillar0_seeds_report.sh` runs
them) -- no features are re-probed here, so this is minutes on a CPU:

    report/summary_by_cell.csv                     analyze          probes on PTQ features
    report/spectrum/{spectrum,spectrum_summary}.csv spectrum         rho in the teacher-FP basis
    report/probe_rank_grid/probe_rank_grid_mean.csv probe_rank_grid  probes on top-k PCs
    report/marginals/marginals_summary.csv          marginals        shift / SD ratio

A replicate or an arm that is missing is warned about and left out; `n` is printed beside
every number, so a partial report cannot pass for a complete one.

**Uncertainty convention: mean +/- s.d. over replicates (ddof=1), everywhere** -- tables,
error bars and bands. Replicates are the unit: each is a full re-split and a re-trained
student (PROTOCOL.md §2), so their spread is partition-and-training noise. One number is
the exception (PROTOCOL §8.2): the replication verdict on the W4A4 DiD is the lower bound
of a two-sided 95% t-interval over replicates, printed in `summary.txt` only. The verdict
uses the NESTED-CV AUROC (`auc_nested` in each replicate's `report/probe_results.csv`,
PROTOCOL §7); the swept-C DiD is printed beside it for reference. Each replicate's own
condition-bootstrap CI is quoted beside it and never pooled.

The pilot (`runs/pillar0_paper`) is not a replicate and is never averaged in. The geometry
and marginal arms are EXPLORATORY, not in PROTOCOL.md, and their captions say so.

**Density panels ARE averaged, after a check.** Each replicate has its own T*, so its
top-variance dimensions could in principle differ. Measured on r2-r5 they do not: the same
10 dimensions in all four and in the pilot, only adjacent ranks swapping. The panels are
the teacher-FP top-n by variance averaged over replicates; each replicate's own top-n is
compared against that set and any disagreement is printed. Per panel, each replicate's KDE
is evaluated on one shared grid and drawn as mean +/- s.d. (`marginals.draw_bands`). This
is the one step that reads `features.npz` beyond its split_id; `--no-densities` skips it.

**Random-init floor (PROTOCOL §8.3).** Per replicate, from
`<rN>/randinit/report/probe_results.csv` (three untrained nets probed on that replicate's
holdout; `examples/pillar0_seeds_floor.sh`). Signal retained is then computed on nested
AUROC against each replicate's own floor. Only if some replicate lacks one does
`--random-probe` (a single table, e.g. the pilot's) stand in, labelled provisional
everywhere and computed on swept AUROC.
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
    "spectrum_summary": "report/spectrum/spectrum_summary.csv",
    "spectrum": "report/spectrum/spectrum.csv",
    "probe_rank_grid": "report/probe_rank_grid/probe_rank_grid_mean.csv",
    "probe_rank_grid_probes": "report/probe_rank_grid/probe_rank_grid.csv",
    "marginals": "report/marginals/marginals_summary.csv",
    "probe_results": "report/probe_results.csv",
}

# (metric, arm, value column, extra key beyond model/config)
METRICS = [
    ("auc_primary", "probes", "auc_primary", None),
    ("drop_from_own_fp", "probes", "drop_from_own_fp", None),
    ("did", "probes", "did", None),
    ("auc_nested_primary", "nested", "auc_nested_primary", None),
    ("did_nested", "nested", "did_nested", None),
    ("rho_teacher_at_10", "spectrum_summary", "rho_teacher_at_10", None),
    ("rho_own_at_10", "spectrum_summary", "rho_own_at_10", None),
    ("rho_k", "spectrum", "rho_vs_teacher_fp", "k"),
    ("pc_probe_auc", "probe_rank_grid", "auc_mean", "k"),
    ("pc_probe_retention", "probe_rank_grid", "ret_mean", "k"),
    ("signal_retained", "signal", "signal_retained", None),
    ("pc_signal_retained", "pc_signal", "pc_signal_retained", "k"),
    ("marg_shift_own_sd", "marginals", "median_abs_shift_own_sd", None),
    ("marg_sd_ratio_own", "marginals", "median_sd_ratio_own", None),
]

EXPLORATORY = "EXPLORATORY, not pre-registered."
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


def load(dirs: List[str], models: List[str], scheme: str):
    """`{arm: long frame with a replicate column}` plus a list of what was missing."""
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
            df = df[df.model.isin(models)]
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
        if os.path.exists(f):
            z = np.load(f, allow_pickle=False)
            if "split_id" in z.files:
                ids[rep] = str(z["split_id"])
            else:
                print(f"[seeds_report] WARNING: {f} carries no split_id; cannot verify "
                      f"{rep} is a distinct replicate")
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


def endpoint_rows(arms, teacher: str, student: str, config: str, conditions,
                  column: str = "auc_nested"):
    """Per-replicate DiD at `config` from the per-condition probe table, one dict each.

    Computed here from `report/probe_results.csv` with the same functions `analyze`
    prints with (`_analysis.did_per_condition`, condition bootstrap seed 7), so the numbers
    match the replicate's own summary.txt without parsing it. `column` is `auc_nested`
    (PROTOCOL §7 primary) or `auc` (swept, descriptive).
    """
    from rsqr_eval import _analysis, stats
    pr = arms.get("probe_results")
    if pr is None or column not in pr.columns:
        return []
    rows = []
    for rep, g in pr.groupby("replicate", sort=True):
        wide = g.pivot_table(index=["condition", "model"], columns="config", values=column)
        d = _analysis.did_per_condition(wide, conditions, teacher, student, config)
        if len(d) == 0:
            continue
        mean, lo, hi = stats.bootstrap_mean_over_conditions(d)
        rows.append({"replicate": rep, "did": mean, "lo": lo, "hi": hi, "n_cond": len(d),
                     "wins": int((d > 0).sum())})
    return rows


def nested_arm(arms, teacher: str, student: str, conditions):
    """Derived arm `nested`: per (replicate, model, config) the nested-CV AUROC averaged
    over the primary conditions, plus the nested DiD for the student. Only cells where
    every condition carries `auc_nested` (analyze --stats computes it for
    --nested-configs) get a value, so a partial average never passes for a full one."""
    pr = arms.get("probe_results")
    if pr is None or "auc_nested" not in pr.columns:
        return {}
    sub = pr[pr.condition.isin(conditions)]
    g = sub.groupby(["replicate", "model", "config"]).auc_nested
    a = pd.DataFrame({"auc_nested_primary": g.mean(), "n": g.count()}).reset_index()
    a = a[a.n == len(conditions)].drop(columns="n")
    did = pd.DataFrame([{"replicate": r["replicate"], "model": student, "config": cfg,
                         "did_nested": r["did"]}
                        for cfg in sorted(set(a.config) - {"fp"}, key=config_key)
                        for r in endpoint_rows(arms, teacher, student, cfg, conditions)])
    if not did.empty:
        a = a.merge(did, on=["replicate", "model", "config"], how="left")
    return {"nested": a}


def replicate_floors(dirs: List[str], conditions, sub: str):
    """Per-replicate random-init floor from `<replicate>/<sub>/report/probe_results.csv`.

    PROTOCOL §8.3: the mean, over the untrained nets, of each net's AUROC averaged over the
    primary conditions, at fp, on THAT replicate's holdout. Returns
    `{replicate: {"nested": ..., "swept": ..., "n_nets": ...}}` only if every replicate has
    one, else None (a floor from some replicates and not others is not a per-replicate
    floor).
    """
    out = {}
    for d in dirs:
        rep = replicate_name(d)
        path = os.path.join(os.path.dirname(os.path.normpath(d)), sub, "report",
                            "probe_results.csv")
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path)
        df = df[(df.config == "fp") & df.condition.isin(conditions)]
        missing = sorted(set(conditions) - set(df.condition))
        if missing:
            sys.exit(f"[seeds_report] {path} lacks conditions {missing}")
        per_net = df.groupby("model")
        out[rep] = {"swept": float(per_net.auc.mean().mean()),
                    "nested": (float(per_net.auc_nested.mean().mean())
                               if "auc_nested" in df.columns
                               and df.auc_nested.notna().all() else np.nan),
                    "n_nets": int(df.model.nunique()), "path": path}
    return out


def random_floor(path: str, conditions):
    """Mean probe AUROC of untrained nets over `conditions`: (mean, s.d. over nets, n nets).

    Same estimator as `auc_primary` (the `auc` column averaged over the report's primary
    conditions), so the line is commensurable with the curves it sits under.
    """
    df = pd.read_csv(path)
    if "config" in df.columns:
        df = df[df.config == "fp"]
    missing = sorted(set(conditions) - set(df.condition))
    if missing:
        sys.exit(f"[seeds_report] --random-probe lacks conditions {missing}")
    per_net = df[df.condition.isin(conditions)].groupby("model").auc.mean()
    sd = float(per_net.std(ddof=1)) if len(per_net) > 1 else float("nan")
    return float(per_net.mean()), sd, int(len(per_net))


def signal_retained(arms, floors, teacher: str, nested: bool):
    """Signal retained, % of teacher FP above the random-init floor, per replicate.

        100 * (AUROC - floor) / (teacher-FP AUROC - floor)

    as a ratio of MEANS over the conditions (each AUROC is already the mean over the 15
    primary conditions; the floor is the random nets' mean over the same 15). Ratio of
    means, not mean of per-condition ratios: per condition the teacher clears the floor by
    as little as 0.03 and in some replicate/condition cells not at all, so per-condition
    ratios explode or flip sign. The denominator is the TEACHER's FP for every model
    (PROTOCOL §8.3), so a student can exceed 100.

    `floors` is `{replicate: {"nested": f, "swept": f}}`. With `nested` (the per-replicate
    floor exists) the `signal` arm is computed on the nested AUROC from the `nested` arm,
    which is the protocol's secondary endpoint; otherwise on the swept `auc_primary`,
    which is what a provisional single floor supports. `pc_signal` (exploratory, per k,
    against `probe_rank_grid`'s own unprojected teacher-FP anchor) is always swept.
    """
    out = {}
    fl = lambda kind: (lambda rep: floors[rep][kind])          # noqa: E731
    if nested:
        pr, col = arms.get("nested"), "auc_nested_primary"
    else:
        pr, col = arms.get("probes"), "auc_primary"
    if pr is not None and col in pr.columns:
        T = pr[(pr.model == teacher) & (pr.config == "fp")].set_index("replicate")[col]
        d = pr.dropna(subset=[col]).copy()
        d = d[d.replicate.isin(floors) & d.replicate.isin(T.index)]
        f = d.replicate.map(fl("nested" if nested else "swept"))
        d["signal_retained"] = 100 * (d[col] - f) / (d.replicate.map(T) - f)
        out["signal"] = d[["replicate", "model", "config", "signal_retained"]]
    pg, raw = arms.get("probe_rank_grid"), arms.get("probe_rank_grid_probes")
    if pg is not None and raw is not None:
        a = raw[(raw.probe == "raw") & (raw.model == teacher) & (raw.config == "fp")]
        A = a.groupby("replicate").auc.mean()
        d = pg.dropna(subset=["auc_mean"]).copy()
        d = d[d.replicate.isin(floors)]
        f = d.replicate.map(fl("swept"))
        d["pc_signal_retained"] = 100 * (d.auc_mean - f) / (d.replicate.map(A) - f)
        out["pc_signal"] = d[["replicate", "model", "config", "k", "pc_signal_retained"]]
    return out


def verdict_lines(arms, teacher, student, config, conditions, primary: bool):
    """Per-replicate DiD on NESTED AUROC with its condition-bootstrap CI, then the
    across-replicate t-interval (PROTOCOL §8.1-8.2). The swept-C DiD is printed beside
    each replicate for reference and never enters the verdict."""
    rows = endpoint_rows(arms, teacher, student, config, conditions, "auc_nested")
    if not rows:
        return [f"  ({config}: no nested AUROC in report/probe_results.csv -- re-run "
                f"analyze --stats with {config} in --nested-configs; no verdict)"]
    swept = {r["replicate"]: r["did"] for r in
             endpoint_rows(arms, teacher, student, config, conditions, "auc")}
    lines = []
    for r in rows:
        sw = swept.get(r["replicate"])
        lines.append(f"  {r['replicate']}  DiD {r['did']:+.4f}   condition-bootstrap 95% "
                     f"CI [{r['lo']:+.4f}, {r['hi']:+.4f}]   wins {r['wins']}/{r['n_cond']}"
                     + (f"   (swept C: {sw:+.4f})" if sw is not None else ""))
    v = np.array([r["did"] for r in rows])
    m, lo, hi = t_interval(v)
    n = len(v)
    lines.append(f"  across replicates: mean {m:+.4f}, s.d. "
                 f"{(v.std(ddof=1) if n > 1 else float('nan')):.4f}, n={n}")
    if n >= 2:
        lines.append(f"  across-replicate {T_LEVEL:.0%} t-interval (df={n - 1}): "
                     f"[{lo:+.4f}, {hi:+.4f}]")
        if primary:
            call = "REPLICATED" if lo > 0 else "NOT REPLICATED"
            note = "" if n >= 5 else f"  -- PROVISIONAL, {n} of 5 replicates"
            lines.append(f"  §8.2 decision rule (lower bound > 0): {call}{note}")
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


def draw_all(agg, out, teacher, student, label, floor=None, floor_label="",
             pca_logx=False, linear_max_k=200):
    models = [teacher, student]
    fl = floor[0] if floor else None
    fl_cap = (f" Horizontal line: {floor_label}." if floor else "")
    # On the retention figures the line drawn is teacher FP (100%), and the floor is what
    # 0% means -- so the floor is named, but not as "the horizontal line".
    fl_def = (f" Floor (0%): {floor_label}." if floor else "")
    colors = figures.assign_colors(models, teacher)
    head = f"{label} - " if label else ""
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

    lines("auc_primary", "fig_auroc.png", "Probe AUROC on PTQ features",
          "AUROC, mean over 15 primary conditions",
          "Refit probe, ptq_best, 5x5 CV within each replicate's holdout." + fl_cap,
          hline=fl, hline_label="random-init" if floor else "", hline_force=True)
    lines("signal_retained", "fig_signal_retained.png",
          f"Signal retention under quantization{' — ' + label if label else ''}, "
          f"all 15 conditions",
          "% of teacher-FP signal above random init retained",
          "100 x (AUROC - floor) / (teacher FP AUROC - floor), means over the 15 primary "
          "conditions; 100 = teacher FP (dashed line), 0 = an untrained network." + fl_def,
          hline=100.0, hline_label="teacher full precision", annotate=("w4a4", "w2a4"),
          legend_loc="lower left", labels={teacher: f"teacher{' (' + label + ')' if label else ''}"},
          no_head=True)
    lines("drop_from_own_fp", "fig_drop.png", "AUROC lost to quantization",
          "drop from own FP AUROC", "Positive = worse than the same model at FP.",
          hline=0.0, drop_fp=True)
    lines("rho_teacher_at_10", "fig_rho10.png",
          "Alignment with the teacher-FP top-10 PCs", "rho@10 vs teacher FP",
          EXPLORATORY + " Mean per-scan correlation with teacher-FP coordinates over "
          "its top-10 principal components.")
    lines("rho_own_at_10", "fig_rho10_own.png",
          "Alignment with own-FP coordinates, top-10 teacher-FP PCs", "rho@10 vs own FP",
          EXPLORATORY + " Same basis, each model against its own FP: isolates what "
          "quantization did from fine-tuning drift.")
    lines("marg_shift_own_sd", "fig_marginals_shift.png",
          "Marginal shift under quantization", "median |shift| / own-FP s.d.",
          EXPLORATORY + " Median over the teacher-FP top-10 variance dimensions.",
          hline=0.0)
    lines("marg_sd_ratio_own", "fig_marginals_sd_ratio.png",
          "Marginal width under quantization", "median s.d. / own-FP s.d.",
          EXPLORATORY + " Median over the teacher-FP top-10 variance dimensions; "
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
          EXPLORATORY + " Band = ± s.d. over replicates. Correlation of each cell's "
          "coordinate along teacher-FP PC k with the teacher's own.", cap_k=True)
    bands("pc_probe_auc", "fig_pc_auroc_k.png",
          "Probe AUROC inside the teacher-FP top-k subspace", "AUROC, mean over conditions",
          EXPLORATORY + " Band = ± s.d. over replicates. Probe refit on the leading k "
          "teacher-FP components." + fl_cap,
          hline=fl, hline_label="random-init (full features)" if floor else "", cap_k=True)
    if floor:
        bands("pc_signal_retained", "fig_pc_signal_retained_k.png",
              "Signal retained inside the teacher-FP top-k subspace",
              "% of teacher-FP signal above random-init",
              EXPLORATORY + " Band = ± s.d. over replicates. 100 x (AUROC_k - floor) / "
              "(teacher FP unprojected AUROC - floor), means over conditions; dashed line "
              "= teacher FP on all dimensions." + fl_def,
              hline=100.0, hline_label="teacher FP (all dims)", cap_k=True)
    else:
        bands("pc_probe_retention", "fig_retention_k.png",
              "Probe signal inside the teacher-FP top-k subspace",
              "retention vs teacher FP (chance floor)",
              EXPLORATORY + " Band = ± s.d. over replicates. Probe refit on the leading k "
              "teacher-FP components; one common denominator (teacher FP, unprojected). "
              "Chance floor: pass --random-probe for the random-init version.",
              hline=1.0, cap_k=True)
    return written


def densities(dirs, teacher, student, out, label, n_dims=10, ncol=5):
    """Marginal density panels across replicates, one figure per quantized config plus the
    student's within-model figure. Returns (written paths, notes for summary.txt)."""
    from rsqr_eval import marginals
    loaded = []
    for d in dirs:
        f = os.path.join(d, FEATURES[0])
        if os.path.exists(f):
            z = np.load(f, allow_pickle=False)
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
    p.add_argument("--secondary-config", default="w2a4")
    p.add_argument("--label", default="")
    p.add_argument("--floor-dir", default="randinit",
                   help="per-replicate random-init floor: <replicate>/<floor-dir>/report/"
                        "probe_results.csv beside each grid (PROTOCOL §8.3). Used when "
                        "every replicate has one; otherwise --random-probe is the fallback")
    p.add_argument("--random-probe", default=None,
                   help="FALLBACK floor when no per-replicate floor exists: one "
                        "per-condition probe CSV of untrained nets (condition, model, auc), "
                        "applied to every replicate and labelled provisional")
    p.add_argument("--random-label",
                   default="random-init, PILOT holdout (not per replicate)",
                   help="where the floor comes from; printed in captions and summary.txt")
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
    ids = check(dirs, arms.get("probes"))
    for m in missing:
        print(f"[seeds_report] missing {m}")

    conds = replicate_conditions(dirs)
    arms.update(nested_arm(arms, args.teacher, args.student, conds))

    # The floor: per replicate if every replicate has one (the protocol's), else the
    # single provisional --random-probe table. `floor` is what the AUROC figures draw: the
    # SWEPT floor, because those figures plot the swept auc_primary.
    floor, floor_label, floor_lines = None, "", []
    floors = replicate_floors(dirs, conds, args.floor_dir) if conds else None
    if floors:
        sw = np.array([f["swept"] for f in floors.values()])
        floor = (float(sw.mean()), float(sw.std(ddof=1)) if len(sw) > 1 else np.nan,
                 len(sw))
        floor_label = (f"random-init, per replicate ({len(sw)} holdouts): mean swept AUROC "
                       f"{floor[0]:.4f}")
        nested_ok = all(np.isfinite(f["nested"]) for f in floors.values())
        arms.update(signal_retained(arms, floors, args.teacher, nested=nested_ok))
        floor_lines = [f"  {rep}: nested {f['nested']:.4f}  swept {f['swept']:.4f}  "
                       f"({f['n_nets']} nets)  {f['path']}" for rep, f in floors.items()]
        if not nested_ok:
            floor_lines.append("  WARNING: some floor lacks auc_nested; signal retained "
                               "computed on SWEPT AUROC, not the protocol's estimator")
    elif args.random_probe:
        if not conds:
            sys.exit("[seeds_report] --random-probe needs report/conditions.json for the "
                     "condition set")
        floor = random_floor(args.random_probe, conds)
        floor_label = (f"{args.random_label}: AUROC {floor[0]:.4f}"
                       + (f" ± {floor[1]:.4f} s.d. over {floor[2]} nets"
                          if floor[2] > 1 else ""))
        reps = {replicate_name(d) for d in dirs}
        arms.update(signal_retained(
            arms, {r: {"swept": floor[0], "nested": np.nan} for r in reps}, args.teacher,
            nested=False))
        floor_lines = [f"  PROVISIONAL: {floor_label}; source {args.random_probe}. "
                       f"PROTOCOL §8.3 wants it per replicate (<rN>/{args.floor_dir}/); "
                       f"signal retained below is on SWEPT AUROC against this one floor."]

    os.makedirs(args.out, exist_ok=True)
    for arm, df in arms.items():
        df.to_csv(os.path.join(args.out, f"seeds_{arm}.csv"), index=False)
    agg = aggregate(arms)
    agg.to_csv(os.path.join(args.out, "seeds_summary.csv"), index=False)
    written = draw_all(agg, args.out, args.teacher, args.student, args.label,
                       floor, floor_label, pca_logx=args.pca_xscale == "log",
                       linear_max_k=args.linear_max_k)
    dens, dens_notes = ([], []) if args.no_densities else densities(
        dirs, args.teacher, args.student, args.out, args.label, args.n_dims)
    written += dens

    L = [f"{args.label + ' ' if args.label else ''}cross-seed report",
         f"replicates: {', '.join(replicate_name(d) for d in dirs)}"
         + (f"   split_ids: {ids}" if ids else ""),
         f"teacher={args.teacher}  student={args.student}  scheme={args.scheme}",
         "Every number: mean ± s.d. over replicates (ddof=1), n in parentheses. "
         "Pilot excluded.", ""]
    sections = [
        ("Probe AUROC, 15 primary conditions, NESTED C (PROTOCOL §7 primary)",
         "auc_nested_primary", 4),
        ("DiD on nested AUROC = teacher drop - student drop (positive favours the student)",
         "did_nested", 4),
        ("Signal retained, % of teacher FP above the random-init floor (§8.3)",
         "signal_retained", 1),
        ("Probe AUROC, 15 primary conditions, swept C (descriptive, optimistic)",
         "auc_primary", 4),
        ("AUROC drop from own FP, swept C", "drop_from_own_fp", 4),
        ("DiD on swept AUROC (descriptive)", "did", 4),
        (f"rho@10 vs teacher FP -- {EXPLORATORY}", "rho_teacher_at_10", 3),
        (f"rho@10 vs own FP -- {EXPLORATORY}", "rho_own_at_10", 3),
        (f"marginals, median |shift| / own-FP s.d. -- {EXPLORATORY}",
         "marg_shift_own_sd", 3),
        (f"marginals, median s.d. ratio vs own FP -- {EXPLORATORY}",
         "marg_sd_ratio_own", 3),
    ]
    for title, metric, digits in sections:
        L += [f"=== {title} ===", table(agg, metric, digits), ""]
    pc_metric, pc_title, pc_d = (
        ("pc_signal_retained", "signal retained (% of teacher FP above random-init)", 1)
        if floor else ("pc_probe_retention", "probe retention (chance floor)", 3))
    ret = agg[agg.metric == pc_metric]
    if not ret.empty:
        ret = ret.assign(k=ret.k.astype(int), cell=ret.apply(
            lambda r: f"{r['mean']:.{pc_d}f}±{r['sd']:.{pc_d}f}" if np.isfinite(r["sd"])
            else f"{r['mean']:.{pc_d}f}", axis=1))
        piv = ret.pivot_table(index=["config", "model"], columns="k", values="cell",
                              aggfunc="first")
        piv = piv.reindex(sorted(piv.index, key=lambda i: (config_key(i[0]), i[1])))
        L += [f"=== {pc_title} in the teacher-FP top-k subspace -- {EXPLORATORY} ===",
              piv.to_string(), ""]

    L += [f"=== PROTOCOL.md §8.1-8.2 primary endpoint: DiD at {args.endpoint_config}, "
          f"nested AUROC (the one t-interval in this report) ===",
          *verdict_lines(arms, args.teacher, args.student, args.endpoint_config, conds,
                         primary=True), "",
          f"=== §8.3 secondary, descriptive: DiD at {args.secondary_config}, nested AUROC ===",
          *verdict_lines(arms, args.teacher, args.student, args.secondary_config, conds,
                         primary=False), ""]
    L += ["=== random-init floor ===",
          *(floor_lines or [f"  none (no <rN>/{args.floor_dir}/report/probe_results.csv for "
                            f"every replicate, and no --random-probe)"]), ""]
    if dens_notes:
        L += [f"=== density panels -- {EXPLORATORY} ===", *dens_notes, ""]
    if missing:
        L += ["=== missing inputs ===", *[f"  {m}" for m in missing], ""]
    L += ["=== figures ===", *[f"  {w}" for w in written]]

    text = "\n".join(L)
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

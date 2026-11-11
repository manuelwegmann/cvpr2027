"""Shared machinery behind the analysis entry points.

There is one entry point per job type — benchmarking (`analyze_cls`) and weight+activation
quantization (`analyze`) — because their config grids, orderings, endpoints and captions
genuinely differ, and a single script branching on all of that is how the weight-only
configs came to be silently dropped from a table in the first place. What does NOT differ
lives here, so the entry points stay thin and cannot drift apart.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from rsqr_eval import _slurm, probing, stats
from rsqr_eval.labels import MISSING, resolve_conditions


# ── partition stamps: which scans, and which partition they came from ─────
#
# `extract` writes two stamps into every features.npz. `feature_set` says WHICH PART of the
# split the rows are (holdout / fit / ...), and `split_id` says WHICH SPLIT. Both were
# being written and neither was ever read, so the protection their comments describe did
# not exist. Every loader in the project now goes through `open_features`.
#
# Both stamps are required (METHOD H): a file without one is refused, exactly like a file
# whose stamp is wrong. The archive tolerated unstamped files so as not to orphan its old
# artifacts; nothing from the archive is ported, so that path is gone.

STAMPS = ("feature_set", "split_id")


def _stamp(z, key):
    """The stamp's value, or None if it is absent or empty."""
    if key not in getattr(z, "files", ()):
        return None
    return str(z[key]) or None


def open_features(path: str, *, expect: str = "holdout", allow_pickle: bool = False):
    """`np.load` a features.npz, enforcing its partition stamps.

    Both `feature_set` and `split_id` must be present. `expect=None` skips the
    `feature_set` VALUE check, for the callers that legitimately take either partition
    (`fit_head` reads a fit file and a holdout file in one go); the stamp itself is still
    required.
    """
    z = np.load(path, allow_pickle=allow_pickle)
    missing = [k for k in STAMPS if _stamp(z, k) is None]
    if missing:
        sys.exit(f"[analysis] {path} carries no {' / '.join(missing)} stamp, so the "
                 f"partition it holds cannot be verified (METHOD H: there is no unstamped "
                 f"path). Re-extract it, or re-merge it with merge_features.")
    feature_set = _stamp(z, "feature_set")
    if expect is not None and feature_set != expect:
        sys.exit(
            f"[analysis] {path} is the {feature_set!r} feature set, but this stage needs "
            f"{expect!r}. Probing the fit pool as if it were the holdout cross-validates "
            f"inside the scans the model trained on and reports an inflated number with no "
            f"error raised — which is exactly why the stamp is written.")
    return z


def assert_same_partition(pairs, keys=("split_id", "feature_set")) -> None:
    """Every `(path, npz)` must agree on each of `keys`.

    `names` equality (checked separately by the callers that merge) catches two files
    describing different scans. It cannot catch two files describing the *same* scans
    quantized under policies selected on different dev sets, because the dev set never
    appears in `names`. `split_id` covers all four lists and closes that gap.

    `keys` is narrowed to `("split_id",)` by the one caller that legitimately holds two
    different partitions of the SAME split — `fit_head`, which reads a fit file and a
    holdout file together and must see their `feature_set` differ.
    """
    seen = {}
    for path, z in pairs:
        for key in keys:
            value = _stamp(z, key)
            if value is None:
                sys.exit(f"[analysis] {path} carries no {key!r} stamp (METHOD H: there is "
                         f"no unstamped path)")
            if key in seen and seen[key][0] != value:
                sys.exit(
                    f"[analysis] {path} has {key}={value!r} but {seen[key][1]} has "
                    f"{seen[key][0]!r} — these files come from different partitions and "
                    f"their cells are not comparable.")
            seen.setdefault(key, (value, path))


def load_features(paths: Sequence[str], teacher: str,
                  expect: str = "holdout") -> Dict[str, np.ndarray]:
    """Load one or more feature files into a single payload, teacher kept once.

    A comparison can be spread over several extract jobs — one per student — each of
    which re-extracted the teacher. Merging them is only sound if those teacher cells agree,
    so this ASSERTS it rather than trusting a check made once by hand. The cells are
    produced by the same deterministic forward on the same scans, so exact equality is the
    right bar; anything else means the files do not describe the same teacher and silently
    averaging over them would be a fabrication.

    `names` and `labels` must match exactly for the same reason: the probe pairs cells by
    row position, so two files disagreeing on scan order would pair the wrong scans.
    """
    paths = list(paths)
    base = open_features(paths[0], expect=expect)
    out = {k: base[k] for k in base.files}
    cells = [str(x) for x in base["cells"]]
    opened = [(paths[0], base)]

    for extra_path in paths[1:]:
        extra = open_features(extra_path, expect=expect)
        opened.append((extra_path, extra))
        assert_same_partition(opened)
        for shared in ("names", "labels", "label_names"):
            if not np.array_equal(base[shared], extra[shared]):
                sys.exit(f"[analysis] {extra_path} disagrees with {paths[0]} on {shared!r} "
                         f"— these files do not describe the same scans, refusing to merge")

        for entry in (str(x) for x in extra["cells"]):
            model, config, scheme, key = entry.split("|")
            if model == teacher:
                if key not in out:
                    sys.exit(f"[analysis] {extra_path} has teacher cell {key} that "
                             f"{paths[0]} lacks — refusing to merge a partial teacher")
                delta = float(np.abs(out[key] - extra[key]).max())
                if delta != 0.0:
                    sys.exit(f"[analysis] teacher cell {key} differs between {paths[0]} and "
                             f"{extra_path} by {delta:.3e} — refusing to merge. Re-extract "
                             f"both on the same GPU architecture (low-bit features are not "
                             f"bitwise reproducible across them).")
                continue
            if key in out:
                sys.exit(f"[analysis] duplicate non-teacher cell {key} across feature files")
            out[key] = extra[key]
            cells.append(entry)

    out["cells"] = np.array(cells)
    floors = [str(f) for _, z in opened if "floor_models" in z.files for f in z["floor_models"]]
    out["floor_models"] = np.array(list(dict.fromkeys(floors)), dtype=str)
    print(f"[analysis] merged {len(paths)} feature file(s) -> {len(cells)} cells "
          f"[{expect}, split_id {_stamp(base, 'split_id')}]")
    return out


def select_cells(payload, schemes: Sequence[str]) -> List[dict]:
    want = {s.strip() for s in schemes if s.strip()}
    cells = []
    for entry in (str(x) for x in payload["cells"]):
        model, config, scheme, key = entry.split("|")
        if scheme in want or scheme == "fp":
            cells.append(dict(model=model, config=config, scheme=scheme, key=key))
    return cells


def check_conditions(chosen: Sequence[str], payload) -> List[str]:
    """Fail loudly on a frozen condition the feature file does not carry."""
    have = {str(s) for s in payload["label_names"]}
    missing = [c for c in chosen if c not in have]
    if missing:
        sys.exit(f"[analysis] conditions absent from the label table: {missing}")
    return list(chosen)


def auc_pivot(df: pd.DataFrame, order: Sequence[str], conditions: Sequence[str],
              model_order: Sequence[str]) -> pd.DataFrame:
    """Mean AUROC per (model, config) over exactly `conditions`, in plot order."""
    sub = df[df.condition.isin(list(conditions))]
    piv = sub.pivot_table(index="model", columns="config", values="auc")
    return piv.reindex(index=[m for m in model_order if m in piv.index],
                       columns=[c for c in order if c in piv.columns])


def did_table(df: pd.DataFrame, conditions: Sequence[str], teacher: str,
              order: Sequence[str], model_order: Sequence[str]) -> pd.DataFrame:
    """Mean difference-in-differences per (student, config).

        d_c = (AUC_teacher,fp - AUC_teacher,q) - (AUC_student,fp - AUC_student,q)

    Positive means the student degrades LESS than the teacher does. Each model is measured
    against its OWN full precision, so a student that starts from a different FP level
    cannot confound the comparison — that is the reason the endpoint is a difference of
    differences rather than a difference of AUROCs.

    Averaged over conditions after differencing, never before: the conditions have wildly
    different label counts and base rates, so a difference of two condition-averages would
    weight them by nothing meaningful.
    """
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc")
    configs = [c for c in order if c != "fp" and c in wide.columns]
    students = [m for m in model_order if m != teacher]

    rows = {}
    for student in students:
        vals = {}
        for cfg in configs:
            d = []
            for cond in conditions:
                try:
                    t, s = wide.loc[(cond, teacher)], wide.loc[(cond, student)]
                except KeyError:
                    continue
                if np.isfinite(t["fp"]) and np.isfinite(s["fp"]) \
                        and np.isfinite(t[cfg]) and np.isfinite(s[cfg]):
                    d.append((t["fp"] - t[cfg]) - (s["fp"] - s[cfg]))
            vals[cfg] = float(np.mean(d)) if d else np.nan
        rows[student] = vals
    return pd.DataFrame(rows).T.reindex(index=students, columns=configs)


def fidelity_table(agreement_csvs: Sequence[str], order: Sequence[str],
                   model_order: Sequence[str], scheme: str) -> pd.DataFrame:
    """Centred cosine to TEACHER full precision, from the extract stage's agreement.csv.

    Deliberately a different reference point from `did_table`, which measures each model
    against its own FP. Fidelity asks how much of the ORIGINAL representation survives, and
    that question only has meaning against the teacher — so only the teacher is pinned at
    1.0 at fp, and the students' shortfall there is the cost of fine-tuning.

    `cos_centred_*` removes each matrix's own column mean before the row-wise cosine
    (`extract.py:_centred`). The shared mean direction carries no scan-specific information
    and an uncentred cosine is dominated by it, which is why the centred form is the one
    plotted.

    One CSV per extract job, mirroring --features: a comparison split across jobs has its
    fidelity numbers split the same way, and reading only the first silently drops every
    student but one from the figure. Rows shared between files (the teacher's) must agree,
    for the same reason the merged teacher features must.
    """
    frames = []
    for path in agreement_csvs:
        if not os.path.exists(path):
            print(f"[analysis] no agreement.csv at {path} — its models will be absent from "
                  f"the fidelity figure (it comes from extract, not from probing)")
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()

    ag = pd.concat(frames, ignore_index=True)
    ag = ag[(ag.scheme == scheme) | (ag.scheme == "fp")]
    spread = (ag.groupby(["model", "config"])["cos_centred_teacher_fp"]
              .agg(lambda v: float(np.ptp(v))))
    if (spread > 1e-9).any():
        bad = spread[spread > 1e-9]
        sys.exit(f"[analysis] agreement.csv files disagree on cells {list(bad.index)} "
                 f"(max spread {bad.max():.3e}) — they do not describe the same models")
    ag = ag.drop_duplicates(subset=["model", "config"], keep="first")
    piv = ag.pivot_table(index="model", columns="config", values="cos_centred_teacher_fp")
    return piv.reindex(index=[m for m in model_order if m in piv.index],
                       columns=[c for c in order if c in piv.columns])


_SD_NOTE = ("Bars are +/-1 sd across the 5 fold partitions of the condition-averaged AUROC "
            "-- partition noise on a fixed set of scans, NOT a sampling interval. Do not "
            "read overlap between two series as absence of a difference: the paired "
            "difference has its own spread, printed in summary.txt. The inferential "
            "interval on the endpoint is the condition-level bootstrap.")


def write_report(df, *, chosen, figure_conditions, teacher, scheme, order, model_order,
                 out, agreement_csvs, caption_ptq, label, curves=None):
    """The three figures and the tables behind them. Returns the printable lines.

    Figure 1 is drawn over the full `chosen` list. When `figure_conditions`
    (`--figure-conditions`) is a narrower subset it is drawn too, as fig1_auroc.png, with
    the full list beside it as fig1_auroc_all<N>.png: the unbiased reference the protocol
    asks to print alongside any narrower cut. By default the two lists are the same and
    figure 1 is drawn once.
    """
    from rsqr_eval import figures

    def n_cond(n):
        return f"{n} condition" + ("" if n == 1 else "s")

    colors = figures.assign_colors(model_order, teacher)
    lines = []

    def emit(title, table):
        lines.append(f"\n=== {title} ===\n" + table.to_string())
        print(lines[-1])

    # ── figure 1: AUROC ────────────────────────────────────────────────
    # Drawn once over the primary list, and a second time only when a narrower
    # --figure-conditions subset was asked for (the full list stays the unbiased reference).
    subset = set(figure_conditions) != set(chosen)
    auc_all = auc_pivot(df, order, chosen, model_order)
    sd_all = sd_pivot(curves["primary"], order, model_order) if curves else None
    auc_fig, sd_fig = auc_all, sd_all
    if subset:
        auc_fig = auc_pivot(df, order, figure_conditions, model_order)
        emit(f"mean AUROC over {len(figure_conditions)} figure conditions ({scheme})",
             auc_fig.round(4))
        sd_fig = sd_pivot(curves["figure"], order, model_order) if curves else None
        figures.series_lines(
            auc_fig, title=f"Probe AUROC under quantization — {label}",
            ylabel=f"mean AUROC over {n_cond(len(figure_conditions))}",
            path=os.path.join(out, "fig1_auroc.png"), colors=colors, teacher=teacher,
            hline=0.5, hline_label="chance", yerr=sd_fig,
            caption=caption_ptq + " " + _SD_NOTE)

    emit(f"mean AUROC over all {len(chosen)} primary conditions ({scheme})"
         + (" — unbiased reference" if subset else ""), auc_all.round(4))
    figures.series_lines(
        auc_all, title=f"Probe AUROC under quantization — {label}"
                       + (f" (all {len(chosen)})" if subset else ""),
        ylabel=f"mean AUROC over {n_cond(len(chosen))}",
        path=os.path.join(out, f"fig1_auroc_all{len(chosen)}.png" if subset
                          else "fig1_auroc.png"), colors=colors,
        teacher=teacher, hline=0.5, hline_label="chance", yerr=sd_all,
        caption=caption_ptq + " " + _SD_NOTE)

    if curves:
        emit("sd across repeats of the condition-averaged AUROC (the figure-1 bars)",
             sd_all.round(4))
        lines.append(paired_sd_lines(curves["primary"], teacher, order, model_order))
        print(lines[-1])

    drop = (auc_all.sub(auc_all["fp"], axis=0) * -1).drop(columns=["fp"])
    emit("drop from each model's own FP (positive = worse under quantization)",
         drop.round(4))

    # ── figure 2: difference-in-differences ────────────────────────────
    did = did_table(df, chosen, teacher, order, model_order)
    emit(f"difference-in-differences vs {teacher} over {len(chosen)} primary conditions "
         f"(positive = student degrades less)", did.round(4))
    figures.did_bars(
        did, title=f"Difference-in-differences vs {teacher} — {label}",
        ylabel=f"mean DiD over {n_cond(len(chosen))}",
        path=os.path.join(out, "fig2_did.png"), colors=colors,
        caption="Each model is compared against its OWN full precision, so models starting "
                "at different FP levels cannot confound the comparison. Positive = the "
                "student loses less AUROC to quantization than the teacher does.")

    # ── figure 3: feature fidelity ─────────────────────────────────────
    fid = fidelity_table(agreement_csvs, order, model_order, scheme)
    if not fid.empty:
        emit("centred cosine to TEACHER full-precision features", fid.round(4))
        figures.series_lines(
            fid, title=f"Centred cosine to teacher-FP features — {label}",
            ylabel="centred cosine to teacher FP",
            path=os.path.join(out, "fig3_fidelity.png"), colors=colors, teacher=teacher,
            caption="Reference is the TEACHER's full-precision features throughout — unlike "
                    "the difference-in-differences, which uses each model's own FP. Only "
                    "the teacher is pinned at 1.0 at fp; a student's shortfall there is the "
                    "representation given up to fine-tuning.")
    # One tidy row per (model, config) instead of six separate (model x config) matrices.
    # Every column below used to be its own CSV; they all share this index, so six files
    # carried one table. Any of the old matrices is a single .pivot() from here, and the
    # long form is what pandas/seaborn want anyway. NaN is meaningful and not padding:
    # DiD is undefined for the teacher and at fp, and drop is undefined at fp.
    # The condition-mean of the nested AUROC (D4's primary estimator) per cell, where every
    # primary condition carries one; the figures and the tables above use the swept `auc`.
    nested = None
    if "auc_nested" in df.columns:
        sub = df[df.condition.isin(list(chosen))]
        full = sub.groupby(["model", "config"]).auc_nested.apply(lambda s: s.notna().all())
        nested = (sub.pivot_table(index="model", columns="config", values="auc_nested")
                  .where(full.unstack()))
        nested = nested.reindex(index=[m for m in model_order if m in nested.index],
                                columns=[c for c in order if c in nested.columns])
    parts = {"auc": auc_fig, "auc_primary": auc_all, "auc_nested": nested, "auc_sd": sd_fig,
             "drop_from_own_fp": drop, "did": did,
             "fidelity_cos": fid if not fid.empty else None}
    tidy = None
    for name, tbl in parts.items():
        if tbl is None:
            continue
        s = tbl.stack(future_stack=True).rename(name)
        s.index.names = ["model", "config"]
        tidy = s.to_frame() if tidy is None else tidy.join(s, how="outer")
    if tidy is not None:
        tidy = tidy.reset_index()
        tidy["config"] = pd.Categorical(tidy["config"], categories=order, ordered=True)
        tidy = tidy.sort_values(["model", "config"])
        tidy.to_csv(os.path.join(out, "summary_by_cell.csv"), index=False)

    return lines


# ── stages ─────────────────────────────────────────────────────────────────

def _one_cell(X, y, fold_sets, cell, cond, args, seed):
    res, scores = probing.evaluate_cell(X, y, fold_sets)
    curve = res.pop("curve")
    row = dict(condition=cond, n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()),
               **cell, **res, **{f"auc_C{k}": v for k, v in curve.items()})
    if args.stats and (nested_configs(args) is None or cell["config"] in nested_configs(args)):
        row["auc_nested"], row["auc_nested_sd"] = probing.nested_auc(
            X, y, fold_sets, args.inner_folds, seed)
    return row, scores


def probe_grid(d, conditions: List[str], cells, args):
    """Probe every cell on every selected condition, sharing folds across cells.

    Parallel over cells rather than over conditions: cells are the larger axis (136 vs 8
    here) and they share the fold sets, so this both balances better and keeps the pairing
    exact. Each cell is independent — same folds, same labels, different features — so the
    result does not depend on the worker count.
    """
    labels = d["labels"]
    names = [str(s) for s in d["label_names"]]
    n_jobs = args.n_jobs if args.n_jobs else (os.cpu_count() or 1)
    rows, store = [], {}

    for cond in conditions:
        ci = names.index(cond)
        y_all = labels[:, ci]
        m = y_all != MISSING
        y = y_all[m].astype(int)
        seed = args.seed + 1000 * ci
        fold_sets = probing.folds_for(y, args.folds, args.repeats, seed)

        results = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_one_cell)(d[c["key"]][m], y, fold_sets, c, cond, args, seed)
            for c in cells)

        for (row, scores), c in zip(results, cells):
            rows.append(row)
            for r, s in enumerate(scores):
                store[f"{cond}|{c['key']}|{r}"] = s
        store[f"__y__|{cond}"] = y
        print(f"[analyze] probed {cond:32s} ({len(cells)} cells, {n_jobs} workers)")

    return pd.DataFrame(rows), store


# ── the shared entry-point body ────────────────────────────────────────────

def add_common_args(ap, *, endpoint):
    """Arguments every analysis job takes. Defaults that DIFFER per job are parameters."""
    ap.add_argument("--features", action="append", required=True,
                    help="features.npz from stage 2. Repeatable: several files are merged, "
                         "which is how a comparison spread over separate extract jobs is "
                         "brought back together. Teacher cells must agree exactly.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--scheme", default="ptq_best", help="scheme plotted in the main tables")
    ap.add_argument("--schemes", default="ptq_best")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=0,
                    help="parallel workers over cells; 0 = all cores")
    ap.add_argument("--endpoint-config", default=endpoint,
                    help="the primary endpoint cell (METHOD D5)")
    ap.add_argument("--secondary-config", default="w3a4",
                    help="the pre-registered secondary cell (METHOD D3b)")
    ap.add_argument("--stats", action=argparse.BooleanOptionalAction, default=True,
                    help="nested-CV AUROC (D4's primary estimator), the endpoint statistics "
                         "and endpoints.csv. On by default: they are the headline "
                         "quantities (D5). --no-stats for a quick look.")
    ap.add_argument("--nested-configs", default="all",
                    help="configs that get the nested-CV AUROC: 'all' (default; D5 reports "
                         "absolute AUROC for every cell, and nested is the primary "
                         "estimator) or a comma-separated list, to which fp and the "
                         "endpoint and secondary cells are always added.")
    ap.add_argument("--conditions", required=True,
                    help="the conditions.json `rsqr_eval.splits` wrote (the admitted list, "
                         "METHOD A5), or a comma-separated list. Fixed from label counts; "
                         "there is no selection on the test scans.")
    ap.add_argument("--figure-conditions", default=None,
                    help="subset figure 1 is drawn over, intersected with --conditions. "
                         "Default: the --conditions list itself, drawn once; a narrower "
                         "subset is drawn beside the full list, which stays the unbiased "
                         "reference")
    ap.add_argument("--agreement", action="append", default=None,
                    help="agreement.csv for the fidelity figure. Repeatable. Defaults to "
                         "the one beside each --features file.")
    _slurm.add_argument(ap)
    return ap


def run(args, *, stage, config_order, label, caption_ptq):
    """Load, probe, report. Everything job-type-specific arrives as a parameter."""
    if _slurm.handle(args, stage):
        return

    os.makedirs(args.out, exist_ok=True)
    d = load_features(args.features, args.teacher)
    cells = select_cells(d, args.schemes.split(","))

    # Model order follows first appearance in the cell list, i.e. the order the extract
    # stage was given its --ckpt flags: teacher first, then students. Sorting alphabetically
    # would put the teacher wherever its name happens to fall and reshuffle the palette
    # whenever a student is renamed.
    model_order, seen = [], set()
    for c in cells:
        if c["model"] not in seen:
            seen.add(c["model"])
            model_order.append(c["model"])
    # Floor nets (METHOD D6): fp-only untrained controls stamped by extract. They are
    # probed with everything else but are never students; they enter only through
    # signal retained.
    floors = [f for f in (str(x) for x in d.get("floor_models", [])) if f in seen]
    if args.teacher in floors:
        sys.exit(f"[{stage}] the teacher {args.teacher!r} is listed as a floor net")
    model_order = [m for m in model_order if m not in floors]
    print(f"[{stage}] {len(model_order)} models: {', '.join(model_order)}"
          + (f" | floor nets: {', '.join(floors)}" if floors else ""))
    if args.teacher not in seen:
        sys.exit(f"[{stage}] no model named {args.teacher!r} in the features")

    # Checked BEFORE probing, which is the expensive part: the config order is also the
    # column filter, so a config it omits is dropped from every table without a word. That
    # is how a whole weight-only grid once reduced to a lone `fp` column and exited 0.
    # Discovering it after the probe would mean paying for the probe to learn nothing.
    unknown = sorted({c["config"] for c in cells} - set(config_order))
    if unknown:
        sys.exit(f"[{stage}] configs {unknown} are not in this job type's CONFIG_ORDER — "
                 f"they would be dropped from every table. Wrong entry point for these "
                 f"features, or the order needs extending.")

    # ── 1. conditions ──────────────────────────────────────────────────
    if args.conditions.strip().lower() == "auto":
        sys.exit(f"[{stage}] --conditions auto is removed: it selected conditions on teacher "
                 f"FP AUROC on the test scans, which METHOD A5 (label counts only) forbids")
    chosen = check_conditions(resolve_conditions(args.conditions), d)
    sel_blob = {"selected": chosen, "source": args.conditions, "reselected": False}
    print(f"[{stage}] {len(chosen)} frozen conditions ({args.conditions}) — no "
          f"selection performed on the test scans")
    fig_conditions = (list(chosen) if args.figure_conditions is None else
                      [c for c in resolve_conditions(args.figure_conditions) if c in chosen])
    sel_blob["figure_conditions"] = fig_conditions
    sel_blob["floor_models"] = floors
    with open(os.path.join(args.out, "conditions.json"), "w") as fh:
        json.dump(sel_blob, fh, indent=2)
    if not chosen:
        sys.exit(f"[{stage}] no conditions to probe")
    if not fig_conditions:
        sys.exit(f"[{stage}] --figure-conditions is disjoint from --conditions")

    # ── 2. probe ───────────────────────────────────────────────────────
    df, store = probe_grid(d, chosen, cells, args)
    # Each row's role, so downstream readers (the cross-replicate report) need not infer it.
    df.insert(df.columns.get_loc("model") + 1, "role",
              np.where(df.model == args.teacher, "teacher",
                       np.where(df.model.isin(floors), "floor", "student")))
    df.to_csv(os.path.join(args.out, "probe_results.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, "oof_scores.npz"), **store)

    # ── 3. tables and figures ──────────────────────────────────────────
    order = [c for c in config_order if c in set(df.config)]

    prim_all = df[(df.scheme == args.scheme) | (df.scheme == "fp")]
    prim = prim_all[~prim_all.model.isin(floors)]

    # Per-repeat curves for the figure-1 error bars, from the scores already in memory.
    prim_cells = [c for c in cells if c["scheme"] in (args.scheme, "fp")
                  and c["model"] not in floors]
    curves = {"primary": repeat_auc(store, prim_cells, chosen, args.repeats),
              "figure": repeat_auc(store, prim_cells, fig_conditions, args.repeats)}

    # One per --features file, in the same order, so a comparison assembled from several
    # extract jobs keeps every student in the fidelity figure.
    agreements = args.agreement or [
        os.path.join(os.path.dirname(os.path.abspath(f)), "agreement.csv")
        for f in args.features]
    out_lines = write_report(prim, chosen=chosen, figure_conditions=fig_conditions,
                             teacher=args.teacher, scheme=args.scheme, order=order,
                             model_order=model_order, out=args.out,
                             agreement_csvs=agreements, caption_ptq=caption_ptq,
                             label=label, curves=curves)

    if floors:
        out_lines.append(signal_retained_section(prim_all, chosen, args.teacher, floors,
                                                 order, model_order, args.out))
        print(out_lines[-1])

    # ── 4. endpoint statistics ─────────────────────────────────────────
    if args.stats:
        text, endpoints = stats_section(df[~df.model.isin(floors)], prim, chosen,
                                        fig_conditions, args)
        out_lines.append(text)
        print(out_lines[-1])
        if len(endpoints):
            endpoints.to_csv(os.path.join(args.out, "endpoints.csv"), index=False)

    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")
    print(f"\n[{stage}] wrote {args.out} (conditions.json, csv, figures, summary.txt)")


def nested_configs(args):
    """Configs whose cells get `auc_nested`: None means every config ('all', the default);
    otherwise --nested-configs plus fp, the endpoint and the secondary cell."""
    if args.nested_configs.strip().lower() == "all":
        return None
    return (set(args.nested_configs.split(","))
            | {"fp", args.endpoint_config, getattr(args, "secondary_config", None)}) - {None}


def did_per_condition(wide: pd.DataFrame, conditions: Sequence[str], teacher: str,
                      student: str, config: str) -> np.ndarray:
    """Per-condition d_c = (teacher fp - teacher q) - (student fp - student q).

    `wide` is indexed (condition, model) with one column per config. Conditions missing
    either model or holding a non-finite AUROC are dropped, so the caller's n is the length
    of the result, not of `conditions`.
    """
    d = []
    for cond in conditions:
        try:
            t, s = wide.loc[(cond, teacher)], wide.loc[(cond, student)]
        except KeyError:
            continue
        if "fp" not in t.index or config not in t.index:
            continue
        v = (t["fp"] - t[config]) - (s["fp"] - s[config])
        if np.isfinite(v):
            d.append(float(v))
    return np.asarray(d)


def gap_per_condition(wide: pd.DataFrame, conditions: Sequence[str], teacher: str,
                      student: str, config: str) -> np.ndarray:
    """Per-condition quantized gap g_c = student q - teacher q (METHOD D5, the second
    primary endpoint): is the quantized student better in absolute terms? Dropped the same
    way as `did_per_condition`."""
    g = []
    for cond in conditions:
        try:
            t, s = wide.loc[(cond, teacher)], wide.loc[(cond, student)]
        except KeyError:
            continue
        if config not in t.index:
            continue
        v = s[config] - t[config]
        if np.isfinite(v):
            g.append(float(v))
    return np.asarray(g)


def endpoint_stats(d: np.ndarray) -> dict:
    """Mean, condition-bootstrap CI and conditions won (of those with a non-zero value) of
    per-condition values. No p-values: the report gives estimates and intervals only
    (METHOD D5, decided 2026-11-09)."""
    mean, lo, hi = stats.bootstrap_mean_over_conditions(d)
    st = stats.sign_test(d)                       # used for its counts only
    return dict(mean=mean, ci_lo=lo, ci_hi=hi, n=st["n"], wins=st["n_pos"])


def did_line(student: str, d: np.ndarray, name: str = "DiD") -> str:
    """One printed endpoint row: mean, condition-bootstrap CI, conditions won."""
    s = endpoint_stats(d)
    return (f"  {student:12s} {name}={s['mean']:+.4f}  95% CI [{s['ci_lo']:+.4f}, "
            f"{s['ci_hi']:+.4f}]  wins {s['wins']}/{s['n']}")


def stats_section(df, prim, chosen, fig_conditions, args):
    """Both D5 quantities with condition-bootstrap CIs, on the primary conditions.

    Per config: the difference-in-differences and the quantized gap (student q - teacher
    q), each on `auc_nested` (D4's primary estimator; C chosen by inner CV, so it never sees
    the scores it is judged on) and on the swept `auc` (descriptive and optimistic). The
    endpoint cell is the primary endpoint, the secondary cell the pre-registered secondary
    (D3b); any other nested config is descriptive. The CI resamples conditions, not scans.
    Returns (text, endpoints): `endpoints` is the same numbers, one row per (student,
    config, estimator, endpoint), for `endpoints.csv` and the cross-replicate report.
    `fig_conditions` is accepted for the caller's signature and not used: a figure subset
    is not part of the protocol.
    """
    lines, rows = [], []
    students = [m for m in prim.model.unique() if m != args.teacher]
    secondary = getattr(args, "secondary_config", None)
    role = {secondary: "secondary", args.endpoint_config: "primary"}   # primary wins a tie
    for col, tag, est in (("auc_nested", "nested C, PRIMARY estimator", "nested"),
                          ("auc", "swept C, descriptive (optimistic)", "swept")):
        if col not in prim.columns:
            continue
        wide = prim.pivot_table(index=["condition", "model"], columns="config", values=col)
        want = nested_configs(args)
        others = sorted(c for c in wide.columns if c not in ("fp", args.endpoint_config,
                                                             secondary)
                        and (want is None or c in want))
        configs = list(dict.fromkeys(c for c in (args.endpoint_config, secondary) if c))
        configs += others
        for cfg in configs:
            if cfg not in wide.columns or "fp" not in wide.columns:
                continue
            r = role.get(cfg, "descriptive")
            for endpoint, fn, name, title in (
                    ("did", did_per_condition, "DiD", "difference-in-differences"),
                    ("gap", gap_per_condition, "GAP", "quantized gap (student - teacher)")):
                block = []
                for student in students:
                    v = fn(wide, chosen, args.teacher, student, cfg)
                    if len(v):
                        block.append(did_line(student, v, name))
                        rows.append(dict(student=student, config=cfg, role=r,
                                         estimator=est, endpoint=endpoint,
                                         **endpoint_stats(v)))
                if block:
                    lines.append(f"\n=== {title} at {cfg}, {args.scheme}, {tag} "
                                 f"({len(chosen)} primary conditions) [{r}] ===")
                    lines.extend(block)
    if not lines:
        return (f"\n[stats] neither fp nor --endpoint-config {args.endpoint_config!r} "
                f"carries a DiD in this grid — skipping the paired tests", pd.DataFrame())
    if "auc_nested" in df.columns:
        gap = (df.auc - df.auc_nested).dropna()
        if len(gap):
            lines.append(f"\n  optimism of the swept C over {len(gap)} cells: "
                         f"mean {gap.mean():+.4f} (quote auc_nested for absolute values)")
    return "\n".join(lines), pd.DataFrame(rows)


def signal_retained_section(prim_all, chosen, teacher, floors, order, model_order, out):
    """Signal retained (METHOD D6): 100 * (A - F) / (T - F), a ratio of MEANS over the
    primary conditions, where A is a cell's mean AUROC, T the teacher's fp mean AUROC and F
    the floor nets' mean fp AUROC (averaged over the floor nets too). The denominator is the
    teacher's fp for every model, so a student can exceed 100. Per-condition ratios are not
    used: their denominators can be near zero or negative. On `auc_nested` when every cell
    carries it (the primary estimator), else on the swept `auc`, and says which. Writes
    signal_retained.csv.
    """
    sub = prim_all[prim_all.condition.isin(list(chosen))]
    col = ("auc_nested" if "auc_nested" in sub.columns and sub.auc_nested.notna().all()
           else "auc")
    piv = sub.pivot_table(index="model", columns="config", values=col)
    floor = float(sub[sub.model.isin(floors) & (sub.config == "fp")][col].mean())
    t_fp = float(piv.loc[teacher, "fp"])
    sig = 100.0 * (piv - floor) / (t_fp - floor)
    sig = sig.reindex(index=[m for m in model_order if m in sig.index],
                      columns=[c for c in order if c in sig.columns])
    long = sig.stack(future_stack=True).rename("signal_retained").reset_index()
    long["estimator"], long["floor"], long["teacher_fp"] = col, floor, t_fp
    long.to_csv(os.path.join(out, "signal_retained.csv"), index=False)
    return (f"\n=== signal retained (%) above the random-init floor, {col} over "
            f"{len(chosen)} primary conditions; floor {floor:.4f} ({len(floors)} nets), "
            f"teacher fp {t_fp:.4f} ===\n" + sig.round(1).to_string())


# ── partition-noise error bars ─────────────────────────────────────────────

def repeat_auc(store, cells, conditions, repeats):
    """{(model, config): [AUROC per repeat, averaged over conditions]}.

    Recomputed from the stored out-of-fold scores rather than from `auc_sd` in the results
    table. `auc_sd` is the spread of ONE condition's AUROC across partitions; the figure
    plots the condition-AVERAGE, and averaging first then taking the spread keeps whatever
    correlation the shared scans induce across conditions. Combining the per-condition sds
    instead would have to assume that correlation away.

    Free: the scores are already in memory from the probe, so nothing is refitted.
    """
    from rsqr_eval import probing

    out = {}
    for cell in cells:
        per_repeat = []
        for r in range(repeats):
            vals = []
            for cond in conditions:
                key, ykey = f"{cond}|{cell['key']}|{r}", f"__y__|{cond}"
                if key in store and ykey in store:
                    vals.append(probing.auc(store[ykey], store[key]))
            if vals:
                per_repeat.append(float(np.mean(vals)))
        if per_repeat:
            out[(cell["model"], cell["config"])] = np.asarray(per_repeat)
    return out


def sd_pivot(curves, order, model_order):
    """Std across repeats of the condition-averaged AUROC, shaped like the AUROC pivot."""
    rows = {m: {c: (float(np.std(curves[(m, c)], ddof=1))
                    if (m, c) in curves and len(curves[(m, c)]) > 1 else np.nan)
                for c in order}
            for m in model_order}
    return pd.DataFrame(rows).T.reindex(index=model_order, columns=order)


def paired_sd_lines(curves, teacher, order, model_order) -> str:
    """Marginal per-cell spread beside the spread of the PAIRED difference.

    Both are printed because neither alone is readable. Sharing folds across cells makes the
    comparison paired, but it does NOT make the difference quieter in general: the DiD
    combines four cells, and measured here its partition sd comes out comparable to or
    larger than any single cell's (w4a4: paired 0.003-0.005 against marginal 0.001-0.003).
    Cancellation shows up only where the two models genuinely agree — at w8afp, where
    student and teacher are near-identical, the paired sd collapses to 0.0001.

    So the honest use of these numbers is as a scale check on the point estimates, not as a
    test. The inferential statement is the condition-level bootstrap in `stats_section`;
    this is partition noise on one fixed set of scans.
    """
    lines = ["\n=== partition noise: marginal vs paired (sd across repeats) ==="]
    configs = [c for c in order if c != "fp"]
    for student in [m for m in model_order if m != teacher]:
        for cfg in configs:
            need = [(teacher, "fp"), (teacher, cfg), (student, "fp"), (student, cfg)]
            if any(k not in curves for k in need):
                continue
            t_fp, t_q, s_fp, s_q = (curves[k] for k in need)
            did = (t_fp - t_q) - (s_fp - s_q)
            if len(did) < 2:             # one repeat: no spread to report (as sd_pivot)
                lines.append(f"  {student:12s} {cfg:6s} marginal sd=n/a   paired DiD sd=n/a"
                             f"   DiD={float(did.mean()):+.4f}  (1 repeat)")
                continue
            marg = float(np.std(curves[(student, cfg)], ddof=1))
            lines.append(f"  {student:12s} {cfg:6s} marginal sd={marg:.4f}   "
                         f"paired DiD sd={float(np.std(did, ddof=1)):.4f}   "
                         f"DiD={float(did.mean()):+.4f}")
    return "\n".join(lines)

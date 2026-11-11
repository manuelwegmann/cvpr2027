"""Is the label information still inside the teacher's leading subspace after quantization?

    python -m rsqr_eval.probe_rank_grid --features runs/<rN>/grid/features.npz \
        --fit-features runs/<rN>/grid_val/features.npz \
        --conditions runs/pillar0_seeds/conditions.json \
        --out runs/<rN>/grid/report/probe_rank_grid

**Descriptive (METHOD D7).** The pre-registered geometry endpoint is rho@10 from
`spectrum.py`; this arm is reported as mean ± s.d. across replicates.

**One basis for every cell: the teacher's full-precision top-k, unstandardised.** The
teacher-FP principal components are computed once on the raw teacher-FP features of the
TEST scans (official test; label-free, METHOD D7 2026-11-11) -- the basis `spectrum.py`'s
rho@k is defined in, so the two arms speak about the same space -- and every cell is
projected onto them unchanged, so a given k means the same directions for the teacher and
for a student and the two are commensurable. There is exactly one variance curve, and each
figure is the teacher's curve with a second probe line added.

**Fit on val, scored on test (METHOD D4/D7, 2026-11-11).** Both the val features
(`--fit-features`) and the test features (`--features`) of every cell are projected onto
that one basis. For every k, and for the anchor, C is chosen by 5-fold x 5-repeat
cross-validation inside val (folds shared across every cell and k), the unscaled probe is
refit on all of val and scored once on test (`_probe_rank.val_fit_curve`).

**What this measures, which the project does not otherwise have:**

  `analyze.py`      refit probe, full space   -> does the information exist ANYWHERE?
  here              fixed basis, refit probe  -> is the information still in this SUBSPACE?

Note it is insensitive to rotation *within* the top-k subspace: a cell that scrambles its
coordinates but keeps the information in the same k directions scores full marks. That is
deliberate -- it isolates subspace alignment from coordinate drift -- but it must be stated,
or the numbers will be read as frozen-transfer numbers, which they are not.

**Every cell gets its own anchor row**: the same unscaled val-fit probe on its unprojected
features. Projecting onto all D components is a rotation of the cell's own centred
features, so k=D reproduces that anchor exactly for every cell (up to solver tolerance),
and the tolerance check applies grid-wide.

**Retention uses ONE common denominator and the replicate's own floor** (METHOD D6, D7):
for each (model, config, k), 100% is the teacher's full-precision anchor and 0% is the
random-init floor nets' fp anchor, as a RATIO OF MEANS over the conditions:
(mean_c AUC_k - mean_c floor) / (mean_c teacher-FP anchor - mean_c floor). Dividing each cell
by its own anchor would send every line to 1.0 at k=D by construction; per-condition ratios
are unusable because a condition's teacher margin over the floor can be near zero or
negative. The floor nets are read from the features file's `floor_models` stamp (or
`--floor-models`); without any, no retention is computed -- there is no chance-level
fallback, because a random deep net probes well above chance.

**Per student, never pooled**, and floor nets are never students. **Every model is PROBED;
only the figures narrow**: `--plot-models` draws a subset, and the CSV, the mean table and
the printed pivot always carry every model, so any claim rests on the table.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from rsqr_eval import _slurm, figures, probing, spectrum            # noqa: E402
from rsqr_eval._analysis import (                                   # noqa: E402
    check_conditions, check_val_counts, load_features, load_val_features, masked_labels)
from rsqr_eval._probe_rank import (                                 # noqa: E402
    AUROC_LEFT, AUROC_RIGHT, DEFAULT_KS, PCA, RAW, RETENTION_LIM, cumulative_variance,
    diagnostics_note, draw_variance, endpoint_gap, legend, n_workers, parse_ks,
    twin_axes, val_fit_curve)
from rsqr_eval.labels import resolve_conditions                     # noqa: E402

# The one Pillar-0 estimator (METHOD D4/D7, 2026-11-11), stamped into both output CSVs and
# checked by seeds_report and --figures-only.
ESTIMATOR = "val_fit"

BY = ("condition", "model", "config")

STUDENT_COLOR = figures.PALETTE[0]
STUDENT_MARKER = figures.MARKERS[2]        # "^" -- "o" is the teacher's, "s" the variance's


def select_cells(payload, models: Sequence[str], configs: Sequence[str], scheme: str,
                 teacher: str, floor_models: Sequence[str] = ()) -> List[Dict]:
    """The cells to probe, in the order the extract stage was given its --ckpt flags.

    `teacher/fp` is forced in: it is the retention denominator and the single-representation
    reference. Full-precision cells carry scheme `fp`, so they are matched on config
    rather than on `--scheme`.
    """
    forced = [teacher, *floor_models]
    want_m, want_c = set(models), set(configs)
    cells, seen = [], set()
    for entry in (str(x) for x in payload["cells"]):
        model, config, sch, key = entry.split("|")
        keep = (model in want_m and config in want_c
                and (config == "fp" or sch == scheme))
        # teacher/fp is the denominator; any floor model's fp cell is the other end of it.
        if keep or (model in set(forced) and config == "fp"):
            if key not in seen:
                seen.add(key)
                cells.append(dict(model=model, config=config, scheme=sch, key=key))
    return cells


def sweep_grid(payload, val_payload, cells, conditions, ks, *, teacher, folds, repeats,
               seed, n_jobs):
    """Probe every (cell, condition, k) through ONE fixed teacher-FP map, fit on val and
    scored on test (METHOD D4/D7, 2026-11-11).

    `payload` is the test features, `val_payload` the val features of the same cells. The
    basis is the raw teacher-FP PCA of the TEST scans (`spectrum.reference_basis`, label-free);
    val features never enter it. Cells are the outer loop so each projection is computed
    once; the val fold sets are built per condition up front (`folds_for(y_val, folds,
    repeats, seed + 1000 * condition index)`, as in analyze) and reused across every cell
    and k, so all cell-to-cell comparisons are paired on identical splits.
    """
    T = np.asarray(payload[f"feat_{teacher}__fp"], dtype=np.float64)
    Vt, eigenvalues = spectrum.reference_basis(T)     # raw teacher-FP basis on TEST (D7)
    cum_var = cumulative_variance(eigenvalues)

    names = [str(s) for s in payload["label_names"]]
    lab, fold_sets = {}, {}
    for cond in conditions:
        lab[cond] = (masked_labels(payload, cond), masked_labels(val_payload, cond))
        yv = lab[cond][1][1]
        check_val_counts(yv, cond, folds)
        fold_sets[cond] = probing.folds_for(yv, folds, repeats,
                                            seed + 1000 * names.index(cond))

    rows = []
    for cell in cells:
        Xt = np.asarray(payload[cell["key"]], dtype=np.float64)
        Xv = np.asarray(val_payload[cell["key"]], dtype=np.float64)
        # Each set is centred by its OWN mean inside `project`, as spectrum.py does. For
        # the probe that is harmless: the probe is fit on val and applied to test, and
        # centring test by its own mean rather than val's shifts every test row by the same
        # vector, hence every test score by the same constant, and AUROC is invariant to a
        # constant shift of the scores.
        Pt, Pv = spectrum.project(Xt, Vt), spectrum.project(Xv, Vt)
        for cond in conditions:
            (mt, yt), (mv, yv) = lab[cond]
            rows.extend(val_fit_curve(Pv[mv], Xv[mv], yv, Pt[mt], Xt[mt], yt,
                                      fold_sets[cond], ks, cum_var,
                                      {"condition": cond, "model": cell["model"],
                                       "config": cell["config"], "scheme": cell["scheme"]},
                                      n_jobs))
        print(f"[probe_rank_grid] probed {cell['model']}/{cell['config']} "
              f"({len(conditions)} conditions x {len(ks)} ranks + anchor)")

    return pd.DataFrame(rows).assign(estimator=ESTIMATOR), cum_var


def denominator(df: pd.DataFrame, teacher: str) -> pd.Series:
    """The teacher's full-precision unprojected probe, per condition."""
    ref = df[(df.model == teacher) & (df.config == "fp") & (df.probe == RAW)]
    if ref.empty:
        sys.exit(f"[probe_rank_grid] no {teacher}/fp anchor rows -- nothing to measure "
                 f"retention against")
    return ref.set_index("condition")["auc"]


def floor_anchor(df: pd.DataFrame, floor_models: Sequence[str]) -> pd.Series:
    """Per-condition floor: the mean, over the floor nets, of their fp unprojected probe.

    A randomly initialised deep net is not a bag of noise -- its features are a structured
    nonlinear function of the input, and a linear probe on them lands well above chance.
    Whatever the architecture gives for free is not something quantization can destroy, so
    it is the 0% of retention (METHOD D6). One draw is a coin flip, not a floor, which is why
    the mean over the floor nets is taken.
    """
    ref = df[(df.model.isin(list(floor_models))) & (df.config == "fp") & (df.probe == RAW)]
    if ref.empty:
        sys.exit(f"[probe_rank_grid] floor nets {list(floor_models)} have no fp anchor "
                 f"rows; they must be probed for their probe to be a floor")
    return ref.groupby("condition").auc.mean()


def summarize(df: pd.DataFrame, teacher: str, floor_models: Sequence[str] = ()) -> pd.DataFrame:
    """Per (model, config, k): mean AUROC over conditions, and retention as a RATIO OF
    MEANS over the same conditions, (mean AUC_k - mean floor) / (mean teacher-FP anchor -
    mean floor). Without floor nets `ret_mean` is NaN: there is no chance fallback.
    Floor nets themselves are not summarised."""
    ref = denominator(df, teacher)
    pca = df[(df.probe == PCA) & ~df.model.isin(list(floor_models))]
    g = pca.groupby(["model", "config", "k"])
    out = g.agg(cum_var=("cum_var", "first"), auc_mean=("auc", "mean")).reset_index()
    if floor_models:
        fl = floor_anchor(df, floor_models)
        conds = pca.condition.unique()
        f, t = float(fl.reindex(conds).mean()), float(ref.reindex(conds).mean())
        out["ret_mean"] = (out.auc_mean - f) / (t - f)
    else:
        out["ret_mean"] = np.nan
    return out


def claim(s: pd.DataFrame, teacher: str, student: str, config: str) -> str:
    """The numeric sentence the captions carry, built from the measured table."""
    ks = sorted(s.k.unique())
    picks = [k for k in (10, 50) if k in ks] or ks[:1]
    parts = []
    for k in picks:
        t = s[(s.model == teacher) & (s.k == k)].ret_mean
        u = s[(s.model == student) & (s.k == k)].ret_mean
        if len(t) and len(u):
            parts.append(f"at k={k}, {teacher} {float(t.iloc[0]) * 100:.1f}% vs {student} "
                         f"{float(u.iloc[0]) * 100:.1f}%")
    return (f"Signal retained at {config}: " + "; ".join(parts) + ".") if parts else ""


def _pair(s: pd.DataFrame, teacher: str, student: str, config: str, col: str):
    """`(ks, teacher series, student series, cum_var)` for one figure."""
    t = s[(s.model == teacher) & (s.config == config)].sort_values("k")
    u = s[(s.model == student) & (s.config == config)].sort_values("k")
    return (list(t.k), t[col].to_numpy(), u[col].to_numpy(), t.cum_var.to_numpy())


def _draw(s, teacher, student, config, path, caption, *, col, left, right, title, ylabel,
          hline=None, hline_label=None):
    """The shared body of both figures: two probe lines plus the one variance curve.

    House convention for the teacher, from `figures.series_lines`: grey, dashed, hollow
    marker -- it is a reference the eye reads the student against, not one series among
    equals. The student takes a palette colour, a solid line and a different marker, so the
    three series separate by shape as well as colour.
    """
    ks, ty, uy, cum = _pair(s, teacher, student, config, col)
    fig, ax, ax2, x = twin_axes(title, ylabel, ks, left=left, right=right)

    if hline is not None:
        ax.axhline(hline, color=figures.INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
                   zorder=1)
        if hline_label:
            # Opaque backing in the surface colour: the variance curve crosses this exact
            # height somewhere in most panels (it maps 0-1 onto the left axis's 0.5-1.0, so
            # it passes the floor between k=10 and k=20 on Pillar-0), and where it crosses
            # moves with the config. A bbox keeps the label legible without having to pick
            # a corner that happens to be empty in one figure and occupied in the next.
            ax.annotate(hline_label, (x[0], hline), xytext=(0, 4),
                        textcoords="offset points", color=figures.INK_MUTED, fontsize=8,
                        va="bottom", zorder=5,
                        bbox=dict(facecolor=figures.SURFACE, edgecolor="none", pad=1.5))
    ax.plot(x, ty, color=figures.TEACHER_COLOR, linewidth=1.8,
            linestyle=figures.TEACHER_DASH, marker=figures.MARKERS[0], markersize=5.5,
            markerfacecolor=figures.SURFACE, markeredgecolor=figures.TEACHER_COLOR,
            markeredgewidth=1.4, zorder=3, label=f"{teacher} ({config}, reference)")
    ax.plot(x, uy, color=STUDENT_COLOR, linewidth=2.4, marker=STUDENT_MARKER,
            markersize=6, zorder=4, label=f"{student} ({config})")
    if ax2 is not None:
        draw_variance(ax2, x, cum)
    legend(ax, ax2)
    figures._finish(fig, path, caption)


def draw_pair(s, teacher, student, config, out, head, note, floor=None):
    """Both figures for one (config, student), on `_probe_rank.twin_axes`.

    `floor` is the retention denominator's lower end, averaged over conditions -- the
    floor nets' unprojected probe -- or `None` when there are no floor nets, in which case
    only the AUROC figure is drawn. It does two things, and both are about not lying in the
    axis furniture:

      * the AUROC panel gets it as a labelled horizontal line, so the reader can see how
        much of every curve is what the architecture gives before any training. Without it
        an absolute-AUROC panel invites the whole height above 0.5 to be read as learned.
      * the retention y-label names BOTH ends of the normalisation. "above chance" is
        simply false once the floor moves, and a label that describes the wrong denominator
        is worse than a vague one.
    """
    # Three short lines, not two long ones: the y-label is rotated, so its length is
    # measured against the AXIS HEIGHT, and the two-line spelling overran it and clipped
    # its own closing bracket at figsize (9, 5.2).
    retention_ylabel = (
        f"probe signal retained\n(0 = random init,\n1 = {teacher} FP; both unprojected)")
    floor_clause = (
        f"The dashed line is the untrained-network floor ({floor:.3f}), the same quantity "
        f"retention divides by. " if floor is not None else "")

    _draw(s, teacher, student, config,
          os.path.join(out, f"fig_{config}_{student}_auroc.png"),
          head + "Both axes span their full attainable range and are NOT fitted to the "
                 "data, so the gap between the curves is not an authored quantity. "
          + floor_clause +
          "Probes fit on official val (C by 5x5 cross-validation inside val) and scored "
          "once on official test; the basis is computed on the test scans' teacher-FP "
          "features, label-free. " + note,
          col="auc_mean", left=AUROC_LEFT, right=AUROC_RIGHT,
          title=f"Probe AUROC in the {teacher}-FP top-k subspace - {config}",
          ylabel="mean AUROC over conditions",
          hline=floor,
          # Short on purpose: the variance curve lives on the TWIN axis, which matplotlib
          # draws above this one, so no zorder here can put text over it -- only keeping
          # the label clear of the crossing works. It reaches the floor between k=10 and
          # k=20, so the label must end before that. The caption carries the full wording.
          hline_label=(f"random init ({floor:.3f})" if floor is not None else None))
    if floor is None:
        return                         # no floor nets, no retention (no chance fallback)
    _draw(s, teacher, student, config,
          os.path.join(out, f"fig_{config}_{student}_retention.png"),
          head + "Both lines share ONE denominator, so the vertical gap between them is a "
                 "difference of fractions and neither is pinned to 1.0 by construction. "
                 "Variance explained is on the AUROC panel and is deliberately not "
                 "repeated here. " + note,
          col="ret_mean", left=RETENTION_LIM, right=None,
          title=f"Signal retained in the {teacher}-FP top-k subspace - {config}",
          ylabel=retention_ylabel, hline=1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", action="append", required=True,
                    help="test features (official test): the basis is computed on their "
                         "teacher-FP cell and every probe is scored on them")
    ap.add_argument("--fit-features", action="append", required=True,
                    help="val features (official val, `extract --feature-set val`) of the "
                         "same grid, where every probe is fit (METHOD D4/D7). Repeatable; "
                         "must share the test files' split_id, cells and label columns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher",
                    help="supplies the basis and the retention denominator")
    ap.add_argument("--models", default="",
                    help="comma-separated; default every model in the features file")
    ap.add_argument("--plot-models", default="all",
                    help="students to draw, comma-separated; 'all' (default) draws every "
                         "one. Every model is probed either way -- this narrows the figures "
                         "only, because thirty near-identical panels get skimmed. A narrower "
                         "choice is made after seeing the results, so the captions label it "
                         "as selection. Floor nets are never students.")
    ap.add_argument("--floor-models", default="",
                    help="untrained-network floor nets whose fp probe is the 0%% of retention, "
                         "comma-separated and averaged over them (METHOD D6). Default: the "
                         "features file's `floor_models` stamp. Without any, retention is "
                         "not computed (there is no chance fallback). Their fp cells are "
                         "forced into the grid.")
    ap.add_argument("--configs", default="all",
                    help="'all' (default): every config in the file, i.e. the D3 grid; or a "
                         "comma-separated list. One figure pair per (config, student); fp is "
                         "the useful control: it shows how much of any gap is fine-tuning "
                         "drift rather than quantization.")
    ap.add_argument("--scheme", default="ptq_best")
    ap.add_argument("--conditions", default=None,
                    help="the conditions.json `rsqr_eval.splits` wrote (METHOD A5), or a "
                         "comma-separated list; must be the one analyze used. Required "
                         "unless --figures-only")
    ap.add_argument("--ks", default=DEFAULT_KS)
    ap.add_argument("--folds", type=int, default=5,
                    help="folds of the val cross-validation that chooses C (METHOD D4)")
    ap.add_argument("--repeats", type=int, default=5,
                    help="repeats of that val cross-validation")
    ap.add_argument("--seed", type=int, default=0,
                    help="val fold seed; must match the analyze stage")
    ap.add_argument("--n-jobs", type=int, default=0, help="0 = the allocated cores")
    ap.add_argument("--figures-only", action="store_true")
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
    if args.conditions is None and not args.figures_only:
        ap.error("--conditions is required (no default list, METHOD A5)")
    if _slurm.handle(args, "probe_rank_grid"):
        return

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "probe_rank_grid.csv")

    if args.figures_only:
        if not os.path.exists(csv_path):
            sys.exit(f"[probe_rank_grid] --figures-only needs an existing {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"[probe_rank_grid] --figures-only: reusing {len(df)} probes")
    else:
        d = load_features(args.features, args.teacher)
        dv = load_val_features(args.fit_features, args.teacher, d, args.features)
        if f"feat_{args.teacher}__fp" not in d:
            sys.exit(f"[probe_rank_grid] no feat_{args.teacher}__fp in the features file")

        all_models, seen = [], set()
        for entry in (str(x) for x in d["cells"]):
            m = entry.split("|")[0]
            if m not in seen:
                seen.add(m)
                all_models.append(m)
        stamped = [str(f) for f in d.get("floor_models", [])]
        floor_models = ([x.strip() for x in args.floor_models.split(",") if x.strip()]
                        or stamped)
        # A stamped floor net is never a student, even when --floor-models names only some.
        not_students = set(floor_models) | set(stamped)
        models = ([x.strip() for x in args.models.split(",") if x.strip()]
                  or [m for m in all_models if m not in not_students])
        missing = [m for m in models if m not in seen]
        if missing:
            sys.exit(f"[probe_rank_grid] models absent from the features file: {missing}")

        # 'all' from the cells themselves: with several --features files the payload's own
        # `configs` index is the first file's only.
        configs = (list(dict.fromkeys(str(e).split("|")[1] for e in d["cells"]))
                   if args.configs.strip().lower() == "all"
                   else [c.strip() for c in args.configs.split(",") if c.strip()])
        absent = [m for m in floor_models if m not in seen]
        if absent:
            sys.exit(f"[probe_rank_grid] --floor-models absent from the features file: "
                     f"{absent}")
        cells = select_cells(d, models, configs, args.scheme, args.teacher, floor_models)
        if not cells:
            sys.exit("[probe_rank_grid] no cells matched --models/--configs/--scheme")
        conditions = check_conditions(resolve_conditions(args.conditions), d)
        D = int(d[f"feat_{args.teacher}__fp"].shape[1])
        ks = parse_ks(args.ks, D)
        print(f"[probe_rank_grid] {len(cells)} cells, {len(conditions)} conditions, "
              f"k in {ks}, basis = {args.teacher}/fp on test (D={D}); fit on val, "
              f"scored on test")

        df, cum_var = sweep_grid(d, dv, cells, conditions, ks, teacher=args.teacher,
                                 folds=args.folds, repeats=args.repeats, seed=args.seed,
                                 n_jobs=n_workers(args.n_jobs))
        df.to_csv(csv_path, index=False)

        with open(os.path.join(args.out, "probe_rank_grid_provenance.json"), "w") as fh:
            json.dump({"features": list(args.features),
                       "fit_features": list(args.fit_features), "teacher": args.teacher,
                       "basis": f"{args.teacher}/fp on test (raw, unstandardised)",
                       "estimator": "val_fit (C by val CV, refit on val, scored on test)",
                       "models": list(models), "floor_models": list(floor_models),
                       "configs": configs, "scheme": args.scheme,
                       "conditions": list(conditions), "ks": [int(k) for k in ks], "D": D,
                       "folds": args.folds, "repeats": args.repeats, "seed": args.seed,
                       "endpoint_gap_max": endpoint_gap(df, BY),
                       "cum_var_at_k": {str(int(k)): float(cum_var[k - 1]) for k in ks},
                       "descriptive": True}, fh, indent=2)

    if args.figures_only:
        prov = os.path.join(args.out, "probe_rank_grid_provenance.json")
        stamped = (json.load(open(prov)).get("floor_models", [])
                   if os.path.exists(prov) else [])
        floor_models = ([x.strip() for x in args.floor_models.split(",") if x.strip()]
                        or stamped)
    ref = denominator(df, args.teacher)
    if floor_models:
        fl = floor_anchor(df, floor_models)
        floor_note = (f"Retention floor: mean fp probe of {', '.join(floor_models)} "
                      f"({fl.mean():.4f} over conditions); 100% is {args.teacher} FP "
                      f"({ref.mean():.4f}); a ratio of means over the conditions.")
    else:
        fl = None
        floor_note = ("No floor nets in the features file and no --floor-models: retention "
                      "is not computed (there is no chance-level fallback, METHOD D6).")
    # A rows file from before 2026-11-11 (C by CV inside the holdout) carries no stamp, so
    # --figures-only on it is refused rather than re-summarised as if it were val-fit.
    if "estimator" not in df.columns or set(map(str, df.estimator)) != {ESTIMATOR}:
        sys.exit(f"[probe_rank_grid] {csv_path} was not made by the val-fit probe "
                 f"({ESTIMATOR!r}, METHOD D4/D7 2026-11-11); re-run without --figures-only")
    s = summarize(df, args.teacher, floor_models)
    s["estimator"] = ESTIMATOR
    s.to_csv(os.path.join(args.out, "probe_rank_grid_mean.csv"), index=False)

    if floor_models:
        print("\n=== retention in the teacher-FP top-k subspace, ratio of means over "
              "conditions ===")
        piv = s.pivot_table(index=["config", "model"], columns="k", values="ret_mean")
    else:
        print("\n=== mean AUROC in the teacher-FP top-k subspace ===")
        piv = s.pivot_table(index=["config", "model"], columns="k", values="auc_mean")
    print(piv.round(4).to_string())

    note = diagnostics_note(df[~df.model.isin(list(floor_models))], BY) + "  " + floor_note
    print("\n" + note)

    # Floor cells are a reference, not students: they are what retention is measured
    # AGAINST, so drawing them as a comparison line would be circular.
    students = [m for m in s.model.unique()
                if m != args.teacher and m not in set(floor_models)]
    wanted = [x.strip() for x in args.plot_models.split(",") if x.strip()]
    if wanted and wanted != ["all"]:
        unknown = [w for w in wanted if w not in students]
        if unknown:
            sys.exit(f"[probe_rank_grid] --plot-models names models that were not probed "
                     f"as students: {unknown}")
        students = [m for m in students if m in wanted]
    print(f"[probe_rank_grid] drawing {len(students)} of "
          f"{len(s.model.unique()) - 1} students: "
          f"{', '.join(students)}")
    for config in [c for c in s.config.unique()]:
        if s[(s.model == args.teacher) & (s.config == config)].empty:
            # The teacher is the reference line; a student-only config (possible in a
            # merged file under --configs all) has nothing to draw against.
            print(f"[probe_rank_grid] no {args.teacher}/{config} cell: no figures for "
                  f"{config} (still in the CSVs)")
            continue
        for student in students:
            if s[(s.model == student) & (s.config == config)].empty:
                continue
            head = (f"Descriptive (METHOD D7). Every cell projected onto ONE fixed basis -- "
                    f"the raw {args.teacher}-FP principal components of the test scans -- "
                    f"and probes fit on val and scored on test on the leading k components, "
                    f"without a scaler on the components. "
                    f"Measures whether the label information is still inside that subspace; "
                    f"insensitive to rotation WITHIN it, so these are not frozen-transfer "
                    f"numbers. This pair is drawn from a larger grid and was chosen after "
                    f"seeing the results -- every model probed is in probe_rank_grid.csv, "
                    f"and claims rest on that table, not on this panel. "
                    + (f"{claim(s[s.config == config], args.teacher, student, config)} "
                       if floor_models else ""))
            draw_pair(s, args.teacher, student, config, args.out, head, note,
                      floor=(float(fl.mean()) if floor_models else None))
    print(f"\n[probe_rank_grid] wrote {args.out}")


if __name__ == "__main__":
    main()

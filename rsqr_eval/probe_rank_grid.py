"""Is the label information still inside the teacher's leading subspace after quantization?

    python -m rsqr_eval.probe_rank_grid \
        --features runs/pillar0_paper/grid_all/features.npz \
        --out runs/pillar0_paper/grid_all/report/probe_rank_grid --submit

**EXPLORATORY, not in `PROTOCOL.md`.** The companion to `probe_rank`, which established on
the teacher alone that k=10 components recover 94.8% of the full-feature probe on 29.1% of
the variance. That is what licenses reading a small leading subspace at all; this stage
reads every quantized cell through exactly that subspace.

**One basis for every cell: the teacher's full-precision top-k.** The whole transform --
divide by the teacher-FP per-dimension spreads, then project onto the teacher-FP components
-- is fixed and applied unchanged to every cell, so a given k means the same directions for
the teacher and for a student and the two are commensurable. It is also the basis
`spectrum.py`'s rho@k is defined in, so this arm and the geometry arm finally speak about the
same space. Because there is one basis there is exactly one variance curve, and each figure
is `probe_rank`'s figure with a second probe line added.

**What this measures, which the project does not otherwise have:**

  `analyze.py`      refit probe, full space   -> does the information exist ANYWHERE?
  `embed.py`        frozen probe direction    -> are the COORDINATES unchanged?
  here              fixed basis, refit probe  -> is the information still in this SUBSPACE?

Note it is insensitive to rotation *within* the top-k subspace: a cell that scrambles its
coordinates but keeps the information in the same k directions scores full marks. That is
deliberate -- it isolates subspace alignment from coordinate drift -- but it must be stated,
or the numbers will be read as frozen-transfer numbers, which they are not.

**Retention uses ONE common denominator: the teacher's full-precision probe on unprojected
features, per condition.** Dividing each cell by its own anchor would send every line to 1.0
at k=D by construction and turn the figure into "who concentrates signal into fewer
dimensions", which is a different question. Against a common denominator both lines answer
"how much of the ORIGINAL full-precision signal is recoverable here", which is the one being
asked, and it matches how `fig3_fidelity` already references everything to teacher FP.

**Every cell still gets its own anchor row**, but the k=D identity holds only for the cell
the map was built from. Rotation invariance survives the rotation; it does not survive two
different scalings, and the anchor divides by the CELL's spreads while the map divides by the
teacher's. Confirmed causally on `s_acc25_lr1e-4/w2a4`, `renal_hypodensities`: k=D through
the teacher's scaling reads 0.6363 against a 0.6846 anchor, but k=D through the CELL's own
scaling reads 0.6840 -- match the scaling on both sides and the identity holds to 0.0006.
Across the grid the gap is 0.008 on teacher/fp and up to 0.035 on w2a4 cells, whose
per-dimension spreads run 0.24-0.40x the teacher's and non-uniformly so. The tolerance
therefore applies to the reference cell only; the grid-wide maximum is still reported, as a
description of how far each cell's own coordinates have drifted from the teacher's rather
than as a fault. To restore a grid-wide check, give every cell a second anchor probed through
the SAME fixed scaling -- ~12% more compute, and then the identity is exact everywhere.

`teacher/fp` is always included. It supplies the retention denominator, and its rows must
reproduce `probe_rank.csv` exactly -- a free cross-check between the two stages.

**Per student, never pooled.** CLAUDE.md records that `s_lr3e-5` is the best of the five on
rho@10 and that `s_lr3e-6` disagrees with the ranking at 2 bits, so a pooled number lets one
student carry another. One figure pair per (config, model), and the four-colour palette is
never cycled.

**Every model is PROBED; only the figures narrow.** `--plot-models` draws a subset, because
five students across three configs is thirty near-identical pictures and the reader stops
looking. The CSV, the mean table and the printed pivot always carry every model, so the
evidence is complete and only the illustration is chosen. That choice is made after seeing
the results, so it is selection: the captions say so, and any claim rests on the table.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _slurm, figures, probing, spectrum            # noqa: E402
from rsqr_eval._analysis import check_conditions, load_features     # noqa: E402
from rsqr_eval._probe_rank import (                                 # noqa: E402
    AUROC_LEFT, AUROC_RIGHT, DEFAULT_KS, PCA, RAW, RETENTION_LIM, cumulative_variance,
    diagnostics_note, draw_variance, endpoint_gap, legend, n_workers, parse_ks,
    probe_curve, twin_axes)
from rsqr_eval.labels import MISSING, resolve_conditions            # noqa: E402

BY = ("condition", "model", "config")

STUDENT_COLOR = figures.PALETTE[0]
STUDENT_MARKER = figures.MARKERS[2]        # "^" -- "o" is the teacher's, "s" the variance's


def select_cells(payload, models: Sequence[str], configs: Sequence[str], scheme: str,
                 teacher: str, floor_models: Sequence[str] = ()) -> List[Dict]:
    """The cells to probe, in the order the extract stage was given its --ckpt flags.

    `teacher/fp` is forced in: it is the retention denominator and the cross-check against
    `probe_rank`. Full-precision cells carry scheme `fp`, so they are matched on config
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


def sweep_grid(payload, cells, conditions, ks, *, teacher, folds, repeats, seed, n_jobs):
    """Probe every (cell, condition, k) through ONE fixed teacher-FP map.

    Cells are the outer loop so each projection is computed once; fold sets are built per
    condition up front and reused across every cell, so all cell-to-cell comparisons are
    paired on identical splits.
    """
    T = np.asarray(payload[f"feat_{teacher}__fp"], dtype=np.float64)
    sd = T.std(0)
    sd = np.where(sd > 0, sd, 1.0)                    # the fixed scaling half of the map
    Vt, eigenvalues = spectrum.reference_basis(T / sd)
    cum_var = cumulative_variance(eigenvalues)

    labels = payload["labels"]
    names = [str(s) for s in payload["label_names"]]
    masks, ys, fold_sets = {}, {}, {}
    for cond in conditions:
        ci = names.index(cond)
        y_all = labels[:, ci]
        masks[cond] = y_all != MISSING
        ys[cond] = y_all[masks[cond]].astype(int)
        fold_sets[cond] = probing.folds_for(ys[cond], folds, repeats, seed + 1000 * ci)

    rows = []
    for cell in cells:
        X = np.asarray(payload[cell["key"]], dtype=np.float64)
        # Centred by its OWN mean inside `project`, as spectrum.py does, so this is a
        # statement about spread rather than translation.
        P = spectrum.project(X / sd, Vt)
        for cond in conditions:
            m = masks[cond]
            rows.extend(probe_curve(P[m], X[m], ys[cond], fold_sets[cond], ks, cum_var,
                                    {"condition": cond, "model": cell["model"],
                                     "config": cell["config"], "scheme": cell["scheme"]},
                                    n_jobs))
        print(f"[probe_rank_grid] probed {cell['model']}/{cell['config']} "
              f"({len(conditions)} conditions x {len(ks)} ranks + anchor)")

    return pd.DataFrame(rows), cum_var


def denominator(df: pd.DataFrame, teacher: str) -> pd.Series:
    """The teacher's full-precision unprojected probe, per condition."""
    ref = df[(df.model == teacher) & (df.config == "fp") & (df.probe == RAW)]
    if ref.empty:
        sys.exit(f"[probe_rank_grid] no {teacher}/fp anchor rows -- nothing to measure "
                 f"retention against")
    return ref.set_index("condition")["auc"]


def floor_series(df: pd.DataFrame, floor_models: Sequence[str], conditions) -> pd.Series:
    """Per-condition floor for retention: chance, or an untrained-network control.

    **Chance is the wrong floor and it inflates every retention number.** `(auc - 0.5)`
    credits *learning* with everything above chance, but a randomly initialised deep net is
    not a bag of noise -- its features are a structured nonlinear function of the input, and
    a linear probe on them lands well above chance. Whatever the architecture gives for free
    is not something quantization can destroy, so counting it as retained signal overstates
    the result. CLAUDE.md carried this as the one control the project had never measured.

    Naming `--floor-models` replaces 0.5 with the mean of those cells' full-precision
    unprojected probes, per condition and averaged over seeds. One draw is a coin flip, not
    a floor, which is why the mean over seeds is taken here rather than a single cell being
    named.

    Two consequences to read the figures with. The denominator SHRINKS, so every ratio's
    noise grows by the same factor and a cell below the floor goes negative -- the 0-1 axis
    is no longer guaranteed. And because both lines share the denominator, the
    teacher-student ORDERING is untouched while their gap widens: this refines the reading,
    it cannot overturn it.
    """
    if not floor_models:
        return pd.Series(0.5, index=pd.Index(list(conditions), name="condition"))
    ref = df[(df.model.isin(list(floor_models))) & (df.config == "fp") & (df.probe == RAW)]
    if ref.empty:
        sys.exit(f"[probe_rank_grid] --floor-models {list(floor_models)} have no fp anchor "
                 f"rows; they must be probed for their probe to be a floor")
    return ref.groupby("condition").auc.mean()


MIN_MARGIN = 0.02


def usable_conditions(ref: pd.Series, fl: pd.Series, min_margin: float = MIN_MARGIN):
    """`(kept, dropped, margin)` -- conditions whose learned margin can carry a ratio.

    **A condition where the untrained control matches or beats the teacher has no learned
    signal to retain, and its retention ratio is not merely noisy but SIGN-INVERTED.**
    Measured on Pillar-0 against a 3-seed random Pillar-0: `gallstones` reads teacher 0.5806
    against a random floor of 0.6189, so `ref - floor` is negative and every cell's ratio
    there flips. Averaged in silently it drags the mean the wrong way, and the figure would
    look fine. `fracture` is the near miss at 0.080, and `anasarca` -- the strongest
    condition in the set -- still gives 87% of its AUROC to the architecture alone.

    So conditions are dropped rather than clipped, and which ones is printed and put in the
    caption. Under the chance floor this drops nothing: every teacher FP probe here clears
    0.52.
    """
    margin = ref - fl
    kept = margin[margin > min_margin].index
    dropped = margin[margin <= min_margin]
    return kept, dropped, margin


def summarize(df: pd.DataFrame, teacher: str, floor_models: Sequence[str] = (),
              min_margin: float = MIN_MARGIN) -> pd.DataFrame:
    """Per (model, config, k): mean AUROC and retention across conditions.

    Retention is each condition's own ratio against the COMMON teacher-FP denominator,
    averaged after the ratio -- conditions weighted equally, as everywhere else here.
    Conditions whose learned margin is too small to carry a ratio are excluded from the
    retention columns (see `usable_conditions`) but still counted in `auc_mean`, which needs
    no denominator.
    """
    ref = denominator(df, teacher)
    pca = df[df.probe == PCA].copy()
    fl = floor_series(df, floor_models, ref.index)
    kept, _, _ = usable_conditions(ref, fl, min_margin)
    lo = pca.condition.map(fl)
    pca["ret"] = (pca.auc - lo) / (pca.condition.map(ref) - lo)
    pca.loc[~pca.condition.isin(kept), "ret"] = np.nan
    g = pca.groupby(["model", "config", "k"])
    out = g.agg(cum_var=("cum_var", "first"), auc_mean=("auc", "mean"),
                ret_mean=("ret", "mean"), ret_min=("ret", "min"), ret_max=("ret", "max"))
    return out.reset_index()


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
    """Both figures for one (config, student), the same axes `probe_rank` uses.

    `floor` is the retention denominator's lower end, averaged over conditions -- the
    untrained control's unprojected probe, or `None` for chance. It does two things, and
    both are about not lying in the axis furniture:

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
        f"probe signal retained\n(0 = random init,\n1 = {teacher} FP; both unprojected)"
        if floor is not None else
        f"probe signal retained above chance\n(vs {teacher} full-precision, unprojected)")
    floor_clause = (
        f"The dashed line is the untrained-network floor ({floor:.3f}), the same quantity "
        f"retention divides by. " if floor is not None else "")

    _draw(s, teacher, student, config,
          os.path.join(out, f"fig_{config}_{student}_auroc.png"),
          head + "Both axes span their full attainable range and are NOT fitted to the "
                 "data, so the gap between the curves is not an authored quantity. "
          + floor_clause +
          "C is selected on the reported metric, so absolute AUROC is optimistic -- "
          "equally for both models, so the comparison is sound. " + note,
          col="auc_mean", left=AUROC_LEFT, right=AUROC_RIGHT,
          title=f"Probe AUROC in the {teacher}-FP top-k subspace - {config}",
          ylabel="mean AUROC over conditions",
          hline=floor,
          # Short on purpose: the variance curve lives on the TWIN axis, which matplotlib
          # draws above this one, so no zorder here can put text over it -- only keeping
          # the label clear of the crossing works. It reaches the floor between k=10 and
          # k=20, so the label must end before that. The caption carries the full wording.
          hline_label=(f"random init ({floor:.3f})" if floor is not None else None))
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
    ap.add_argument("--features", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher",
                    help="supplies the basis, the scaling and the retention denominator")
    ap.add_argument("--models", default="",
                    help="comma-separated; default every model in the features file")
    ap.add_argument("--plot-models", default="all",
                    help="students to draw, comma-separated; 'all' (default) draws every "
                         "one. Every model is probed either way -- this narrows the figures "
                         "only, because thirty near-identical panels get skimmed. The pilot "
                         "report used 's_lr3e-5,s_acc25_lr1e-4', chosen after seeing the "
                         "results, so the captions label any narrowing as selection. The "
                         "default used to be that pair, which exits non-zero on any file "
                         "without them (every seed replicate) after the CSVs are written.")
    ap.add_argument("--floor-models", default="",
                    help="untrained-network control cells whose fp probe replaces CHANCE as "
                         "the retention floor, comma-separated and averaged over them. "
                         "Empty keeps 0.5, which credits learning with everything above "
                         "chance and so overstates retention -- a random deep net probes "
                         "well above chance. Their fp cells are forced into the grid.")
    ap.add_argument("--configs", default="fp,w4a4,w2a4",
                    help="one figure pair per (config, student). fp is the useful control: "
                         "it shows how much of any gap is fine-tuning drift rather than "
                         "quantization.")
    ap.add_argument("--scheme", default="ptq_best")
    ap.add_argument("--conditions", default="protocol15")
    ap.add_argument("--ks", default=DEFAULT_KS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0,
                    help="must match probe_rank and the analyze stage")
    ap.add_argument("--n-jobs", type=int, default=0, help="0 = the allocated cores")
    ap.add_argument("--figures-only", action="store_true")
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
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
        if f"feat_{args.teacher}__fp" not in d:
            sys.exit(f"[probe_rank_grid] no feat_{args.teacher}__fp in the features file")

        all_models, seen = [], set()
        for entry in (str(x) for x in d["cells"]):
            m = entry.split("|")[0]
            if m not in seen:
                seen.add(m)
                all_models.append(m)
        models = ([x.strip() for x in args.models.split(",") if x.strip()]
                  or all_models)
        missing = [m for m in models if m not in seen]
        if missing:
            sys.exit(f"[probe_rank_grid] models absent from the features file: {missing}")

        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        floor_models = [x.strip() for x in args.floor_models.split(",") if x.strip()]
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
              f"k in {ks}, basis = {args.teacher}/fp (D={D})")

        df, cum_var = sweep_grid(d, cells, conditions, ks, teacher=args.teacher,
                                 folds=args.folds, repeats=args.repeats, seed=args.seed,
                                 n_jobs=n_workers(args.n_jobs))
        df.to_csv(csv_path, index=False)

        with open(os.path.join(args.out, "probe_rank_grid_provenance.json"), "w") as fh:
            json.dump({"features": list(args.features), "teacher": args.teacher,
                       "basis": f"{args.teacher}/fp standardized",
                       "models": list(models), "configs": configs, "scheme": args.scheme,
                       "conditions": list(conditions), "ks": [int(k) for k in ks], "D": D,
                       "folds": args.folds, "repeats": args.repeats, "seed": args.seed,
                       "endpoint_gap_max": endpoint_gap(df, BY),
                       "cum_var_at_k": {str(int(k)): float(cum_var[k - 1]) for k in ks},
                       "exploratory": True}, fh, indent=2)

    floor_models = [x.strip() for x in args.floor_models.split(",") if x.strip()]
    fl = floor_series(df, floor_models, denominator(df, args.teacher).index)
    ref = denominator(df, args.teacher)
    kept, dropped, margin = usable_conditions(ref, fl)
    floor_note = (
        f"Retention floor: mean fp probe of {', '.join(floor_models)} "
        f"({fl.mean():.4f} over conditions) instead of chance; the denominator is "
        f"{(ref - fl).mean():.4f} against {(ref - 0.5).mean():.4f} above chance, so "
        f"retention read {(ref - 0.5).mean() / (ref - fl).mean():.2f}x high before."
        + ("" if dropped.empty else
           f" EXCLUDED from retention, learned margin <= {MIN_MARGIN}: "
           + ", ".join(f"{c} ({m:+.3f})" for c, m in dropped.items())
           + f" -- {len(kept)}/{len(margin)} conditions carry it.")
        if floor_models else
        "Retention floor: CHANCE (0.5), which credits learning with everything above it "
        "and so overstates retention; pass --floor-models for an untrained-network floor.")
    s = summarize(df, args.teacher, floor_models)
    s.to_csv(os.path.join(args.out, "probe_rank_grid_mean.csv"), index=False)

    print("\n=== retention in the teacher-FP top-k subspace, mean over conditions ===")
    piv = s.pivot_table(index=["config", "model"], columns="k", values="ret_mean")
    print(piv.round(4).to_string())

    reference = df[(df.model == args.teacher) & (df.config == "fp")]
    note = diagnostics_note(df, BY, check=reference) + "  " + floor_note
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
          f"{len(s.model.unique()) - 1 - len(floor_models)} students: "
          f"{', '.join(students)}")
    for config in [c for c in s.config.unique()]:
        for student in students:
            if s[(s.model == student) & (s.config == config)].empty:
                continue
            head = (f"EXPLORATORY, not pre-registered. Every cell projected onto ONE fixed "
                    f"map -- the standardized {args.teacher}-FP basis -- and probes refit "
                    f"on the leading k components, without a scaler on the components. "
                    f"Measures whether the label information is still inside that subspace; "
                    f"insensitive to rotation WITHIN it, so these are not frozen-transfer "
                    f"numbers. This pair is drawn from a larger grid and was chosen after "
                    f"seeing the results -- every model probed is in probe_rank_grid.csv, "
                    f"and claims rest on that table, not on this panel. "
                    f"{claim(s[s.config == config], args.teacher, student, config)} ")
            draw_pair(s, args.teacher, student, config, args.out, head, note,
                      floor=(float(fl.mean()) if floor_models else None))
    print(f"\n[probe_rank_grid] wrote {args.out}")


if __name__ == "__main__":
    main()

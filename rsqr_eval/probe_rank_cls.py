"""Rank sweep for balanced classification benchmarks -- STL-10, CIFAR-10.

    python -m rsqr_eval.probe_rank_cls \
        --features runs/stl10/vit_b16_lowbit/grid/features.npz \
        --out runs/stl10/vit_b16_lowbit/report/probe_rank --submit

**EXPLORATORY, not in `PROTOCOL.md`.** The multiclass sibling of `probe_rank` /
`probe_rank_grid`, and a separate entry point for the same reason `analyze_cls` is separate
from `analyze`: the CT stages score rare, imbalanced, partly-unlabelled findings one at a
time by AUROC behind a count rule, and STL-10 is ten mutually exclusive classes, exactly
balanced and fully labelled, reported as top-1 accuracy. Forcing one through the other's
machinery answers a question nobody asked.

Four things genuinely differ, and each changes a number:

  * **top-1 accuracy, not AUROC**, from `probing.oof_predictions`. Same estimator --
    `LogisticRegression` is multinomial on a multiclass `y` with no change -- so only what
    is read off the fitted model differs (`predict` here, `decision_function` there).
  * **chance is 1/n_classes, not 0.5.** Retention is `(acc - 1/K) / (acc_ref - 1/K)`, and
    the accuracy axis spans `(1/K, 1)` rather than `(0.5, 1)`.
  * **there is no condition axis.** One label vector, so the spread that the CT figures draw
    across conditions is replaced by the spread across fold-partition repeats, which is what
    an error bar means here.
  * **the jobs are cut finer.** One fit at k=768 on 8000 samples takes ~13 s, so a whole
    (cell, k) probe over the C grid and 5 repeats is ~65 min and would set the makespan on
    its own. Jobs are therefore one `(cell, k, C)` each -- ~5 min at the worst k -- so 32
    workers actually fill. This is why `analyze_cls` wanted a GPU for its own head.

Everything else is `probe_rank_grid`: ONE fixed map (divide by the teacher-FP per-dimension
spreads, project onto the teacher-FP components) applied unchanged to every cell, so a given
k means the same directions for teacher and student; retention against ONE common
denominator (the teacher's full-precision probe on unprojected features), so neither line is
pinned to 1.0 at k=D by construction; and the k=D identity checked on the reference cell
only, because rotation invariance survives the rotation but not two different scalings.

**Every model is PROBED; `--plot-models` only narrows the figures.** The default names the
two students that lead across the existing STL-10 tables, chosen after seeing those results
-- so it is selection, the captions say so, and the CSV carries every model.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _slurm, figures, probing, spectrum            # noqa: E402
from rsqr_eval._analysis import load_features                       # noqa: E402
from rsqr_eval._probe_rank import (                                 # noqa: E402
    DEFAULT_KS, PCA, RAW, RETENTION_LIM, cumulative_variance, diagnostics_note,
    draw_variance, legend, n_workers, parse_ks, twin_axes)
from rsqr_eval.probe_rank_grid import select_cells                  # noqa: E402

BY = ("model", "config")
KEYS = ["model", "config", "probe", "k"]

STUDENT_COLOR = figures.PALETTE[0]
STUDENT_MARKER = figures.MARKERS[2]


def class_index(labels: np.ndarray) -> np.ndarray:
    """`[N, K]` one-hot to `[N]` class indices, asserting it really is one-hot.

    STL-10's table is one row per image with exactly one 1. Anything else means the file is
    not the balanced-classification shape this stage assumes, and silently `argmax`-ing a
    multi-label table would produce a plausible number for the wrong question.
    """
    if labels.ndim != 2:
        sys.exit(f"[probe_rank_cls] labels must be [N, K] one-hot, got {labels.shape}")
    per_row = labels.sum(1)
    if not np.all(per_row == 1):
        sys.exit(f"[probe_rank_cls] labels are not one-hot: rows sum to "
                 f"{np.unique(per_row)[:5]}. This stage is for mutually exclusive classes; "
                 f"use probe_rank_grid for the per-condition binary tables.")
    return labels.argmax(1).astype(int)


def _acc(P, k, y, fold_sets, C, estimator, tag: Dict) -> Dict:
    """One `(cell, k, C)` job: out-of-fold top-1, once per repeat.

    `P` arrives whole and is sliced here rather than by the caller, so joblib memmaps one
    array per cell and shares it across that cell's jobs instead of pickling a fresh
    `[N, k]` copy for each of them.
    """
    Z = P if k is None else P[:, :k]
    accs = [float((probing.oof_predictions(Z, y, C, folds, estimator) == y).mean())
            for folds in fold_sets]
    return dict(tag, C=float(C), acc=float(np.mean(accs)),
                acc_sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0)


def collapse(rows: List[Dict], c_grid: Sequence[float]) -> pd.DataFrame:
    """One row per (cell, probe, k): the best C and the whole C curve beside it.

    C is chosen once from the repeat-averaged accuracy, not once per repeat -- picking per
    repeat would maximize over exactly the noise the repeats exist to average away, the same
    rule `probing.evaluate_cell` follows.
    """
    df = pd.DataFrame(rows)
    out = []
    for _, g in df.groupby(KEYS, sort=False):
        best = g.loc[g.acc.idxmax()]
        rec = {k: best[k] for k in KEYS}
        rec.update(scheme=best.scheme, n_dims=int(best.n_dims), cum_var=best.cum_var,
                   best_C=float(best.C), acc=float(best.acc), acc_sd=float(best.acc_sd))
        by_c = dict(zip(g.C, g.acc))
        rec.update({f"acc_C{c:g}": float(by_c.get(c, np.nan)) for c in c_grid})
        out.append(rec)
    return pd.DataFrame(out)


def sweep(payload, cells, ks, *, teacher, folds, repeats, seed, n_jobs, c_grid):
    """Every (cell, k, C) through ONE fixed teacher-FP map."""
    T = np.asarray(payload[f"feat_{teacher}__fp"], dtype=np.float64)
    sd = np.where(T.std(0) > 0, T.std(0), 1.0)
    Vt, eigenvalues = spectrum.reference_basis(T / sd)
    cum_var = cumulative_variance(eigenvalues)

    y = class_index(payload["labels"])
    fold_sets = probing.folds_for(y, folds, repeats, seed)
    D = T.shape[1]

    jobs = []
    for cell in cells:
        X = np.asarray(payload[cell["key"]], dtype=np.float64)
        P = spectrum.project(X / sd, Vt)       # centred by its OWN mean, as spectrum.py does
        tag = {"model": cell["model"], "config": cell["config"], "scheme": cell["scheme"]}
        for k in ks:
            t = dict(tag, probe=PCA, k=int(k), n_dims=int(k),
                     cum_var=float(cum_var[k - 1]))
            jobs += [delayed(_acc)(P, int(k), y, fold_sets, C, probing.unscaled, t)
                     for C in c_grid]
        t = dict(tag, probe=RAW, k=D, n_dims=D, cum_var=np.nan)
        jobs += [delayed(_acc)(X, None, y, fold_sets, C, probing.pipeline, t)
                 for C in c_grid]

    print(f"[probe_rank_cls] {len(jobs)} (cell, k, C) jobs over {n_jobs} workers")
    rows = Parallel(n_jobs=n_jobs, prefer="processes", verbose=5)(jobs)
    return collapse(rows, c_grid), cum_var, len(np.unique(y))


def summarize(df: pd.DataFrame, teacher: str, chance: float) -> pd.DataFrame:
    """Per (model, config, k): accuracy and retention against the common denominator.

    Retention is measured above chance -- `1/K`, not 0 -- so a cell sitting at the floor
    scores 0 rather than being credited a tenth of the reference for guessing.
    """
    ref = df[(df.model == teacher) & (df.config == "fp") & (df.probe == RAW)]
    if ref.empty:
        sys.exit(f"[probe_rank_cls] no {teacher}/fp anchor row to measure retention against")
    denom = float(ref.acc.iloc[0]) - chance

    s = df[df.probe == PCA].copy()
    s["ret"] = (s.acc - chance) / denom
    s["ret_sd"] = s.acc_sd / denom
    return s[["model", "config", "k", "cum_var", "acc", "acc_sd", "ret", "ret_sd"]] \
        .sort_values(["config", "model", "k"]).reset_index(drop=True)


def claim(s: pd.DataFrame, teacher: str, student: str, config: str) -> str:
    ks = sorted(s.k.unique())
    picks = [k for k in (10, 50) if k in ks] or ks[:1]
    parts = []
    for k in picks:
        t = s[(s.model == teacher) & (s.k == k)].ret
        u = s[(s.model == student) & (s.k == k)].ret
        if len(t) and len(u):
            parts.append(f"at k={k}, {teacher} {float(t.iloc[0]) * 100:.1f}% vs {student} "
                         f"{float(u.iloc[0]) * 100:.1f}%")
    return (f"Signal retained at {config}: " + "; ".join(parts) + ".") if parts else ""


def _draw(s, teacher, student, config, path, caption, *, col, sd_col, left, right, title,
          ylabel, hline=None):
    """Two probe lines plus the one variance curve, with a repeat-spread band.

    The band is the sd across fold partitions, which is what an error bar can mean when
    there is no condition axis to average over. It is partition noise on a fixed set of
    images, not a sampling interval.
    """
    t = s[(s.model == teacher) & (s.config == config)].sort_values("k")
    u = s[(s.model == student) & (s.config == config)].sort_values("k")
    ks = list(t.k)
    fig, ax, ax2, x = twin_axes(title, ylabel, ks, left=left, right=right)

    if hline is not None:
        ax.axhline(hline, color=figures.INK_MUTED, linewidth=1.0, linestyle=(0, (4, 3)),
                   zorder=1)
    for frame, color, dash, marker, face, label in (
            (t, figures.TEACHER_COLOR, figures.TEACHER_DASH, figures.MARKERS[0],
             figures.SURFACE, f"{teacher} ({config}, reference)"),
            (u, STUDENT_COLOR, "-", STUDENT_MARKER, STUDENT_COLOR, f"{student} ({config})")):
        v, e = frame[col].to_numpy(), frame[sd_col].to_numpy()
        ax.fill_between(x, v - e, v + e, color=color, alpha=0.12, linewidth=0, zorder=2)
        ax.plot(x, v, color=color, linewidth=2.4 if dash == "-" else 1.8, linestyle=dash,
                marker=marker, markersize=6, markerfacecolor=face, markeredgecolor=color,
                markeredgewidth=1.4, zorder=4 if dash == "-" else 3, label=label)
    draw_variance(ax2, x, t.cum_var.to_numpy())
    legend(ax, ax2)
    figures._finish(fig, path, caption)


def draw_pair(s, teacher, student, config, out, head, note, chance):
    left_acc = (chance, 1.0, np.linspace(chance, 1.0, 6))
    right = (0.0, 1.0, np.linspace(0.0, 1.0, 6))
    _draw(s, teacher, student, config, os.path.join(out, f"fig_{config}_{student}_acc.png"),
          head + "Both axes span their full attainable range and are NOT fitted to the data, "
                 "so the gap between the curves is not an authored quantity; the accuracy "
                 "axis starts at chance. Bands are +/-1 sd across fold partitions. " + note,
          col="acc", sd_col="acc_sd", left=left_acc, right=right,
          title=f"Top-1 accuracy in the {teacher}-FP top-k subspace - {config}",
          ylabel="top-1 accuracy")
    _draw(s, teacher, student, config,
          os.path.join(out, f"fig_{config}_{student}_retention.png"),
          head + "Both axes carry ONE identical 0-1 scale, so the vertical gap is the "
                 "arithmetic difference between the two fractions. Retention is above chance "
                 f"({chance:.2f}) against the SAME denominator for both lines - the "
                 "teacher's full-precision probe on unprojected features. " + note,
          col="ret", sd_col="ret_sd", left=RETENTION_LIM, right=RETENTION_LIM,
          title=f"Signal retained in the {teacher}-FP top-k subspace - {config}",
          ylabel=f"probe signal retained above chance\n(vs {teacher} full-precision, "
                 f"unprojected)", hline=1.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--features", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--models", default="", help="default every model in the features file")
    ap.add_argument("--plot-models", default="s_w48a48,s_w28a48",
                    help="students to draw; 'all' draws every one. Every model is probed "
                         "either way. The default names the two leading students in the "
                         "existing STL-10 tables, chosen after seeing them.")
    ap.add_argument("--configs", default="fp,w4a4,w2a4")
    ap.add_argument("--scheme", default="ptq_best")
    ap.add_argument("--ks", default=DEFAULT_KS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=0)
    ap.add_argument("--figures-only", action="store_true")
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
    if _slurm.handle(args, "probe_rank_cls"):
        return

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "probe_rank_cls.csv")
    chance_path = os.path.join(args.out, "probe_rank_cls_provenance.json")

    if args.figures_only:
        if not os.path.exists(csv_path):
            sys.exit(f"[probe_rank_cls] --figures-only needs an existing {csv_path}")
        df = pd.read_csv(csv_path)
        with open(chance_path) as fh:
            n_classes = json.load(fh)["n_classes"]
        print(f"[probe_rank_cls] --figures-only: reusing {len(df)} probes")
    else:
        d = load_features(args.features, args.teacher)
        if f"feat_{args.teacher}__fp" not in d:
            sys.exit(f"[probe_rank_cls] no feat_{args.teacher}__fp in the features file")

        all_models, seen = [], set()
        for entry in (str(x) for x in d["cells"]):
            m = entry.split("|")[0]
            if m not in seen:
                seen.add(m)
                all_models.append(m)
        models = [x.strip() for x in args.models.split(",") if x.strip()] or all_models
        missing = [m for m in models if m not in seen]
        if missing:
            sys.exit(f"[probe_rank_cls] models absent from the features file: {missing}")

        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        cells = select_cells(d, models, configs, args.scheme, args.teacher)
        if not cells:
            sys.exit("[probe_rank_cls] no cells matched --models/--configs/--scheme")
        D = int(d[f"feat_{args.teacher}__fp"].shape[1])
        ks = parse_ks(args.ks, D)
        print(f"[probe_rank_cls] {len(cells)} cells, k in {ks}, "
              f"basis = {args.teacher}/fp (D={D})")

        df, cum_var, n_classes = sweep(d, cells, ks, teacher=args.teacher,
                                       folds=args.folds, repeats=args.repeats,
                                       seed=args.seed, n_jobs=n_workers(args.n_jobs),
                                       c_grid=probing.C_GRID)
        df.to_csv(csv_path, index=False)
        with open(chance_path, "w") as fh:
            json.dump({"features": list(args.features), "teacher": args.teacher,
                       "basis": f"{args.teacher}/fp standardized", "models": list(models),
                       "configs": configs, "scheme": args.scheme, "n_classes": n_classes,
                       "chance": 1.0 / n_classes, "ks": [int(k) for k in ks], "D": D,
                       "folds": args.folds, "repeats": args.repeats, "seed": args.seed,
                       "cum_var_at_k": {str(int(k)): float(cum_var[k - 1]) for k in ks},
                       "exploratory": True}, fh, indent=2)

    chance = 1.0 / n_classes
    s = summarize(df, args.teacher, chance)
    s.to_csv(os.path.join(args.out, "probe_rank_cls_mean.csv"), index=False)

    print(f"\n=== retention above chance ({chance:.2f}) in the "
          f"{args.teacher}-FP top-k subspace ===")
    print(s.pivot_table(index=["config", "model"], columns="k",
                        values="ret").round(4).to_string())

    reference = df[(df.model == args.teacher) & (df.config == "fp")]
    note = diagnostics_note(df, BY, check=reference, col="acc")
    print("\n" + note)

    students = [m for m in s.model.unique() if m != args.teacher]
    wanted = [x.strip() for x in args.plot_models.split(",") if x.strip()]
    if wanted and wanted != ["all"]:
        unknown = [w for w in wanted if w not in students]
        if unknown:
            sys.exit(f"[probe_rank_cls] --plot-models names models that were not probed "
                     f"as students: {unknown}")
        students = [m for m in students if m in wanted]
    print(f"[probe_rank_cls] drawing {len(students)} students: {', '.join(students)}")

    for config in s.config.unique():
        for student in students:
            if s[(s.model == student) & (s.config == config)].empty:
                continue
            head = (f"EXPLORATORY, not pre-registered. Every cell projected onto ONE fixed "
                    f"map -- the standardized {args.teacher}-FP basis -- and probes refit on "
                    f"the leading k components, without a scaler on the components. Top-1 "
                    f"accuracy over {n_classes} balanced classes. This pair is drawn from a "
                    f"larger grid and was chosen after seeing the results; every model "
                    f"probed is in probe_rank_cls.csv. "
                    f"{claim(s[s.config == config], args.teacher, student, config)} ")
            draw_pair(s, args.teacher, student, config, args.out, head, note, chance)

    print(f"\n[probe_rank_cls] wrote {args.out}")


if __name__ == "__main__":
    main()

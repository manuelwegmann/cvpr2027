"""Frozen-head transfer for balanced multiclass datasets: does the teacher's own decision
boundary still work on a quantized cell?

This is `embed.py`'s measurement for STL-10 and CIFAR-10, and it is a separate stage for the
same reason `analyze_cls.py` is separate from `analyze.py`: those datasets are ten mutually
exclusive, exactly balanced, fully labelled classes reported as top-1 accuracy, and forcing
them through the per-condition binary-AUROC machinery answers a question nobody asked.

Two numbers per cell, the same pair `embed.py` reports:

  frozen   the teacher-FP probe applied UNCHANGED to that cell's features
  refit    a probe retrained on that cell (read from analyze_cls's accuracy.csv)

`frozen << refit` means the class information survived but the geometry moved; `frozen ~=
refit` means the geometry is intact; both falling means the information is gone.

**Why `frozen` is reported twice.** A binary frozen score is read through AUROC, which is
invariant to any monotone transform of the score, so a cell whose features have merely been
reparameterized scores identically. A 10-way argmax has no such invariance: the head applies
the REFERENCE's mean and std, so any cell whose own mean or per-dimension scale differs adds
a per-class constant to the logits that has nothing to do with the class.

The failure is not about overall magnitude, which is the intuitive guess and is wrong.
Measured on planted data with a perfectly separable 6-class structure
(`tests/test_frozen_transfer.py`), transferring a head onto an exactly-invertible
reparameterization of the reference:

    global x20        strict 1.000    the signal is amplified, the constants are swamped
    global x0.05      strict 0.167    ...shrink it instead and the constants dominate: chance
    mean shift +50    strict 0.167
    per-dim rescale   strict 0.770
    per-dim affine    strict 0.410
    (rescaled reads 1.000 on every one of them — the geometry is intact in all five)

So a large row norm is not by itself a problem; a mismatched mean or an anisotropic rescale
is. STL-10 students carry both — ResNet18's `s_w28a28` has row norms ~20x the teacher's and
loses 0.038 under `strict` **at full precision**, before any quantization is involved. Hence:

  acc_frozen_rescaled  (PRIMARY) each cell standardized by its OWN StandardScaler, fit on
                       that fold's training rows, then the frozen coefficients. Unsupervised
                       and applied identically to every cell, so it leaks nothing; what it
                       removes is per-cell scale, which is not the geometry under test.
  acc_frozen_strict    the teacher's scaler, i.e. a head that is frozen in the literal
                       deployment sense. Charges the cell for scale drift as well as for
                       rotation.

The gap between them is itself the measurement of how much of a frozen failure was scale
alone. Both are written; quote the rescaled one unless the question is specifically about
dropping a fixed head onto a new model.

**Chance is not a floor for this statistic, unlike 0.5 for AUROC.** A transferred head on a
moved basis does not guess uniformly, it commits to a consistently wrong class: the rotation
control — provably lossless, and a probe refit on it matches the reference exactly — scores
**0.018** against a 0.167 chance line. So read a collapse against `--controls`, never
against 1/n_classes, and do not treat a below-chance cell as a bug.

**Pooling.** `embed.py` warns at length that cross-fitted *scores* must never be pooled
across folds, because each fold's basis carries its own offset and a shifted score changes
a pooled AUROC. That trap does not apply here and the difference is worth being explicit
about: an argmax is taken inside its own fold using that fold's own head, so pooling
predictions and taking accuracy is arithmetically the fold-size-weighted mean of the
per-fold accuracies. Nothing is compared across folds. The per-fold sd is reported anyway.

    python -m rsqr_eval.embed_cls --features runs/.../features.npz \\
        --accuracy-csv runs/.../report/accuracy.csv --out runs/.../report/embed_cls \\
        --controls all --submit
"""

import argparse
import json
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _slurm, figures, probing                # noqa: E402
from rsqr_eval._analysis import open_features                 # noqa: E402
from rsqr_eval.embed import CONTROLS, Cell, build_controls, load_cells   # noqa: E402

CONFIG_ORDER = ["fp", "w8a8", "w6a6", "w4a6", "w4a4", "w4a2", "w2a4", "w2a2"]


def pick_C(X, y, inner_folds: int, seed: int) -> float:
    """`C` by inner CV on the reference's training rows only.

    Same search `probing.nested_accuracy` runs, over the same `probing.C_GRID`, but hoisted
    out so the chosen value can be applied to a head that is then transferred to other
    cells. It never sees the outer test rows, and it is chosen on the REFERENCE alone --
    tuning it per cell would be refitting, which is what `refit` already measures.
    """
    k = int(min(inner_folds, np.bincount(y).min()))
    if k < 2:
        return probing.C_GRID[len(probing.C_GRID) // 2]
    inner = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y))
    means = [np.mean([(probing.pipeline(c).fit(X[a], y[a]).predict(X[b]) == y[b]).mean()
                      for a, b in inner])
             for c in probing.C_GRID]
    return probing.C_GRID[int(np.argmax(means))]


def transfer(X_by_cell, X_ref, y, folds, inner_folds: int, seed: int):
    """Fit the head on the reference's training rows, score every cell's test rows.

    Returns `(results, per_fold_C)` where results maps each cell key to
    `(strict_mean, strict_sd, rescaled_mean, rescaled_sd)`.
    """
    strict = {k: [] for k in X_by_cell}
    rescaled = {k: [] for k in X_by_cell}
    Cs = []

    for i, (tr, te) in enumerate(folds):
        C = pick_C(X_ref[tr], y[tr], inner_folds, seed + i)
        Cs.append(C)
        pipe = probing.pipeline(C).fit(X_ref[tr], y[tr])
        ref_scaler, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]

        for k, X in X_by_cell.items():
            strict[k].append(float((clf.predict(ref_scaler.transform(X[te])) == y[te]).mean()))
            # The cell's own scaler, fit on the SAME training rows the head saw. Unsupervised
            # -- it never touches y -- so this removes scale, not difficulty.
            own = StandardScaler().fit(X[tr])
            rescaled[k].append(float((clf.predict(own.transform(X[te])) == y[te]).mean()))

    def agg(v):
        return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)

    return {k: (*agg(strict[k]), *agg(rescaled[k])) for k in X_by_cell}, Cs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--features", required=True, help="features.npz from the extract stage")
    p.add_argument("--out", required=True)
    p.add_argument("--accuracy-csv", default=None,
                   help="analyze_cls's accuracy.csv, to print refit alongside frozen. Its "
                        "--folds/--seed must match this stage's or the two are not paired.")
    p.add_argument("--reference", default="teacher",
                   help="model whose FP cell the transferred head is fitted on")
    p.add_argument("--models", nargs="*", default=None,
                   help="default: the reference plus every other model in the file")
    p.add_argument("--configs", nargs="*", default=None)
    p.add_argument("--folds", type=int, default=5, help="must match analyze_cls's --folds")
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="must match analyze_cls's --seed")
    p.add_argument("--controls", default="",
                   help=f"reference floors synthesized from the reference FP cell: "
                        f"{','.join(CONTROLS)} (or 'all'). See embed.build_controls -- a "
                        f"pure rotation is lossless yet scores at chance frozen, which is "
                        f"what makes a frozen collapse readable.")
    _slurm.add_argument(p)
    args = p.parse_args(argv)
    if _slurm.handle(args, "embed_cls"):
        return

    import pandas as pd

    z = open_features(args.features)
    lab = z["labels"]
    if not (lab.sum(1) == 1).all():
        sys.exit("[embed_cls] labels are not one-hot; this stage is for mutually exclusive "
                 "classes. Use embed.py instead.")
    y = lab.argmax(1).astype(int)
    classes = [str(c) for c in z["label_names"]]

    cells = load_cells(z)
    models = args.models or list(dict.fromkeys(c.model for c in cells))
    configs = args.configs or list(dict.fromkeys(c.config for c in cells))
    cells = [c for c in cells if c.model in models and c.config in configs]
    ref = next((c for c in cells if c.model == args.reference and c.config == "fp"), None)
    if ref is None:
        sys.exit(f"[embed_cls] no FP cell for reference model {args.reference!r}")

    X_ref = z[ref.key].astype(np.float64)
    which = CONTROLS if args.controls == "all" else tuple(
        c for c in args.controls.split(",") if c)
    bad = [c for c in which if c not in CONTROLS]
    if bad:
        sys.exit(f"[embed_cls] unknown --controls {bad}; choose from {list(CONTROLS)}")
    ctrl = build_controls(X_ref, which, args.seed)
    for name in ctrl:
        cells.append(Cell(name, "fp", "fp", name))
        models.append(name)
    if ctrl:
        print(f"[embed_cls] reference floors from {args.reference} FP: {list(ctrl)}")

    print(f"[embed_cls] {len(y)} samples, {len(classes)} classes, {len(cells)} cells, "
          f"reference {ref.model} fp, folds={args.folds} seed={args.seed}")

    # Checked BEFORE any fitting: frozen and refit are a paired comparison only if
    # analyze_cls built the same folds. `folds_for` is a pure function of (y, n_folds, seed),
    # so a mismatch is not a rounding difference -- they are different test sets, and the
    # gap between the two columns stops meaning anything. Loud and early, because a silent
    # unpaired table is exactly the shape of error this project keeps having to undo, and
    # because dying after the fitting wastes the whole run.
    refit = {}
    if args.accuracy_csv:
        acc = pd.read_csv(args.accuracy_csv)
        col = "acc_logreg" if "acc_logreg" in acc.columns else "acc"
        refit = {(r.model, r.config): getattr(r, col) for r in acc.itertuples()}
        meta = os.path.join(os.path.dirname(os.path.abspath(args.accuracy_csv)),
                            "summary.json")
        if os.path.exists(meta):
            cfg = json.load(open(meta)).get("config", {})
            for key, mine in (("folds", args.folds), ("seed", args.seed)):
                theirs = cfg.get(key)
                if theirs is not None and theirs != mine:
                    sys.exit(f"[embed_cls] --{key} is {mine} but {args.accuracy_csv} was "
                             f"produced with {key}={theirs}. frozen and refit would be "
                             f"scored on DIFFERENT folds and could not be compared. Pass "
                             f"--{key} {theirs}, or drop --accuracy-csv to report frozen "
                             f"alone.")

    # One fold set from the labels, shared by every cell — the same construction and the
    # same default seed analyze_cls uses, so frozen and refit are paired on identical splits.
    folds = probing.folds_for(y, args.folds, 1, args.seed)[0]
    X_by_cell = {(c.model, c.config): (ctrl[c.key] if c.key in ctrl
                                       else z[c.key].astype(np.float64))
                 for c in cells}
    results, Cs = transfer(X_by_cell, X_ref, y, folds, args.inner_folds, args.seed)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for c in cells:
        strict, strict_sd, resc, resc_sd = results[(c.model, c.config)]
        rows.append(dict(model=c.model, config=c.config, scheme=c.scheme, n=len(y),
                         n_classes=len(classes), folds=args.folds, seed=args.seed,
                         basis_C=";".join(f"{v:g}" for v in Cs),
                         acc_frozen_rescaled=resc, acc_frozen_rescaled_sd=resc_sd,
                         acc_frozen_strict=strict, acc_frozen_strict_sd=strict_sd,
                         acc_refit=refit.get((c.model, c.config))))
    df = pd.DataFrame(rows)
    csv = os.path.join(args.out, "frozen_accuracy.csv")
    df.to_csv(csv, index=False)

    order = [c for c in CONFIG_ORDER if c in set(df.config)]
    order += [c for c in dict.fromkeys(df.config) if c not in order]
    # Controls stay out of the figure: each is a single FP-only floor, so as a series across
    # the config grid it is one point and eleven gaps. They are read as numbers, in the CSV.
    plot = df[df.config.isin(order) & ~df.model.isin(ctrl)]
    if len(order) > 1 and plot.model.nunique() > 1:
        def piv(col):
            return plot.pivot_table(index="model", columns="config",
                                    values=col).reindex(columns=order)
        frozen = piv("acc_frozen_rescaled")
        sd = piv("acc_frozen_rescaled_sd")
        refit = piv("acc_refit") if plot.acc_refit.notna().any() else None
        if refit is None:
            print("[embed_cls] no --accuracy-csv, so the figure carries frozen only")
        figures.transfer_panels(
            frozen, refit, sd, order, args.reference, "top-1 accuracy",
            os.path.join(args.out, "frozen_accuracy.png"))

    json.dump({"classes": classes, "n": int(len(y)), "reference": args.reference,
               "config": vars(args), "C_per_fold": Cs},
              open(os.path.join(args.out, "summary.json"), "w"), indent=2, default=str)

    pd.set_option("display.width", 200)
    shown = ["model", "config", "acc_frozen_rescaled", "acc_frozen_strict", "acc_refit"]
    print(f"\n{df[shown].to_string(index=False)}")
    print(f"\n[embed_cls] wrote {csv}")


if __name__ == "__main__":
    main()

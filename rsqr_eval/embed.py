"""Frozen-basis transfer: does the teacher's own decision boundary survive quantization?

Companion to the probe tables — those say *how much* AUROC each cell loses, this says
whether the loss is the information going away or the geometry moving under it.

Every cell is scored through ONE basis derived from the reference model's full-precision
features: the reference's own probe direction for that condition. Three columns per cell:

  auc_frozen   that transferred direction scored on this cell, cross-fitted over the same
               5 folds the probe stage uses and averaged across them — so it is
               out-of-sample for the reference panel too, and sits alongside `refit` as the
               same kind of number, differing only in transferred-vs-retrained.
  auc_refit    the probe retrained on that cell (from --probe-csv).
  cos_direction / cos_direction_scaled
               the cosine between the reference's probe direction and the direction a probe
               fitted on that cell picks — in feature space, and in each cell's own
               standardized coordinates (see `probe_direction` for why both).

frozen << refit means the information survived but the geometry moved; frozen ~= refit means
the geometry is intact; both falling means the information is gone. `cos_direction` measures
directly what frozen << refit only implies: a cell where frozen collapses while
`cos_direction` stays high has moved its scale or offset, not its geometry.

Read a frozen collapse against `--controls`, never against 0.5 — a pure rotation is
provably lossless and still scores near chance frozen. See `build_controls`.
"""

import argparse
import json
import os
import sys
from typing import List, NamedTuple, Sequence

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold

from rsqr_eval import _slurm, figures, probing          # noqa: E402
from rsqr_eval._analysis import open_features                 # noqa: E402

class Cell(NamedTuple):
    model: str
    config: str
    scheme: str
    key: str

    @property
    def label(self) -> str:
        return self.config if self.config == "fp" else f"{self.config} ({self.scheme})"


def load_cells(z) -> List[Cell]:
    """Parse the `cells` index the extract stage writes, keeping its order."""
    return [Cell(*str(c).split("|")) for c in z["cells"]]


def condition_mask(labels: np.ndarray, names: Sequence[str], cond: str):
    """`(mask, y)` for one condition. `-1` is masked, never folded into the negatives —
    it carries affirmative findings (see `rsqr_eval/labels`)."""
    y = labels[:, list(names).index(cond)]
    m = y >= 0
    return m, y[m].astype(int)


CONTROLS = ("rotation", "gaussian", "shuffle")

# Ordering for the summary figure only; unlisted configs are appended, never dropped.
CONFIG_ORDER = ["fp", "w8afp", "w4afp", "w2afp", "w8a8", "w4a8", "w2a8", "w6a6", "w4a6",
                "w8a4", "w4a4", "w3a4", "w2a4", "w4a3", "w4a2", "w2a2"]


def build_controls(X_ref, which, seed: int):
    """Synthetic reference cells derived from the reference FP features.

    `frozen << refit` has two readings that the real cells cannot separate on their own —
    the geometry moved, or the probe is strong enough to fit anything — and each control
    pins one end of that.

      rotation  X_ref @ Q, Q a random orthogonal DxD. Every pairwise distance and angle is
                preserved EXACTLY, so no information is lost and `refit` must match the
                reference cell; only the coordinate system changed. Its `frozen` is
                therefore the floor for a cell whose geometry is fully intact and whose
                basis has been rotated away — the value "frozen collapsed" is worth
                nothing above.
      gaussian  i.i.d. normal matched to X_ref's per-dimension mean and std. Second-order
                marginals intact, all structure gone.
      shuffle   X_ref with its rows permuted: real features, real geometry, decoupled from
                the labels.

    The last two share a job: they say what this probe reports when there is nothing to
    find. A 1152-d logistic regression tuned over C on ~1k samples could in principle fit
    noise, and if it did, every `refit` number in the report would be capacity rather than
    signal. These make that check part of the output instead of an assumption.

    None of them substitutes for an untrained *network* (`extract --ckpt name=random`).
    A random deep net's features are a highly structured nonlinear function of the input,
    which none of these three are; only that control can say whether `refit` on a badly
    degraded cell beats what the architecture alone would give.
    """
    rng = np.random.default_rng(seed)
    out = {}
    if "rotation" in which:
        Q, _ = np.linalg.qr(rng.standard_normal((X_ref.shape[1], X_ref.shape[1])))
        out["ctrl_rotation"] = X_ref @ Q
    if "gaussian" in which:
        out["ctrl_gaussian"] = (rng.standard_normal(X_ref.shape) * X_ref.std(0)
                                + X_ref.mean(0))
    if "shuffle" in which:
        out["ctrl_shuffle"] = X_ref[rng.permutation(len(X_ref))]
    return out


def pick_C(X, y, folds) -> float:
    """The C the probe stage would pick for this cell, on the same grid."""
    return max(probing.C_GRID,
               key=lambda C: probing.auc(y, probing.oof_scores(X, y, C, folds)))


class Basis(NamedTuple):
    """A frozen 2-D coordinate system derived from one reference cell."""
    scaler: object
    w: np.ndarray            # unit vector along the reference probe direction
    pc: np.ndarray           # unit vector, leading residual PC, orthogonal to w
    C: float

    def project(self, X) -> np.ndarray:
        Z = self.scaler.transform(X)
        return np.column_stack([Z @ self.w, Z @ self.pc])


def fit_basis(X_ref, y_ref, C: float, seed: int) -> Basis:
    pipe = probing.pipeline(C).fit(X_ref, y_ref)
    scaler = pipe.named_steps["scale"]
    w = pipe.named_steps["clf"].coef_[0]
    w = w / np.linalg.norm(w)
    Z = scaler.transform(X_ref)
    resid = Z - np.outer(Z @ w, w)
    pc = PCA(n_components=1, random_state=seed).fit(resid).components_[0]
    pc = pc - (pc @ w) * w                            # numerical drift only
    return Basis(scaler, w, pc / np.linalg.norm(pc), C)


def probe_direction(X, y, C: float):
    """The probe's discriminant direction for one cell, in two coordinate systems.

    Returns `(raw, scaled)`, both unit vectors:

      raw     the direction in the cell's own FEATURE space. A standardized probe scores
              `w . (x - mu) / sigma`, so the vector acting on raw `x` is `w / sigma`. This is
              the one to compare when asking whether two cells discriminate along the same
              physical direction.
      scaled  the direction inside each cell's own standardized coordinates, i.e. `w`
              itself. This deliberately discards each cell's per-dimension scale, which is
              the right question when the two cells differ in overall feature scale for
              reasons unrelated to geometry -- a real effect here: STL-10 students carry row
              norms ~20x the teacher's.

    They answer different questions and disagreeing is informative, so both are reported.
    """
    pipe = probing.pipeline(C).fit(X, y)
    w = pipe.named_steps["clf"].coef_[0]
    sigma = pipe.named_steps["scale"].scale_
    raw = w / np.where(sigma > 0, sigma, 1.0)
    return raw / np.linalg.norm(raw), w / np.linalg.norm(w)


def direction_cosines(X_by_cell, X_ref, y, C: float):
    """|cos| between the reference's probe direction and each cell's own, per coordinate
    system. See `probe_direction`.

    Fitted in-sample on every labelled row, for the same reason `project_and_score` fits its
    plot basis in-sample: this describes where an axis points, it is not an out-of-sample
    performance estimate, and cross-fitting an axis only adds fold noise to a descriptive
    quantity. The absolute value is taken because the sign of a discriminant direction is a
    labelling convention, not geometry.
    """
    ref_raw, ref_scaled = probe_direction(X_ref, y, C)
    out = {}
    for k, X in X_by_cell.items():
        raw, scaled = probe_direction(X, y, C)
        out[k] = (float(abs(raw @ ref_raw)), float(abs(scaled @ ref_scaled)))
    return out


def project_and_score(X_by_cell, X_ref, y, folds, seed: int):
    """Coordinates for the picture, AUROC for the number -- deliberately not the same fit.

    **The picture** uses ONE basis fit on every labelled scan of the reference cell. A
    scatter is only readable if all its points share a coordinate system, and the drawing
    is about where the clouds sit relative to each other, which no resampling scheme
    improves. Its direction is therefore in-sample; that is a statement about the axis, not
    about any number reported off it.

    **The number** is cross-fitted and averaged over folds, never pooled across them.
    Pooling cross-fitted scores is wrong here and the error is large: each fold's basis
    carries its own offset, and applying a teacher-FP scaler to features that have drifted
    far from it makes that offset fold-dependent. Measured on Pillar-0 `renal_cyst`, the
    fold-mean spread is 0.21-0.34 on the FP and W4A4 cells but **1.32** on teacher W2A4,
    and pooling drags its AUROC from 0.671 down to 0.556 -- i.e. most of the apparent
    collapse would have been this function's own fold noise. AUROC is invariant to a
    per-fold monotone shift, so scoring inside each fold and averaging is immune.
    """
    C = pick_C(X_ref, y, folds)
    plot_basis = fit_basis(X_ref, y, C, seed)
    coords = {k: plot_basis.project(X) for k, X in X_by_cell.items()}

    per_fold = {k: [] for k in X_by_cell}
    for tr, te in folds:
        b = fit_basis(X_ref[tr], y[tr], C, seed)
        for k, X in X_by_cell.items():
            per_fold[k].append(probing.auc(y[te], b.project(X[te])[:, 0]))
    scores = {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in per_fold.items()}
    return coords, scores, C, direction_cosines(X_by_cell, X_ref, y, C)

# --------------------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--features", required=True, help="features.npz from the extract stage")
    p.add_argument("--out", required=True)
    p.add_argument("--models", nargs="*", default=None,
                   help="default: the teacher plus every student in the file")
    p.add_argument("--configs", nargs="*", default=None)
    p.add_argument("--conditions", nargs="*", default=None)
    p.add_argument("--conditions-json", default=None,
                   help="report/conditions.json — takes its 'selected' list")
    p.add_argument("--probe-csv", default=None,
                   help="report/probe_results.csv, to record refit AUROC alongside frozen")
    p.add_argument("--reference", default="teacher",
                   help="model whose FP features define the frozen basis")
    p.add_argument("--min-per-class", type=int, default=20)
    p.add_argument("--folds", type=int, default=5,
                   help="cross-fitting folds for the frozen basis; matches the probe "
                        "stage's 5, so 'frozen' and 'refit' are the same kind of number")
    p.add_argument("--controls", default="",
                   help=f"comma-separated reference floors synthesized from the reference "
                        f"FP cell: {','.join(CONTROLS)} (or 'all'). See build_controls.")
    p.add_argument("--seed", type=int, default=1234)
    _slurm.add_argument(p)
    args = p.parse_args(argv)
    if _slurm.handle(args, "embed"):
        return

    import pandas as pd

    z = open_features(args.features)
    cells = load_cells(z)
    labels, names = z["labels"], list(z["label_names"])

    conds = args.conditions
    if conds is None and args.conditions_json:
        conds = json.load(open(args.conditions_json))["selected"]
    if conds is None:
        conds = [c for c in names
                 if min((labels[:, names.index(c)] == 1).sum(),
                        (labels[:, names.index(c)] == 0).sum()) >= args.min_per_class]
    missing = [c for c in conds if c not in names]
    if missing:
        sys.exit(f"[embed] conditions absent from the label table: {missing}")

    models = args.models or list(dict.fromkeys(c.model for c in cells))
    configs = args.configs or list(dict.fromkeys(c.config for c in cells))
    cells = [c for c in cells if c.model in models and c.config in configs]
    ref = next((c for c in cells if c.model == args.reference and c.config == "fp"), None)
    if ref is None:
        sys.exit(f"[embed] no FP cell for reference model {args.reference!r}")

    which = CONTROLS if args.controls == "all" else tuple(
        c for c in args.controls.split(",") if c)
    bad = [c for c in which if c not in CONTROLS]
    if bad:
        sys.exit(f"[embed] unknown --controls {bad}; choose from {list(CONTROLS)}")
    ctrl = build_controls(z[ref.key].astype(np.float64), which, args.seed)
    for name in ctrl:
        cells.append(Cell(name, "fp", "fp", name))
    if ctrl:
        print(f"[embed] reference floors from {args.reference} FP: {list(ctrl)}")

    refit = {}
    if args.probe_csv:
        df = pd.read_csv(args.probe_csv)
        refit = {(r.condition, r.model, r.config): r.auc for r in df.itertuples()}

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for cond in conds:
        mask, y = condition_mask(labels, names, cond)
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        if min(n_pos, n_neg) < args.min_per_class:
            print(f"[embed] {cond}: {n_pos}+/{n_neg}- below --min-per-class, skipped")
            continue

        folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
                     .split(np.zeros(len(y)), y))
        X_by_cell = {(c.model, c.config):
                     (ctrl[c.key] if c.key in ctrl
                      else z[c.key].astype(np.float64))[mask]
                     for c in cells}
        _, scores, C, dirs = project_and_score(
            X_by_cell, z[ref.key].astype(np.float64)[mask], y, folds, args.seed)
        for c in cells:
            frozen, sd = scores[(c.model, c.config)]
            cos_raw, cos_scaled = dirs[(c.model, c.config)]
            rows.append(dict(condition=cond, model=c.model, config=c.config,
                             scheme=c.scheme, n_pos=n_pos, n_neg=n_neg,
                             n_drawn=len(y), basis_C=C, auc_frozen=frozen,
                             auc_frozen_sd=sd,
                             auc_refit=refit.get((cond, c.model, c.config)),
                             cos_direction=cos_raw,
                             cos_direction_scaled=cos_scaled))
        print(f"[embed] {cond}: {n_pos}+/{n_neg}- done", flush=True)

    out_csv = os.path.join(args.out, "frozen_basis_auc.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"[embed] wrote {out_csv}")

    # One value per cell, averaged over conditions. Averaging is the right reduction here
    # because the conditions are a fixed pre-registered set scored on the same scans, so
    # every cell is summarised over exactly the same 15 tasks -- but it does hide the
    # per-condition disagreement the CSV keeps (Pillar-0 `s_lr3e-6` sits above the teacher
    # by rho and below it by frozen transfer), so read the CSV before quoting a curve.
    plot = df[~df.model.str.startswith("ctrl")]
    seen = list(dict.fromkeys(plot.config))
    order = ([c for c in CONFIG_ORDER if c in seen]
             + [c for c in seen if c not in CONFIG_ORDER])
    if len(order) > 1 and plot.model.nunique() > 1:
        def piv(col, how="mean"):
            return plot.pivot_table(index="model", columns="config", values=col,
                                    aggfunc=how).reindex(columns=order)
        refit = piv("auc_refit") if plot.auc_refit.notna().any() else None
        if refit is None:
            print("[embed] no --probe-csv, so the figure carries frozen only")
        fig_path = os.path.join(args.out, "frozen_vs_refit.png")
        figures.transfer_panels(piv("auc_frozen"), refit, piv("auc_frozen_sd"),
                                order, args.reference, "AUROC", fig_path)
        print(f"[embed] wrote {fig_path}")


if __name__ == "__main__":
    main()

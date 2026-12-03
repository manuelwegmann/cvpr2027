"""How much of the reference's principal subspace do probes need, and do other models keep
those components?

    python -m rsqr_eval.subspace \
        --features <test features.npz> --fit-features <val features.npz> \
        --conditions <conditions.json> --out <dir> \
        --reference teacher:fp --models <model> [<model> ...] [--configs all]

Backbone-agnostic: it reads the stamped `features.npz` files every extract path writes (or,
for privbn_lowbit, `addons/privbn_lowbit/export_features.py`) and needs nothing else.
Descriptive only: it reports curves, it does not pick a "sufficient" k.

## Two parts, on one basis

**Basis.** PCA of the reference cell (default teacher FP) on the TEST scans, raw and
unstandardised, all D components ordered by variance (`spectrum.reference_basis`; the basis
`spectrum.py` uses). Label-free; val features never enter it.

**(a) Reference probes in the top-k subspace.** For each k in `--ks` (default
10,20,50,100,200,500,full), the reference cell's val and test features are projected onto
the first k components and the D4 probe is run on them: C by stratified 5-fold x 5-repeat
CV on val, refit on all of val, scored once on test (`_probe_rank.val_fit_curve`, through
`probing.unscaled` -- standardising PCA coordinates would whiten them). One extra row per
condition, the **anchor**, is the same probe on the unprojected features; k = D is a
rotation of those, so it must reproduce the anchor (`endpoint_gap`, printed). Only the
reference is probed.

Folds are seeded per condition as `--seed + 1000 * index of the condition in label_names`
and shared by every k, so the curve is paired across k.

Note the probe is the UNSCALED estimator. A probe pipeline that standardises the raw
features (e.g. privbn_lowbit's `probe_results.csv`) is a different estimator and its AUROC
will not equal this anchor.

**(b) Per-component correlation with the reference.** For every model in `--models` and
every config, the model's TEST features are projected onto the same basis (each centred by
its own mean) and, per component k = 1..D,

    rho_k = corr over scans( <x_ref - mean, v_k>, <x_cell - mean, v_k> )

i.e. whether the cell orders the scans along v_k as the reference does. Sign is kept. This
is per component, deliberately: it is sensitive to rotation WITHIN the top-k subspace,
which the probe in (a) is not. Where neighbouring eigenvalues are close, a small rotation
among those components lowers rho_k even if the subspace itself is kept; read a dip there
with the eigenvalue gap (`lambda_ref` in the CSV) in mind.

## Outputs

    subspace_probes.csv        one row per (condition, k) plus the anchor: auc, cv_auc,
                               best_C, cum_var, n_pos/n_neg on val and test
    subspace_probes_mean.csv   per k: mean and s.d. of test AUROC over conditions, cum_var
    subspace_rho.csv           per (model, config, k): rho, lambda_ref, lambda_cell
    subspace.<fmt>             (a) on top, one (b) panel per config below, shared log k
    subspace_provenance.json

`--figures-only` redraws from the CSVs.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.ticker import NullLocator             # noqa: E402

from rsqr_eval import _slurm, figures, marginals, probing, spectrum          # noqa: E402
from rsqr_eval._analysis import (                                             # noqa: E402
    check_conditions, check_val_counts, load_features, load_val_features, masked_labels)
from rsqr_eval._probe_rank import (                                           # noqa: E402
    PCA, RAW, VAR_COLOR, VAR_DASH, cumulative_variance, diagnostics_note, n_workers,
    parse_ks, val_fit_curve)
from rsqr_eval.labels import resolve_conditions                               # noqa: E402

DEFAULT_KS = "10,20,50,100,200,500,full"
# Smoothing of the rho trend line: the median over components within a factor (1 + SMOOTH)
# of k on either side. Log-uniform, because the axis is log k: a fixed window of indices
# would be hundreds of components wide in the tail's pixels and a handful in the head's.
SMOOTH = 0.15


# ── computation ────────────────────────────────────────────────────────────

def reference_probes(Xt, Xv, Vt, eigenvalues, d, dv, conditions, ks, *, folds, repeats,
                     seed, n_jobs):
    """Part (a): the reference's val-fit probe on its top-k projection, per condition."""
    cum_var = cumulative_variance(eigenvalues)
    Pt, Pv = spectrum.project(Xt, Vt), spectrum.project(Xv, Vt)
    names = [str(s) for s in d["label_names"]]
    rows = []
    for cond in conditions:
        mt, yt = masked_labels(d, cond)
        mv, yv = masked_labels(dv, cond)
        check_val_counts(yv, cond, folds)
        fold_sets = probing.folds_for(yv, folds, repeats, seed + 1000 * names.index(cond))
        rows.extend(val_fit_curve(Pv[mv], Xv[mv], yv, Pt[mt], Xt[mt], yt, fold_sets, ks,
                                  cum_var, {"condition": cond}, n_jobs))
        print(f"[subspace] probed {cond}", flush=True)
    return pd.DataFrame(rows), cum_var


def mean_probes(df):
    """Per k (and the anchor): mean and s.d. of test AUROC over conditions."""
    g = df.groupby(["probe", "k"])
    out = g.auc.agg(auc_mean="mean", auc_sd="std", n_conditions="count").reset_index()
    out["cum_var"] = g.cum_var.first().to_numpy()
    return out.sort_values(["probe", "k"]).reset_index(drop=True)


def component_rho(X_ref, X_cells, Vt):
    """Part (b): rho_k and both variances along every component, per cell."""
    P_ref = spectrum.project(X_ref, Vt)
    lam_ref = P_ref.var(0)
    k = np.arange(1, Vt.shape[0] + 1)
    frames = []
    for (model, config), X in X_cells.items():
        P = spectrum.project(X, Vt)
        frames.append(pd.DataFrame({"model": model, "config": config, "k": k,
                                    "rho": spectrum.correlate(P_ref, P),
                                    "lambda_ref": lam_ref, "lambda_cell": P.var(0)}))
    return pd.concat(frames, ignore_index=True)


def log_rolling_median(y, frac=SMOOTH):
    """Median of y over components j with k/(1+frac) <= j <= k(1+frac), for each k (1-based)."""
    y = np.asarray(y, dtype=float)
    k = np.arange(1, len(y) + 1)
    lo = np.searchsorted(k, k / (1 + frac), side="left")
    hi = np.searchsorted(k, k * (1 + frac), side="right")
    return np.array([np.nanmedian(y[a:b]) for a, b in zip(lo, hi)])


# ── figure ─────────────────────────────────────────────────────────────────

def _log_k_axis(ax, ks, D):
    ax.set_xscale("log")
    ax.set_xlim(0.9, D * 1.15)
    ax.set_xticks(list(ks))
    ax.set_xticklabels([str(int(k)) for k in ks])
    ax.xaxis.set_minor_locator(NullLocator())
    for k in ks:
        ax.axvline(k, color=figures.GRID, lw=0.8, zorder=0)


def draw(mean, rho, *, ref_label, names, models, configs, D, n_test, path, title, ncol,
         note=""):
    """(a) spanning the top row, (b) one panel per config below, all on one log-k axis."""
    ks = sorted(int(k) for k in mean[mean.probe == PCA].k)
    ncol = max(1, min(ncol, len(configs)))
    nrow_b = int(np.ceil(len(configs) / ncol))
    fig = plt.figure(figsize=(4.2 * ncol, 3.9 + 3.0 * nrow_b), facecolor=figures.SURFACE)
    gs = fig.add_gridspec(1 + nrow_b, ncol, height_ratios=[1.25] + [1.0] * nrow_b,
                          hspace=0.55, wspace=0.22)

    # (a) the reference's probe against k, cumulative variance on the twin axis.
    ax = fig.add_subplot(gs[0, :])
    figures._frame(ax, f"(a) {ref_label}: probe on its top-k principal components",
                   "test AUROC, mean over conditions")
    pca = mean[mean.probe == PCA].sort_values("k")
    raw = mean[mean.probe == RAW]
    # Mean only: the s.d. over conditions (in subspace_probes_mean.csv) is dominated by how
    # far apart the conditions' AUROC LEVELS are, not by k, and as error bars it buried the
    # k trend the panel is about.
    ax.plot(pca.k, pca.auc_mean, color=figures.INK_2, lw=1.8, marker="o", ms=5, zorder=3,
            label="top-k components")
    if not raw.empty:
        ax.axhline(float(raw.auc_mean.iloc[0]), color=figures.INK_MUTED, lw=1.2,
                   ls=(0, (2, 2)), label="unprojected features (anchor)")
    _log_k_axis(ax, ks, D)
    ax.set_xlim(ks[0] / 1.25, D * 1.15)     # (a) has no probe below ks[0]
    ax2 = ax.twinx()
    ax2.plot(pca.k, pca.cum_var, color=VAR_COLOR, lw=1.6, ls=VAR_DASH, marker="s", ms=4,
             label="cumulative variance explained")
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("cumulative variance explained", color=VAR_COLOR, fontsize=9)
    ax2.tick_params(axis="y", colors=VAR_COLOR, labelsize=9)
    for side in ("top", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_color(VAR_COLOR)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower right", frameon=False)

    # (b) rho_k per config, model as colour.
    colors = {m: figures.PALETTE[i % len(figures.PALETTE)] for i, m in enumerate(models)}
    axes_b = []
    for i, cfg in enumerate(configs):
        axb = fig.add_subplot(gs[1 + i // ncol, i % ncol], sharey=axes_b[0] if axes_b else None)
        axes_b.append(axb)
        figures._frame(axb, f"(b) {cfg}", "ρ_k vs " + ref_label if i % ncol == 0 else "")
        axb.title.set_fontsize(10.5)
        for m in models:
            r = rho[(rho.model == m) & (rho.config == cfg)].sort_values("k")
            if r.empty:
                continue
            axb.scatter(r.k, r.rho, s=2.5, color=colors[m], alpha=0.18, linewidths=0,
                        zorder=2)
            axb.plot(r.k, log_rolling_median(r.rho.to_numpy()), color=colors[m], lw=1.9,
                     zorder=3, label=names.get(m, m))
        axb.axhline(0, color=figures.INK_MUTED, lw=0.7, zorder=1)
        axb.set_ylim(-0.25, 1.02)
        _log_k_axis(axb, ks, D)
        axb.tick_params(axis="x", labelsize=7.5)
        if i // ncol == nrow_b - 1:
            axb.set_xlabel("principal component k (log scale)", color=figures.INK_2,
                           fontsize=8.5)
    if axes_b:
        axes_b[0].legend(fontsize=8, loc="lower left", frameon=False)

    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=figures.INK)
    caption = (f"Basis: PCA of {ref_label} on {n_test} test scans (D={D}, raw). (a) probe fit "
               f"on val (C by 5x5 CV) and scored on test on the first k components; no "
               f"scaler. (b) ρ_k = per-scan correlation along component k between each "
               f"model and {ref_label}, each centred by its own mean; faint = per component, "
               f"bold = median over k/{1 + SMOOTH:g}..k·{1 + SMOOTH:g}. Vertical lines: the "
               f"k of (a). {note}")
    import textwrap
    fig.text(0.01, 0.005, textwrap.fill(caption, 170), fontsize=7.5, color=figures.INK_2,
             va="bottom")
    fig.savefig(path, facecolor=figures.SURFACE, bbox_inches="tight", dpi=160)
    plt.close(fig)


# ── entry point ────────────────────────────────────────────────────────────

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--features", action="append", required=True,
                   help="TEST features.npz (feature_set holdout); repeatable")
    p.add_argument("--fit-features", action="append", required=True,
                   help="VAL features.npz (feature_set val), same cells; repeatable")
    p.add_argument("--conditions", required=False, default=None,
                   help="conditions.json (its 'admitted' list) or a comma list; "
                        "default: every label column")
    p.add_argument("--out", required=True)
    p.add_argument("--reference", default="teacher:fp", metavar="MODEL:CONFIG")
    p.add_argument("--models", nargs="+", default=None,
                   help="models whose rho_k is drawn (default: every model except the "
                        "reference's and floor nets)")
    p.add_argument("--configs", nargs="*", default=["all"],
                   help="configs for (b); 'all' = every quantized config all --models hold")
    p.add_argument("--scheme", default=None,
                   help="PTQ scheme, when a model holds more than one per config")
    p.add_argument("--ks", default=DEFAULT_KS)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0,
                   help="fold seed; condition i (in label_names) uses seed + 1000 i")
    p.add_argument("--n-jobs", type=int, default=0, help="0 = the allocated cores")
    p.add_argument("--name", nargs="*", default=[], metavar="MODEL=LABEL")
    p.add_argument("--label", default="", help="figure title prefix, e.g. 'Merlin'")
    p.add_argument("--ncol", type=int, default=4)
    p.add_argument("--format", default="png", choices=("png", "pdf"))
    p.add_argument("--figures-only", action="store_true")
    _slurm.add_argument(p)
    args = p.parse_args(argv)
    if _slurm.handle(args, "subspace"):
        return

    os.makedirs(args.out, exist_ok=True)
    out = lambda f: os.path.join(args.out, f)                       # noqa: E731
    names = marginals.parse_names(args.name)
    ref_model, ref_config = marginals.parse_reference(args.reference, "teacher")
    ref_label = f"{names.get(ref_model, ref_model)} {ref_config}"

    if args.figures_only:
        prov = json.load(open(out("subspace_provenance.json")))
        df = pd.read_csv(out("subspace_probes.csv"))
        rho = pd.read_csv(out("subspace_rho.csv"))
        models, configs, D, n_test = (prov["models"], prov["configs"], prov["D"],
                                      prov["n_test"])
    else:
        d = load_features(args.features, ref_model)
        dv = load_val_features(args.fit_features, ref_model, d, args.features)
        floors = {str(f) for f in d.get("floor_models", [])}
        cells = [c for c in marginals.load_cells(d) if c.model not in floors]
        present = list(dict.fromkeys(c.model for c in cells))
        models = list(dict.fromkeys(args.models or
                                    [m for m in present if m != ref_model]))
        missing = [m for m in [ref_model, *models] if m not in present]
        if missing:
            sys.exit(f"[subspace] models absent from the features file: {missing}; "
                     f"have {present}")
        if not models:
            sys.exit("[subspace] no models to correlate against the reference")
        configs = (marginals.resolve_configs(cells, models, ["all"], None)
                   if args.configs == ["all"] else list(args.configs))
        conditions = check_conditions(
            resolve_conditions(args.conditions) if args.conditions
            else [str(s) for s in d["label_names"]], d)

        ref_cell = marginals.pick_cell(cells, ref_model, ref_config,
                                       None if ref_config == "fp" else args.scheme)
        Xt = np.asarray(d[ref_cell.key], dtype=np.float64)
        Xv = np.asarray(dv[ref_cell.key], dtype=np.float64)
        n_test, D = Xt.shape
        Vt, eigenvalues = spectrum.reference_basis(Xt)
        ks = parse_ks(args.ks, D)
        print(f"[subspace] basis: PCA of {ref_label} on {n_test} test scans, D={D}; "
              f"{len(conditions)} conditions, k in {ks}; rho for {models} at {configs}",
              flush=True)

        X_cells = {}
        for m in models:
            for cfg in configs:
                c = marginals.pick_cell(cells, m, cfg, None if cfg == "fp" else args.scheme)
                X_cells[(m, cfg)] = np.asarray(d[c.key], dtype=np.float64)
        rho = component_rho(Xt, X_cells, Vt)
        rho.to_csv(out("subspace_rho.csv"), index=False)

        df, cum_var = reference_probes(Xt, Xv, Vt, eigenvalues, d, dv, conditions, ks,
                                       folds=args.folds, repeats=args.repeats,
                                       seed=args.seed, n_jobs=n_workers(args.n_jobs))
        df.insert(0, "reference", ref_label)
        df.to_csv(out("subspace_probes.csv"), index=False)
        json.dump({"features": list(args.features), "fit_features": list(args.fit_features),
                   "reference": f"{ref_model}:{ref_config}", "reference_key": ref_cell.key,
                   "basis": f"PCA of {ref_label} on the test scans (raw, unstandardised)",
                   "estimator": "val_fit, probing.unscaled (C by val CV, refit on val, "
                                "scored on test)",
                   "models": models, "configs": configs, "conditions": list(conditions),
                   "ks": [int(k) for k in ks], "D": int(D), "n_test": int(n_test),
                   "n_val": int(Xv.shape[0]), "folds": args.folds, "repeats": args.repeats,
                   "seed": args.seed,
                   "cum_var_at_k": {str(int(k)): float(cum_var[k - 1]) for k in ks},
                   "descriptive": True}, open(out("subspace_provenance.json"), "w"),
                  indent=2)

    mean = mean_probes(df)
    mean.to_csv(out("subspace_probes_mean.csv"), index=False)
    note = diagnostics_note(df)
    print("\n=== (a) " + ref_label + ": test AUROC on the top-k components, over conditions ===")
    print(mean.round(4).to_string(index=False))
    print(note)

    table = (rho.assign(band=pd.cut(rho.k, [0, 10, 20, 50, 100, 200, 500, np.inf],
                                    labels=["1-10", "11-20", "21-50", "51-100", "101-200",
                                            "201-500", ">500"]))
             .groupby(["config", "model", "band"], observed=True).rho.median().unstack())
    print(f"\n=== (b) median rho_k vs {ref_label}, by component band (printout only) ===")
    print(table.round(3).to_string())

    path = out(f"subspace.{args.format}")
    head = f"{args.label + ' ' if args.label else ''}principal subspace: " \
           f"probes and per-component correlation"
    draw(mean, rho, ref_label=ref_label, names=names, models=models, configs=configs, D=D,
         n_test=n_test, path=path, title=head, ncol=args.ncol, note=note)
    print(f"[subspace] wrote {path}")


if __name__ == "__main__":
    main()

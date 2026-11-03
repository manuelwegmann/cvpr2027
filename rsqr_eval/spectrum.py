"""Label-free spectral comparison: which directions of the representation survive
quantization, and is the surviving variance the *same* variance.

This is deliberately not a probe measurement. Downstream AUROC recovering on one task
says nothing about how the feature space behaved, and a different task could read the
same features very differently, so nothing here touches a label.

The construction, in one paragraph. PCA the reference cell (teacher, FP) over all scans to
get an orthonormal basis v_1..v_D ordered by decreasing variance. Project **every** cell
onto that same fixed basis, each centred by its own mean so the measurement is about spread
rather than translation. Then per component k report three things:

  lambda_k   the cell's variance along v_k -- the raw spectrum
  r_k        lambda_k divided by a baseline's, i.e. how much variance survived
  rho_k      the per-scan correlation between the cell's coordinate along v_k and the
             baseline's -- i.e. whether it is the *same* variance

`rho_k` is what makes `r_k` safe to read. Quantization error is roughly isotropic, so it
adds a flat noise floor to every direction; far enough down the spectrum that floor exceeds
the reference's own eigenvalue and `r_k` climbs above 1. Read alone that looks like
preservation. `r_k` above 1 with `rho_k` at 0 is the signature of noise injection, and the
crossing point is a real quantity: the number of directions in which the model's signal
still stands above its own quantization noise.

Two baselines are reported because they answer different questions:

  vs teacher FP   total divergence from the original representation. For a student this
                  mixes fine-tuning drift with quantization damage.
  vs own FP       the same cell's model at full precision -- isolates what quantization
                  did, which is why a student can look flat here while its FP features
                  already differ from the teacher's.

They coincide for the teacher's own cells.

**rho_teacher_at_10 at W4A4, student minus teacher, is the pre-registered geometry
endpoint** (METHOD D7; the verdict over replicates is computed by `seeds_report`). Every
other quantity here is descriptive. Floor nets (the `floor_models` stamp, METHOD D6) are
untrained controls, not models whose geometry is in question, and are left out.

**The figure shows only rho against the reference FP** -- one panel per config, model as
colour. lambda_k, r_k and the own-FP baseline are all still written to spectrum.csv, and
spectrum_summary.csv digests them per cell; they are simply not plotted, because a single
axis carrying every cell was unreadable.
"""

import argparse
import os
import sys
from typing import List, NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

from rsqr_eval import _slurm, figures                 # noqa: E402
from rsqr_eval._analysis import open_features                 # noqa: E402

# float32 has ~24 bits of mantissa; a stored value carries relative error ~2^-24, so its
# variance contribution is that squared. Anything below it is storage noise, not signal.
F32_REL = float(np.finfo(np.float32).eps) ** 2


# The shared ordering (D3 cells included). Here it is ONLY an ordering: `draw` appends
# anything unlisted rather than dropping it, so an unknown config is mis-placed but never
# silently lost.
CONFIG_ORDER = figures.CONFIG_ORDER


class Cell(NamedTuple):
    model: str
    config: str
    scheme: str
    key: str


def load_cells(z) -> List[Cell]:
    return [Cell(*str(c).split("|")) for c in z["cells"]]


def reference_basis(X_ref):
    """Orthonormal PCA basis of the reference, all D components, plus its eigenvalues.

    The SVD is scoped to one thread: numpy's bundled OpenBLAS is built NO_AFFINITY and
    thrashes on a small cpuset, which is a ~140x effect on exactly this call (see
    `extract.py`, same fix).
    """
    Xc = X_ref - X_ref.mean(0)
    with threadpool_limits(limits=1):
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Vt, (s ** 2) / (len(Xc) - 1)


def project(X, V):
    """Cell projected onto the fixed basis, centred by its OWN mean."""
    return (X - X.mean(0)) @ V.T


def correlate(P_a, P_b):
    """Per-component Pearson correlation between two projections of the same scans.

    Both are column-centred by construction, so this is a normalised inner product. Sign is
    kept: a negative value means the cell genuinely anti-aligns along that component, which
    is worth seeing rather than hiding behind an absolute value.
    """
    na = np.linalg.norm(P_a, axis=0)
    nb = np.linalg.norm(P_b, axis=0)
    denom = na * nb
    out = np.zeros(P_a.shape[1])
    ok = denom > 0
    out[ok] = (P_a * P_b).sum(0)[ok] / denom[ok]
    return out


def rolling_median(y, window: int):
    """Bold trend line for the scatter beneath it.

    A rolling median rather than the log-spaced binning used previously: on a linear x-axis
    log bins would smooth the tail hundreds of components wide while leaving the head raw,
    which is a smoothing artefact masquerading as a change in shape.
    """
    import pandas as pd
    w = max(3, window | 1)
    return pd.Series(y).rolling(w, center=True, min_periods=1).median().to_numpy()


# Definitions, rendered under the panels. Mathematical rather than prose: the reader needs
# to know exactly what was computed, and a sentence describing an equation is strictly worse
# than the equation.
#
# Built by concatenation, NOT by str.format on a template: the mathtext is full of literal
# braces (`a^{(c)}_{ik}`, `\Sigma^{ref}`) and format() reads those as substitution fields --
# `{ik}` raises KeyError and `{ref}` silently interpolates the reference name into an
# exponent. Only the one line carrying numbers is interpolated, and it contains no math.
def caption(ref, n, D, K, win):
    return (f"Basis: PCA of {ref} ({n} scans, D={D}); each cell centred by its own mean. "
            f"Faint = raw, bold = rolling median (window {win}).\n"
            f"rho_k = 1: the cell still orders the scans as the reference does along "
            f"component k.  rho_k = 0: that direction no longer tracks it.")


def draw(res, cells, ref_label, n, D, out, max_k):
    """One panel per config, model as colour.

    The previous version put all cells on one axis and distinguished them by colour AND
    linestyle, which at 6 models x 5 configs is 30 overlapping curves -- unreadable, and it
    hid the only comparison anyone makes here, which is teacher-vs-students at a FIXED bit
    width. Faceting on config puts exactly that comparison inside one panel.

    Only rho against the reference FP is drawn. r_k and the raw spectrum answered a
    different question and are still in spectrum.csv for anyone who wants them.
    """
    models = sorted({c.model for c in cells})
    colors = figures.assign_colors(models, "teacher")
    seen = list(dict.fromkeys(c.config for c in cells))
    configs = ([c for c in CONFIG_ORDER if c in seen]
               + [c for c in seen if c not in CONFIG_ORDER])
    K = min(max_k, D)
    k = np.arange(1, K + 1)
    win = max(3, K // 25)

    ncol = min(len(configs), 3)
    nrow = int(np.ceil(len(configs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.5 * nrow + 1.0),
                             squeeze=False, sharey=True)
    fig.patch.set_facecolor(figures.SURFACE)

    for i, cfg in enumerate(configs):
        ax = axes[i // ncol][i % ncol]
        ax.set_facecolor(figures.SURFACE)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(figures.GRID)
        ax.tick_params(colors=figures.INK_MUTED, labelsize=8)
        ax.grid(True, color=figures.GRID, lw=0.6, alpha=0.7)
        ax.set_xlim(1, K)
        ax.set_ylim(-0.35, 1.05)
        ax.axhline(0.0, color=figures.INK, lw=0.8, ls=(0, (4, 3)))

        for c in [c for c in cells if c.config == cfg]:
            y = res["rho"]["teacher"].get(c)
            if y is None:
                continue
            y = y[:K]
            ax.plot(k, y, color=colors[c.model], lw=0.6, alpha=0.20)
            ax.plot(k, rolling_median(y, win), color=colors[c.model], lw=2.0,
                    label=c.model if i == 0 else None)

        ax.set_title(cfg, fontsize=11, color=figures.INK)
        ax.set_xlabel("component k", fontsize=9, color=figures.INK_2)
        if i % ncol == 0:
            ax.set_ylabel(rf"$\rho_k$ vs {ref_label.split()[0]} FP", fontsize=9,
                          color=figures.INK_2)

    for j in range(len(configs), nrow * ncol):
        axes[j // ncol][j % ncol].set_visible(False)

    leg = axes[0][0].legend(fontsize=8, loc="lower left", framealpha=1.0,
                        facecolor=figures.SURFACE, edgecolor="none")
    leg.set_zorder(5)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.text(0.012, 0.012, caption(ref_label, n, D, K, win),
             fontsize=8.2, color=figures.INK_2, va="bottom", linespacing=1.8)
    fig.savefig(out, facecolor=figures.SURFACE, bbox_inches="tight")
    plt.close(fig)


def compute(features, reference, models, configs):
    """The expensive half: one SVD of the reference plus a projection per cell."""
    z = open_features(features)
    cells = load_cells(z)
    odd = sorted({c.scheme for c in cells} - {"fp", "ptq_best"})
    if odd:
        sys.exit(f"[spectrum] schemes {odd} in {features}: only ptq_best is extracted "
                 f"(METHOD D1), and mixing schemes would blend cells")
    floors = {str(f) for f in z["floor_models"]} if "floor_models" in z.files else set()
    if models:
        cells = [c for c in cells if c.model in models]
    else:
        cells = [c for c in cells if c.model not in floors]
    if configs:
        cells = [c for c in cells if c.config in configs]
    ref = next((c for c in cells if c.model == reference and c.config == "fp"), None)
    if ref is None:
        sys.exit(f"[spectrum] no FP cell for reference model {reference!r}")

    X = {c: z[c.key].astype(np.float64) for c in cells}
    n, D = X[ref].shape
    norms = np.linalg.norm(X[ref], axis=1)
    print(f"[spectrum] {len(cells)} cells, n={n}, D={D}; reference row norms "
          f"{norms.min():.5f}-{norms.max():.5f}", flush=True)

    V, _ = reference_basis(X[ref])
    P = {c: project(Xc, V) for c, Xc in X.items()}
    own_fp = {c: next((d for d in cells if d.model == c.model and d.config == "fp"), None)
              for c in cells}

    res = {"lambda": {c: P[c].var(0) for c in cells},
           "r": {"teacher": {}, "own": {}}, "rho": {"teacher": {}, "own": {}}}
    for c in cells:
        for base, b in (("teacher", ref), ("own", own_fp[c])):
            if b is None:
                continue
            lb = res["lambda"][b]
            with np.errstate(divide="ignore", invalid="ignore"):
                res["r"][base][c] = np.where(lb > 0, res["lambda"][c] / lb, np.nan)
            res["rho"][base][c] = correlate(P[b], P[c])
    return cells, res, n, D


SUMMARY_KS = (1, 10, 30)


def summarize(cells, res, ks=SUMMARY_KS):
    """One scalar row per cell, from the per-k arrays `compute`/`load_csv` already built.

    The per-k CSV holds everything this needs, but reading it takes an ad-hoc script every
    time, and the ad-hoc script is where the mistake gets made. Two of these columns exist
    specifically to stop a wrong reading:

    `share_at_K` is the fraction of the cell's OWN variance living in the reference's first
    K directions -- not `lambda`, and not `r_k`. Both of those are absolute, and feature
    scale is not comparable across cells wherever the backbone does not l2-norm its output:
    on STL-10 total variance spans 329 to 903,907 across the cells of a single file, so an
    absolute comparison there measures scale and nothing else.

    `share_at_K` on its own is still not safe, which is why `rho_teacher_at_K` sits beside
    it in both the CSV and the printed table. Quantization noise is roughly isotropic, so it
    lands in the leading directions too, and a cell can concentrate MORE of its variance
    there while that variance has stopped tracking the reference scan-for-scan. Measured, and
    the reason this is spelled out: STL-10 ResNet18 `s_w28a28` at w2a4 reads share_at_10
    0.888 -- the highest value anywhere in that file, and it looks like perfect preservation
    -- while its rho_teacher_at_10 is 0.34 and its top-1 accuracy has fallen 0.384. High
    share with low rho is the `r_k > 1 / rho_k ~ 0` signature described at the top of this
    module. **rho is the load-bearing number; share is context for it.**

    `rho_own_at_K` is the same correlation against the cell's own FP rather than the
    reference's, so a student is not charged for the fine-tuning drift it already had at
    full precision. That separation matters here: students cap out around rho_teacher 0.9 at
    FP purely from drift, which flattens the very comparison the column exists to make.
    """
    rows = []
    for c in cells:
        lam = res["lambda"][c]
        total = float(lam.sum())
        row = {"model": c.model, "config": c.config, "scheme": c.scheme,
               "total_var": total}
        for K in ks:
            row[f"share_at_{K}"] = float(lam[:K].sum() / total) if total > 0 else float("nan")
            for base, name in (("teacher", "rho_teacher"), ("own", "rho_own")):
                rho = res["rho"][base].get(c)
                row[f"{name}_at_{K}"] = (float(np.mean(rho[:K])) if rho is not None
                                         else float("nan"))
        rows.append(row)
    return rows


def load_csv(path, models, configs, n_override):
    """Rebuild everything the figure needs from a previous run's CSV.

    The CSV carries every component of every cell, so re-plotting at a different --max-k,
    --format or --models costs nothing: no SVD, no features.npz, no projections.
    """
    import pandas as pd
    df = pd.read_csv(path)
    if models:
        df = df[df.model.isin(models)]
    if configs:
        df = df[df.config.isin(configs)]
    if df.empty:
        sys.exit(f"[spectrum] {path} has no rows matching --models/--configs")

    cells, res = [], {"lambda": {}, "r": {"teacher": {}, "own": {}},
                      "rho": {"teacher": {}, "own": {}}}
    for (model, config, scheme), g in df.groupby(["model", "config", "scheme"],
                                                 sort=False):
        g = g.sort_values("k")
        c = Cell(model, config, scheme, "")
        cells.append(c)
        res["lambda"][c] = g.lam.to_numpy()
        res["r"]["teacher"][c] = g.r_vs_teacher_fp.to_numpy()
        res["r"]["own"][c] = g.r_vs_own_fp.to_numpy()
        res["rho"]["teacher"][c] = g.rho_vs_teacher_fp.to_numpy()
        res["rho"]["own"][c] = g.rho_vs_own_fp.to_numpy()
    D = int(df.k.max())
    n = int(df.n_scans.iloc[0]) if "n_scans" in df.columns else n_override
    print(f"[spectrum] redrawing {len(cells)} cells from {path} (D={D}, n={n or '?'})",
          flush=True)
    return cells, res, n, D


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--features", help="features.npz; omit when using --from-csv")
    p.add_argument("--from-csv", metavar="PATH",
                   help="redraw from a previous run's spectrum.csv. The CSV holds every "
                        "component of every cell, so changing --max-k, --format or "
                        "--models is a re-plot, not a recompute — no SVD, no features.npz.")
    p.add_argument("--out", required=True)
    p.add_argument("--reference", default="teacher")
    p.add_argument("--models", nargs="*", default=None,
                   help="default: every model except the floor nets")
    p.add_argument("--configs", nargs="*", default=None)
    p.add_argument("--max-k", type=int, default=200,
                   help="highest component plotted, on a LINEAR x-axis (default 200 ~= 89%% "
                        "of the reference's variance). Pass a number >= D for the full "
                        "spectrum. The CSV always holds all D regardless.")
    p.add_argument("--n-scans", type=int, default=0,
                   help="only for --from-csv on a CSV predating the n_scans column")
    _slurm.add_argument(p)
    args = p.parse_args(argv)
    if _slurm.handle(args, "spectrum"):
        return

    import pandas as pd

    if args.from_csv:
        cells, res, n, D = load_csv(args.from_csv, args.models, args.configs,
                                    args.n_scans)
        csv = args.from_csv
    else:
        if not args.features:
            sys.exit("[spectrum] need --features (or --from-csv to redraw a previous run)")
        cells, res, n, D = compute(args.features, args.reference, args.models,
                                   args.configs)
        os.makedirs(args.out, exist_ok=True)
        rows = []
        for c in cells:
            for k in range(D):
                rows.append(dict(model=c.model, config=c.config, scheme=c.scheme,
                                 n_scans=n, k=k + 1, lam=res["lambda"][c][k],
                                 r_vs_teacher_fp=res["r"]["teacher"].get(
                                     c, [np.nan] * D)[k],
                                 r_vs_own_fp=res["r"]["own"].get(c, [np.nan] * D)[k],
                                 rho_vs_teacher_fp=res["rho"]["teacher"].get(
                                     c, [np.nan] * D)[k],
                                 rho_vs_own_fp=res["rho"]["own"].get(
                                     c, [np.nan] * D)[k]))
        csv = os.path.join(args.out, "spectrum.csv")
        pd.DataFrame(rows).to_csv(csv, index=False)

    ref = next((c for c in cells if c.model == args.reference and c.config == "fp"), None)
    if ref is None:
        sys.exit(f"[spectrum] no FP cell for reference model {args.reference!r}")

    os.makedirs(args.out, exist_ok=True)
    fig_path = os.path.join(args.out, "spectrum.pdf")
    draw(res, cells, f"{ref.model} {ref.config}", n, D, fig_path, args.max_k)

    summary = summarize(cells, res)
    for row in summary:
        row["n_scans"] = n
    summary_csv = os.path.join(args.out, "spectrum_summary.csv")
    pd.DataFrame(summary).to_csv(summary_csv, index=False)
    print(f"[spectrum] wrote {csv}\n[spectrum] wrote {fig_path}\n"
          f"[spectrum] wrote {summary_csv}")

    # share and rho are printed adjacent, per K, on purpose: share alone inverts (see
    # `summarize`), so the two must not be separable by eye.
    head = "".join(f"{'share@'+str(k):>9s}{'rho@'+str(k):>9s}" for k in SUMMARY_KS)
    print(f"\n{'cell':22s} {'total_var':>11s} {head}   (rho vs {ref.model} fp)")
    for c, row in zip(cells, summary):
        vals = "".join(f"{row[f'share_at_{k}']:9.3f}{row[f'rho_teacher_at_{k}']:9.3f}"
                       for k in SUMMARY_KS)
        print(f"{c.model + ' ' + c.config:22s} {row['total_var']:11.4g} {vals}")


if __name__ == "__main__":
    main()

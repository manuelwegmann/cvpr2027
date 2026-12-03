"""The RSQR objective decomposed along the teacher's principal components, through training.

For l2-normalised teacher embeddings phi_i and student embeddings psi_i^b under
quantization configuration b, the paper's principal-component decomposition is

    mean_i ||psi_i - phi_i||^2  =  ||mu_s - mu_t||^2                    mean offset
                                 + sum_k (sqrt(lam_k) - sqrt(s_k))^2     spectrum mismatch
                                 + 2 sum_k (sqrt(lam_k s_k) - cross_k)   PC misalignment

with a_k, c_k the centred teacher/student coordinates along u_k, lam_k = |a_k|^2/N,
s_k = |c_k|^2/N, cross_k = <a_k, c_k>/N = rho_k sqrt(lam_k s_k). Units: ||psi - phi||^2 is
2(1 - cos), i.e. TWICE the loss `rsqr.fit` logs.

**The identity holds for any orthonormal basis U**, not only the eigenbasis of the probe
set's own teacher covariance: Lemma 2 only inserts I = sum_k u_k u_k^T. That freedom is
used here and it is not cosmetic. The probe is the run's 398 label-free val images, and a
basis estimated on those same 398 rows has rank <= 397 < D = 512, so student variance
outside that span is booked as "spectrum mismatch". Measured on the 8000-image STL-10
ResNet18 holdout, subsampled to 398: teacher w4a4 spectrum term 0.032 vs 0.006 on the full
set, misalignment 0.175 vs 0.202 -- the split between the two is biased ~5x while their sum
is fine. Taking U from the teacher features of the TRAINING rows (3180, already in the
teacher cache) and measuring on the val rows reproduces the full-holdout terms to ~1-2%
with the identity still exact to 1e-16. So: basis from train rows, moments on val rows,
and lam_k is the held-out teacher variance along u_k rather than an exact eigenvalue.
`Probe(..., holdout=dataset)` goes one step further and takes the moments on an
evaluation holdout instead of the val rows (on STL-10, 8000 images: ~20x the rows), so the
final point describes the same images as the evaluation. Its teacher features are the
untrained student's FP features, checked against the teacher cache on the val rows first.

Two readings that will otherwise mislead:

  * **A small misalignment term does not mean aligned PCs.** It is weighted by
    sqrt(lam_k s_k), so when quantization collapses the student's variance (s_k -> 0) the
    term vanishes and the loss moves into the spectrum term. STL-10 ResNet18 teacher w2a4:
    rho@10 = 0.13 with a misalignment term of 0.011. Read rho_k and s_k/lam_k directly.
  * **The mean term is not negligible on post-ReLU features.** ResNet18's teacher sits at
    ||mu_t||^2 = 0.56, so only 0.44 of the unit sphere's budget is variance at all.

Cost, by design small (see `Probe`): the teacher side is free (the fit's teacher cache),
the inputs are staged on the GPU once, and each point is one no-grad forward of the val set
per cell under the training quantizer, observers frozen. Nothing is checkpointed.

Tracking is attached to a training run through `rsqr.fit`'s private `_probe` hook. The
probe writes <out>/decomp.npz, rewritten atomically at every point:

    from rsqr_eval import decomp
    probe = decomp.Probe(f"{out}/decomp.npz", cells=("fp", "w8a8", "w4a4", "w2a4"),
                         n_points=25)          # holdout=<Dataset> to measure off the val rows
    rsqr.fit(model, train_dataset, ..., output_dir=out, _probe=probe)

fit needs validation rows for the moments (its val split, or `val_dataset=`); the basis
comes from the train rows of its teacher cache. Afterwards, figures and a tidy CSV:

    python -m rsqr_eval.decomp --npz <out>/decomp.npz --out <out>/decomp
"""

import argparse
import csv
import os
import re
import time
from pathlib import Path

import numpy as np

from rsqr_eval import _slurm

# The cells measured by default. They are measured under the training quantizer (the
# fit's EMA observers), not a calibrated PTQ policy, so the final point describes the same
# configs as an evaluation but not the same quantized features.
DEFAULT_CELLS = ("fp", "w8a8", "w6a6", "w4a4", "w3a4", "w3a3")
TERMS = ("mean", "spectrum", "misalign")


# ── the decomposition (pure) ───────────────────────────────────────────────

def parse_cell(name):
    """'fp' -> (None, None); 'w4a4' -> (4, 4); 'w4afp' -> (4, None)."""
    if name == "fp":
        return None, None
    m = re.fullmatch(r"w(\d+)a(\d+|fp)", name)
    if not m:
        raise ValueError(f"cell must look like 'fp', 'w4a4' or 'w4afp', got {name!r}")
    return int(m.group(1)), None if m.group(2) == "fp" else int(m.group(2))


def log_schedule(total_steps, n_points):
    """0, the last step, and log-spaced steps between: the loss moves fastest early."""
    if total_steps <= 0 or n_points <= 2:
        return sorted({0, max(total_steps, 0)})
    g = np.rint(np.geomspace(1, total_steps, n_points - 1)).astype(int)
    return sorted({0, total_steps, *g.tolist()})


def unit(X):
    X = np.asarray(X, dtype=np.float64)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def teacher_basis(T):
    """Orthonormal [D, D], columns = teacher PCs by decreasing variance."""
    Tc = T - T.mean(0)
    _, U = np.linalg.eigh(Tc.T @ Tc / len(Tc))
    return U[:, ::-1].copy()


def moments(T, S, U):
    """Sufficient statistics of the decomposition; every term and rho derive from these."""
    mt, ms = T.mean(0), S.mean(0)
    a, c = (T - mt) @ U, (S - ms) @ U
    return {"lam": (a * a).mean(0), "s": (c * c).mean(0), "cross": (a * c).mean(0),
            "mean_off": float(((ms - mt) ** 2).sum()),
            "loss": float(((S - T) ** 2).sum(1).mean())}


def terms(lam, s, cross, mean_off):
    """(mean, spectrum, misalign); broadcasts over leading axes of s/cross.

    Misalignment is written as 2 sum(sqrt(lam s) - cross) rather than
    2 sum(sqrt(lam s)(1 - rho)), which is the same thing without dividing by zero on
    directions where either side has no variance."""
    spectrum = ((np.sqrt(lam) - np.sqrt(s)) ** 2).sum(-1)
    misalign = 2.0 * (np.sqrt(lam * s) - cross).sum(-1)
    return np.asarray(mean_off), spectrum, misalign


def rho(lam, s, cross):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cross / np.sqrt(lam * s)
    return np.where(lam * s > 0, r, np.nan)


# ── the training-time probe (the object `rsqr.fit(_probe=...)` calls) ─────────

class Probe:
    """Measures the decomposition at a log-spaced set of optimizer steps.

    `fit` calls `setup(ctx)` once (see `rsqr.fit._probe_context`) and then `probe(step)`.
    Holds only the sufficient statistics -- per point and cell two D-vectors and two
    scalars -- so the file is ~1 MB for a whole run.
    """

    def __init__(self, path, cells=DEFAULT_CELLS, n_points=25, holdout=None):
        """`holdout`: a Dataset outside the fit (`holdout[i][0]` is the input) to take the
        moments on instead of the fit's label-free val rows. The basis still comes from the
        train rows of the teacher cache."""
        self.path = Path(path)
        self.cells = list(cells)
        self.bits = [parse_cell(c) for c in self.cells]
        self.n_points = n_points
        self.holdout = holdout

    def setup(self, ctx):
        self.ctx = ctx
        cache = ctx.teacher_cache.float()
        self.U = teacher_basis(unit(cache[ctx.train_pos].numpy()))
        if self.holdout is None:
            self.probe_set = "val"
            self.forward = ctx.forward
            self.T = unit(cache[ctx.probe_pos].numpy())
        else:
            # The holdout is not in the teacher cache. setup runs before the first update,
            # so the student still IS the teacher; its FP features are the targets. That
            # only holds if it reproduces the cache, which is checked on the val rows
            # first -- a mismatch here would put wrong targets under every point.
            self.probe_set = "holdout"
            fp_val = unit(ctx.forward(None, None).numpy())
            err = float(((fp_val - unit(cache[ctx.probe_pos].numpy())) ** 2).sum(1).mean())
            if err > 1e-3:
                raise RuntimeError(
                    f"[decomp] the untrained student does not reproduce the teacher cache "
                    f"on the val rows (mean ||psi-phi||^2 {err:.2e}), so its FP features "
                    f"cannot stand in for the teacher's on the holdout")
            t0 = time.perf_counter()
            self.forward = ctx.stage(self.holdout)
            self.T = unit(self.forward(None, None).numpy())
            print(f"[decomp] holdout staged: {len(self.T)} images, teacher features from "
                  f"the untrained student (val-row check {err:.1e}), "
                  f"{time.perf_counter() - t0:.0f}s")
        self.lam = moments(self.T, self.T, self.U)["lam"]
        self.n_basis, self.n_probe = len(ctx.train_pos), len(self.T)
        self.steps, self.seconds = [], []
        self.s, self.cross, self.mean_off, self.loss = [], [], [], []
        schedule = log_schedule(ctx.total_steps, self.n_points)
        print(f"[decomp] basis from {self.n_basis} train rows, moments on {self.n_probe} "
              f"{self.probe_set} rows, D={self.T.shape[1]} | cells {' '.join(self.cells)} | "
              f"{len(schedule)} points over {ctx.total_steps} optimizer steps")
        return schedule

    def __call__(self, step):
        t0 = time.perf_counter()
        rows = [moments(self.T, unit(self.forward(w, a).numpy()), self.U)
                for w, a in self.bits]
        self.steps.append(int(step))
        self.s.append([r["s"] for r in rows])
        self.cross.append([r["cross"] for r in rows])
        self.mean_off.append([r["mean_off"] for r in rows])
        self.loss.append([r["loss"] for r in rows])
        self.seconds.append(time.perf_counter() - t0)
        self._write()

        parts = []
        for name, r in zip(self.cells, rows):
            mo, sp, mi = terms(self.lam, r["s"], r["cross"], r["mean_off"])
            parts.append(f"{name} {r['loss']:.4f}={mo:.4f}+{sp:.4f}+{mi:.4f}")
        print(f"[decomp] step {step:6d} ({self.seconds[-1]:.1f}s)  " + "  ".join(parts))
        if step == 0 and "fp" in self.cells:
            fp0 = rows[self.cells.index("fp")]["loss"]
            if fp0 > 1e-3:
                print(f"[decomp] WARNING step-0 fp loss {fp0:.2e}: the untrained student "
                      f"should reproduce the teacher cache. The probe is not measuring "
                      f"the function the cache was computed from.")

    def _write(self):
        tmp = self.path.with_name(self.path.name + f".tmp.{os.getpid()}")
        with open(tmp, "wb") as fh:
            np.savez(fh, cells=np.array(self.cells), steps=np.array(self.steps),
                     total_steps=self.ctx.total_steps, lam=self.lam,
                     s=np.array(self.s), cross=np.array(self.cross),
                     mean_off=np.array(self.mean_off), loss=np.array(self.loss),
                     seconds=np.array(self.seconds),
                     n_basis=self.n_basis, n_probe=self.n_probe,
                     probe_set=self.probe_set)
        os.replace(tmp, self.path)


# ── reading it back ────────────────────────────────────────────────────────

def load(path):
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    d["cells"] = [str(c) for c in d["cells"]]
    d["probe_set"] = str(d["probe_set"])     # every file records it; no legacy default
    d["mean"], d["spectrum"], d["misalign"] = terms(d["lam"], d["s"], d["cross"],
                                                    d["mean_off"])
    d["rho"] = rho(d["lam"], d["s"], d["cross"])
    return d


def write_csv(d, path):
    """One row per (step, cell): the three terms, the measured loss, the identity error."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "cell", "loss", "mean", "spectrum", "misalign",
                    "identity_err", "rho_at_10", "var_ratio_at_10"])
        for p, step in enumerate(d["steps"]):
            for c, cell in enumerate(d["cells"]):
                parts = [d[t][p, c] for t in TERMS]
                w.writerow([int(step), cell, f"{d['loss'][p, c]:.6g}",
                            *(f"{x:.6g}" for x in parts),
                            f"{abs(sum(parts) - d['loss'][p, c]):.2e}",
                            f"{np.nanmean(d['rho'][p, c, :10]):.6g}",
                            f"{np.mean(d['s'][p, c, :10] / d['lam'][:10]):.6g}"])


def draw(d, out, max_k=256):
    from rsqr_eval import figures
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cells, steps = d["cells"], d["steps"]
    x = np.maximum(steps, 0)
    ncol = min(len(cells), 3)
    nrow = int(np.ceil(len(cells) / ncol))
    colors = dict(zip(TERMS, figures.PALETTE))
    labels = {"mean": "mean offset", "spectrum": "spectrum mismatch",
              "misalign": "PC misalignment"}

    def grid(sharey):
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.3 * nrow + 0.8),
                                 squeeze=False, sharey=sharey)
        fig.patch.set_facecolor(figures.SURFACE)
        for j in range(len(cells), nrow * ncol):
            axes[j // ncol][j % ncol].set_visible(False)
        return fig, [axes[i // ncol][i % ncol] for i in range(len(cells))]

    # 1. the three terms, stacked, against step. One shared y-axis, so the panels compare
    # directly: the lowest-bit cell sets the top and the in-range cells read against it.
    fig, axes = grid(sharey=True)
    ylabel = r"mean $\|\psi-\phi\|^2 = 2(1-\cos)$"
    for c, (ax, cell) in enumerate(zip(axes, cells)):
        figures._frame(ax, cell, ylabel if c % ncol == 0 else "")
        ax.stackplot(x, *[d[t][:, c] for t in TERMS], colors=[colors[t] for t in TERMS],
                     labels=[labels[t] for t in TERMS], alpha=0.85)
        ax.plot(x, d["loss"][:, c], ls="none", marker="o", ms=2.5, color=figures.INK,
                label="measured loss" if c == 0 else None)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("optimizer step", fontsize=9, color=figures.INK_2)
    axes[0].set_ylim(0, 1.05 * float(d["loss"].max()))
    axes[0].legend(fontsize=7, loc="upper right", framealpha=1.0,
                   facecolor=figures.SURFACE, edgecolor="none")
    figures._finish(fig, out / "terms.png",
                    f"y: squared distance between l2-normalised student (at the panel's "
                    f"bit-width) and teacher-FP embeddings, averaged over "
                    f"{int(d['n_probe'])} held-out images ({d['probe_set']} set); "
                    f"0 = identical, 4 = opposite, and twice the logged training loss "
                    f"(1 - cos). Bands: the three terms of the decomposition, basis = "
                    f"teacher PCs of {int(d['n_basis'])} training images. Dots: the distance measured directly; the stack meets them "
                    f"exactly.")

    # 2. rho_k over step x k
    K = min(max_k, d["rho"].shape[-1])
    k = np.arange(1, K + 1)
    fig, axes = grid(sharey=True)
    for c, (ax, cell) in enumerate(zip(axes, cells)):
        figures._frame(ax, cell, "measurement point" if c % ncol == 0 else "")
        im = ax.pcolormesh(k, np.arange(len(steps)), d["rho"][:, c, :K], vmin=0, vmax=1,
                           cmap="viridis", shading="nearest")
        ax.set_xscale("log")
        ticks = np.unique(np.linspace(0, len(steps) - 1, 5).astype(int))
        ax.set_yticks(ticks, [str(int(steps[t])) for t in ticks])
        ax.set_xlabel("teacher component k", fontsize=9, color=figures.INK_2)
    fig.colorbar(im, ax=axes, shrink=0.8, label=r"$\rho_k$")
    fig.savefig(out / "rho_heatmap.png", dpi=160, facecolor=figures.SURFACE,
                bbox_inches="tight")
    plt.close(fig)

    # 3. s_k / lam_k at the first, a middle and the last point
    picks = sorted({0, len(steps) // 2, len(steps) - 1})
    shades = [figures.INK_MUTED, figures.PALETTE[0], figures.INK][-len(picks):]
    fig, axes = grid(sharey=True)
    for c, (ax, cell) in enumerate(zip(axes, cells)):
        figures._frame(ax, cell, r"$s_k/\lambda_k$" if c % ncol == 0 else "")
        for p, col in zip(picks, shades):
            ax.plot(k, d["s"][p, c, :K] / d["lam"][:K], color=col, lw=1.2,
                    label=f"step {int(steps[p])}" if c == 0 else None)
        ax.axhline(1.0, color=figures.INK, lw=0.8, ls=(0, (4, 3)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("teacher component k", fontsize=9, color=figures.INK_2)
    axes[0].legend(fontsize=7, loc="lower left", framealpha=1.0,
                   facecolor=figures.SURFACE, edgecolor="none")
    figures._finish(fig, out / "variance_ratio.png",
                    "Student variance along each teacher component relative to the "
                    "teacher's. Below 1 is collapse, which also silences the misalignment "
                    "term, so read it next to the rho heatmap.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--npz", required=True, help="decomp.npz written by a decomp.Probe during rsqr.fit")
    ap.add_argument("--out", required=True, help="directory for figures + decomp_terms.csv")
    ap.add_argument("--max-k", type=int, default=256)
    _slurm.add_argument(ap)
    args = ap.parse_args()
    if _slurm.handle(args, "decomp"):
        return
    d = load(args.npz)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    write_csv(d, Path(args.out) / "decomp_terms.csv")
    draw(d, args.out, args.max_k)
    err = np.abs(sum(d[t] for t in TERMS) - d["loss"]).max()
    print(f"[decomp] {len(d['steps'])} points x {len(d['cells'])} cells | "
          f"max identity error {err:.1e} | probe time {d['seconds'].sum():.0f}s total | "
          f"wrote {args.out}")


if __name__ == "__main__":
    main()

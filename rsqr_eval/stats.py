"""Paired statistics for the probe results.

Kept separate from the default reporting path because the default output is descriptive
(AUROC tables and drop-from-own-FP curves) while these answer a different question: is a
difference distinguishable from noise. They run in seconds from stored out-of-fold scores,
so `analyze.py` computes them (on by default, `--no-stats` to skip) without refitting
anything.

Every function here is validated against a reference implementation in tests/test_stats.py —
AUROC against sklearn including ties, Wilcoxon against scipy exact and approximate,
Benjamini-Hochberg against scipy.false_discovery_control over randomized trials, plus a
bootstrap coverage check at nominal 95%. These are what the paper's claims are made with,
so self-consistency is not enough.

Two levels of uncertainty, answering different questions:

  * **scan-level bootstrap** — how precisely is one condition's AUROC estimated? The SAME
    resample indices are used for every cell, so the interval on a paired difference is
    itself paired, not the much wider one from differencing two independent intervals.
  * **condition-level bootstrap** — would this hold on a different set of findings? This is
    the one that carries a headline claim.

An all-positive exact sign test is at its floor for small n (2/2^n), so n=8 cannot beat
p=0.0078 however large the effect. That is a property of the design, not evidence.
"""

from math import comb, erfc
from typing import Dict

import numpy as np


def sign_test(d: np.ndarray) -> Dict[str, float]:
    """Exact two-sided sign test on non-zero paired differences."""
    d = np.asarray([x for x in d if x != 0 and np.isfinite(x)])
    n, k = len(d), int((d > 0).sum())
    if n == 0:
        return {"n": 0, "n_pos": 0, "p": 1.0}
    tail = sum(comb(n, i) for i in range(min(k, n - k) + 1))
    return {"n": n, "n_pos": k, "p": float(min(1.0, 2 * tail / 2 ** n))}


def wilcoxon(d: np.ndarray) -> Dict[str, float]:
    """Exact Wilcoxon signed-rank for small n, normal approximation beyond n=20."""
    d = np.asarray([x for x in d if x != 0 and np.isfinite(x)])
    n = len(d)
    if n == 0:
        return {"n": 0, "W": float("nan"), "p": 1.0}
    order = np.argsort(np.abs(d))
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    W = min(w_pos, w_neg)

    if n <= 20:
        # Exact: enumerate every sign assignment's positive-rank sum.
        counts = np.zeros(int(n * (n + 1) / 2) + 1)
        counts[0] = 1
        for r in range(1, n + 1):
            counts[r:] += counts[:-r].copy() if r < len(counts) else 0
        total = 2 ** n
        p = float(min(1.0, 2 * counts[:int(W) + 1].sum() / total))
    else:
        mu = n * (n + 1) / 4
        sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        z = (W - mu) / sigma
        from math import erfc
        p = float(min(1.0, erfc(abs(z) / np.sqrt(2))))
    return {"n": n, "W": W, "p": p}


def benjamini_hochberg(pvals: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Return the boolean reject vector at FDR level q."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    thresh = q * (np.arange(1, n + 1)) / n
    passed = p[order] <= thresh
    reject = np.zeros(n, dtype=bool)
    if passed.any():
        cutoff = np.max(np.flatnonzero(passed))
        reject[order[:cutoff + 1]] = True
    return reject


# ── bootstrap ──────────────────────────────────────────────────────────────

def bootstrap_indices(y: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Stratified scan resamples, shared across every cell for this condition.

    Stratifying preserves the class balance, so a resample cannot accidentally produce a
    single-class sample and an undefined AUROC. Sharing the indices is what makes the
    resulting interval on a paired difference correct rather than conservative.
    """
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    out = np.empty((n_boot, len(pos) + len(neg)), dtype=np.int64)
    for b in range(n_boot):
        out[b] = np.concatenate([rng.choice(pos, len(pos), replace=True),
                                 rng.choice(neg, len(neg), replace=True)])
    return out


def bootstrap_mean_over_conditions(d: np.ndarray, n_boot=10000, seed=7, alpha=0.05):
    """Percentile CI for the mean paired difference, resampling *conditions*.

    This is the interval that carries the headline: it asks whether the effect would
    survive a different set of findings, which is the generalization the paper claims.
    """
    d = np.asarray([x for x in d if np.isfinite(x)])
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi)

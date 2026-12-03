"""Guards for `rsqr_eval.subspace`: the reference-only top-k probe and the per-component
correlation with the reference.

Planted data: the label lives on the reference's FIRST principal component, so the probe on
the top-k subspace must already be near the anchor at small k; a model that is the
reference plus small noise must correlate ~1 along the leading components; an independent
model must not.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import subspace


D = 30


def _pair(tmp, n=500, seed=0):
    rng = np.random.default_rng(seed)
    scale = np.r_[12.0, 8.0, np.linspace(3.0, 0.5, D - 2)]   # PCs 1-2 well separated

    def split(tag, off):
        Z = rng.standard_normal((n, D))
        T = Z * scale
        y = np.stack([(Z[:, 0] + 0.4 * rng.standard_normal(n) > 0),
                      (Z[:, 1] + 0.4 * rng.standard_normal(n) > 0)], 1).astype(np.float32)
        y[:7, 1] = -1.0                                   # masked labels are dropped
        cells = {"teacher|fp|fp|feat_teacher__fp": T,
                 "teacher|w4a4|obs|feat_teacher__w4a4__obs": T + rng.standard_normal(T.shape),
                 "near|w4a4|obs|feat_near__w4a4__obs": T + 0.05 * rng.standard_normal(T.shape),
                 "far|w4a4|obs|feat_far__w4a4__obs": rng.standard_normal(T.shape) * scale}
        payload = {c.split("|")[3]: X.astype(np.float32) for c, X in cells.items()}
        payload.update(names=np.array([f"{tag}{i}" for i in range(off, off + n)]),
                       labels=y, label_names=np.array(["c0", "c1"]),
                       cells=np.array(list(cells)), split_id=np.array("s"),
                       feature_set=np.array("holdout" if tag == "t" else "val"))
        path = tmp / f"{tag}.npz"
        np.savez(path, **payload)
        return str(path)

    return split("t", 0), split("v", 10_000)


def _run(tmp, *extra):
    test, val = _pair(tmp)
    out = tmp / "out"
    subspace.main(["--features", test, "--fit-features", val, "--out", str(out),
                   "--models", "near", "far", "--ks", "2,10,full", "--n-jobs", "1",
                   "--repeats", "1", *extra])
    return out


def test_end_to_end_outputs_and_planted_structure(tmp_path):
    out = _run(tmp_path)
    for f in ("subspace.png", "subspace_probes.csv", "subspace_probes_mean.csv",
              "subspace_rho.csv", "subspace_provenance.json"):
        assert (out / f).exists(), f
    m = pd.read_csv(out / "subspace_probes_mean.csv").set_index(["probe", "k"])
    anchor = m.loc[("raw", D), "auc_mean"]
    # The label sits on PCs 1-2, so k=2 already reaches the anchor; k=D IS the anchor.
    assert m.loc[("pca", 2), "auc_mean"] == pytest.approx(anchor, abs=0.02)
    assert m.loc[("pca", D), "auc_mean"] == pytest.approx(anchor, abs=1e-3)
    rho = pd.read_csv(out / "subspace_rho.csv")
    lead = rho[rho.k <= 5].groupby("model").rho.median()
    assert lead["near"] > 0.99 and abs(lead["far"]) < 0.2
    # Only the asked-for models are correlated, at the configs they all hold.
    assert set(rho.model) == {"near", "far"} and set(rho.config) == {"w4a4"}
    assert set(rho.k) == set(range(1, D + 1))


def test_only_the_reference_is_probed_and_masked_labels_drop(tmp_path):
    out = _run(tmp_path)
    df = pd.read_csv(out / "subspace_probes.csv")
    assert set(df.reference) == {"teacher fp"}
    c1 = df[df.condition == "c1"]
    assert (c1.n_pos + c1.n_neg == 500 - 7).all()


def test_figures_only_redraws_from_the_csvs(tmp_path):
    out = _run(tmp_path)
    (out / "subspace.png").unlink()
    subspace.main(["--features", "x", "--fit-features", "x", "--out", str(out),
                   "--figures-only"])
    assert (out / "subspace.png").exists()


def test_log_rolling_median_is_local_in_log_k():
    y = np.r_[np.ones(10), np.zeros(990)]
    s = subspace.log_rolling_median(y, 0.15)
    assert s[0] == 1.0 and s[4] == 1.0           # head stays sharp
    assert s[500] == 0.0

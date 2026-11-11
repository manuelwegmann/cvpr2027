"""End-to-end validation of stage 3 on a planted effect.

Builds a synthetic test features.npz and its val twin in exactly the layout `extract.py`
writes (the probes are fit on val and scored on test, METHOD D4), with a known RSQR-shaped
effect: the teacher's signal collapses under "quantization" while the
student's barely moves. Then runs the real probing code and checks
the planted difference comes back out with the right sign and roughly the right size.

This exercises the parts most likely to be silently wrong — cell key parsing, label masking,
fold sharing across cells, and the sign of the endpoint — without a GPU or a 30-hour fit. A
sign error here would invert the conclusion and no unit test of the pieces would catch it.
"""

import argparse

import numpy as np
import pytest

from rsqr_eval.analyze import probe_grid

MODELS = ["teacher", "student"]
CONFIGS = ["fp", "w4a4"]
SCHEME = "ptq_best"

# Signal strength per (model, config). The teacher falls off a cliff under quantization;
# the student gives up a little at FP and holds most of its signal at W4A4. That is the
# effect RSQR claims, planted here so the analysis can be checked against a known truth.
STRENGTH = {("teacher", "fp"): 1.10, ("teacher", "w4a4"): 0.25,
            ("student", "fp"): 1.00, ("student", "w4a4"): 0.85}


def _build_npz(path, n_scans=500, dim=32, n_cond=6, seed=0, prefix="scan"):
    rng = np.random.default_rng(seed)
    label_names = [f"cond_{i}" for i in range(n_cond)]

    labels = np.full((n_scans, n_cond), -1.0, dtype=np.float32)
    truth = np.zeros((n_scans, n_cond), dtype=int)
    for c in range(n_cond):
        y = rng.integers(0, 2, n_scans)
        truth[:, c] = y
        # Mask a fifth of the scans as -1, mirroring the real data's missingness.
        observed = rng.random(n_scans) > 0.2
        labels[observed, c] = y[observed].astype(np.float32)

    payload = {
        "names": np.array([f"{prefix}_{i}" for i in range(n_scans)]),
        "labels": labels,
        "label_names": np.array(label_names),
        "models": np.array(MODELS),
        "configs": np.array(CONFIGS),
        "schemes": np.array([SCHEME]),
    }
    cells = []
    for model in MODELS:
        for config in CONFIGS:
            key = (f"feat_{model}__{config}" if config == "fp"
                   else f"feat_{model}__{config}__{SCHEME}")
            scheme = "fp" if config == "fp" else SCHEME
            cells.append(f"{model}|{config}|{scheme}|{key}")

            X = rng.normal(size=(n_scans, dim)).astype(np.float32)
            s = STRENGTH[(model, config)]
            # Each condition gets its own signal direction, so conditions are not clones.
            for c in range(n_cond):
                X[:, c] += s * truth[:, c]
            payload[key] = X

    payload["cells"] = np.array(cells)
    np.savez_compressed(path, **payload)
    return label_names


def _args(**kw):
    base = dict(folds=5, repeats=2, seed=0, endpoint_config="w4a4",
                secondary_config="w3a4", stats=False, n_jobs=2)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def probed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("integration")
    features, val = tmp / "features.npz", tmp / "features_val.npz"
    conditions = _build_npz(features)
    assert _build_npz(val, n_scans=400, seed=1, prefix="val") == conditions
    d = np.load(features, allow_pickle=False)
    dv = np.load(val, allow_pickle=False)
    cells = []
    for entry in (str(x) for x in d["cells"]):
        model, config, scheme, key = entry.split("|")
        cells.append(dict(model=model, config=config, scheme=scheme, key=key))
    df, store = probe_grid(d, dv, conditions, cells, _args())
    return df, conditions, store, d


def _mean_auc(df):
    return df.pivot_table(index="model", columns="config", values="auc")


def _did(df, conditions, teacher="teacher", student="student", config="w4a4"):
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc")
    out = []
    for cond in conditions:
        t, s = wide.loc[(cond, teacher)], wide.loc[(cond, student)]
        out.append((t["fp"] - t[config]) - (s["fp"] - s[config]))
    return np.asarray(out)


def test_planted_ordering_is_recovered(probed):
    df, _, _, _ = probed
    m = _mean_auc(df)
    assert m.loc["teacher", "fp"] > m.loc["student", "fp"] > 0.6
    assert m.loc["student", "w4a4"] > m.loc["teacher", "w4a4"]
    assert (m.loc["teacher", "fp"] - m.loc["teacher", "w4a4"]
            > m.loc["student", "fp"] - m.loc["student", "w4a4"])


def test_endpoint_recovers_the_planted_effect(probed):
    df, conditions, _, _ = probed
    d = _did(df, conditions)
    assert len(d) == len(conditions)
    assert d.mean() > 0.05, f"planted effect not recovered: mean {d.mean():+.4f}"
    assert (d > 0).all(), "every condition should favour the student"


def test_the_quantized_gap_recovers_the_planted_effect(probed):
    """D5's second endpoint, student W4A4 - teacher W4A4: the planted student holds its
    signal where the teacher's collapses, so the gap is positive on every condition."""
    from rsqr_eval._analysis import gap_per_condition
    df, conditions, _, _ = probed
    wide = df.pivot_table(index=["condition", "model"], columns="config", values="auc")
    g = gap_per_condition(wide, conditions, "teacher", "student", "w4a4")
    assert len(g) == len(conditions) and g.mean() > 0.05 and (g > 0).all()
    swapped = gap_per_condition(wide, conditions, "student", "teacher", "w4a4")
    assert np.allclose(g, -swapped, atol=1e-12)


def test_endpoint_sign_flips_when_the_roles_are_swapped(probed):
    """Guards against a sign error that would invert the conclusion."""
    df, conditions, _, _ = probed
    forward = _did(df, conditions, "teacher", "student")
    reverse = _did(df, conditions, "student", "teacher")
    assert np.allclose(forward, -reverse, atol=1e-12)


def test_folds_are_shared_across_cells_so_comparisons_are_paired(probed):
    """Every cell must be scored on the same test scans and fit on the same val scans, or
    the pairing is a fiction."""
    df, conditions, store, _ = probed
    assert df.groupby("condition").size().nunique() == 1
    for cond in conditions:
        y = store[f"__y__|{cond}"]
        lengths = {len(v) for k, v in store.items() if k.startswith(f"{cond}|")}
        assert lengths == {len(y)}, f"{cond}: cells scored on different sample counts"
        sub = df[df.condition == cond]
        for col in ("n_pos", "n_neg", "n_pos_val", "n_neg_val"):
            assert sub[col].nunique() == 1, (cond, col)


def test_masked_labels_are_excluded(probed):
    """-1 is missing, not negative: masked scans must never reach a probe."""
    _, conditions, store, _ = probed
    for cond in conditions:
        y = store[f"__y__|{cond}"]
        assert len(y) < 500, f"{cond}: masked scans leaked into the probe"
        assert 350 < len(y) < 460, f"{cond}: unexpected retained count {len(y)}"
        assert set(np.unique(y)) == {0, 1}, f"{cond}: labels must be binary after masking"
    # and on the val side the probe is fit on, masked separately
    df = probed[0]
    n_val = df.n_pos_val + df.n_neg_val
    assert (n_val < 400).all() and (n_val > 280).all()


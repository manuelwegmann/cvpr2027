"""End-to-end validation of stage 3 on a planted effect.

Builds a synthetic features.npz in exactly the layout `extract.py` writes, with a
known RSQR-shaped effect: the teacher's signal collapses under "quantization" while the
student's barely moves. Then runs the real condition-selection and probing code and checks
the planted difference comes back out with the right sign and roughly the right size.

This exercises the parts most likely to be silently wrong — cell key parsing, label masking,
fold sharing across cells, and the sign of the endpoint — without a GPU or a 30-hour fit. A
sign error here would invert the conclusion and no unit test of the pieces would catch it.
"""

import argparse

import numpy as np
import pytest

from rsqr_eval.analyze import probe_grid, select_conditions

MODELS = ["teacher", "student"]
CONFIGS = ["fp", "w4a4"]
SCHEME = "ptq_best"

# Signal strength per (model, config). The teacher falls off a cliff under quantization;
# the student gives up a little at FP and holds most of its signal at W4A4. That is the
# effect RSQR claims, planted here so the analysis can be checked against a known truth.
STRENGTH = {("teacher", "fp"): 1.10, ("teacher", "w4a4"): 0.25,
            ("student", "fp"): 1.00, ("student", "w4a4"): 0.85}


def _build_npz(path, n_scans=500, dim=32, n_cond=6, seed=0):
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
        "names": np.array([f"scan_{i}" for i in range(n_scans)]),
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
    base = dict(folds=5, inner_folds=3, repeats=2, seed=0, min_per_class=20,
                signal_threshold=0.55, endpoint_config="w4a4", stats=False, n_jobs=2)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture(scope="module")
def probed(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("integration")
    features = tmp / "features.npz"
    conditions = _build_npz(features)
    d = np.load(features, allow_pickle=False)
    cells = []
    for entry in (str(x) for x in d["cells"]):
        model, config, scheme, key = entry.split("|")
        cells.append(dict(model=model, config=config, scheme=scheme, key=key))
    df, store = probe_grid(d, conditions, cells, _args())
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


def test_endpoint_sign_flips_when_the_roles_are_swapped(probed):
    """Guards against a sign error that would invert the conclusion."""
    df, conditions, _, _ = probed
    forward = _did(df, conditions, "teacher", "student")
    reverse = _did(df, conditions, "student", "teacher")
    assert np.allclose(forward, -reverse, atol=1e-12)


def test_folds_are_shared_across_cells_so_comparisons_are_paired(probed):
    """Every cell must be scored on the same scans, or the pairing is a fiction."""
    df, conditions, store, _ = probed
    assert df.groupby("condition").size().nunique() == 1
    for cond in conditions:
        y = store[f"__y__|{cond}"]
        lengths = {len(v) for k, v in store.items() if k.startswith(f"{cond}|")}
        assert lengths == {len(y)}, f"{cond}: cells scored on different sample counts"


def test_masked_labels_are_excluded(probed):
    """-1 is missing, not negative: masked scans must never reach a probe."""
    _, conditions, store, _ = probed
    for cond in conditions:
        y = store[f"__y__|{cond}"]
        assert len(y) < 500, f"{cond}: masked scans leaked into the probe"
        assert 350 < len(y) < 460, f"{cond}: unexpected retained count {len(y)}"
        assert set(np.unique(y)) == {0, 1}, f"{cond}: labels must be binary after masking"


def test_condition_selection_keeps_only_signal_bearing_conditions(probed):
    """All planted conditions carry signal so all should survive; a threshold above every
    planted AUROC should leave none. That it switches both ways is the check."""
    _, conditions, _, d = probed
    keep = select_conditions(d, "teacher", _args(signal_threshold=0.55))
    assert set(keep["selected"]) == set(conditions)
    none = select_conditions(d, "teacher", _args(signal_threshold=0.999))
    assert none["selected"] == []

"""Merlin's official split (METHOD A2/A3/A5/C5/D4, 2026-11-11).

What the unit promises, each checked here:

  * the official column is read with the index's id normalisation, and a scan without a
    value, an id under two values, or a value outside train/val/test is refused;
  * the base split: holdout = test, val = val, fit pool = train, and a seeded early-stopping
    subset of val; independent of input order, different per seed;
  * the derived split carries val and its subset through unchanged, carves calib/dev/train
    from official train only, and its split_id covers val; a 4-key split keeps its old id;
  * disjointness: val against every other set, early stop inside val;
  * admission on val AND test;
  * train validates on exactly the early-stopping scans and trains on every train scan;
  * extract's `val` feature set.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rsqr_eval import splits                                           # noqa: E402
from rsqr_eval.data import merlin_index                                # noqa: E402
from test_finetune import tb                                           # noqa: E402,F401

TB = "_fixtures.tiny_backbone"
NAMES = [f"AC{i:04d}" for i in range(300)]
OFFICIAL = {n: ("test" if i % 5 == 0 else "val" if i % 5 == 1 else "train")
            for i, n in enumerate(NAMES)}


# ── reading the column ───────────────────────────────────────────────────────

def _reports(tmp_path, ids, values):
    p = tmp_path / "reports.csv"
    pd.DataFrame({"study id": ids, "Findings": ["x"] * len(ids),
                  "Split": values}).to_csv(p, index=False)
    return p


def test_official_split_reads_the_column_with_the_index_normalisation(tmp_path):
    p = _reports(tmp_path, ["AC1.nii.gz", " AC2 ", "AC3", "AC9"],
                 ["train", " Val", "test", "train"])
    assert merlin_index.official_split(["AC1", "AC2", "AC3"], p) == {
        "AC1": "train", "AC2": "val", "AC3": "test"}


@pytest.mark.parametrize("ids, values, match", [
    (["AC1", "AC2"], ["train", "val"], "no 'Split' value"),          # AC3 missing
    (["AC1", "AC2", "AC3", "AC3"], ["train", "val", "test", "train"], "two splits"),
    (["AC1", "AC2", "AC3"], ["train", "val", "holdout"], "not one of"),
])
def test_official_split_refuses_a_gap_a_double_entry_and_a_bad_value(tmp_path, ids,
                                                                     values, match):
    with pytest.raises(SystemExit, match=match):
        merlin_index.official_split(["AC1", "AC2", "AC3"], _reports(tmp_path, ids, values))


def test_a_repeated_id_under_the_same_split_is_accepted(tmp_path):
    """3 report ids appear twice in the real table, same split (METHOD A2)."""
    p = _reports(tmp_path, ["AC1", "AC1", "AC2"], ["val", "val", "test"])
    assert merlin_index.official_split(["AC1", "AC2"], p) == {"AC1": "val", "AC2": "test"}


# ── the base split ───────────────────────────────────────────────────────────

def test_base_split_puts_each_official_part_in_its_role():
    b = splits.make_official_base_split(NAMES, OFFICIAL, seed=1, n_earlystop=20)
    assert b["holdout_names"] == [n for n in NAMES if OFFICIAL[n] == "test"]
    assert b["val_names"] == [n for n in NAMES if OFFICIAL[n] == "val"]
    assert b["fit_names"] == [n for n in NAMES if OFFICIAL[n] == "train"]
    stop = b["earlystop_names"]
    assert len(stop) == len(set(stop)) == 20 and set(stop) <= set(b["val_names"])
    assert splits.is_base_split(b)


def test_base_split_depends_on_the_scan_set_and_the_seed_only():
    a = splits.make_official_base_split(NAMES, OFFICIAL, seed=1, n_earlystop=20)
    assert splits.make_official_base_split(NAMES[::-1], OFFICIAL, 1, 20) == a
    other = splits.make_official_base_split(NAMES, OFFICIAL, seed=2, n_earlystop=20)
    assert other["earlystop_names"] != a["earlystop_names"]
    # Only the early-stopping subset varies with the seed: test and val are Merlin's.
    for k in ("holdout_names", "val_names", "fit_names"):
        assert other[k] == a[k]


@pytest.mark.parametrize("n", [0, 61])                      # 60 val scans in NAMES
def test_base_split_refuses_an_early_stopping_size_outside_val(n):
    with pytest.raises(ValueError, match="n_earlystop"):
        splits.make_official_base_split(NAMES, OFFICIAL, seed=1, n_earlystop=n)


def test_base_split_refuses_a_scan_without_an_official_value():
    with pytest.raises(ValueError, match="no official split value"):
        splits.make_official_base_split(NAMES + ["AC9999"], OFFICIAL, 1, 20)


# ── the derived split ────────────────────────────────────────────────────────

def _derived(tmp_path, seed=1, n_stop=20):
    base = splits.make_official_base_split(NAMES, OFFICIAL, seed, n_stop)
    p = tmp_path / f"split{seed}.json"
    splits.write_base_split(base, str(p))
    return base, splits.make_ptq_split(str(p), 10, 10, seed)


def test_derived_split_carves_calib_dev_from_official_train_and_keeps_val(tmp_path):
    base, d = _derived(tmp_path)
    assert d["val_names"] == base["val_names"]
    assert d["earlystop_names"] == base["earlystop_names"]
    assert d["holdout_names"] == base["holdout_names"]
    fit = set(base["fit_names"])
    parts = [set(d[k]) for k in ("calib_names", "dev_names", "train_names")]
    assert set().union(*parts) == fit and sum(map(len, parts)) == len(fit)
    assert (len(d["calib_names"]), len(d["dev_names"])) == (10, 10)


def test_resolve_and_load_round_trip_keeps_val(tmp_path):
    base, d = _derived(tmp_path)
    out = tmp_path / "rep"
    got = splits.resolve_and_persist(str(tmp_path / "split1.json"), str(out), 10, 10, 1,
                                     tag="t")
    again = splits.load_ptq_split(str(out / "ptq_split.json"))
    assert got["split_id"] == again["split_id"] == d["split_id"]
    assert again["earlystop_names"] == base["earlystop_names"]


def test_split_id_covers_val_and_the_early_stopping_subset(tmp_path):
    _, d = _derived(tmp_path)
    sid = splits.split_fingerprint(d)
    moved = dict(d, earlystop_names=d["earlystop_names"][:-1] + [
        next(n for n in d["val_names"] if n not in d["earlystop_names"])])
    assert splits.split_fingerprint(moved) != sid
    assert splits.split_fingerprint(dict(d, val_names=d["val_names"][:-1])) != sid


def test_a_split_without_val_keeps_the_id_it_always_had():
    """The pre-2026-11-11 fingerprint over the four lists, recomputed by hand."""
    import hashlib
    s = {"holdout_names": ["a", "b"], "calib_names": ["c"], "dev_names": ["d"],
         "train_names": ["f", "e"]}
    h = hashlib.sha256()
    for key in ("holdout_names", "calib_names", "dev_names", "train_names"):
        h.update(key.encode() + b"\0")
        for n in sorted(s[key]):
            h.update(n.encode() + b"\0")
        h.update(b"\x01")
    assert splits.split_fingerprint(s) == h.hexdigest()[:12]


@pytest.mark.parametrize("plant, match", [
    ("val_in_test", "val ∩ test"),
    ("val_in_train", "val ∩ train"),
    ("val_in_calib", r"val ∩ \(calib ∪ dev\)"),
    ("stop_outside_val", "not val scans"),
    ("stop_without_val", "earlystop_names without val_names"),
])
def test_disjointness_covers_val(tmp_path, plant, match):
    _, d = _derived(tmp_path)
    d = {k: (list(v) if isinstance(v, list) else v) for k, v in d.items()}
    if plant == "val_in_test":
        d["val_names"].append(d["holdout_names"][0])
    elif plant == "val_in_train":
        d["val_names"].append(d["train_names"][0])
    elif plant == "val_in_calib":
        d["val_names"].append(d["calib_names"][0])
    elif plant == "stop_outside_val":
        d["earlystop_names"].append(d["train_names"][0])
    else:
        del d["val_names"]
    with pytest.raises(AssertionError, match=match):
        splits.assert_disjoint(d)


# ── admission on val and test ────────────────────────────────────────────────

def test_admission_needs_the_threshold_on_val_and_on_test():
    names = NAMES
    val = [n for n in names if OFFICIAL[n] == "val"]
    test = [n for n in names if OFFICIAL[n] == "test"]
    lab = np.zeros((len(names), 3), dtype=int)
    pos = {n: i for i, n in enumerate(names)}
    for j, (nv, nt) in enumerate([(5, 5), (5, 2), (2, 5)]):  # positives on val, test
        for n in val[:nv]:
            lab[pos[n], j] = 1
        for n in test[:nt]:
            lab[pos[n], j] = 1
    counts, admitted = splits.official_admission(names, lab, ["both", "test_short",
                                                              "val_short"],
                                                 OFFICIAL, 3, 3)
    assert admitted == ["both"]
    assert counts["val"]["val_short"] == (2, 58) and counts["test"]["test_short"] == (2, 58)


def test_the_official_cli_writes_splits_and_the_val_and_test_admission(tmp_path,
                                                                      monkeypatch):
    universe = tmp_path / "universe.json"
    splits.write_base_split({"holdout_names": NAMES[:1], "fit_names": NAMES[1:]},
                            str(universe))
    rep = _reports(tmp_path, NAMES, [OFFICIAL[n] for n in NAMES])
    labels = tmp_path / "labels.csv"
    rng = np.random.default_rng(0)
    pd.DataFrame({"VolumeName": NAMES, "common": rng.integers(0, 2, len(NAMES)),
                  "rare": [1 if i == 1 else 0 for i in range(len(NAMES))]}).to_csv(
        labels, index=False)
    out = tmp_path / "seeds"
    monkeypatch.setattr(sys, "argv", [
        "splits", "--official", "--universe", str(universe), "--reports", str(rep),
        "--labels", str(labels), "--out", str(out), "--replicates", "2",
        "--n-earlystop", "25", "--min-pos", "5", "--min-neg", "5"])
    splits.main()
    blob = json.loads((out / "conditions.json").read_text())
    assert blob["admitted"] == ["common"] and blob["partition"] == "merlin_official"
    assert "val" in blob["rule"] and "test" in blob["rule"]
    assert set(blob["counts"]) == {"val", "test"}
    stops = []
    for i in (1, 2):
        sp = json.loads((out / f"r{i}" / "split.json").read_text())
        assert sp["seed"] == i and len(sp["earlystop_names"]) == 25
        assert sp["holdout_names"] == [n for n in NAMES if OFFICIAL[n] == "test"]
        stops.append(sp["earlystop_names"])
    assert stops[0] != stops[1]


def test_the_cli_needs_a_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["splits", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        splits.main()


# ── train: early stopping on exactly the early-stopping scans ────────────────

HO, CAL, DEV, VAL = 150, 190, 230, 330          # tiny backbone: 480 scans


def _official_tiny_split(tmp_path, tb, n_stop=40):
    names = [f"T{i:05d}" for i in range(tb.N_SCANS)]
    val = names[DEV:VAL]
    stop = list(np.random.default_rng(0).permutation(val)[:n_stop])
    split = {"source_split": "synthetic", "seed": 0, "n_dataset": tb.N_SCANS,
             "holdout_names": names[:HO], "calib_names": names[HO:CAL],
             "dev_names": names[CAL:DEV], "train_names": names[VAL:],
             "val_names": val, "earlystop_names": stop}
    p = tmp_path / "ptq_split.json"
    splits.write_ptq_split(split, str(p))
    return p, split


def _train_argv(split, out, *extra):
    return ["train", "--model", TB, "--split", str(split), "--seed", "0",
            "--out", str(out), "--w-bits", "4", "5", "--a-bits", "4", "5",
            "--epochs", "2", "--batch-size", "8", "--lr", "1e-3", *extra]


def test_train_hands_fit_the_early_stopping_scans_as_its_val_set(tmp_path, monkeypatch, tb):
    import rsqr
    from rsqr_eval import train
    seen = {}
    monkeypatch.setattr(rsqr, "fit", lambda model, ds, **kw: seen.update(kw, ds=ds))
    p, s = _official_tiny_split(tmp_path, tb)
    monkeypatch.setattr(sys, "argv", _train_argv(p, tmp_path / "s"))
    train.main()
    ds, val = seen["ds"], seen["val_dataset"]
    assert [tb.sample_name(ds.dataset, i) for i in ds.indices] == s["train_names"]
    assert [tb.sample_name(val.dataset, i) for i in val.indices] == s["earlystop_names"]


def test_train_without_early_stopping_scans_keeps_the_90_10_cut(tmp_path, monkeypatch, tb):
    import rsqr
    from rsqr_eval import train
    from test_finetune import _tiny_split
    seen = {}
    monkeypatch.setattr(rsqr, "fit", lambda model, ds, **kw: seen.update(kw))
    p, _ = _tiny_split(tmp_path, tb)
    monkeypatch.setattr(sys, "argv", _train_argv(p, tmp_path / "s"))
    train.main()
    assert seen["val_dataset"] is None


def test_train_refuses_early_stopping_scans_missing_from_the_dataset(tmp_path, monkeypatch,
                                                                    tb):
    from rsqr_eval import train
    p, s = _official_tiny_split(tmp_path, tb)
    # A scan the dataset does not have, planted in val and in the early-stopping set.
    s = dict(s, val_names=s["val_names"] + ["T99999"],
             earlystop_names=s["earlystop_names"] + ["T99999"])
    splits.write_ptq_split(s, str(p))
    monkeypatch.setattr(sys, "argv", _train_argv(p, tmp_path / "s"))
    with pytest.raises(SystemExit, match="early-stopping scans are not in the dataset"):
        train.main()


def test_fit_trains_on_every_train_scan_and_validates_on_the_given_set(tmp_path,
                                                                       monkeypatch, tb):
    """The real rsqr.fit through train: n_train = all train scans (no 90/10 cut), n_val =
    the early-stopping scans, and the cache holds both, keyed apart from a 90/10 run."""
    from rsqr_eval import train
    p, s = _official_tiny_split(tmp_path, tb)
    out = tmp_path / "student"
    monkeypatch.setattr(sys, "argv", _train_argv(p, out, "--teacher-cache",
                                                 str(out / "teacher_cache.pt")))
    train.main()
    res = json.loads((out / "results.json").read_text())
    assert (res["n_train"], res["n_val"]) == (len(s["train_names"]),
                                              len(s["earlystop_names"]))
    assert res["val_set"] == "explicit"
    assert res["provenance"]["config"]["n_val_explicit"] == len(s["earlystop_names"])
    cache = torch.load(out / "teacher_cache.pt", weights_only=True)
    assert cache.shape[0] == len(s["train_names"]) + len(s["earlystop_names"])


def test_fit_val_rows_are_the_teacher_features_of_the_val_set(tb):
    """Position alignment through the concatenated view: the cache rows fit validates
    against are the teacher's features of exactly the val items, in order."""
    from rsqr.fit import fit
    from torch.utils.data import Subset
    model = tb.build_model(None).eval()
    ds = tb.build_dataset()
    train, val = Subset(ds, list(range(200, 260))), Subset(ds, list(range(0, 40)))
    seen = {}

    class Probe:
        def setup(self, ctx):          # before any update: the student is the teacher
            seen["ctx"], seen["fp"] = ctx, ctx.forward(None, None)
            return []

        def __call__(self, step):
            pass

    fit(model, train, val_dataset=val, w_bits=(4, 5), a_bits=(4, 5), epochs=1,
        batch_size=8, lr=1e-3, early_stopping=False, num_workers=0, _probe=Probe())
    ctx = seen["ctx"]
    with torch.no_grad():
        want = model(torch.stack([val[i][0] for i in range(len(val))])).float()
    # The cache rows validation compares against, and the inputs it validates on, are
    # both the val items, in order.
    torch.testing.assert_close(ctx.teacher_cache[ctx.probe_pos].float(), want,
                               atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(seen["fp"], want, atol=1e-5, rtol=1e-5)
    assert sorted(ctx.train_pos.tolist()) == list(range(60))


# ── extract's val feature set ────────────────────────────────────────────────

def test_extract_val_feature_set_is_official_val_and_needs_one(tmp_path):
    from rsqr_eval import extract
    _, d = _derived(tmp_path)
    assert extract.feature_names(d, "val") == d["val_names"]
    four = {k: d[k] for k in splits._SPLIT_KEYS}
    with pytest.raises(SystemExit, match="official"):
        extract.feature_names(four, "val")


# ── review additions (each caught a surviving planted bug) ──────────────────

def test_train_refuses_an_official_split_without_early_stopping_scans(tmp_path,
                                                                     monkeypatch, tb):
    from rsqr_eval import train
    p, s = _official_tiny_split(tmp_path, tb)
    s = {k: v for k, v in s.items() if k != "earlystop_names"}
    splits.write_ptq_split(s, str(p))
    monkeypatch.setattr(sys, "argv", _train_argv(p, tmp_path / "s"))
    with pytest.raises(SystemExit, match="without early-stopping scans"):
        train.main()


def _train_key(tmp_path, monkeypatch, split_path, sub):
    import rsqr
    from rsqr_eval import train
    seen = {}
    monkeypatch.setattr(rsqr, "fit", lambda model, ds, **kw: seen.update(kw))
    monkeypatch.setattr(sys, "argv", _train_argv(split_path, tmp_path / sub))
    train.main()
    return seen["teacher_cache_key"]


def test_train_cache_key_names_the_early_stopping_scans(tmp_path, monkeypatch, tb):
    """fit sees only the val COUNT; train's key must carry which scans they are."""
    p, s = _official_tiny_split(tmp_path, tb)
    k1 = _train_key(tmp_path, monkeypatch, p, "a")
    other = [n for n in s["val_names"]
             if n not in s["earlystop_names"]][:len(s["earlystop_names"])]
    splits.write_ptq_split(dict(s, earlystop_names=other), str(p))
    assert _train_key(tmp_path, monkeypatch, p, "b") != k1


def test_universe_of_an_official_split_names_val(tmp_path):
    b = splits.make_official_base_split(NAMES, OFFICIAL, 1, 20)
    p = tmp_path / "s.json"
    splits.write_base_split(b, str(p))
    assert sorted(splits.universe_names(str(p))) == sorted(NAMES)
    q = tmp_path / "d.json"
    splits.write_ptq_split(splits.make_ptq_split(str(p), 10, 10, 1), str(q))
    assert sorted(splits.universe_names(str(q))) == sorted(NAMES)


def _fit(tb, out, val=None, cache=None, key="k"):
    from rsqr.fit import fit
    from torch.utils.data import Subset
    ds = tb.build_dataset()
    fit(tb.build_model(None).eval(), Subset(ds, list(range(200, 400))),
        val_dataset=None if val is None else Subset(ds, val), w_bits=(4, 5), a_bits=(4, 5),
        epochs=1, batch_size=4, lr=1e-3, early_stopping=False, num_workers=0,
        output_dir=str(out), teacher_cache_path=cache, teacher_cache_key=key)
    return json.loads((out / "results.json").read_text())


def test_a_val_frac_run_keeps_its_config(tmp_path, tb):
    """No n_val_explicit key without val_dataset, so its config hash is unchanged."""
    assert "n_val_explicit" not in _fit(tb, tmp_path / "a")["provenance"]["config"]


def test_an_explicit_val_cache_is_reused_on_a_rerun(tmp_path, tb):
    c = str(tmp_path / "tc.pt")
    a = _fit(tb, tmp_path / "a", val=list(range(40)), cache=c)
    b = _fit(tb, tmp_path / "b", val=list(range(40)), cache=c)
    assert a["teacher_cache_key"] == b["teacher_cache_key"]


def test_fit_keys_an_explicit_val_run_apart_from_a_val_frac_run(tmp_path, tb):
    a = _fit(tb, tmp_path / "a")
    b = _fit(tb, tmp_path / "b", val=list(range(40)))
    assert a["teacher_cache_key"] != b["teacher_cache_key"]

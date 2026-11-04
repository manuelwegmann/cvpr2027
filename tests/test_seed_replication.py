"""Guards for seed replication: what varies per replicate, and what must never cross one.

Five replicates are only independent evidence if (a) each is internally reproducible in its
data, (b) the per-step bit-width draw stays random as the regime intends, and (c) nothing
built under one replicate's partition is ever scored under another's. Every test below
plants a specific way one of those could fail silently.
"""

import importlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from rsqr.fit import fit
from rsqr_eval import _analysis, merge_features, splits

# `rsqr.fit` as an attribute is the exported FUNCTION (rsqr/__init__.py re-exports it),
# which shadows the submodule; the monkeypatching below needs the module itself.
fitmod = importlib.import_module("rsqr.fit")


# ── fixtures ────────────────────────────────────────────────────────────────

class _Feats(Dataset):
    def __init__(self, n=64, dim=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, dim, generator=g)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], 0


def _model(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))


def _fit(tmp_path, **kw):
    # A 4-cell grid and batch size 2: validation needs a batch per cell (C5).
    kw.setdefault("w_bits", (4, 5))
    kw.setdefault("a_bits", (4, 5))
    kw.setdefault("epochs", 2)
    kw.setdefault("batch_size", 2)
    kw.setdefault("device", torch.device("cpu"))
    kw.setdefault("output_dir", str(tmp_path))
    return fit(_model(), _Feats(), **kw)


def _derived(holdout, calib, dev, train):
    return {"holdout_names": list(holdout), "calib_names": list(calib),
            "dev_names": list(dev), "train_names": list(train)}


def _write(path, blob):
    Path(path).write_text(json.dumps(blob))
    return str(path)


NAMES = [f"S{i:04d}" for i in range(400)]


# ── base splits ─────────────────────────────────────────────────────────────

def test_base_split_is_a_reproducible_disjoint_partition():
    a = splits.make_base_split(NAMES, 250, seed=3)
    assert len(a["holdout_names"]) == 250 and len(a["fit_names"]) == 150
    assert set(a["holdout_names"]).isdisjoint(a["fit_names"])
    assert set(a["holdout_names"]) | set(a["fit_names"]) == set(NAMES)
    assert splits.make_base_split(NAMES, 250, seed=3) == a
    assert splits.make_base_split(NAMES, 250, seed=4)["holdout_names"] != a["holdout_names"]


def test_base_split_rejects_duplicate_names():
    with pytest.raises(ValueError, match="duplicates"):
        splits.make_base_split(NAMES + NAMES[:1], 100, seed=1)


def test_universe_is_recovered_from_a_derived_split(tmp_path):
    d = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    assert sorted(splits.universe_names(_write(tmp_path / "p.json", d))) == sorted(NAMES)


def test_draws_are_random_and_a_condition_is_admitted_only_if_it_passes_everywhere():
    """METHOD A5: no draw is rejected (replicate i is seed i); a condition is admitted only
    if it clears the threshold on EVERY replicate's holdout."""
    labels = np.zeros((len(NAMES), 3), np.float32)
    labels[:200, 0] = 1                                  # common: passes everywhere
    labels[:14, 1] = 1                                   # rare: fails on some holdouts
    labels[:, 2] = -1                                    # unlabelled: never passes
    reps, admitted = splits.draw_replicates(
        NAMES, labels, ["common", "rare", "blank"], n_holdout=200, n_replicates=5,
        min_pos=7, min_neg=7)
    assert [s for s, _, _ in reps] == [1, 2, 3, 4, 5]
    pos = {n: i for i, n in enumerate(NAMES)}
    for seed, split, counts in reps:
        assert split == splits.make_base_split(NAMES, 200, seed)
        rows = [pos[n] for n in split["holdout_names"]]          # counted on the HOLDOUT
        assert counts == splits.condition_counts(rows, labels, ["common", "rare", "blank"],
                                                 ["common", "rare", "blank"])
    assert any(c["rare"][0] < 7 for _, _, c in reps), "vacuous: rare passes everywhere"
    assert admitted == ["common"]
    assert splits.admitted_conditions({1: {"x": (7, 7)}, 2: {"x": (7, 6)}}, 7, 7) == []
    assert splits.admitted_conditions({1: {"x": (7, 7)}, 2: {"x": (8, 9)}}, 7, 7) == ["x"]


def test_the_draw_depends_on_the_scan_set_not_its_order():
    """A universe listed in another order (a file, a directory walk) gives the same split."""
    shuffled = list(np.random.default_rng(0).permutation(NAMES))
    assert splits.make_base_split(shuffled, 200, 3) == splits.make_base_split(NAMES, 200, 3)


def test_the_cli_draws_over_the_universe_file_it_is_given(tmp_path, monkeypatch):
    names = [f"U{i:03d}" for i in range(60)][::-1]
    uni = _write(tmp_path / "u.json", {"holdout_names": names[:20], "fit_names": names[20:]})
    lab = tmp_path / "l.csv"
    lab.write_text("VolumeName,c\n" + "".join(f"{n},{i % 2}\n" for i, n in enumerate(names)))
    monkeypatch.setattr(sys, "argv", ["splits", "--universe", uni, "--labels", str(lab),
                                      "--out", str(tmp_path / "o"), "--n-holdout", "20",
                                      "--replicates", "2", "--min-pos", "1", "--min-neg", "1"])
    splits.main()
    got = json.loads((tmp_path / "o" / "r1" / "split.json").read_text())
    want = splits.make_base_split(names, 20, 1)
    assert got["holdout_names"] == want["holdout_names"]
    assert json.loads((tmp_path / "o" / "conditions.json").read_text())["admitted"] == ["c"]


def test_masked_labels_count_as_neither_class():
    labels = np.array([[1.0], [0.0], [-1.0], [-1.0]])
    assert splits.condition_counts([0, 1, 2, 3], labels, ["c"], ["c"]) == {"c": (1, 1)}


# ── the fingerprint ─────────────────────────────────────────────────────────

def test_fingerprint_ignores_order_but_not_membership():
    a = _derived(["h1", "h2"], ["c"], ["d"], ["t1", "t2"])
    reordered = _derived(["h2", "h1"], ["c"], ["d"], ["t2", "t1"])
    moved = _derived(["h1"], ["c"], ["d"], ["t1", "t2", "h2"])
    swapped = _derived(["h1", "h2"], ["d"], ["c"], ["t1", "t2"])
    assert splits.split_fingerprint(a) == splits.split_fingerprint(reordered)
    assert splits.split_fingerprint(a) != splits.split_fingerprint(moved)
    assert splits.split_fingerprint(a) != splits.split_fingerprint(swapped)


def test_a_tampered_split_file_is_refused(tmp_path):
    d = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    path = tmp_path / "p.json"
    splits.write_ptq_split(d, str(path))
    blob = json.loads(path.read_text())
    blob["train_names"].append(blob["holdout_names"].pop())      # quietly move one scan
    path.write_text(json.dumps(blob))
    with pytest.raises(AssertionError, match="modified after it was written"):
        splits.load_ptq_split(str(path))


# ── resolve_split: the derived file is the single source of truth ───────────

def test_a_derived_split_is_used_as_is_whatever_seed_is_passed(tmp_path):
    d = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    path = str(tmp_path / "p.json")
    splits.write_ptq_split(d, path)
    for seed in (1, 2, None):
        got = splits.resolve_split(path, n_calib=64, n_dev=64, seed=seed)
        assert splits.split_fingerprint(got) == splits.split_fingerprint(d)


def test_a_base_split_needs_an_explicit_seed(tmp_path):
    """METHOD C8 / H: there is no default carve seed, so another replicate's calib/dev
    cannot be reproduced by omission."""
    path = _write(tmp_path / "s.json", splits.make_base_split(NAMES, 200, seed=1))
    with pytest.raises(SystemExit, match="replicate seed"):
        splits.resolve_split(path, 20, 20)
    assert not hasattr(splits, "CALIB_SEED")


def test_a_base_split_is_carved_with_its_own_seed(tmp_path):
    """METHOD C8: one replicate seed draws the holdout and carves calib/dev."""
    path = _write(tmp_path / "s.json", splits.make_base_split(NAMES, 200, seed=5))
    splits.resolve_split(path, 20, 20, seed=5)
    with pytest.raises(SystemExit, match="drawn with seed 5"):
        splits.resolve_split(path, 20, 20, seed=99)


def test_an_unstamped_derived_split_is_refused(tmp_path):
    d = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    with pytest.raises(SystemExit, match="no split_id"):
        splits.load_ptq_split(_write(tmp_path / "p.json", d))


def _unseeded_base(tmp_path):
    """A base split that records no seed (STL-10's fixed test holdout), so any carve seed
    is allowed and different seeds can be compared on one holdout."""
    base = splits.make_base_split(NAMES, 200, seed=1)
    base.pop("seed")
    return _write(tmp_path / "s.json", base)


def test_a_base_split_is_derived_with_the_seed_given(tmp_path):
    path = _unseeded_base(tmp_path)
    a = splits.resolve_split(path, 20, 20, seed=1)
    b = splits.resolve_split(path, 20, 20, seed=2)
    assert a["holdout_names"] == b["holdout_names"]
    assert a["calib_names"] != b["calib_names"]
    assert splits.split_fingerprint(a) == splits.split_fingerprint(
        splits.resolve_split(path, 20, 20, seed=1))


def test_the_old_silent_reuse_now_fails_loudly(tmp_path):
    """The bug this replaces: an out dir already holding one partition, re-entered with a
    --split that resolves to another, used to keep the old one and say nothing."""
    base = _unseeded_base(tmp_path)
    out = tmp_path / "run"
    splits.resolve_and_persist(base, str(out), 20, 20, 1, tag="t")
    splits.resolve_and_persist(base, str(out), 20, 20, 1, tag="t")      # same: fine
    with pytest.raises(SystemExit, match="Refusing to guess"):
        splits.resolve_and_persist(base, str(out), 20, 20, 2, tag="t")


def test_ambiguous_split_files_are_rejected():
    with pytest.raises(ValueError):
        splits.is_base_split({"fit_names": [], "calib_names": []})
    with pytest.raises(ValueError):
        splits.is_base_split({"holdout_names": []})


# ── checkpoints carry their split ───────────────────────────────────────────

def test_student_from_another_replicate_is_refused(tmp_path):
    r2 = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    r3 = _derived(NAMES[300:], NAMES[100:110], NAMES[110:130], NAMES[:100] + NAMES[130:300])
    sdir = tmp_path / "r2" / "s_rand"
    splits.write_training_split(str(sdir), r2, "r2.json", seed=2, n_train=270)
    ckpt = str(sdir / "checkpoint_best.pt")
    splits.assert_checkpoint_split(ckpt, r2, tag="t")
    with pytest.raises(SystemExit, match="overlap this holdout"):
        splits.assert_checkpoint_split(ckpt, r3, tag="t")


def test_teacher_is_checked_through_the_ptq_split_beside_it(tmp_path):
    r1 = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    r2 = _derived(NAMES[:100], NAMES[110:120], NAMES[120:140], NAMES[100:110] + NAMES[140:])
    splits.write_ptq_split(r1, str(tmp_path / "ptq_split.json"))
    ckpt = str(tmp_path / "T_star.pt")
    splits.assert_checkpoint_split(ckpt, r1, tag="t")
    with pytest.raises(SystemExit):
        splits.assert_checkpoint_split(ckpt, r2, tag="t")


def test_an_unverifiable_checkpoint_is_refused(tmp_path):
    """METHOD H: a checkpoint with no split file beside it is treated like a mismatch."""
    d = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    with pytest.raises(SystemExit, match="cannot be verified"):
        splits.assert_checkpoint_split(str(tmp_path / "old" / "ckpt.pt"), d, tag="t")


# ── features.npz stamps ─────────────────────────────────────────────────────

def _npz(path, feature_set=None, split_id=None, names=("a", "b"), cell="t|fp|fp|feat_t__fp"):
    payload = {"names": np.array(names), "labels": np.zeros((len(names), 1)),
               "label_names": np.array(["c"]), "cells": np.array([cell]),
               cell.split("|")[3]: np.ones((len(names), 3))}
    if feature_set is not None:
        payload["feature_set"] = np.array(feature_set)
    if split_id is not None:
        payload["split_id"] = np.array(split_id)
    np.savez(path, **payload)
    return str(path)


def test_a_fit_file_is_refused_where_the_holdout_is_expected(tmp_path):
    with pytest.raises(SystemExit, match="cross-validates"):
        _analysis.open_features(_npz(tmp_path / "f.npz", "fit", "x"))
    _analysis.open_features(_npz(tmp_path / "h.npz", "holdout", "x"))


@pytest.mark.parametrize("feature_set, split_id, missing", [
    (None, None, "feature_set / split_id"), (None, "x", "feature_set"),
    ("holdout", None, "split_id")])
def test_an_unstamped_file_is_refused(tmp_path, feature_set, split_id, missing):
    """METHOD H: either stamp missing is fatal, whatever partition is expected."""
    path = _npz(tmp_path / "f.npz", feature_set, split_id)
    for expect in ("holdout", None):
        with pytest.raises(SystemExit, match=f"no {missing} stamp"):
            _analysis.open_features(path, expect=expect)


def test_combining_files_needs_both_stamps(tmp_path):
    a = _npz(tmp_path / "a.npz", "holdout", "split_A")
    with pytest.raises(SystemExit, match="no 'split_id' stamp"):
        _analysis.assert_same_partition([(a, np.load(a)),
                                         ("b", {"feature_set": "holdout"})])


def test_files_from_different_partitions_cannot_be_combined(tmp_path):
    a = _npz(tmp_path / "a.npz", "holdout", "split_A")
    b = _npz(tmp_path / "b.npz", "holdout", "split_B", cell="s|fp|fp|feat_s__fp")
    with pytest.raises(SystemExit, match="different partitions"):
        _analysis.load_features([a, b], teacher="t")


def test_merge_carries_the_stamps_and_refuses_a_mismatch(tmp_path):
    """The merge used to rebuild its payload from names/labels only, which is how
    grid_all/features.npz lost its feature_set."""
    a = _npz(tmp_path / "a.npz", "holdout", "split_A")
    b = _npz(tmp_path / "b.npz", "holdout", "split_A", cell="s|fp|fp|feat_s__fp")
    c = _npz(tmp_path / "c.npz", "holdout", "split_B", cell="r|fp|fp|feat_r__fp")
    merged = merge_features.merge([a, b])
    assert str(merged["feature_set"]) == "holdout" and str(merged["split_id"]) == "split_A"
    with pytest.raises(SystemExit, match="partitions do not"):
        merge_features.merge([a, c])


def test_same_partition_refuses_when_every_file_is_unstamped(tmp_path):
    a = _npz(tmp_path / "a.npz", "holdout", None)
    b = _npz(tmp_path / "b.npz", "holdout", None, cell="s|fp|fp|feat_s__fp")
    with pytest.raises(SystemExit, match="no 'split_id' stamp"):
        _analysis.assert_same_partition([(a, np.load(a)), (b, np.load(b))])


def test_an_empty_split_id_counts_as_missing(tmp_path):
    with pytest.raises(SystemExit, match="no split_id stamp"):
        _analysis.open_features(_npz(tmp_path / "f.npz", "holdout", ""))


def test_a_training_split_without_an_id_is_refused(tmp_path):
    d = _derived(NAMES[:100], NAMES[100:110], NAMES[110:130], NAMES[130:])
    sdir = tmp_path / "s"
    sdir.mkdir()
    (sdir / splits.TRAINING_SPLIT).write_text(json.dumps({"seed": 1}))
    with pytest.raises(SystemExit, match="carries no split_id"):
        splits.assert_checkpoint_split(str(sdir / "checkpoint_best.pt"), d, tag="t")


def test_merge_accepts_two_fit_files_and_keeps_the_stamp(tmp_path):
    """merge takes any partition, as long as every input carries the same stamps."""
    a = _npz(tmp_path / "a.npz", "fit", "S")
    b = _npz(tmp_path / "b.npz", "fit", "S", cell="s|fp|fp|feat_s__fp")
    assert str(merge_features.merge([a, b])["feature_set"]) == "fit"


def test_merge_refuses_an_unstamped_input(tmp_path):
    a = _npz(tmp_path / "a.npz", "holdout", "split_A")
    b = _npz(tmp_path / "b.npz", "holdout", None, cell="s|fp|fp|feat_s__fp")
    with pytest.raises(SystemExit, match="no split_id stamp"):
        merge_features.merge([a, b])


# ── seeding: data reproducible, bit-width draw not ──────────────────────────

def _record(monkeypatch):
    """Wrap the epoch so the batch order and every bit-width draw are logged, without
    changing what the loop consumes."""
    log = {"pos": [], "bits": []}
    real = fitmod._train_epoch

    class _Loader:
        def __init__(self, inner):
            self.inner = inner

        def __len__(self):
            return len(self.inner)

        def __iter__(self):
            for x, pos in self.inner:
                log["pos"].append(pos.tolist())
                yield x, pos

    class _Sampler:
        def __init__(self, inner):
            self.inner = inner

        def sample(self):
            wa = self.inner.sample()
            log["bits"].append(wa)
            return wa

    def wrapped(student, loader, optimizer, sampler, *a, **k):
        return real(student, _Loader(loader), optimizer, _Sampler(sampler), *a, **k)

    monkeypatch.setattr(fitmod, "_train_epoch", wrapped)
    return log


def test_same_seed_reproduces_the_data_but_not_the_bit_widths(tmp_path, monkeypatch):
    """The two halves of the design, in one test. The second half is what stops a future
    session from 'fixing' the nondeterminism by seeding Python's `random`."""
    runs = []
    for i in range(2):
        log = _record(monkeypatch)
        _fit(tmp_path / f"r{i}", seed=7, epochs=3)
        runs.append(log)
        monkeypatch.undo()
    assert runs[0]["pos"] == runs[1]["pos"], "same seed must give the same batch order"
    assert runs[0]["bits"] != runs[1]["bits"], (
        "same seed gave the same bit-width sequence: something is seeding Python's "
        "`random`, which the regime deliberately leaves unseeded")


def test_different_seeds_give_different_data_order(tmp_path, monkeypatch):
    orders = []
    for seed in (7, 8):
        log = _record(monkeypatch)
        _fit(tmp_path / f"s{seed}", seed=seed)
        orders.append(log["pos"])
        monkeypatch.undo()
    assert orders[0] != orders[1]


def test_nothing_in_the_package_seeds_python_random():
    root = Path(fitmod.__file__).parent
    for f in root.glob("*.py"):
        assert not re.search(r"\brandom\.seed\(", f.read_text()), (
            f"{f.name} seeds Python's random, which drives BitWidthSampler")


def test_the_seed_is_recorded(tmp_path):
    _fit(tmp_path, seed=11)
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["seed"] == 11
    assert res["provenance"]["seeds"]["rsqr_split"] == 11


# ── the teacher-cache guard ─────────────────────────────────────────────────

def test_a_cache_from_another_replicate_is_refused_despite_matching_shape(tmp_path):
    """Two replicates train on the same NUMBER of scans, so row count cannot tell their
    caches apart. The key can."""
    cache = str(tmp_path / "teacher.pt")
    _fit(tmp_path / "a", teacher_cache_path=cache, teacher_cache_key="replicate-2")
    with pytest.raises(ValueError, match="different teacher, scan set, seed or precision"):
        _fit(tmp_path / "b", teacher_cache_path=cache, teacher_cache_key="replicate-3")


def test_a_cache_written_under_another_seed_is_refused(tmp_path):
    """Its rows are in another permutation's order even for identical data."""
    cache = str(tmp_path / "teacher.pt")
    _fit(tmp_path / "a", teacher_cache_path=cache, teacher_cache_key="k", seed=1)
    with pytest.raises(ValueError, match="teacher cache"):
        _fit(tmp_path / "b", teacher_cache_path=cache, teacher_cache_key="k", seed=2)


def test_a_matching_cache_is_reused(tmp_path):
    cache = str(tmp_path / "teacher.pt")
    _fit(tmp_path / "a", teacher_cache_path=cache, teacher_cache_key="k", seed=5)
    first = torch.load(cache, weights_only=True).clone()
    _fit(tmp_path / "b", teacher_cache_path=cache, teacher_cache_key="k", seed=5)
    assert torch.equal(torch.load(cache, weights_only=True), first)


def test_an_unkeyed_cache_is_always_refused(tmp_path):
    """A cache predating the key (or copied without its sidecar) fails closed, with or
    without a caller key."""
    cache = tmp_path / "teacher.pt"
    _fit(tmp_path / "a", teacher_cache_path=str(cache))
    os.remove(str(cache) + ".key")
    with pytest.raises(ValueError, match="carries no key"):
        _fit(tmp_path / "b", teacher_cache_path=str(cache), teacher_cache_key="k")
    with pytest.raises(ValueError, match="carries no key"):
        _fit(tmp_path / "c", teacher_cache_path=str(cache))

"""Loading feature files for the analysis stages (marginals, subspace, spectrum).

Every features.npz carries two partition stamps: `feature_set` (which part of the split
the rows are: holdout, val, fit, ...) and `split_id` (which split). `open_features` refuses
a file without them or with the wrong `feature_set`; `load_features` merges several files
of one partition, keeping the teacher once and refusing teacher cells that differ;
`load_val_features` loads the val rows a probe is fit on and checks them against the test
rows it is scored on.
"""

import sys
from typing import Dict, List, Sequence

import numpy as np

from rsqr_eval.labels import MISSING


# ── partition stamps: which scans, and which partition they came from ─────
#
# `extract` (and privbn_lowbit's export_features) writes two stamps into every
# features.npz: `feature_set` says WHICH PART of the split the rows are (holdout / val /
# fit / ...), and `split_id` says WHICH SPLIT. Both are required: a file without one is
# refused, exactly like a file whose stamp is wrong. Every loader goes through
# `open_features`.

STAMPS = ("feature_set", "split_id")


def _stamp(z, key):
    """The stamp's value, or None if it is absent or empty."""
    if key not in getattr(z, "files", ()):
        return None
    return str(z[key]) or None


def open_features(path: str, *, expect: str = "holdout", allow_pickle: bool = False):
    """`np.load` a features.npz, enforcing its partition stamps.

    Both `feature_set` and `split_id` must be present. `expect=None` skips the
    `feature_set` VALUE check, for callers that take either partition; the stamp itself
    is still required.
    """
    z = np.load(path, allow_pickle=allow_pickle)
    missing = [k for k in STAMPS if _stamp(z, k) is None]
    if missing:
        sys.exit(f"[analysis] {path} carries no {' / '.join(missing)} stamp, so the "
                 f"partition it holds cannot be verified. Re-extract it, or re-merge it "
                 f"with merge_features.")
    feature_set = _stamp(z, "feature_set")
    if expect is not None and feature_set != expect:
        sys.exit(
            f"[analysis] {path} is the {feature_set!r} feature set, but this stage needs "
            f"{expect!r}. Probing the fit pool as if it were the holdout cross-validates "
            f"inside the scans the model trained on and reports an inflated number with no "
            f"error raised — which is exactly why the stamp is written.")
    return z


def assert_same_partition(pairs, keys=("split_id", "feature_set")) -> None:
    """Every `(path, npz)` must agree on each of `keys`.

    `names` equality (checked separately by the callers that merge) catches two files
    describing different scans. It cannot catch two files describing the *same* scans
    quantized under policies selected on different dev sets, because the dev set never
    appears in `names`. `split_id` covers all four lists and closes that gap.

    `keys` can be narrowed to `("split_id",)` by a caller that holds two different
    partitions of the SAME split (a fit file and a holdout file), whose `feature_set`
    must differ.
    """
    seen = {}
    for path, z in pairs:
        for key in keys:
            value = _stamp(z, key)
            if value is None:
                sys.exit(f"[analysis] {path} carries no {key!r} stamp")
            if key in seen and seen[key][0] != value:
                sys.exit(
                    f"[analysis] {path} has {key}={value!r} but {seen[key][1]} has "
                    f"{seen[key][0]!r} — these files come from different partitions and "
                    f"their cells are not comparable.")
            seen.setdefault(key, (value, path))


def load_features(paths: Sequence[str], teacher: str,
                  expect: str = "holdout") -> Dict[str, np.ndarray]:
    """Load one or more feature files into a single payload, teacher kept once.

    A comparison can be spread over several extract jobs — one per student — each of
    which re-extracted the teacher. Merging them is only sound if those teacher cells agree,
    so this ASSERTS it rather than trusting a check made once by hand. The cells are
    produced by the same deterministic forward on the same scans, so exact equality is the
    right bar; anything else means the files do not describe the same teacher and silently
    averaging over them would be a fabrication.

    `names` and `labels` must match exactly for the same reason: the probe pairs cells by
    row position, so two files disagreeing on scan order would pair the wrong scans.
    """
    paths = list(paths)
    base = open_features(paths[0], expect=expect)
    out = {k: base[k] for k in base.files}
    cells = [str(x) for x in base["cells"]]
    opened = [(paths[0], base)]

    for extra_path in paths[1:]:
        extra = open_features(extra_path, expect=expect)
        opened.append((extra_path, extra))
        assert_same_partition(opened)
        for shared in ("names", "labels", "label_names"):
            if not np.array_equal(base[shared], extra[shared]):
                sys.exit(f"[analysis] {extra_path} disagrees with {paths[0]} on {shared!r} "
                         f"— these files do not describe the same scans, refusing to merge")

        for entry in (str(x) for x in extra["cells"]):
            model, config, scheme, key = entry.split("|")
            if model == teacher:
                if key not in out:
                    sys.exit(f"[analysis] {extra_path} has teacher cell {key} that "
                             f"{paths[0]} lacks — refusing to merge a partial teacher")
                delta = float(np.abs(out[key] - extra[key]).max())
                if delta != 0.0:
                    sys.exit(f"[analysis] teacher cell {key} differs between {paths[0]} and "
                             f"{extra_path} by {delta:.3e} — refusing to merge. Re-extract "
                             f"both on the same GPU architecture (low-bit features are not "
                             f"bitwise reproducible across them).")
                continue
            if key in out:
                sys.exit(f"[analysis] duplicate non-teacher cell {key} across feature files")
            out[key] = extra[key]
            cells.append(entry)

    out["cells"] = np.array(cells)
    floors = [str(f) for _, z in opened if "floor_models" in z.files for f in z["floor_models"]]
    out["floor_models"] = np.array(list(dict.fromkeys(floors)), dtype=str)
    print(f"[analysis] merged {len(paths)} feature file(s) -> {len(cells)} cells "
          f"[{expect}, split_id {_stamp(base, 'split_id')}]")
    return out


def load_val_features(paths: Sequence[str], teacher: str, test, test_paths) -> Dict:
    """Load the official-val features the probes are FIT on and check them against the
    test payload they will be SCORED on.

    Loaded with `expect="val"` through `load_features`, so several val files are merged
    under the same teacher-agreement checks as the test files. Then refused unless the two
    sides describe one replicate's grid: the same `split_id` (the same calib/dev, hence the
    same calibration and selected PTQ policies), the same cells, the same floor nets and
    the same label columns, and no scan on both sides.
    """
    val = load_features(paths, teacher, expect="val")
    tp, vp = list(test_paths)[0], list(paths)[0]
    if str(val["split_id"]) != str(test["split_id"]):
        sys.exit(f"[analysis] {vp} has split_id={str(val['split_id'])!r} but {tp} has "
                 f"{str(test['split_id'])!r} -- the val features the probe is fit on and "
                 f"the test features it is scored on come from different partitions")
    # Low-bit features are not bitwise reproducible across GPU types, so the val features
    # the probe is fit on and the test features it is scored on must come from one GPU type
    # (read from extract_provenance.json, as merge_features does; files without one, such
    # as export_features' output, are not checked).
    from rsqr_eval.merge_features import extract_gpu
    gpus = {q: extract_gpu(q) for q in list(paths) + list(test_paths)}
    if len({g for g in gpus.values() if g is not None}) > 1:
        sys.exit(f"[analysis] the val and test features were extracted on different GPU "
                 f"types ({gpus}); low-bit features differ across architectures -- "
                 f"extract both on one GPU type")
    cv, ct = (sorted(str(c) for c in z["cells"]) for z in (val, test))
    if cv != ct:
        only_v, only_t = sorted(set(cv) - set(ct)), sorted(set(ct) - set(cv))
        sys.exit(f"[analysis] the val and test features carry different cells (val only: "
                 f"{only_v[:5]}, test only: {only_t[:5]}); every cell scored on test needs "
                 f"its own val features to be fit on")
    fv, ft = (sorted(str(f) for f in z.get("floor_models", [])) for z in (val, test))
    if fv != ft:
        sys.exit(f"[analysis] the val and test features stamp different floor nets "
                 f"({fv} vs {ft})")
    if not np.array_equal(np.asarray(val["label_names"]), np.asarray(test["label_names"])):
        sys.exit(f"[analysis] {vp} and {tp} disagree on 'label_names': a condition's val "
                 f"labels would be paired with another condition's test labels")
    both = set(str(n) for n in val["names"]) & set(str(n) for n in test["names"])
    if both:
        sys.exit(f"[analysis] {len(both)} scans are in both the val and the test features "
                 f"(e.g. {sorted(both)[:3]}): the probe would be fit on scans it is scored on")
    return val


def check_conditions(chosen: Sequence[str], payload) -> List[str]:
    """Fail loudly on a frozen condition the feature file does not carry."""
    have = {str(s) for s in payload["label_names"]}
    missing = [c for c in chosen if c not in have]
    if missing:
        sys.exit(f"[analysis] conditions absent from the label table: {missing}")
    return list(chosen)


def masked_labels(payload, cond: str):
    """`(mask, y)` for one condition: `-1` (not determinable) is dropped, never negative."""
    names = [str(s) for s in payload["label_names"]]
    y_all = payload["labels"][:, names.index(cond)]
    m = y_all != MISSING
    return m, y_all[m].astype(int)


def check_val_counts(yv, cond: str, folds: int):
    """Stratified `folds`-fold CV on val needs at least `folds` of each class, or a held-out
    fold holds one class and its AUROC is undefined. Refused before any probe is fit."""
    n_pos, n_neg = int((yv == 1).sum()), int((yv == 0).sum())
    if min(n_pos, n_neg) < folds:
        sys.exit(f"[analysis] {cond}: official val has {n_pos} positives / {n_neg} "
                 f"negatives, too few for {folds}-fold cross-validation inside val")

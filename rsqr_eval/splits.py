"""Draw the evaluation partitions, derive the PTQ calibration / selection split, guard both.

Two levels live here, and the distinction matters because different stages consume
different ones:

    BASE split.json      holdout | fit pool          `make_base_split`
    DERIVED ptq_split    holdout | calib | dev | train   `make_ptq_split`

The invariant that matters, and the reason this is a module rather than four lines inside
a script: **no calibration or selection scan may appear in the test set.** If it did, the
PTQ configuration would have been chosen using the data it is later scored on, and the
whole "the baseline got the best PTQ we could honestly find" argument collapses. That is
asserted here, on every run, rather than trusted.

## Why `resolve_split` exists

`extract` and `fold_bn` used to re-derive calib/dev from a base split with a *default*
seed (the archive's `CALIB_SEED`), no matter which partition the model in front of them
had been trained under.
Point them at a replicate's base split and they silently reproduce a different replicate's
calib/dev — and nothing raises, because the re-derived split is internally consistent, just
not the one the student saw. `resolve_split` accepts either kind of file and only derives
when handed a base one, which makes the written `ptq_split.json` the single source of truth
for a replicate. There is no default carve seed any more (METHOD C8, H): deriving from a
base split needs the replicate seed passed explicitly.

## Why `split_fingerprint` exists

Passing the right file is not something to be trusted either. Every derived split carries
a `split_id` over all four name lists, and downstream artifacts (`features.npz`, the head
and finetune outputs) carry it forward, so a cell built under one partition cannot be
silently compared against a cell built under another.

## CLI

Draw the replicate base splits, rejecting any whose holdout would starve a primary
condition (PROTOCOL.md §4: `n_pos >= 50` and `n_neg >= 50`):

    python -m rsqr_eval.splits --universe runs/pillar0_paper/ptq_split.json \\
        --n-holdout 2500 --replicates 5 --out runs/pillar0_seeds
"""

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

# Keys of a derived split, in the order the fingerprint consumes them.
_SPLIT_KEYS = ("holdout_names", "calib_names", "dev_names", "train_names")


def split_fingerprint(split: Dict[str, object]) -> str:
    """Stable 12-hex identity of a derived split, over all four name lists.

    Sorted within each list, so it does not change when a list is merely reordered, and
    keyed by list, so it *does* change the moment a scan moves between train and holdout.
    Path-independent on purpose: the same partition written to two locations is the same
    partition, and two different partitions at the same path are not.
    """
    h = hashlib.sha256()
    for key in _SPLIT_KEYS:
        h.update(key.encode())
        h.update(b"\0")
        for name in sorted(str(n) for n in split[key]):
            h.update(name.encode())
            h.update(b"\0")
        h.update(b"\x01")
    return h.hexdigest()[:12]


def is_base_split(blob: Dict[str, object]) -> bool:
    """True for an undivided `holdout | fit` split, False for a derived four-way one."""
    has_fit = "fit_names" in blob
    has_derived = "calib_names" in blob
    if has_fit and has_derived:
        raise ValueError(
            "split carries both 'fit_names' and 'calib_names'; it is neither a base split "
            "nor a derived one, and deriving from it would double-count the fit pool")
    if not has_fit and not has_derived:
        raise ValueError(
            "split carries neither 'fit_names' (base) nor 'calib_names' (derived)")
    return has_fit


def make_base_split(names: Sequence[str], n_holdout: int,
                    seed: int) -> Dict[str, object]:
    """Draw a base `holdout | fit` partition over `names`, by name.

    Uniform, unstratified: the holdout must be an unbiased sample of the population the
    absolute AUROCs are claimed on. The balance of the primary conditions is *checked*
    afterwards rather than engineered, so a draw either qualifies or is rejected whole —
    see `check_condition_balance`.
    """
    names = [str(n) for n in names]
    if len(set(names)) != len(names):
        raise ValueError(f"universe has duplicates: {len(names)} names, "
                         f"{len(set(names))} unique")
    if not 0 < n_holdout < len(names):
        raise ValueError(f"n_holdout must be in (0, {len(names)}), got {n_holdout}")

    order = np.random.default_rng(seed).permutation(len(names))
    return {
        "seed": seed,
        "n_dataset": len(names),
        "holdout_names": [names[i] for i in order[:n_holdout]],
        "fit_names": [names[i] for i in order[n_holdout:]],
    }


def universe_names(split_json: str) -> List[str]:
    """Every scan named by a split file, base or derived.

    The base `split.json` the CT backbones descend from was deleted with the CT-CLIP run
    directories, but the partition survives inside any `ptq_split.json` written from it, so
    the name universe is recoverable from what is on disk.
    """
    with open(split_json) as fh:
        blob = json.load(fh)
    keys = ("holdout_names", "fit_names") if is_base_split(blob) else _SPLIT_KEYS
    names: List[str] = []
    for key in keys:
        names += [str(n) for n in blob[key]]
    if len(set(names)) != len(names):
        raise ValueError(f"{split_json} names {len(names)} scans but only "
                         f"{len(set(names))} are unique — its sets overlap")
    return names


def make_ptq_split(split_json: str, n_calib: int, n_dev: int,
                   seed: int) -> Dict[str, object]:
    """Split the fit pool into calib / dev / train, by scan name.

    Selection is by name, never by re-deriving a permutation over dataset indices: the
    dataset drops scans that lack a labels row, so an index-based split would silently
    shift if the discovered count ever changed.
    """
    with open(split_json) as fh:
        base = json.load(fh)

    holdout: List[str] = list(base["holdout_names"])
    fit_names: List[str] = list(base["fit_names"])

    if n_calib + n_dev >= len(fit_names):
        raise ValueError(
            f"calib({n_calib}) + dev({n_dev}) must leave scans to train on, but the fit "
            f"pool holds only {len(fit_names)}")

    order = np.random.default_rng(seed).permutation(len(fit_names))
    calib = [fit_names[i] for i in order[:n_calib]]
    dev = [fit_names[i] for i in order[n_calib:n_calib + n_dev]]
    train = [fit_names[i] for i in order[n_calib + n_dev:]]

    split = {
        "source_split": split_json,
        "seed": seed,
        "n_dataset": base.get("n_dataset"),
        "holdout_names": holdout,
        "calib_names": calib,
        "dev_names": dev,
        "train_names": train,
    }
    assert_disjoint(split)
    split["split_id"] = split_fingerprint(split)
    return split


def resolve_split(path: str, n_calib: int, n_dev: int,
                  seed=None) -> Dict[str, object]:
    """Return the derived split `path` describes: load it, or derive it from a base split.

    A derived file is returned **unchanged**, and `n_calib` / `n_dev` / `seed` are ignored
    — it already fixes the partition, and silently re-deriving over it is exactly the bug
    this function exists to remove. Only a base split is divided, using `seed`, which must
    then be given: a default would silently carve another replicate's calib/dev.
    """
    with open(path) as fh:
        blob = json.load(fh)
    if is_base_split(blob):
        if seed is None:
            raise SystemExit(f"{path} is a base split: deriving calib/dev from it needs the "
                             f"replicate seed (--split-seed); there is no default")
        # The replicate seed drew the holdout and carves calib/dev (METHOD C8). A base
        # split that records its seed must be carved with that same seed.
        if blob.get("seed") is not None and int(blob["seed"]) != int(seed):
            raise SystemExit(f"{path} was drawn with seed {blob['seed']} but --split-seed "
                             f"is {seed}: one replicate seed drives the whole split")
        return make_ptq_split(path, n_calib, n_dev, seed)
    return load_ptq_split(path)


def resolve_and_persist(split_path: str, out_dir: str, n_calib: int, n_dev: int,
                        seed: int, *, tag: str) -> Dict[str, object]:
    """Resolve `--split`, reconcile it with any `ptq_split.json` already in `out_dir`.

    Stages are resumable, so `out_dir` may already hold a split from an earlier attempt.
    Preferring it silently — which is what both call sites used to do — means a rerun
    pointed at a different `--split` keeps the old partition and says nothing. Here the
    two must agree, and a disagreement is fatal: one of them is not the partition the
    model in front of this stage was built under, and there is no way to tell which from
    inside the job.
    """
    resolved = resolve_split(split_path, n_calib, n_dev, seed)
    path = os.path.join(out_dir, "ptq_split.json")
    if os.path.exists(path):
        existing = load_ptq_split(path)
        if split_fingerprint(existing) != split_fingerprint(resolved):
            raise SystemExit(
                f"[{tag}] {path} describes partition {split_fingerprint(existing)} but "
                f"--split {split_path} resolves to {split_fingerprint(resolved)}. Refusing "
                f"to guess which one the inputs were built under — point --out at a fresh "
                f"directory, or pass the --split that made this one.")
        print(f"[{tag}] loaded existing {path} (split_id {split_fingerprint(existing)})")
        return existing
    os.makedirs(out_dir, exist_ok=True)
    write_ptq_split(resolved, path)
    print(f"[{tag}] wrote {path} (split_id {split_fingerprint(resolved)})")
    return resolved


def assert_disjoint(split: Dict[str, object]) -> None:
    """Fail loudly if the sets overlap. Cheap to check, expensive to discover later."""
    holdout = set(split["holdout_names"])
    calib = set(split["calib_names"])
    dev = set(split["dev_names"])
    train = set(split["train_names"])

    problems = []
    if calib & dev:
        problems.append(f"calib ∩ dev = {len(calib & dev)} scans")
    if (calib | dev) & holdout:
        problems.append(f"(calib ∪ dev) ∩ test = {len((calib | dev) & holdout)} scans — "
                        f"PTQ would be tuned on data it is scored on")
    if train & holdout:
        problems.append(f"train ∩ test = {len(train & holdout)} scans")
    if (calib | dev) & train:
        problems.append(f"(calib ∪ dev) ∩ train = {len((calib | dev) & train)} scans — "
                        f"models would be calibrated on scans they trained on")
    if problems:
        raise AssertionError("PTQ split is not disjoint: " + "; ".join(problems))


def load_ptq_split(path: str) -> Dict[str, object]:
    """Load a derived split, asserting disjointness and that its stamp matches its content.

    A `split_id` that disagrees with the names beneath it means the file was edited after
    it was written, so anything already stamped with the old id — features, heads,
    finetunes — no longer describes this partition. A file without a `split_id` is refused
    (METHOD H: there is no unstamped path).
    """
    with open(path) as fh:
        split = json.load(fh)
    assert_disjoint(split)
    stamped = split.get("split_id")
    if stamped is None:
        raise SystemExit(f"{path} carries no split_id (METHOD H: there is no unstamped "
                         f"path); write derived splits with splits.write_ptq_split")
    actual = split_fingerprint(split)
    if stamped != actual:
        raise AssertionError(
            f"{path} carries split_id {stamped} but its scan lists fingerprint to "
            f"{actual} — the file was modified after it was written, and artifacts "
            f"stamped {stamped} do not describe this partition")
    return split


def write_ptq_split(split: Dict[str, object], path: str) -> None:
    """Write a derived split, stamping it if it is not stamped already."""
    split = dict(split)
    split["split_id"] = split_fingerprint(split)
    with open(path, "w") as fh:
        json.dump(split, fh, indent=2)


def write_base_split(split: Dict[str, object], path: str) -> None:
    with open(path, "w") as fh:
        json.dump(split, fh, indent=2)


# ── checkpoints carry the split they were built under ──────────────────────
#
# The most damaging mismatch is not between two feature files but between a MODEL and a
# split. Replicate 2's student extracted under replicate 3's split is scored on a holdout
# that overlaps the scans it trained on, and every number is then inflated with nothing
# raised. Both kinds of checkpoint sit next to a file that names their partition:
#
#   T_star.pt           <- fold_bn writes ptq_split.json into the same directory
#   checkpoint_best.pt  <- train writes training_split.json into the same directory
#
# so the check needs no change to the checkpoint format.

TRAINING_SPLIT = "training_split.json"


def write_training_split(out_dir: str, split: Dict[str, object], split_path: str,
                         seed: int, n_train: int) -> None:
    """Record, beside a student checkpoint, which partition it trained on."""
    os.makedirs(out_dir, exist_ok=True)
    blob = {"split_id": split_fingerprint(split), "split_path": os.path.abspath(split_path),
            "seed": seed, "n_train_scans": n_train}
    with open(os.path.join(out_dir, TRAINING_SPLIT), "w") as fh:
        json.dump(blob, fh, indent=2)


def checkpoint_split_id(ckpt_path: str):
    """`split_id` a checkpoint was built under, or None if nothing beside it says.

    A student's `training_split.json` wins over a `ptq_split.json`, because a student
    trained into a replicate directory sits beside both and the former is about the
    checkpoint itself.
    """
    d = os.path.dirname(os.path.abspath(ckpt_path))
    student = os.path.join(d, TRAINING_SPLIT)
    if os.path.exists(student):
        with open(student) as fh:
            blob = json.load(fh)
        if not blob.get("split_id"):
            raise SystemExit(f"{student} carries no split_id (METHOD H)")
        return blob["split_id"]
    teacher = os.path.join(d, "ptq_split.json")
    if os.path.exists(teacher):
        return split_fingerprint(load_ptq_split(teacher))
    return None


def assert_checkpoint_split(ckpt_path: str, split: Dict[str, object], *, tag: str) -> None:
    """Refuse a checkpoint built under a different partition than `split`.

    Unknown (no file beside it) is fatal too (METHOD H): an unverifiable checkpoint is
    treated like a mismatched one.
    """
    have = checkpoint_split_id(ckpt_path)
    want = split_fingerprint(split)
    if have is None:
        raise SystemExit(
            f"[{tag}] {ckpt_path} has no {TRAINING_SPLIT} or ptq_split.json beside it, so "
            f"the split it was built under cannot be verified against {want} (METHOD H: "
            f"there is no unstamped path).")
    if have != want:
        raise SystemExit(
            f"[{tag}] {ckpt_path} was built under split {have}, but this stage runs split "
            f"{want}. Its training or calibration scans are not this split's, so they can "
            f"overlap this holdout — refusing rather than report a leaked number.")
    else:
        print(f"[{tag}] {os.path.basename(os.path.dirname(os.path.abspath(ckpt_path)))}/"
              f"{os.path.basename(ckpt_path)} verified against split {want}")


# ── condition balance: the rejection rule for a candidate holdout ──────────
#
# PROTOCOL.md §4 freezes the 15 primary conditions by label count on a 2500-scan holdout.
# Re-drawing the holdout re-draws those counts, so a replicate whose holdout starves a
# condition would silently analyse a *different* condition set than its siblings and the
# across-replicate mean would average over unlike things. The draw is rejected whole rather
# than the condition dropped, because dropping keeps the replicates incomparable.

MIN_POS = 50
MIN_NEG = 50


def condition_counts(rows, labels, label_names, conditions):
    """`{condition: (n_pos, n_neg)}` over the label rows `rows`, with `-1` masked out.

    `labels` is the [N, C] table returned by `rsqr_eval.labels.load` for the whole universe;
    `rows` indexes the holdout scans into it.
    """
    out = {}
    idx = {c: i for i, c in enumerate(label_names)}
    for cond in conditions:
        if cond not in idx:
            raise KeyError(f"condition {cond!r} absent from the label table")
        col = np.asarray(labels)[np.asarray(rows), idx[cond]]
        out[cond] = (int((col == 1).sum()), int((col == 0).sum()))
    return out


def check_condition_balance(counts) -> List[str]:
    """Conditions failing `n_pos >= MIN_POS and n_neg >= MIN_NEG`; empty means the draw is usable."""
    return [c for c, (p, n) in counts.items() if p < MIN_POS or n < MIN_NEG]


# ── CLI: draw the replicate base splits ───────────────────────────────────


def draw_replicates(names, labels, label_names, conditions, *, n_holdout: int,
                    n_replicates: int, max_tries: int = 100):
    """First `n_replicates` seeds from 1.. whose holdout keeps every condition usable.

    One candidate stream shared by all replicates, rather than a per-replicate retry: a
    rejected seed is skipped by everyone, so the accepted set cannot collide and replicate
    `i` is simply the `i`-th seed that qualified. Returns `(accepted, rejected)`.
    """
    pos = {n: i for i, n in enumerate(names)}
    accepted, rejected = [], []
    for seed in range(1, max_tries + 1):
        if len(accepted) == n_replicates:
            break
        split = make_base_split(names, n_holdout, seed)
        rows = [pos[n] for n in split["holdout_names"]]
        counts = condition_counts(rows, labels, label_names, conditions)
        failed = check_condition_balance(counts)
        if failed:
            rejected.append({"seed": seed,
                             "failed": {c: counts[c] for c in failed}})
        else:
            accepted.append((seed, split, counts))
    if len(accepted) < n_replicates:
        raise SystemExit(
            f"[splits] only {len(accepted)} of {n_replicates} draws qualified within "
            f"{max_tries} seeds; the holdout may be too large for the rarest condition")
    return accepted, rejected


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--universe", required=True,
                    help="any split file naming every scan (base or derived); the name "
                         "universe is read from it, its partition is not reused")
    ap.add_argument("--out", required=True, help="parent directory for r1..rN")
    ap.add_argument("--n-holdout", type=int, default=2500)
    ap.add_argument("--replicates", type=int, default=5)
    ap.add_argument("--conditions", default="protocol15",
                    help="frozen set whose balance gates a draw (PROTOCOL.md §4)")
    ap.add_argument("--labels", default=None, help="override the labels CSV")
    ap.add_argument("--max-tries", type=int, default=100)
    args = ap.parse_args()

    from rsqr_eval import labels as labels_mod    # lazy: pulls pandas

    names = universe_names(args.universe)
    conditions = labels_mod.resolve_conditions(args.conditions)
    labels, label_names = (labels_mod.load(names, args.labels) if args.labels
                           else labels_mod.load(names))
    print(f"[splits] universe {len(names)} scans from {args.universe}; "
          f"gating on {len(conditions)} conditions at {MIN_POS}/{MIN_NEG}")

    accepted, rejected = draw_replicates(
        names, labels, label_names, conditions, n_holdout=args.n_holdout,
        n_replicates=args.replicates, max_tries=args.max_tries)

    for entry in rejected:
        detail = ", ".join(f"{c} {p}/{n}" for c, (p, n) in entry["failed"].items())
        print(f"[splits] seed {entry['seed']:>3} REJECTED — {detail}")

    os.makedirs(args.out, exist_ok=True)
    manifest = {"universe": args.universe, "n_dataset": len(names),
                "n_holdout": args.n_holdout, "conditions": conditions,
                "min_pos": MIN_POS, "min_neg": MIN_NEG,
                "rejected": rejected, "replicates": []}

    for i, (seed, split, counts) in enumerate(accepted, start=1):
        rdir = os.path.join(args.out, f"r{i}")
        os.makedirs(rdir, exist_ok=True)
        split = dict(split, replicate=i)
        write_base_split(split, os.path.join(rdir, "split.json"))
        tightest = min(counts.items(), key=lambda kv: min(kv[1]))
        print(f"[splits] r{i}: seed {seed} -> holdout {len(split['holdout_names'])} "
              f"fit {len(split['fit_names'])}  (tightest {tightest[0]} "
              f"{tightest[1][0]}/{tightest[1][1]})")
        manifest["replicates"].append(
            {"replicate": i, "seed": seed, "path": os.path.join(rdir, "split.json"),
             "counts": {c: list(v) for c, v in counts.items()}})

    with open(os.path.join(args.out, "splits_manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[splits] wrote {args.out}/splits_manifest.json "
          f"({len(accepted)} replicates, {len(rejected)} rejected)")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()

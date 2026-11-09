"""Merge feature files from separate extract runs into one features.npz.

    python -m rsqr_eval.merge_features \
        --into runs/<rN>/grid/features.npz \
        --add  runs/<rN>/extra/features.npz \
        --out  runs/<rN>/grid_merged/features.npz

Why this exists: `extract` writes a fresh `features.npz` holding every model it was given,
so adding one control model to a finished grid would mean re-extracting the models already
measured — hours of GPU for bytes that already exist on disk. Extracting the new model
alone and merging is the same result at a fraction of the cost, *provided* the two runs
saw the same scans in the same order. That is checked here rather than trusted: `names`
must match element-for-element, and the label table with it. Both come from the same
split.json by name, so a mismatch means the runs are not comparable and merging them would
silently pair each row with the wrong scan.

Downstream stages read cells out of the npz by key, so a merged file needs no special
handling anywhere else.

The runs must also have used the same GPU type (METHOD A9): low-bit features differ slightly
across GPU architectures, and the cells of one grid are compared with each other. Each
input's GPU is read from the `extract_provenance.json` that `extract` writes beside its
features.npz; two different recorded GPUs are refused.
"""

import argparse
import json
import os

import numpy as np

SHARED = ("names", "labels", "label_names")

# Partition stamps: required on every input (read through `_analysis.open_features`, METHOD
# H), checked for agreement, and CARRIED INTO THE MERGE. The archive rebuilt the payload from
# SHARED alone, so every merged file silently lost `feature_set`.
STAMPS = ("feature_set", "split_id")


def extract_gpu(path):
    """The GPU recorded beside `path` by `extract` ("CPU" for a CPU run), or None when there
    is no extract_provenance.json to read it from."""
    prov = os.path.join(os.path.dirname(os.path.abspath(path)), "extract_provenance.json")
    if not os.path.exists(prov):
        return None
    with open(prov) as fh:
        return json.load(fh).get("gpu") or "CPU"


def _check_same_gpu(paths):
    gpus = {p: extract_gpu(p) for p in paths}
    recorded = {g for g in gpus.values() if g is not None}
    if len(recorded) > 1:
        raise SystemExit(
            "[merge] these grids were extracted on different GPU types: "
            + "; ".join(f"{p}: {g}" for p, g in gpus.items())
            + ". Low-bit features differ slightly across GPU architectures, so cells from "
              "them are not compared within one grid (METHOD A9). Re-extract the added "
              "models on the base grid's GPU type.")
    unknown = [p for p, g in gpus.items() if g is None]
    if recorded and unknown:
        print(f"[merge] warning: no extract_provenance.json beside {unknown}; their GPU "
              f"cannot be checked against {sorted(recorded)}")


def merge(paths, allow_overwrite=False):
    from rsqr_eval._analysis import open_features
    files = [(p, open_features(p, expect=None, allow_pickle=True)) for p in paths]
    base_path, base = files[0]
    _check_same_gpu(paths)

    for path, z in files[1:]:
        for k in SHARED:
            if not np.array_equal(base[k], z[k]):
                raise SystemExit(
                    f"[merge] {k!r} differs between {base_path} and {path} — the runs did "
                    f"not see the same scans in the same order, so their rows do not "
                    f"correspond and merging them would mislabel every row.")
        for k in STAMPS:
            if str(base[k]) != str(z[k]):
                raise SystemExit(
                    f"[merge] {k!r} differs between {base_path} ({base[k]}) and {path} "
                    f"({z[k]}). The scans match but the partitions do not, so these cells "
                    f"were quantized under policies selected on different dev sets and are "
                    f"not comparable.")

    payload = {k: base[k] for k in SHARED}
    for k in STAMPS:
        payload[k] = base[k]
    cells, seen = [], {}
    for path, z in files:
        for cell in z["cells"]:
            key = str(cell).split("|")[3]
            if key in seen and not allow_overwrite:
                raise SystemExit(f"[merge] cell {key!r} is in both {seen[key]} and {path}; "
                                 f"pass --overwrite to let the later file win")
            seen[key] = path
            payload[key] = z[key]
            cells.append(str(cell))

    # Ordered unions of the index arrays, rebuilt from the cells rather than concatenated
    # from each file's own arrays, so a duplicate cell resolved by --overwrite cannot leave
    # a model or config listed twice. 'fp' is a config and also the scheme label the FP
    # cells carry; extract keeps it out of `schemes`, so this does too.
    cells = list(dict.fromkeys(cells))
    parts = [c.split("|") for c in cells]
    payload["models"] = np.array(list(dict.fromkeys(p[0] for p in parts)))
    payload["configs"] = np.array(list(dict.fromkeys(p[1] for p in parts)))
    payload["schemes"] = np.array(list(dict.fromkeys(p[2] for p in parts if p[2] != "fp")))
    payload["cells"] = np.array(cells)
    # Floor nets (METHOD D6) stay floor nets in the merge: the union, in order, of every
    # input's list, restricted to models that are still present.
    floors = [str(f) for _, z in files if "floor_models" in z.files for f in z["floor_models"]]
    payload["floor_models"] = np.array(
        [f for f in dict.fromkeys(floors) if f in set(payload["models"])], dtype=str)
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--into", required=True, help="the base features.npz")
    ap.add_argument("--add", action="append", required=True,
                    help="features.npz to fold in; repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="let a later file replace a cell the base already holds")
    args = ap.parse_args(argv)

    payload = merge([args.into] + args.add, args.overwrite)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **payload)
    n_cells = len(payload["cells"])
    print(f"[merge] {n_cells} cells over {len(payload['names'])} scans, models "
          f"{list(payload['models'])} -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

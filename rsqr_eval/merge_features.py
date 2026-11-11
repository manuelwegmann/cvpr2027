"""Merge feature files from separate extract runs into one features.npz.

    python -m rsqr_eval.merge_features \
        --into runs/<rN>/grid/features.npz \
        --add  runs/<rN>/extra/features.npz \
        --out  runs/<rN>/grid_merged/features.npz

or, given extract OUTPUT DIRECTORIES, a whole grid directory (see `merge_grid`):

    python -m rsqr_eval.merge_features \
        --into runs/<rN>/grid_parts/teacher/grid \
        --add  runs/<rN>/grid_parts/s_rand_lr3e-5/grid \
        --out  runs/<rN>/grid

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


def merge(paths, allow_overwrite=False, floors_last=False):
    """The merged payload. `floors_last` puts the floor nets' cells after every other
    model's, which is the order the chains' single extract job listed them in."""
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
    # Floor nets (METHOD D6) stay floor nets in the merge: the union, in order, of every
    # input's list, restricted to models that are still present.
    floors = [str(f) for _, z in files if "floor_models" in z.files for f in z["floor_models"]]
    floors = list(dict.fromkeys(floors))
    if floors_last:
        cells = ([c for c in cells if c.split("|")[0] not in floors]
                 + [c for c in cells if c.split("|")[0] in floors])
    parts = [c.split("|") for c in cells]
    payload["models"] = np.array(list(dict.fromkeys(p[0] for p in parts)))
    payload["configs"] = np.array(list(dict.fromkeys(p[1] for p in parts)))
    payload["schemes"] = np.array(list(dict.fromkeys(p[2] for p in parts if p[2] != "fp")))
    payload["cells"] = np.array(cells)
    payload["floor_models"] = np.array(
        [f for f in floors if f in set(payload["models"])], dtype=str)
    return payload


# ── whole extract directories (METHOD A9, 2026-11-11) ─────────────────────
#
# A Pillar-0 replicate's grid is extracted in two jobs under one ptq_split.json: teacher +
# floor nets right after the fold, the student after training. Each job leaves a complete
# extract directory. `merge_grid` joins them into the directory ONE job would have left, so
# every downstream reader (analyze, probe_rank_grid, spectrum, marginals, seeds_report, the
# finetune chain's Stage 0, verify_quant) runs on it unchanged:
#
#   features.npz           the cells of every part, floor nets last, stamps carried
#   agreement.csv          RECOMPUTED on the merged cells: the student's job had no teacher,
#                          so it could not fill the teacher-FP columns (METHOD D8)
#   ptq_selected.json      the union of the parts' selected policies (`selected`); a key in
#                          two parts with different policies is refused
#   calibration/<m>.npz    every part's calibration files, byte copies
#   ptq_split.json         the one split every part was extracted under (byte copy)
#   extract_provenance.json  `gpu` = the parts' common GPU, which `extract_gpu` and the
#                          val/test check in `_analysis.load_val_features` read, plus each
#                          part's own provenance and the merge's
#
# Every part must record its GPU and its split: the GPU check is the reason two jobs are
# allowed at all, so a part that cannot be checked is refused rather than warned about.
# Nothing measured is recomputed: features, policies and calibrations are copied.

GRID_INPUTS = ("features.npz", "extract_provenance.json", "ptq_split.json",
               "ptq_selected.json")


def _read_json(path):
    with open(path) as fh:
        return json.load(fh)


def _same_file(a, b):
    import filecmp
    return filecmp.cmp(a, b, shallow=False)


def merge_grid(dirs, out):
    """Merge whole extract output directories `dirs` into `out` (see the comment above).

    Refuses an `out` that already holds a features.npz (it never overwrites one), parts
    without a recorded GPU or split, parts from different GPU types or splits, and a policy
    or calibration file two parts disagree on. features.npz is written last, so a merge
    that stops early leaves no features.npz and is simply rerun.
    """
    import shutil

    from rsqr._provenance import provenance
    from rsqr_eval.extract import write_agreement
    from rsqr_eval.splits import load_ptq_split, split_fingerprint

    dirs = [os.path.abspath(d) for d in dirs]
    out = os.path.abspath(out)
    if out in dirs:
        raise SystemExit(f"[merge] --out {out} is one of the parts being merged")
    if len(set(dirs)) != len(dirs):
        raise SystemExit(f"[merge] a part is named twice: {dirs}")
    out_npz = os.path.join(out, "features.npz")
    if os.path.exists(out_npz):
        raise SystemExit(f"[merge] {out_npz} exists; merge never overwrites a grid. Move "
                         f"it aside to re-merge.")
    for d in dirs:
        missing = [f for f in GRID_INPUTS if not os.path.exists(os.path.join(d, f))]
        if missing:
            raise SystemExit(
                f"[merge] {d} has no {missing}: it is not a finished extract directory. "
                f"Every part must record its GPU (extract_provenance.json) and its split "
                f"(ptq_split.json), which are what make two jobs one grid (METHOD A9).")

    # One split: the ptq_split.json files, and below the features' split_id stamps.
    sids = {d: split_fingerprint(load_ptq_split(os.path.join(d, "ptq_split.json")))
            for d in dirs}
    if len(set(sids.values())) > 1:
        raise SystemExit(f"[merge] the parts were extracted under different splits "
                         f"({sids}); their cells are not comparable")
    feats = [os.path.join(d, "features.npz") for d in dirs]
    payload = merge(feats, floors_last=True)       # refuses different GPUs, scans, stamps
    split_id = next(iter(sids.values()))
    if str(payload["split_id"]) != split_id:
        raise SystemExit(f"[merge] the features carry split_id {payload['split_id']} but "
                         f"the parts' ptq_split.json is {split_id}")
    # Every non-floor model must carry the same configs: a grid in which the teacher has a
    # cell the student lacks (e.g. a part rerun with another CONFIGS) is one no single job
    # could produce, and the endpoint at that config would lose its student (review).
    floors = {str(f) for f in payload.get("floor_models", [])}
    per_model = {}
    for entry in (str(c) for c in payload["cells"]):
        model, config = entry.split("|")[:2]
        if model not in floors:
            per_model.setdefault(model, set()).add(config)
    if len({frozenset(v) for v in per_model.values()}) > 1:
        raise SystemExit("[merge] the parts' models carry different configs ("
                         + "; ".join(f"{m}: {sorted(v)}" for m, v in per_model.items())
                         + "); extract every model of a replicate over the same CONFIGS")
    provs = [_read_json(os.path.join(d, "extract_provenance.json")) for d in dirs]
    gpu = provs[0].get("gpu")

    # The policies: union, refusing a key two parts selected differently.
    models = [str(m) for m in payload["models"]]
    configs = [str(c) for c in payload["configs"]]
    selected, owner, sel_sources = {}, {}, []
    for d in dirs:
        blob = _read_json(os.path.join(d, "ptq_selected.json"))
        sel_sources.append({"dir": d, "provenance": blob.get("provenance")})
        for key, val in blob["selected"].items():
            if key in selected and selected[key]["spec"] != val["spec"]:
                raise SystemExit(
                    f"[merge] {key!r} has different selected policies in {owner[key]} "
                    f"({selected[key]['spec']}) and {d} ({val['spec']}): one model, two "
                    f"quantizers, and no way to tell which its cells were extracted under")
            selected.setdefault(key, val)
            owner.setdefault(key, d)

    def order(key):
        m, _, tag = key.partition("::")
        return (models.index(m) if m in models else len(models),
                configs.index(tag) if tag in configs else len(configs), key)
    selected = {k: selected[k] for k in sorted(selected, key=order)}

    # Every quantized cell must have its policy and its calibration in the merged dir.
    calib_src = {}
    for d in dirs:
        cdir = os.path.join(d, "calibration")
        for f in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
            src = os.path.join(cdir, f)
            if f in calib_src and not _same_file(calib_src[f], src):
                raise SystemExit(f"[merge] calibration/{f} differs between "
                                 f"{os.path.dirname(os.path.dirname(calib_src[f]))} and {d}")
            calib_src.setdefault(f, src)
    for cell in (str(c) for c in payload["cells"]):
        m, cfg, scheme, _ = cell.split("|")
        if scheme == "fp":
            continue
        if f"{m}::{cfg}" not in selected:
            raise SystemExit(f"[merge] cell {cell} has no selected policy in any part")
        if f"{m}.npz" not in calib_src:
            raise SystemExit(f"[merge] cell {cell} has no calibration/{m}.npz in any part")

    os.makedirs(os.path.join(out, "calibration"), exist_ok=True)
    for f, src in calib_src.items():
        dst = os.path.join(out, "calibration", f)
        if os.path.exists(dst):
            if not _same_file(src, dst):
                raise SystemExit(f"[merge] {dst} exists and differs from {src}; move it "
                                 f"aside")
            continue
        shutil.copyfile(src, dst)
    split_dst = os.path.join(out, "ptq_split.json")
    if not (os.path.exists(split_dst) and _same_file(os.path.join(dirs[0], "ptq_split.json"),
                                                     split_dst)):
        shutil.copyfile(os.path.join(dirs[0], "ptq_split.json"), split_dst)

    config = {"parts": dirs, "out": out}
    with open(os.path.join(out, "ptq_selected.json"), "w") as fh:
        json.dump({"provenance": provenance(config=config), "merged_from": sel_sources,
                   "selected": selected}, fh, indent=2)
    with open(os.path.join(out, "extract_provenance.json"), "w") as fh:
        json.dump({"gpu": gpu,
                   "merged_from": [{"dir": d, "provenance": p} for d, p in zip(dirs, provs)],
                   "merge": provenance(config=config)}, fh, indent=2)

    cells = [tuple(str(c).split("|")) for c in payload["cells"]]
    write_agreement(payload, cells, [str(f) for f in payload["floor_models"]], out,
                    tag="merge")

    tmp = out_npz + ".partial"
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **payload)
    os.replace(tmp, out_npz)
    print(f"[merge] {len(cells)} cells over {len(payload['names'])} "
          f"{payload['feature_set']} scans, models {models}, GPU {gpu or 'CPU'} -> {out}")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--into", required=True,
                    help="the base features.npz, or the base extract directory")
    ap.add_argument("--add", action="append", required=True,
                    help="features.npz (or extract directory) to fold in; repeatable")
    ap.add_argument("--out", required=True,
                    help="the merged features.npz, or the merged grid directory")
    ap.add_argument("--overwrite", action="store_true",
                    help="let a later file replace a cell the base already holds (files "
                         "only; a directory merge refuses duplicate cells)")
    args = ap.parse_args(argv)

    inputs = [args.into] + args.add
    if any(os.path.isdir(p) for p in inputs):
        if not all(os.path.isdir(p) for p in inputs):
            ap.error("give --into and every --add as extract directories, or all as files")
        if args.overwrite:
            ap.error("--overwrite is for files; a directory merge refuses duplicate cells")
        merge_grid(inputs, args.out)
        return

    payload = merge(inputs, args.overwrite)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **payload)
    n_cells = len(payload["cells"])
    print(f"[merge] {n_cells} cells over {len(payload['names'])} scans, models "
          f"{list(payload['models'])} -> {args.out} "
          f"({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

"""Export privbn_lowbit features as one stamped features.npz that rsqr_eval stages read.

`privbn_lowbit extract` writes one file per model, `<eval>/features/<model>.npz`
(`names`, `X_<cell>`; official val then official test) with a `.json` sidecar. The
rsqr_eval stages read one file holding every model, indexed by `cells`
(`model|config|scheme|key`) and stamped with `feature_set` and `split_id`
(`_analysis.open_features`). This writes that file. Nothing is recomputed: the rows are
copied out of the inputs.

    python addons/privbn_lowbit/export_features.py \
        --model teacher=runs/privbn_lowbit/eval_qw_obs_ranges/features/teacher.npz \
        --model sampled=runs/privbn_lowbit/eval_qw_obs_ranges/features/student.npz \
        --model noupdate=runs/privbn_lowbit_teacher_noupdate/eval_qw_obs_ranges/features/student.npz \
        --scans runs/privbn_lowbit/scans.json --rows test \
        --out runs/privbn_lowbit/marginals/features.npz

`--model NAME=PATH` names each model in the output. Several runs call their model
`student`, so the name is given here, not read from the file.

**Rows.** `test` (the official test split, the rows probes are scored on) is stamped
`feature_set=holdout`, which is what the analysis stages require. `val` (the probe fit
rows) is stamped `val`, which is what `_analysis.load_val_features` requires.

**Split.** `split_id` = 12 hex of sha256 over the sorted train / val / test lists of
`scans.json`. Every input's `names` must equal that file's val + test, element for element,
so rows correspond across models by construction, not by trust.

**Scheme.** Each quantized cell is labelled by how its activation ranges were set, read
from the sidecar: `obs_ranges` (the checkpoint's frozen training observers) or
`calib_select` (calibrated histograms, clip chosen on the selection scans). FP cells carry
`fp`.

**Labels.** With `--conditions <conditions.json>`, `labels` / `label_names` hold exactly
that file's admitted conditions, in its order, read with `rsqr_eval.labels.load` (-1 = not
determinable, masked downstream) -- the same source privbn_lowbit's probe reads. Because
`label_names` is the admitted list, a probe stage seeding folds by `seed + 1000 * index in
label_names` with `--seed 20261118` builds the same folds as privbn_lowbit's probe. Without
`--conditions` the file carries no labels and serves only the label-free stages.

A `<out>.json` provenance sidecar records every input with its sha256 and its own sidecar.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROWS = {"test": "holdout", "val": "val"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def split_id(lists):
    """12 hex over the sorted train / val / test name lists, keyed by list."""
    h = hashlib.sha256()
    for key in ("train", "val", "test"):
        h.update(key.encode() + b"\0")
        for n in sorted(str(x) for x in lists[key]):
            h.update(n.encode() + b"\0")
        h.update(b"\x01")
    return h.hexdigest()[:12]


def scheme_of(side):
    """How the sidecar says the quantized cells' activation ranges were set."""
    ranges = str(side.get("activation_ranges") or "")
    if ranges.startswith("observers"):
        return "obs_ranges"
    if side.get("calibration"):
        return "calib_select"
    raise SystemExit(f"[export] cannot tell how activation ranges were set: "
                     f"activation_ranges={ranges!r}, calibration={side.get('calibration')!r}")


def parse_models(specs):
    out = {}
    for s in specs:
        name, sep, path = s.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"[export] --model {s!r}: expected NAME=PATH")
        if "|" in name or "__" in name:
            raise SystemExit(f"[export] model name {name!r} may not contain '|' or '__'")
        if name in out:
            raise SystemExit(f"[export] model name {name!r} given twice")
        out[name] = Path(path)
    return out


def export(models, scans, rows, conditions=None, label_loader=None):
    """The payload and its provenance. `models`: {name: npz path}; `conditions`: a
    conditions.json whose admitted list becomes the label columns (None = no labels).
    `label_loader(names) -> (Y, all condition names)` defaults to rsqr_eval.labels.load."""
    lists = json.load(open(scans))
    want = list(lists["val"]) + list(lists["test"])
    nv = len(lists["val"])
    sl = slice(nv, None) if rows == "test" else slice(0, nv)

    payload, cells, prov = {}, [], {}
    base_weights = None
    for name, path in models.items():
        side_path = path.with_suffix(".json")
        side = json.load(open(side_path))
        z = np.load(path, allow_pickle=False)
        if list(z["names"]) != want:
            raise SystemExit(f"[export] {path}: names differ from {scans} val + test, so its "
                             f"rows do not correspond to the other models' rows")
        if (side.get("n_val"), side.get("n_test")) != (nv, len(lists["test"])):
            raise SystemExit(f"[export] {side_path}: n_val/n_test disagree with {scans}")
        # The base weights every model starts from: the published checkpoint of one backbone.
        # Two different ones mean the files are not from the same comparison.
        if base_weights is None:
            base_weights = side.get("weights_sha256")
        elif side.get("weights_sha256") != base_weights:
            raise SystemExit(f"[export] {path}: base weights differ from the first model's")
        scheme = scheme_of(side)
        for cfg in side["cells"]:
            if f"X_{cfg}" not in z.files:
                raise SystemExit(f"[export] {path}: sidecar lists {cfg!r} but X_{cfg} is absent")
            s = "fp" if cfg == "fp" else scheme
            key = f"feat_{name}__{cfg}" + ("" if cfg == "fp" else f"__{s}")
            payload[key] = np.ascontiguousarray(z[f"X_{cfg}"][sl])
            cells.append(f"{name}|{cfg}|{s}|{key}")
        prov[name] = {"npz": str(path), "npz_sha256": sha256(path),
                      "sidecar": str(side_path), "sidecar_content": side, "scheme": scheme}

    parts = [c.split("|") for c in cells]
    payload.update(
        names=np.array(want[sl]),
        cells=np.array(cells),
        models=np.array(list(dict.fromkeys(p[0] for p in parts))),
        configs=np.array(list(dict.fromkeys(p[1] for p in parts))),
        schemes=np.array(list(dict.fromkeys(p[2] for p in parts if p[2] != "fp"))),
        feature_set=np.array(ROWS[rows]),
        split_id=np.array(split_id(lists)),
    )
    meta = {"rows": rows, "feature_set": ROWS[rows], "split_id": str(payload["split_id"]),
            "n_rows": int(len(payload["names"])), "scans": str(scans),
            "scans_sha256": sha256(scans), "cells": cells, "models": prov}

    if conditions is not None:
        if label_loader is None:
            from rsqr_eval.labels import load as label_loader
        admitted = list(json.load(open(conditions))["admitted"])
        Y, conds = label_loader([str(n) for n in payload["names"]])
        absent = [c for c in admitted if c not in conds]
        if absent:
            raise SystemExit(f"[export] conditions absent from the label table: {absent}")
        payload["labels"] = np.asarray(Y, dtype=np.float32)[:, [conds.index(c) for c in admitted]]
        payload["label_names"] = np.array(admitted)
        meta.update(conditions=str(conditions), conditions_sha256=sha256(conditions),
                    label_names=admitted)
    return payload, meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH",
                   help="a privbn_lowbit features/<model>.npz, named NAME in the output")
    p.add_argument("--scans", required=True, type=Path, help="the run's scans.json")
    p.add_argument("--rows", choices=sorted(ROWS), default="test")
    p.add_argument("--conditions", type=Path, default=None,
                   help="the run's conditions.json: its admitted list becomes the labels")
    p.add_argument("--out", required=True, type=Path, help="features.npz to write")
    args = p.parse_args(argv)

    if args.out.exists():
        sys.exit(f"[export] {args.out} exists; move it aside to re-export")
    payload, meta = export(parse_models(args.model), args.scans, args.rows, args.conditions)
    os.makedirs(args.out.parent, exist_ok=True)
    np.savez(args.out, **payload)
    json.dump(meta, open(args.out.with_suffix(".json"), "w"), indent=1)
    print(f"[export] {meta['n_rows']} {args.rows} rows, split {meta['split_id']}, "
          f"{len(meta['cells'])} cells -> {args.out}")


if __name__ == "__main__":
    main()

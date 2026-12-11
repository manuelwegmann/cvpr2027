"""Build the list of CT-RATE volumes to download: one soft-tissue reconstruction per patient.

Reads only CT-RATE's metadata tables and the repository's file listing, both at the pinned
revision; downloads no image. Writes `manifest.csv` (one row per volume to download, with
its size and LFS sha256) and `aux_files.txt` (the small label/metadata/report files).

Rules, in order (agreed 2026-12-03):
1. CT-RATE v2 only (`dataset/train_fixed`, `dataset/valid_fixed`), already in HU.
2. Drop the brain scans CT-RATE lists in `no_chest_{train,valid}.txt`.
3. Drop non-axial volumes (slice normal from ImageOrientationPatient with |z| <= 0.9).
4. Keep soft-tissue reconstructions only (SOFT below, by manufacturer and kernel). Lung/sharp
   and unclear kernels are dropped, and so are studies with no soft-tissue reconstruction.
5. Per study: the soft-tissue reconstruction with the lowest index (`_1` before `_2` ...).
6. Per patient: the first study (`_a` before `_b` ...) that has one.
7. valid: every patient left. train: 5,000 patients drawn from those left, sorted by numeric
   patient id, with numpy default_rng(SEED).

Run on the login node (needs internet and an HF token with CT-RATE access):
    .venv/bin/python -I scripts/ctrate/build_manifest.py --out-dir scripts/ctrate
"""

import argparse
import ast
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "ibrahimhamamci/CT-RATE"
REVISION = "7d13bc33e987314ed0fbf285ae324fbcab6c99b3"
SEED = 20261203
N_TRAIN_PATIENTS = 5000

# (Manufacturer as in the metadata, first ConvolutionKernel entry)
SOFT = {
    ("Philips", "A"), ("Philips", "B"),
    ("Siemens Healthineers", "Br36f"), ("Siemens Healthineers", "Br40f"),
    ("SIEMENS", "Br36d"), ("SIEMENS", "B31s"), ("SIEMENS", "Br32f"), ("SIEMENS", "Br32d"),
    ("SIEMENS", "Qr40d"),
    ("PNMS", "SA"),
}

AUX_FILES = [
    "README.md",
    "dataset/README.md",
    "dataset/data_correction_note.md",
    "dataset/metadata/Metadata_Attributes.xlsx",
    "dataset/metadata/no_chest_train.txt",
    "dataset/metadata/no_chest_valid.txt",
    "dataset/metadata/train_metadata.csv",
    "dataset/metadata/validation_metadata.csv",
    "dataset/multi_abnormality_labels/train_predicted_labels.csv",
    "dataset/multi_abnormality_labels/valid_predicted_labels.csv",
    "dataset/radiology_text_reports/train_reports.csv",
    "dataset/radiology_text_reports/validation_reports.csv",
]

SPLITS = {"valid": ("validation", "dataset/valid_fixed"), "train": ("train", "dataset/train_fixed")}


def kernel(raw) -> str:
    """'B' -> 'B'; "['Br40f', '3']" -> 'Br40f'."""
    s = str(raw)
    if s.startswith("["):
        return str(ast.literal_eval(s)[0]).strip()
    return s.strip()


def is_axial(iop: str) -> bool:
    v = np.asarray(ast.literal_eval(iop), dtype=float)
    return abs(np.cross(v[:3], v[3:])[2]) > 0.9


def letter_key(study: str):
    """'valid_12_ab' -> (2, 'ab'): order studies a, b, ..., z, aa, ..."""
    s = study.rsplit("_", 1)[1]
    return (len(s), s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    tables = {}
    for f in AUX_FILES:
        if f.startswith("dataset/metadata/"):
            tables[f] = hf_hub_download(REPO, f, repo_type="dataset", revision=REVISION)

    rows = []
    for split, (meta_name, folder) in SPLITS.items():
        listing = {}
        for f in api.list_repo_tree(REPO, path_in_repo=folder, repo_type="dataset",
                                    recursive=True, revision=REVISION):
            if type(f).__name__ == "RepoFile" and f.path.endswith(".nii.gz"):
                listing[f.path.rsplit("/", 1)[1]] = (f.path, f.size, f.lfs.sha256 if f.lfs else "")
        meta = pd.read_csv(tables[f"dataset/metadata/{meta_name}_metadata.csv"])
        no_chest = {l.strip().rsplit("/", 1)[-1]
                    for l in Path(tables[f"dataset/metadata/no_chest_{split}.txt"]).read_text().split()
                    if l.strip()}
        assert set(meta.VolumeName) == set(listing), f"{split}: metadata and file listing differ"
        assert no_chest <= set(listing), f"{split}: no_chest names not in listing"
        n0 = len(meta)
        meta = meta[~meta.VolumeName.isin(no_chest)].copy()
        n1 = len(meta)
        meta = meta[meta.ImageOrientationPatient.map(is_axial)].copy()
        n2 = len(meta)
        meta["kernel"] = meta.ConvolutionKernel.map(kernel)
        meta = meta[[(m, k) in SOFT for m, k in zip(meta.Manufacturer, meta.kernel)]].copy()
        n3 = len(meta)
        meta["study"] = meta.VolumeName.str.rsplit("_", n=1).str[0]
        meta["patient"] = meta.study.str.rsplit("_", n=1).str[0]
        meta["recon"] = meta.VolumeName.str.extract(r"_(\d+)\.nii\.gz$")[0].astype(int)
        meta = meta.sort_values("recon").groupby("study", sort=False).head(1)
        meta["skey"] = meta.study.map(letter_key)
        meta = meta.sort_values("skey").groupby("patient", sort=False).head(1)
        meta["pid"] = meta.patient.str.rsplit("_", n=1).str[1].astype(int)
        meta = meta.sort_values("pid")
        n_eligible = len(meta)
        if split == "train":
            pick = np.random.default_rng(SEED).choice(len(meta), N_TRAIN_PATIENTS, replace=False)
            meta = meta.iloc[np.sort(pick)]
        print(f"{split}: {n0} volumes -> {n1} chest -> {n2} axial -> {n3} soft tissue -> "
              f"{n_eligible} patients -> {len(meta)} kept")
        for r in meta.itertuples():
            path, size, sha = listing[r.VolumeName]
            rows.append(dict(split=split, patient=r.patient, study=r.study, volume=r.VolumeName,
                             path=path, bytes=size, sha256=sha, manufacturer=r.Manufacturer,
                             kernel=r.kernel, series_description=r.SeriesDescription))

    out = args.out_dir / "manifest.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out_dir / "aux_files.txt").write_text("\n".join(AUX_FILES) + "\n")
    df = pd.DataFrame(rows)
    print(df.groupby("split").agg(volumes=("volume", "size"), patients=("patient", "nunique"),
                                  GB=("bytes", lambda b: round(b.sum() / 1e9, 1))).to_string())
    print(f"revision {REVISION}; manifest sha256 "
          f"{hashlib.sha256(out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()

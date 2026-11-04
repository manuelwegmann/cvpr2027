"""Check that the input data is complete and readable, before any job is submitted.

    python -m rsqr_eval.check_data                 # everything under data/ (or RSQR_DATA)
    python -m rsqr_eval.check_data --only merlin   # one part

`sha256sum -c data/checksums.sha256` proves the small files are the ones used so far; this
covers what checksums cannot:

  merlin      the four tables are there; the volumes are counted and matched against the
              report and label tables (the scan index of METHOD A2); the labels hold only
              -1 / 0 / 1 (METHOD A6); a sample of volumes opens and has a 3-D header
  stl10       the torchvision binary files
  pillar0     the pinned checkpoint and its model code
  torch_home  the two ImageNet weight files

Exits non-zero if any check fails, so it can gate a job chain.
"""

import argparse
import random
import sys
from pathlib import Path

from rsqr_eval.data import paths

STL10_FILES = ("train_X.bin", "train_y.bin", "test_X.bin", "test_y.bin", "class_names.txt")
PILLAR0_FILES = ("model.safetensors", "config.json", "modeling_clip_mmatlas.py",
                 "config_clip_mmatlas.py", "multimodal_msa.py")
TORCH_FILES = ("resnet18-f37072fd.pth", "vit_b_16-c867db91.pth")
PARTS = ("merlin", "stl10", "pillar0", "torch_home")


def _missing(folder: Path, names) -> list:
    return [str(folder / n) for n in names if not (folder / n).exists()]


def check_merlin(n_open: int, seed: int = 0) -> list:
    problems = _missing(paths.merlin(), ("reports_final.xlsx",
                                         "zero_shot_findings_disease_cls.csv",
                                         "metadata.csv"))
    if not paths.merlin_volumes().is_dir():
        problems.append(f"{paths.merlin_volumes()} is not a directory")
    if problems:
        return problems
    from rsqr_eval import labels
    from rsqr_eval.data import merlin_index
    vols = paths.merlin_volumes()
    n_files = len(list(vols.rglob("*.nii.gz"))) + len(list(vols.rglob("*.nii")))
    idx = merlin_index.build()
    print(f"[check_data] merlin: {n_files} volume files, {len(idx)} in the index "
          f"(a report row and a label row each); {n_files - len(idx)} left out")
    if not len(idx):
        return ["the Merlin index is empty"]
    lab, cond = labels.load(idx.names)                 # refuses values outside {-1,0,1}
    print(f"[check_data] merlin: {len(cond)} label columns, "
          f"{(lab == -1).mean():.1%} of cells masked (-1)")
    import nibabel as nib
    sample = random.Random(seed).sample(idx.samples, min(n_open, len(idx)))
    for (path,) in sample:
        try:
            shape = nib.load(path).shape
            if len(shape) < 3:
                problems.append(f"{path}: shape {shape} is not a volume")
        except Exception as exc:                                       # noqa: BLE001
            problems.append(f"{path}: {exc}")
    print(f"[check_data] merlin: opened {len(sample)} volume headers")
    return problems


def check_stl10() -> list:
    return _missing(paths.stl10() / "stl10_binary", STL10_FILES)


def check_pillar0() -> list:
    return _missing(paths.pillar0_checkpoint(), PILLAR0_FILES)


def check_torch_home() -> list:
    return _missing(paths.torch_home() / "hub" / "checkpoints", TORCH_FILES)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=",".join(PARTS),
                    help=f"comma-separated subset of {PARTS}")
    ap.add_argument("--open", type=int, default=20,
                    help="Merlin volumes whose headers are opened")
    args = ap.parse_args(argv)
    parts = [p.strip() for p in args.only.split(",") if p.strip()]
    unknown = sorted(set(parts) - set(PARTS))
    if unknown:
        sys.exit(f"[check_data] unknown parts {unknown}; choose from {PARTS}")

    print(f"[check_data] data root {paths.root()}")
    checks = {"merlin": lambda: check_merlin(args.open), "stl10": check_stl10,
              "pillar0": check_pillar0, "torch_home": check_torch_home}
    failed = {}
    for part in parts:
        problems = checks[part]()
        print(f"[check_data] {part}: " + ("OK" if not problems else
                                          f"{len(problems)} problem(s)"))
        for p in problems[:20]:
            print(f"    {p}")
        if problems:
            failed[part] = problems
    if failed:
        sys.exit(f"[check_data] FAILED: {', '.join(failed)}")
    print("[check_data] all checks passed")


if __name__ == "__main__":
    main()

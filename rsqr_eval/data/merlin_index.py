"""The Merlin scan index: which volumes exist, under which names (METHOD A2).

Reproduces the rule the archive inherited from CT-CLIP's `CTReportDatasetinfer.
prepare_samples`, so the same files on disk give the same scans under the same names:

  * volumes are found by a recursive search of `merlin_data/` and listed in scan-name order
    (the archive sorted by path; identical while every volume sits in one folder);
  * a scan's name is its file name without `.nii.gz` / `.nii`;
  * a scan is kept iff its name has a row in `reports_final.xlsx` (a non-null id; the
    report text may be empty) AND a row in the label table.

Two differences from the archive, neither of which changes its universe: `.nii` files are
accepted beside `.nii.gz` (Merlin's docs name `.nii`; the archive's copy has only
`.nii.gz`), and a name found twice is refused instead of silently kept twice.

`samples[i][0]` is the volume path, the duck type `pillar0` and `sample_name` read.
"""

from pathlib import Path
from typing import List, Optional, Sequence

from rsqr_eval.data import paths

ID_COLUMNS = ("VolumeName", "study id", "StudyInstanceUID")


def volume_name(name) -> Optional[str]:
    """`AC123.nii.gz` -> `AC123`; None for a blank or missing value."""
    if name is None or (isinstance(name, float) and name != name):
        return None
    name = str(name).strip()
    if not name:
        return None
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


def _ids(df, what: str) -> set:
    col = next((c for c in ID_COLUMNS if c in df.columns), None)
    if col is None:
        raise SystemExit(f"[merlin_index] the {what} table has none of the id columns "
                         f"{ID_COLUMNS}")
    return {n for n in (volume_name(v) for v in df[col]) if n is not None}


class MerlinIndex:
    def __init__(self, samples: Sequence[tuple]):
        self.samples = list(samples)

    def __len__(self):
        return len(self.samples)

    @property
    def names(self) -> List[str]:
        return [volume_name(Path(p).name) for p, in self.samples]


def build(volumes: Path = None, reports: Path = None, labels: Path = None) -> MerlinIndex:
    """The index over `paths` (or the given files)."""
    import pandas as pd
    volumes = Path(volumes or paths.merlin_volumes())
    reports = Path(reports or paths.merlin_reports())
    labels = Path(labels or paths.merlin_labels())
    for p in (volumes, reports, labels):
        if not p.exists():
            raise SystemExit(f"[merlin_index] {p} does not exist (see data/README.md; "
                             f"RSQR_DATA={paths.root()})")
    rep = (pd.read_excel(reports) if reports.suffix in (".xlsx", ".xls")
           else pd.read_csv(reports))
    report_ids, label_ids = _ids(rep, "reports"), _ids(pd.read_csv(labels), "labels")

    files = sorted(list(volumes.rglob("*.nii.gz"))
                   + [p for p in volumes.rglob("*.nii")])
    samples, seen = [], {}
    for f in files:
        name = volume_name(f.name)
        if name in seen:
            raise SystemExit(f"[merlin_index] scan {name!r} found twice: {seen[name]} and "
                             f"{f}")
        seen[name] = f
        if name in report_ids and name in label_ids:
            samples.append((str(f),))
    samples.sort(key=lambda s: volume_name(Path(s[0]).name))
    return MerlinIndex(samples)


SPLIT_COLUMN = "Split"
OFFICIAL_SPLITS = ("train", "val", "test")


def official_split(names: Sequence[str], reports: Path = None) -> dict:
    """`{scan name: "train" | "val" | "test"}` from Merlin's own split column (METHOD A2/A3).

    Read from `reports_final.xlsx` with the same id normalisation the index uses. Refused:
    a scan in `names` with no split value, an id carrying two different values (it would
    sit on both sides of a boundary), and a value other than train/val/test.
    """
    import pandas as pd
    reports = Path(reports or paths.merlin_reports())
    rep = (pd.read_excel(reports) if reports.suffix in (".xlsx", ".xls")
           else pd.read_csv(reports))
    col = next((c for c in ID_COLUMNS if c in rep.columns), None)
    if col is None or SPLIT_COLUMN not in rep.columns:
        raise SystemExit(f"[merlin_index] {reports} needs an id column {ID_COLUMNS} and a "
                         f"{SPLIT_COLUMN!r} column")
    seen = {}
    for raw_id, raw_split in zip(rep[col], rep[SPLIT_COLUMN]):
        name = volume_name(raw_id)
        if name is None:
            continue
        value = str(raw_split).strip().lower()
        if value not in OFFICIAL_SPLITS:
            raise SystemExit(f"[merlin_index] {name!r}: split value {raw_split!r} is not "
                             f"one of {OFFICIAL_SPLITS}")
        if seen.setdefault(name, value) != value:
            raise SystemExit(f"[merlin_index] {name!r} is listed under two splits "
                             f"({seen[name]!r} and {value!r})")
    missing = [n for n in names if n not in seen]
    if missing:
        raise SystemExit(f"[merlin_index] {len(missing)} scans have no {SPLIT_COLUMN!r} "
                         f"value in {reports}, e.g. {missing[:3]}")
    return {n: seen[n] for n in names}

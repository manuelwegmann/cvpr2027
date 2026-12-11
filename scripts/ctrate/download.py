"""Download exactly the CT-RATE files in `manifest.csv` + `aux_files.txt`, then verify them.

Files land at `<dest>/<repository path>` (e.g. `<dest>/dataset/valid_fixed/valid_1/...`),
from the pinned revision in build_manifest.py. Nothing outside the two lists is fetched.
A rerun skips files already complete, so an interrupted download resumes.
Verification checks every volume's size and sha256 against the manifest and writes
`<dest>/verify.csv`; the exit code is non-zero if any file is missing or differs.

Run on the login node:
    .venv/bin/python -I scripts/ctrate/download.py --dest /dcai/projects/iu_0122/data/ctrate
    .venv/bin/python -I scripts/ctrate/download.py --dest ... --verify-only
"""

import argparse
import csv
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manifest import REPO, REVISION  # noqa: E402

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(path: str, dest: Path) -> str:
    hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, local_dir=dest)
    return path


def check(row: dict, dest: Path) -> dict:
    p = dest / row["path"]
    if not p.is_file():
        return dict(path=row["path"], status="missing")
    if p.stat().st_size != int(row["bytes"]):
        return dict(path=row["path"], status=f"size {p.stat().st_size} != {row['bytes']}")
    if sha256(p) != row["sha256"]:
        return dict(path=row["path"], status="sha256 mismatch")
    return dict(path=row["path"], status="ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=HERE / "manifest.csv")
    ap.add_argument("--aux", type=Path, default=HERE / "aux_files.txt")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    os.umask(0o002)  # group iu_0122 can read and write
    args.dest.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader(args.manifest.open()))
    aux = [l.strip() for l in args.aux.read_text().splitlines() if l.strip()]
    print(f"manifest: {len(rows)} volumes, {sum(int(r['bytes']) for r in rows) / 1e9:.1f} GB; "
          f"aux: {len(aux)} files; revision {REVISION}", flush=True)

    if not args.verify_only:
        todo = aux + [r["path"] for r in rows]
        done = 0
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(fetch, p, args.dest) for p in todo]
            for f in as_completed(futs):
                f.result()  # re-raises a failed download
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"downloaded {done}/{len(todo)}", flush=True)

    bad = 0
    with ThreadPoolExecutor(args.workers) as ex, (args.dest / "verify.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "status"])
        w.writeheader()
        for i, f in enumerate(as_completed([ex.submit(check, r, args.dest) for r in rows]), 1):
            res = f.result()
            w.writerow(res)
            bad += res["status"] != "ok"
            if i % 500 == 0 or i == len(rows):
                print(f"verified {i}/{len(rows)}, problems {bad}", flush=True)
    missing_aux = [a for a in aux if not (args.dest / a).is_file()]
    print(f"volumes with problems: {bad}; aux files missing: {missing_aux or 'none'}")
    sys.exit(1 if bad or missing_aux else 0)


if __name__ == "__main__":
    main()

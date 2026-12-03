"""A PTQ split over the tiny backbone's scans: holdout, calib, dev and train partitions."""

from rsqr_eval import splits

# holdout [0, HO), calib [HO, CAL), dev [CAL, DEV), train [DEV, N_SCANS)
HO, CAL, DEV = 150, 190, 230


def tiny_split(tmp_path, tb):
    names = [f"T{i:05d}" for i in range(tb.N_SCANS)]
    split = {"source_split": "synthetic", "seed": 0, "n_dataset": tb.N_SCANS,
             "holdout_names": names[:HO], "calib_names": names[HO:CAL],
             "dev_names": names[CAL:DEV], "train_names": names[DEV:]}
    p = tmp_path / "ptq_split.json"
    splits.write_ptq_split(split, str(p))
    return p, names

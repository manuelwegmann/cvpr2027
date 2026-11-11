"""Stage 0: fit the converged linear head that every finetune starts from.

Two jobs, one pass over a pair of feature files.

**The head.** Finetuning a backbone underneath a randomly-initialised head destroys the
representation in the first few hundred steps: the gradient reaching the backbone early is
mostly the head's own error, not task signal. So the head is converged first, on the frozen
backbone, and `rsqr_eval.finetune` refuses to start without one. One head per
`(model, config)` cell, because the head must match the cell it will be used in -- a head
fit on FP features is the wrong head for a backbone running at W2A4.

**The floor.** The same head, scored once on the holdout, is the number a finetune has to
beat to have done anything. It is *not* the AUROC in `probe_results.csv`: that one is a
probe fit on official val (C by 5x5 cross-validation inside val; METHOD D4, 2026-11-11),
whereas a finetune trains on the train pool and is tested on the holdout. Those are
different estimators over different data, and comparing them directly is the class of unfair comparison this project was
rewritten to remove. So `C` is chosen by cross-validation **within the train pool only**,
the head is fit once on the whole train pool, and the holdout is touched exactly once.

The estimator is `probing.pipeline` -- StandardScaler then L2 logistic regression with
balanced class weights -- so every AUROC in this arm is produced the same way as every
other AUROC in the project.

    python -m rsqr_eval.fit_head --split runs/pillar0_paper/ptq_split.json \
        --fit-features runs/pillar0_ft/stage0_fit/features.npz \
        --holdout-features runs/pillar0_paper/grid_all/features.npz \
        --condition renal_cyst --out runs/pillar0_ft/stage0
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr._provenance import provenance                       # noqa: E402
from rsqr_eval import _slurm, labels as labels_mod, probing    # noqa: E402
from rsqr_eval._analysis import (assert_same_partition,        # noqa: E402
                                 open_features)
from rsqr_eval.splits import load_ptq_split                    # noqa: E402


def load_cells(path, expect):
    """Return `(names, labels, label_names, {cell_key: [N, D]}, blob)` from a features.npz.

    `expect` is asserted against the file's own `feature_set` stamp: this stage is the one
    place that deliberately reads BOTH partitions, so getting them the wrong way round
    would fit the head on the holdout and score it on the training pool.
    """
    blob = open_features(path, expect=expect, allow_pickle=True)
    feats = {k[len("feat_"):]: blob[k] for k in blob.files if k.startswith("feat_")}
    return (list(blob["names"]), blob["labels"], list(blob["label_names"]), feats, blob)


def cell_config(cell: str) -> str:
    """`s_lr3e-5__w2a4__ptq_best` -> `w2a4`; `teacher__fp` -> `fp`."""
    return cell.split("__")[1]


def cell_model(cell: str) -> str:
    return cell.split("__")[0]


def fold_scaler(pipe):
    """Collapse `StandardScaler -> LogisticRegression` into one affine map.

    The runtime head in `finetune.py` is a single `nn.Linear`, so the scaler has to be
    folded rather than carried alongside it -- a second normalisation step kept in sync by
    hand is a standing invitation to apply it twice, or not at all.

        s = coef . (x - mean) / scale + intercept
          = (coef / scale) . x + (intercept - sum(coef * mean / scale))
    """
    scaler, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
    coef = clf.coef_.ravel().astype(np.float64)
    w = coef / scaler.scale_
    b = float(clf.intercept_[0]) - float((coef * scaler.mean_ / scaler.scale_).sum())
    return w.astype(np.float32), np.float32(b)


def choose_C(X, y, folds, repeats, seed):
    """Pick `C` on the *fit* pool only. Nothing about the holdout enters this."""
    fold_sets = probing.folds_for(y, folds, repeats, seed)
    best_C, best_auc = None, -np.inf
    curve = {}
    for C in probing.C_GRID:
        aucs = [probing.auc(y, probing.oof_scores(X, y, C, f)) for f in fold_sets]
        m = float(np.nanmean(aucs))
        curve[C] = m
        if m > best_auc:
            best_C, best_auc = C, m
    return best_C, best_auc, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-features", required=True,
                    help="features.npz extracted with --feature-set fit (train+calib+dev)")
    ap.add_argument("--holdout-features", required=True,
                    help="features.npz over the holdout; runs/pillar0_paper/grid_all "
                         "already holds one for every cell this stage needs")
    ap.add_argument("--split", required=True,
                    help="ptq_split.json. The head is fit on train_names ONLY: calib and "
                         "dev are the finetune's validation set, and a head that has seen "
                         "them inflates every val reading the finetune selects on")
    ap.add_argument("--condition", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="",
                    help="comma-separated cell keys to fit (default: every cell present "
                         "in BOTH feature files)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    _slurm.add_argument(ap)
    args = ap.parse_args()
    if _slurm.handle(args, "fit_head"):
        return

    os.makedirs(args.out, exist_ok=True)

    fit_names, fit_labels, fit_conds, fit_feats, fit_blob = load_cells(
        args.fit_features, expect="fit")
    ho_names, ho_labels, ho_conds, ho_feats, ho_blob = load_cells(
        args.holdout_features, expect="holdout")

    # The scan-overlap check below catches two files from the same split. It cannot catch
    # two files from DIFFERENT splits, whose scans legitimately do not overlap — that pairs
    # a head fit on replicate 2's train pool against replicate 3's holdout, and every
    # number downstream is then measured across a partition boundary.
    # split_id only: the two files are different partitions OF the same split by design,
    # so their feature_set stamps must differ and are checked individually above.
    assert_same_partition([(args.fit_features, fit_blob),
                           (args.holdout_features, ho_blob)], keys=("split_id",))
    head_split_id = str(ho_blob["split_id"])        # required by open_features (METHOD H)

    # The two files are extracted by separate jobs; a condition-column reorder between them
    # would silently pair one finding's labels against another's.
    if fit_conds != ho_conds:
        sys.exit("condition columns differ between the two feature files")
    if args.condition not in fit_conds:
        sys.exit(f"no condition {args.condition!r}; have {len(fit_conds)} columns")
    ci = fit_conds.index(args.condition)

    overlap = set(fit_names) & set(ho_names)
    if overlap:
        sys.exit(f"LEAKAGE: {len(overlap)} scans appear in both feature files, "
                 f"e.g. {sorted(overlap)[:3]}. The fit file must be --feature-set fit.")

    cells = ([c.strip() for c in args.cells.split(",") if c.strip()]
             or sorted(set(fit_feats) & set(ho_feats)))
    missing = [c for c in cells if c not in fit_feats or c not in ho_feats]
    if missing:
        sys.exit(f"cells absent from one of the feature files: {missing}")

    # Restrict the fit rows to train_names. The `fit` feature set is train + calib + dev,
    # and calib + dev are exactly the finetune's validation scans. The first Pillar-0 run
    # (job 4847) fit on all 1028 labelled rows = 835 train + 193 val, which read val AUROC
    # 0.93 against a holdout 0.81 and biased early stopping toward the earliest checkpoint.
    # The feature files' split_id must be the --split the train names come from.
    split = load_ptq_split(args.split)
    if head_split_id != str(split["split_id"]):
        sys.exit(f"[fit_head] the feature files are split {head_split_id} but --split "
                 f"{args.split} is {split['split_id']}: the train names would come from "
                 f"another partition")
    train_names = set(split["train_names"])
    in_train = np.array([n in train_names for n in fit_names])
    if not in_train.any():
        sys.exit("no fit-feature rows are in the split's train_names; wrong --split?")
    leaked = set(ho_names) & train_names
    if leaked:
        sys.exit(f"LEAKAGE: {len(leaked)} holdout scans are in the split's train_names")

    y_fit_all = np.where(in_train, fit_labels[:, ci], labels_mod.MISSING)
    y_ho_all = ho_labels[:, ci]
    m_fit = y_fit_all != labels_mod.MISSING
    m_ho = y_ho_all != labels_mod.MISSING
    y_fit = y_fit_all[m_fit].astype(int)
    y_ho = y_ho_all[m_ho].astype(int)

    print(f"[fit_head] {int(in_train.sum())}/{len(fit_names)} fit-feature rows are "
          f"train_names; calib/dev rows excluded")
    print(f"[fit_head] {args.condition}: fit {m_fit.sum()} scans "
          f"({(y_fit == 1).sum()}+/{(y_fit == 0).sum()}-)  "
          f"holdout {m_ho.sum()} scans ({(y_ho == 1).sum()}+/{(y_ho == 0).sum()}-)")
    print(f"[fit_head] {len(cells)} cells\n")

    rows = []
    for cell in cells:
        X_fit = fit_feats[cell][m_fit].astype(np.float64)
        X_ho = ho_feats[cell][m_ho].astype(np.float64)

        C, cv_auc, curve = choose_C(X_fit, y_fit, args.folds, args.repeats, args.seed)
        pipe = probing.pipeline(C).fit(X_fit, y_fit)
        ho_auc = probing.auc(y_ho, pipe.decision_function(X_ho))

        w, b = fold_scaler(pipe)
        # Assert the fold before it is ever used as a warm start: a sign or scale error
        # here looks exactly like "the finetune started badly" twenty hours later.
        folded = X_ho @ w.astype(np.float64) + float(b)
        gap = float(np.abs(folded - pipe.decision_function(X_ho)).max())
        if gap > 1e-3:
            sys.exit(f"scaler fold is wrong for {cell}: max |diff| = {gap:.3e}")

        model, config = cell_model(cell), cell_config(cell)
        # split_id travels with the head so `finetune` can refuse a head fit on a
        # different partition than the one it is about to train and score against.
        np.savez(os.path.join(args.out, f"head_{model}_{config}.npz"),
                 w=w, b=b, C=np.float64(C), cell=np.array(cell),
                 condition=np.array(args.condition), feat_dim=np.int64(len(w)),
                 split_id=np.array(head_split_id))
        with open(os.path.join(args.out, f"floor_{model}_{config}.txt"), "w") as fh:
            fh.write(f"{ho_auc:.6f}\n")

        rows.append({"cell": cell, "model": model, "config": config, "C": C,
                     "auc_cv_fit": cv_auc, "auc_holdout": ho_auc,
                     "n_fit": int(m_fit.sum()), "n_holdout": int(m_ho.sum()),
                     "fold_max_abs_err": gap})
        print(f"[fit_head] {model:10s} {config:6s}  C={C:<8g} "
              f"cv(fit)={cv_auc:.4f}  HOLDOUT={ho_auc:.4f}")

    import pandas as pd
    df = pd.DataFrame(rows)
    csv = os.path.join(args.out, "heads.csv")
    df.to_csv(csv, index=False)
    with open(os.path.join(args.out, "fit_head_provenance.json"), "w") as fh:
        json.dump(provenance(config=vars(args)), fh, indent=2)
    print(f"\n[fit_head] wrote {csv} and {len(rows)} head_*.npz / floor_*.txt")
    print("[fit_head] pass --head-init and --floor from these into rsqr_eval.finetune")


if __name__ == "__main__":
    main()

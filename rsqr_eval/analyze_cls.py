"""Stage 3 for balanced image-classification datasets: linear probes, top-1 accuracy.

`analyze.py` is built for the CT tables -- rare, imbalanced, partly-unlabelled findings
scored one at a time by AUROC, with a count rule and a signal filter deciding which are
worth probing at all. STL-10 and CIFAR-10 are the opposite: ten mutually exclusive classes,
exactly balanced, fully labelled, and reported in the literature as top-1 accuracy. Forcing
them through the per-condition AUROC machinery would answer a question nobody asked, so
this is a separate stage rather than a branch.

**The primary endpoint is the convex multinomial logistic**, and qit's gradient-trained
head runs alongside it for comparability. That ordering is the opposite of what it looks
like it should be, and it is based on measurement rather than principle. qit's protocol
carries no weight decay -- its only regulariser is early stopping -- and against a tuned-L2
logistic on the same splits it loses 0.013 at D=64 but 0.084 at D=512 and 0.116 once the
features are noisy. Our features are D=512 (ResNet18) and D=768 (ViT), so the shortfall
lands squarely in our regime. The decisive part is that it is not a constant offset: in the
noisy high-dimensional case early stopping fired after 4 seconds instead of 48, because
validation loss never improved. The stopping epoch depends on how well-conditioned the
features are, quantized features are less well-conditioned than FP ones, and the endpoint is
a difference between exactly those cells -- so the shortfall varies with the thing being
measured instead of cancelling.

**qit's protocol is reproduced exactly**, because comparing against qit's published
numbers is the entire point of re-running STL-10: `nn.Linear` + Adam(1e-3) + cosine anneal
over 500 epochs, early stopping on a held-out validation loss (patience 30, tol 1e-5),
best-validation weights restored before scoring, averaged over seeds. qit used 3 seeds; the
default here is 10, which costs nothing once features exist and turns the seed spread into a
reportable error bar instead of a footnote.

**Where the probe's training data comes from matters more than the probe class.** It is
drawn entirely from the evaluation holdout, never from the RSQR-train images: the student
was fitted to reproduce teacher features on exactly those, so its features there are fitted
rather than representative and would bias the comparison in its own favour.

    outer 5-fold CV over the holdout      -> every sample gets an out-of-fold prediction
      15% of each outer-train split       -> early-stopping validation
      train head, restore best, predict   -> pool -> top-1 over the whole holdout
    repeat over `--seeds` seeds           -> mean +- sd

Folds are built once from the labels and reused for every (model, config) cell, so
teacher-vs-student at a given config is paired on identical splits. The seed drives both the
head initialisation and the validation carve, and is likewise shared across cells.

`--hidden N` swaps the linear head for a one-hidden-layer MLP. That answers a *different*
question -- whether the information survives, rather than whether linear structure does --
and a nonlinear probe can mask exactly the degradation this experiment is measuring, so it
is off by default and should be reported as a labelled secondary if used at all.

    python -m rsqr_eval.analyze_cls --features runs/.../features.npz \\
        --out runs/.../report --submit
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rsqr_eval import _slurm, probing
from rsqr_eval._analysis import open_features                 # noqa: E402


def _head(d_in: int, n_classes: int, hidden: int) -> nn.Module:
    if hidden <= 0:
        return nn.Linear(d_in, n_classes)
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def _fit_predict(Xtr, ytr, Xva, yva, Xte, n_classes, seed, args, device):
    """qit's probe: Adam + cosine, early stop on validation loss, restore best weights."""
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp(min=1e-8)
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    Xtr, ytr, Xva, yva, Xte = (t.to(device) for t in (Xtr, ytr, Xva, yva, Xte))

    torch.manual_seed(seed)
    head = _head(Xtr.shape[1], n_classes, args.hidden).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=0)

    g = torch.Generator(device="cpu").manual_seed(seed)
    best, no_improve = float("inf"), 0
    best_state = {k: v.clone() for k, v in head.state_dict().items()}
    n = len(Xtr)
    for _ in range(args.epochs):
        head.train()
        for i in torch.randperm(n, generator=g).split(args.batch_size):
            opt.zero_grad()
            F.cross_entropy(head(Xtr[i]), ytr[i]).backward()
            opt.step()
        sch.step()
        head.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(head(Xva), yva))
        if best - vl > args.tol:
            best, no_improve = vl, 0
            best_state = {k: v.clone() for k, v in head.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        return head(Xte).argmax(1).cpu().numpy()


def _cell_accuracy(X, y, folds, n_classes, args, device):
    """Mean +- sd top-1 over seeds, pooling out-of-fold predictions within each seed."""
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    accs = []
    for seed in range(args.seeds):
        pred = np.zeros(len(y), dtype=int)
        for tr, te in folds:
            # Validation carve for early stopping, stratified and seed-dependent, taken
            # from the outer-TRAIN split only so the outer test fold stays untouched.
            rng = np.random.default_rng(1000 * seed + len(tr))
            va = np.concatenate([rng.permutation(tr[y[tr] == c])[:max(1, int(
                round(args.val_frac * (y[tr] == c).sum())))] for c in range(n_classes)])
            sub = np.setdiff1d(tr, va, assume_unique=False)
            pred[te] = _fit_predict(Xt[sub], yt[sub], Xt[va], yt[va], Xt[te],
                                    n_classes, seed, args, device)
        accs.append(float((pred == y).mean()))
    return float(np.mean(accs)), (float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=10, help="qit used 3")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--hidden", type=int, default=0,
                    help="0 = linear (qit's protocol). >0 makes it an MLP, which answers a "
                         "different question and can mask linear-structure damage.")
    ap.add_argument("--no-logreg", action="store_true",
                    help="skip the convex arm — this is the PRIMARY endpoint, so only do "
                         "this for a quick look")
    ap.add_argument("--seed", type=int, default=0, help="seed for the shared outer folds")
    ap.add_argument("--inner-folds", type=int, default=3, help="for the logreg arm")
    _slurm.add_argument(ap)
    args = ap.parse_args()
    if _slurm.handle(args, "analyze_cls"):
        return

    os.makedirs(args.out, exist_ok=True)
    blob = open_features(args.features, allow_pickle=True)
    lab = blob["labels"]
    if not (lab.sum(1) == 1).all():
        raise SystemExit("[analyze_cls] labels are not one-hot; this stage is for mutually "
                         "exclusive classes. Use analyze.py instead.")
    y = lab.argmax(1).astype(int)
    classes = [str(c) for c in blob["label_names"]]
    n_classes = len(classes)
    cells = sorted(k for k in blob.files if k.startswith("feat_"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[analyze_cls] {len(y)} samples, {n_classes} classes, {len(cells)} cells, "
          f"device={device.type}")
    print(f"[analyze_cls] class balance: {np.bincount(y).tolist()}")
    print(f"[analyze_cls] head={'linear' if args.hidden <= 0 else f'MLP({args.hidden})'} "
          f"seeds={args.seeds} folds={args.folds} val_frac={args.val_frac}")

    # One fold set, built from the labels and shared by every cell and every seed, so
    # teacher-vs-student at a given config is paired on identical splits.
    folds = probing.folds_for(y, args.folds, 1, args.seed)[0]

    rows = []
    for key in cells:
        X = blob[key]
        acc, sd = _cell_accuracy(X, y, folds, n_classes, args, device)
        row = {"cell": key, "acc": acc, "acc_sd": sd}
        if not args.no_logreg:
            lg, lgsd = probing.nested_accuracy(
                X.astype(np.float64), y, [folds], args.inner_folds, args.seed)
            row["acc_logreg"] = lg
            row["acc_logreg_sd"] = lgsd
        body = key[len("feat_"):].split("__")
        row["model"], row["config"] = body[0], body[1]
        row["scheme"] = body[2] if len(body) > 2 else "fp"
        rows.append(row)
        print(f"[analyze_cls] {row['model']:>12s} {row['config']:>6s}  "
              f"head {acc:.4f}±{sd:.4f}"
              + (f"   logreg {row['acc_logreg']:.4f}" if not args.no_logreg else ""))

    import pandas as pd
    df = pd.DataFrame(rows)

    order = [c for c in ["fp", "w8a8", "w6a6", "w4a6", "w4a4", "w4a2", "w2a4", "w2a2"]
             if c in set(df.config)]
    piv = df.pivot_table(index="model", columns="config", values="acc")[order]
    if not args.no_logreg:
        pl = df.pivot_table(index="model", columns="config", values="acc_logreg")[order]
        print("\n=== PRIMARY: top-1 accuracy, convex multinomial logistic (nested C) ===")
        print(pl.to_string(float_format="%.4f"))
    print("\n=== SECONDARY (qit protocol: linear head, Adam, early stop, "
          f"{args.seeds} seeds) — for comparability with qit's published numbers ===")
    print(piv.to_string(float_format="%.4f"))

    if "fp" in piv.columns:
        dd = pd.DataFrame(piv["fp"].values[:, None] - piv.values,
                          index=piv.index, columns=piv.columns)
        print("\n=== drop from each model's own FP (positive = worse quantized) ===")
        print(dd.to_string(float_format="%.4f"))
        if args.teacher in piv.index:
            print(f"\n=== difference-in-differences vs {args.teacher} "
                  f"(positive = student degrades less) ===")
            for m in piv.index:
                if m == args.teacher:
                    continue
                did = dd.loc[args.teacher] - dd.loc[m]
                print(f"  {m:>16s}: " + "  ".join(f"{c}={did[c]:+.4f}"
                                                  for c in order if c != "fp"))
    if not args.no_logreg:
        ddl = pd.DataFrame(pl["fp"].values[:, None] - pl.values,
                           index=pl.index, columns=pl.columns)
        print("\n=== PRIMARY drop from own FP, and DiD ===")
        print(ddl.to_string(float_format="%.4f"))
        if args.teacher in pl.index:
            for m in pl.index:
                if m == args.teacher:
                    continue
                d = ddl.loc[args.teacher] - ddl.loc[m]
                print(f"  DiD {m:>14s}: " + "  ".join(f"{c}={d[c]:+.4f}"
                                                      for c in order if c != "fp"))
        gap = (df.acc - df.acc_logreg)
        print(f"\n[analyze_cls] head minus logreg: mean {gap.mean():+.4f} "
              f"min {gap.min():+.4f} — expected negative; a gap that VARIES across cells "
              f"is why the head is not the primary endpoint")

    # Both drop tables were pure derivations of this frame -- acc[fp] - acc[config], and
    # the same on acc_logreg -- so they are columns here rather than two more files. NaN
    # only where a model has no fp cell to subtract.
    def _drop(col):
        fp = df[df.config == "fp"].set_index("model")[col]
        return df.model.map(fp) - df[col]

    df["drop_from_own_fp"] = _drop("acc")
    if not args.no_logreg:
        df["drop_from_own_fp_logreg"] = _drop("acc_logreg")
    df.to_csv(os.path.join(args.out, "accuracy.csv"), index=False)

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"classes": classes, "n": int(len(y)), "config": vars(args),
                   "rows": rows}, fh, indent=2, default=str)
    print(f"\n[analyze_cls] wrote {args.out}/(accuracy.csv, summary.json)")


if __name__ == "__main__":
    main()

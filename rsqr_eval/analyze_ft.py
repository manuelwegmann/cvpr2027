"""Pair the finetune arms and put an interval on the difference.

The endpoint: holdout AUROC at the target bit-width, **student-init minus teacher-init**,
on the scans labelled for the condition. Everything else on the table is context for it.

The interval is a paired stratified scan bootstrap: the same resample indices score both
arms, which is what makes an interval on a paired difference correct rather than
conservative (`stats.bootstrap_indices`). It is an interval over *scans*, not over training
runs -- one seed per arm -- and the summary says so rather than letting the CI imply more
than it covers.

**This arm is exploratory and is not in PROTOCOL.md.** The label is printed with the
results, not left to whoever quotes them.

    python -m rsqr_eval.analyze_ft --runs runs/pillar0_ft/qat_w2a4_* \
        --reference teacher --out runs/pillar0_ft/report
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr._provenance import provenance                     # noqa: E402
from rsqr_eval import _slurm, probing, stats                 # noqa: E402

N_BOOT = 10000


def load_run(d):
    """Read one finetune run directory."""
    blob = np.load(os.path.join(d, "holdout_scores.npz"), allow_pickle=True)
    meta = {}
    rj = os.path.join(d, "results.json")
    if os.path.exists(rj):
        meta = json.load(open(rj))
    init = str(blob["init"])
    # Arms are named by which checkpoint they started from, which is the only thing that
    # differs between them; derive it from the path rather than asking for a label.
    arm = "teacher" if "T_star" in init else os.path.basename(os.path.dirname(init)) or init
    return {
        "dir": d, "arm": arm, "init": init,
        "config": str(blob["config"]), "condition": str(blob["condition"]),
        "names": list(blob["names"]), "y": blob["y"].astype(int),
        "s_quant": blob["logits_quant"], "s_fp": blob["logits_fp"],
        "auc_quant": float(blob["auc_quant"]), "auc_fp": float(blob["auc_fp"]),
        # The frozen head scored IN the run, on the run's own GPU and quantizer, is the
        # baseline. Stage 0's number is kept only as the reproduction reference; runs from
        # before that measurement existed fall back to it.
        "floor": (float(blob["auc_frozen"]) if "auc_frozen" in blob.files
                  else float(blob["floor"])),
        "stage0_floor": float(blob["floor"]),
        "stop_reason": meta.get("stop_reason"), "best_step": meta.get("best_step"),
        # How much training this arm actually received. Early stopping sets it per arm, so
        # on a two-arm comparison it is a variable like any other and has to be reported.
        "last_step": max((r["step"] for r in meta.get("trace", [])
                          if r.get("phase") == 2), default=0),
        "steps_per_epoch": meta.get("steps_per_epoch"),
        "eval_every_steps": meta.get("eval_every_steps"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="finetune output directories (globs are expanded)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="teacher",
                    help="arm the difference is taken against")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=7)
    _slurm.add_argument(ap)
    args = ap.parse_args()
    if _slurm.handle(args, "analyze_ft"):
        return

    dirs = sorted({d for pat in args.runs for d in glob.glob(pat) if os.path.isdir(d)})
    if not dirs:
        sys.exit(f"no run directories matched {args.runs}")
    runs = [load_run(d) for d in dirs]
    os.makedirs(args.out, exist_ok=True)

    conds = {r["condition"] for r in runs}
    if len(conds) > 1:
        sys.exit(f"runs span several conditions {conds}; analyze one at a time")
    condition = conds.pop()

    # ── per-run table ─────────────────────────────────────────────────────
    rows = [{"arm": r["arm"], "config": r["config"], "auc": r["auc_quant"],
             "auc_fp_eval": r["auc_fp"], "frozen_head_floor": r["floor"],
             "stage0_floor": r["stage0_floor"],
             "gain_over_floor": r["auc_quant"] - r["floor"],
             "stop_reason": r["stop_reason"], "best_step": r["best_step"],
             "last_step": r["last_step"],
             "n": len(r["y"]), "dir": r["dir"]} for r in runs]
    df = pd.DataFrame(rows).sort_values(["config", "arm"])
    df.to_csv(os.path.join(args.out, "finetune_runs.csv"), index=False)

    print(f"\n=== {condition} — finetuned holdout AUROC (EXPLORATORY, not in "
          f"PROTOCOL.md) ===")
    print(df.drop(columns=["dir"]).to_string(index=False, float_format="%.4f"))

    # ── paired difference against the reference arm, per config ───────────
    out = []
    for config in sorted({r["config"] for r in runs}):
        cells = [r for r in runs if r["config"] == config]
        # Two runs of the same arm at the same config is not a comparison, it is a name
        # collision -- most likely the same command pointed at two output dirs. Which one
        # got used would be silent, so refuse.
        seen = {}
        for r in cells:
            if r["arm"] in seen:
                sys.exit(f"two runs claim arm {r['arm']!r} at {config}: "
                         f"{seen[r['arm']]} and {r['dir']}. Arm names come from --init, "
                         f"so these two started from the same checkpoint.")
            seen[r["arm"]] = r["dir"]
        # ── did the two arms get comparable training? ─────────────────────
        # Early stopping decides run length per arm. If one arm trained far longer, or if
        # one was stopped while its best was still at the very end of its curve, the
        # endpoint below is partly a comparison of budgets. This is the check that job
        # 1891 needed and did not have.
        for r in cells:
            if r["stop_reason"] == "patience" and r["last_step"] and r["best_step"]:
                tail = r["last_step"] - r["best_step"]
                if r["eval_every_steps"] and tail <= 2 * r["eval_every_steps"]:
                    print(f"\n[analyze_ft] WARNING {config} {r['arm']}: best step "
                          f"{r['best_step']} is within 2 evaluations of the last step "
                          f"{r['last_step']} -- it may have been stopped while still "
                          f"improving.")
        lengths = {r["arm"]: r["last_step"] for r in cells if r["last_step"]}
        if len(lengths) > 1 and max(lengths.values()) > 2 * min(lengths.values()):
            print(f"\n[analyze_ft] WARNING {config}: the arms trained for very different "
                  f"lengths {lengths} -- the endpoint below is partly a comparison of "
                  f"budgets, not of initializations.")

        ref = next((r for r in cells if r["arm"] == args.reference), None)
        if ref is None:
            print(f"\n[analyze_ft] no {args.reference!r} arm at {config}; skipping")
            continue
        for r in cells:
            if r["arm"] == args.reference:
                continue
            # Scan-level pairing by name. The two runs score the same holdout, but a
            # reordering between them would silently pair one scan's score against
            # another's, which no AUROC could reveal.
            if r["names"] != ref["names"]:
                order = {n: i for i, n in enumerate(r["names"])}
                if set(order) != set(ref["names"]):
                    sys.exit(f"{r['dir']} and {ref['dir']} score different scan sets")
                perm = np.array([order[n] for n in ref["names"]])
                r = {**r, "names": ref["names"], "y": r["y"][perm],
                     "s_quant": r["s_quant"][perm], "s_fp": r["s_fp"][perm]}
            assert np.array_equal(r["y"], ref["y"])

            d = r["auc_quant"] - ref["auc_quant"]
            idx = stats.bootstrap_indices(ref["y"], args.n_boot, args.seed)
            diffs = np.array([probing.auc(r["y"][b], r["s_quant"][b])
                              - probing.auc(ref["y"][b], ref["s_quant"][b]) for b in idx])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            out.append({"config": config, "arm": r["arm"], "reference": args.reference,
                        "auc_arm": r["auc_quant"], "auc_reference": ref["auc_quant"],
                        "delta": d, "ci_lo": float(lo), "ci_hi": float(hi),
                        "p_two_sided": float(2 * min((diffs <= 0).mean(),
                                                     (diffs >= 0).mean())),
                        "n_scans": len(ref["y"]), "n_boot": args.n_boot})
            print(f"\n[{config}] {r['arm']} - {args.reference}: "
                  f"{d:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
                  f"(paired scan bootstrap, n={len(ref['y'])})")

    written = ["finetune_runs.csv"]
    if out:
        dd = pd.DataFrame(out)
        dd.to_csv(os.path.join(args.out, "paired_delta.csv"), index=False)
        written.append("paired_delta.csv")
        print("\n=== endpoint ===")
        print(dd.to_string(index=False, float_format="%.4f"))
        print("\nThe interval resamples SCANS, not training runs: one seed per arm, so "
              "it carries no claim about variance across retraining.")
    else:
        print(f"\n[analyze_ft] no endpoint computed: nothing to pair against "
              f"{args.reference!r}. Arms present: "
              f"{sorted({r['arm'] for r in runs})}")

    with open(os.path.join(args.out, "analyze_ft_provenance.json"), "w") as fh:
        json.dump(provenance(config=vars(args)), fh, indent=2)
    print(f"[analyze_ft] wrote {', '.join(written)} to {args.out}")


if __name__ == "__main__":
    main()

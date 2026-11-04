"""Cross-seed report for the QAT-initialization arm.

    python -m rsqr_eval.ft_seeds_report --root runs/pillar0_seeds \
        --out runs/pillar0_seeds/ft_report

Reads what `examples/pillar0_finetune_seeds.sh` wrote per replicate and condition -- no
model is touched, so this is seconds on a CPU:

    rN/ft/<condition>/report/paired_delta.csv    analyze_ft   student - teacher, per config
    rN/ft/<condition>/report/finetune_runs.csv   analyze_ft   per arm: AUROC, floor, steps
    rN/ft/<condition>/stage1/gate.json           finetune     the FP-finetune ceiling, if run

Writes `ft_seeds_long.csv` (one row per replicate x condition x config), `ft_seeds_summary.csv`
(one row per condition x config), `ft_seeds_gates.csv` (the FP-finetune ceilings) and
`summary.txt`.

**Uncertainty convention, as in `seeds_report`: mean +/- s.d. over replicates (ddof=1).**
The replicate is the unit -- a full re-split, its own T* and its own student -- so the
spread is partition-and-training noise. Each cell's own paired scan-bootstrap CI is test-set
noise and is quoted beside it, never pooled. A two-sided 95% t-interval over replicates is
printed once per (condition, config) as the replication rule; this arm is **EXPLORATORY**
unless and until that rule is pre-registered, and every output says so.

**Reported next to the endpoint, because the pilot showed they decide how to read it:**

- `frozen_gap`: student minus teacher frozen-head AUROC at step 0, measured in-run. The
  pilot's W4A4 endpoint (+0.025) was almost exactly its step-0 gap (+0.026), i.e. the
  advantage was inherited and preserved, not created by QAT. `qat_added = delta -
  frozen_gap` is that question asked per cell.
- `budget_flag`: early stopping sets each arm's run length, so on a two-arm comparison it
  is a variable. Flagged when the arms' last steps differ by more than 2x -- the shape of
  the pilot's void v2 W2A4 endpoint.
- `same_quantizer`: each model gets its own best PTQ policy (selected on that replicate's
  dev scans), so the two arms can run different quantizers and the init is then not the
  only difference. Kept by design and disclosed (user's call, 2026-10-02); r4's W4A4
  student selected a 99.5 activation percentile against the teacher's 99.9.

Missing cells (a failed gate, a crashed arm, a job not yet run) are listed, and `n` is
printed beside every number, so a partial report cannot pass for a complete one. The pilot
(`runs/pillar0_ft/v3`, seed 0) is not a replicate and is never averaged in.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr._provenance import provenance               # noqa: E402
from rsqr_eval import _slurm                          # noqa: E402
from rsqr_eval.seeds_report import T_LEVEL, t_interval  # noqa: E402

EXPLORATORY = "EXPLORATORY (QAT-initialization arm), not pre-registered."
REFERENCE = "teacher"
_REP = re.compile(r"^r(\d+)$")


def discover(root):
    """Every rN/ft/<condition> directory under `root`, as (replicate, condition, path)."""
    cells = []
    for d in sorted(glob.glob(os.path.join(root, "r*", "ft", "*"))):
        rep = os.path.basename(os.path.dirname(os.path.dirname(d)))
        cond = os.path.basename(d)
        if not _REP.match(rep) or not os.path.isdir(d) or cond.startswith("stage0"):
            continue
        cells.append((rep, cond, d))
    return cells


def quant_spec(run_dir):
    rj = os.path.join(run_dir, "results.json")
    return json.load(open(rj)).get("quant_spec") if os.path.exists(rj) else None


def spec_diff(a, b):
    """'a_percentile 99.5 vs 99.9' for the fields two specs disagree on; '' if equal."""
    if a is None or b is None:
        return "unknown"
    keys = sorted(set(a) | set(b))
    return ", ".join(f"{k} {a.get(k)} vs {b.get(k)}" for k in keys if a.get(k) != b.get(k))


def load_cell(rep, cond, d):
    """One (replicate, condition): rows per config, the gate, and what is missing."""
    gate, missing, rows = None, [], []
    gp = os.path.join(d, "stage1", "gate.json")
    if os.path.exists(gp):
        g = json.load(open(gp))
        gate = {"replicate": rep, "condition": cond, "passed": bool(g["passed"]),
                "auc_frozen": g["auc_frozen_this_run"], "auc_finetuned": g["auc_finetuned"],
                "delta": g["delta"], "ci_lo": g["ci_lo"], "ci_hi": g["ci_hi"]}
    # No gate.json is the default (the gate is optional), so it is not "missing".

    pd_path = os.path.join(d, "report", "paired_delta.csv")
    fr_path = os.path.join(d, "report", "finetune_runs.csv")
    if not (os.path.exists(pd_path) and os.path.exists(fr_path)):
        why = (" (its Stage 1 failed: expected only if it ran as a blocking gate, GATE=1)"
               if gate is not None and not gate["passed"] else "")
        missing.append(f"{rep}/{cond}: no analyze_ft report{why}")
        return rows, gate, missing

    delta = pd.read_csv(pd_path)
    runs = pd.read_csv(fr_path)
    bad = set(delta["reference"]) - {REFERENCE}
    if bad:
        sys.exit(f"{pd_path}: reference arm {bad}, expected {REFERENCE!r}")
    # A finetune that ran against another replicate's split would still produce a
    # plausible-looking row here; every run records the split_id it ran under (METHOD H),
    # checked against the replicate's own ptq_split.json.
    from rsqr_eval.splits import load_ptq_split
    want = str(load_ptq_split(os.path.join(os.path.dirname(os.path.dirname(
        os.path.normpath(d))), "ptq_split.json"))["split_id"])
    for run_dir in runs["dir"]:
        rj = os.path.join(run_dir, "results.json")
        if not os.path.exists(rj):
            sys.exit(f"{run_dir} has no results.json, so its split cannot be verified")
        have = json.load(open(rj)).get("split_id")
        if have != want:
            sys.exit(f"{run_dir} ran under split {have}, not replicate {rep}'s {want}")

    for _, e in delta.iterrows():
        cfg, arm = e["config"], e["arm"]
        a = runs[(runs.config == cfg) & (runs.arm == arm)]
        t = runs[(runs.config == cfg) & (runs.arm == REFERENCE)]
        if len(a) != 1 or len(t) != 1:
            sys.exit(f"{fr_path}: expected one {arm} and one {REFERENCE} run at {cfg}")
        a, t = a.iloc[0], t.iloc[0]
        frozen_gap = float(a.frozen_head_floor - t.frozen_head_floor)
        qdiff = spec_diff(quant_spec(a.dir), quant_spec(t.dir))
        steps = (int(a.last_step), int(t.last_step))
        rows.append({
            "replicate": rep, "condition": cond, "config": cfg, "arm": arm,
            "delta": float(e["delta"]), "ci_lo": float(e["ci_lo"]), "ci_hi": float(e["ci_hi"]),
            "p_two_sided": float(e["p_two_sided"]), "n_scans": int(e["n_scans"]),
            "auc_student": float(a.auc), "auc_teacher": float(t.auc),
            "frozen_student": float(a.frozen_head_floor),
            "frozen_teacher": float(t.frozen_head_floor),
            "gain_student": float(a.gain_over_floor), "gain_teacher": float(t.gain_over_floor),
            "frozen_gap": frozen_gap, "qat_added": float(e["delta"]) - frozen_gap,
            "fp_eval_student": float(a.auc_fp_eval), "fp_eval_teacher": float(t.auc_fp_eval),
            "last_step_student": steps[0], "last_step_teacher": steps[1],
            "budget_flag": bool(min(steps) > 0 and max(steps) > 2 * min(steps)),
            "same_quantizer": qdiff == "", "quantizer_diff": qdiff,
        })
    return rows, gate, missing


SUMMARIZED = ["delta", "frozen_gap", "qat_added", "auc_student", "auc_teacher",
              "gain_student", "gain_teacher", "fp_eval_student", "fp_eval_teacher"]


def summarize(long):
    """One row per (condition, config, arm): mean, s.d. (ddof=1), n, and the t-interval."""
    out = []
    for (cond, cfg, arm), g in long.groupby(["condition", "config", "arm"], sort=True):
        row = {"condition": cond, "config": cfg, "arm": arm, "n": len(g)}
        for m in SUMMARIZED:
            row[f"{m}_mean"] = float(g[m].mean())
            row[f"{m}_sd"] = float(g[m].std(ddof=1)) if len(g) > 1 else np.nan
        _, lo, hi = t_interval(g["delta"].to_numpy())
        row.update({"delta_t_lo": lo, "delta_t_hi": hi,
                    "n_positive": int((g["delta"] > 0).sum()),
                    "n_ci_above_0": int((g["ci_lo"] > 0).sum()),
                    "n_ci_below_0": int((g["ci_hi"] < 0).sum()),
                    "n_budget_flag": int(g["budget_flag"].sum()),
                    "n_quantizer_differs": int((~g["same_quantizer"]).sum()),
                    "replicates": ",".join(sorted(g["replicate"], key=lambda r: int(r[1:])))})
        out.append(row)
    return pd.DataFrame(out)


def pm(m, s, digits=4):
    return f"{m:+.{digits}f} ± {s:.{digits}f}" if np.isfinite(s) else f"{m:+.{digits}f}"


def render(long, summary, gates, missing):
    L = [f"=== QAT initialization across seed replicates — {EXPLORATORY} ===",
         "Every number: mean ± s.d. over replicates (ddof=1), n in parentheses.",
         "delta = student-init minus teacher-init holdout AUROC after QAT; frozen_gap = the",
         "same difference for the frozen heads at step 0; qat_added = delta - frozen_gap.",
         "The pilot (runs/pillar0_ft/v3, seed 0) is not included.", ""]

    if len(gates):
        L.append("--- FP-finetune ceiling (Stage 1: FP finetune from T* vs its own frozen "
                 "head; only the replicates it was run on) ---")
        for cond, g in gates.groupby("condition"):
            d = g["delta"]
            L.append(f"  {cond:30s} ({','.join(g.replicate)})  FP-finetuned AUROC "
                     f"{g.auc_finetuned.mean():.4f}   gain over frozen "
                     f"{pm(d.mean(), d.std(ddof=1) if len(d) > 1 else np.nan)}   "
                     f"beat frozen {int(g.passed.sum())}/{len(g)}")
            for _, r in g[~g.passed].iterrows():
                L.append(f"      DID NOT BEAT FROZEN HEAD {r.replicate}: {r.delta:+.4f} "
                         f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]")
        L.append("")

    for _, s in summary.iterrows():
        n = int(s["n"])
        L.append(f"--- {s.condition}  {s.config}  {s.arm} - {REFERENCE}  (n={n}) ---")
        L.append(f"  after QAT     student {s.auc_student_mean:.4f}   teacher "
                 f"{s.auc_teacher_mean:.4f}")
        L.append(f"  delta         {pm(s.delta_mean, s.delta_sd)}")
        L.append(f"  frozen_gap    {pm(s.frozen_gap_mean, s.frozen_gap_sd)}   (step 0)")
        L.append(f"  qat_added     {pm(s.qat_added_mean, s.qat_added_sd)}")
        L.append(f"  QAT gain      student {pm(s.gain_student_mean, s.gain_student_sd)}   "
                 f"teacher {pm(s.gain_teacher_mean, s.gain_teacher_sd)}")
        cells = long[(long.condition == s.condition) & (long.config == s.config)
                     & (long.arm == s.arm)]
        for _, c in cells.sort_values("replicate", key=lambda x: x.str[1:].astype(int)).iterrows():
            L.append(f"    {c.replicate}: {c.delta:+.4f} [{c.ci_lo:+.4f}, {c.ci_hi:+.4f}]"
                     f"  frozen_gap {c.frozen_gap:+.4f}  steps S/T "
                     f"{c.last_step_student}/{c.last_step_teacher}"
                     f"{'  BUDGET >2x' if c.budget_flag else ''}"
                     f"{'' if c.same_quantizer else '  QUANTIZER: ' + c.quantizer_diff + ' (S vs T)'}")
        L.append(f"  {int(s.n_positive)}/{n} replicates positive; scan-CI excludes 0 above in "
                 f"{int(s.n_ci_above_0)}, below in {int(s.n_ci_below_0)} (descriptive)")
        if n >= 2:
            verdict = ("lower bound > 0" if s.delta_t_lo > 0 else
                       "upper bound < 0" if s.delta_t_hi < 0 else "includes 0")
            L.append(f"  replication rule, {T_LEVEL:.0%} t-interval over replicates "
                     f"(df={n - 1}): [{s.delta_t_lo:+.4f}, {s.delta_t_hi:+.4f}] -> {verdict}")
        if s.n_quantizer_differs:
            L.append(f"  NOTE: in {int(s.n_quantizer_differs)} replicate(s) the arms ran different "
                     f"quantizers (each model's own best PTQ), so the init is not the only "
                     f"difference there.")
        if s.n_budget_flag:
            L.append(f"  WARNING: {int(s.n_budget_flag)} replicate(s) trained the two arms for "
                     f">2x different lengths; their delta is partly a budget comparison.")
        L.append("")

    if missing:
        L.append(f"--- missing ({len(missing)}) ---")
        L.extend(f"  {m}" for m in missing)
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the seeds directory holding rN/ft/")
    ap.add_argument("--out", required=True)
    _slurm.add_argument(ap)
    args = ap.parse_args(argv)
    if _slurm.handle(args, "ft_seeds_report"):
        return

    cells = discover(args.root)
    if not cells:
        sys.exit(f"no rN/ft/<condition> directories under {args.root}")
    rows, gates, missing = [], [], []
    for rep, cond, d in cells:
        r, g, m = load_cell(rep, cond, d)
        rows += r
        missing += m
        if g:
            gates.append(g)

    os.makedirs(args.out, exist_ok=True)
    long = pd.DataFrame(rows)
    gates = pd.DataFrame(gates)
    if len(gates):
        gates.to_csv(os.path.join(args.out, "ft_seeds_gates.csv"), index=False)
    if long.empty:
        text = render(long, pd.DataFrame(), gates, missing)
    else:
        long.to_csv(os.path.join(args.out, "ft_seeds_long.csv"), index=False)
        summary = summarize(long)
        summary.to_csv(os.path.join(args.out, "ft_seeds_summary.csv"), index=False)
        text = render(long, summary, gates, missing)
    with open(os.path.join(args.out, "summary.txt"), "w") as fh:
        fh.write(text)
    with open(os.path.join(args.out, "ft_seeds_report_provenance.json"), "w") as fh:
        json.dump(provenance(config=vars(args)), fh, indent=2)
    print(text)
    print(f"[ft_seeds_report] wrote {args.out}")


if __name__ == "__main__":
    main()

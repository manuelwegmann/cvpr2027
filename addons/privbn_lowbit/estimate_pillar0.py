"""GPU-hours of the full Pillar-0 run, from the staged path's measurements (CPU, seconds).

    python estimate_pillar0.py --out runs/privbn_pillar0

Reads <out>/smoke/train/{results,status}.json (the 8-GPU smoke), <out>/smoke/eval_obs/
features/student.json (the 1-GPU extraction smoke) and <out>/dist_check/report.json (the
2-GPU check). Every phase of the full run is the smoke's measured phase scaled by its size:

    teacher cache     15,448 rows (15,168 train + 280 es) at the smoke's rows/s (600 rows)
    observer seeding  the same 256 scans as the smoke: as measured
    validation        9 rounds (0-8) on the same 280 es scans: 9 x the smoke's round
    training          1,896 steps x the steady-state s/step (median of the smoke's steps
                      after the first 10) + 8 rounds x the smoke round's start-up excess
    the rest          (start, model build, saving): the smoke's remainder, once
    mirror            the same without the cache (copied from the student's), its s/step
                      scaled by the 2-GPU check's mirror/student ratio (capped at 1)
    extraction        10,100 scans (official val + test) per model at the smoke's s/scan

Prints a table and writes <out>/smoke/estimate.json. A second line uses the 90th percentile
step time instead of the median.
"""
import argparse
import json
from pathlib import Path

import numpy as np

N_CACHE, N_STEPS, N_ROUNDS, N_VAL_ROUNDS, N_EXTRACT, GPUS = 15448, 1896, 8, 9, 10100, 8
WARM = 10                      # steps at a round's start excluded from the steady state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    res = json.load(open(out / "smoke/train/results.json"))
    st = json.load(open(out / "smoke/train/status.json"))
    fj = json.load(open(out / "smoke/eval_obs/features/student.json"))
    chk = json.load(open(out / "dist_check/report.json"))
    ts, lc = res["timing"], res["loss_curve"]
    r0, r1 = lc[0]["timing"], lc[1]["timing"]
    steps = r1["step_s"]
    if len(steps) <= WARM + 5:
        raise SystemExit(f"only {len(steps)} smoke steps; need > {WARM + 5}")
    t_med, t_p90 = float(np.median(steps[WARM:])), float(np.percentile(steps[WARM:], 90))
    wait_med = float(np.median(r1["data_wait_s"][WARM:]))
    rows_s = ts["teacher_cache_rows_computed"] / ts["teacher_cache_s"]
    val_round = np.mean([r0["val_s"] + r0["fp_fidelity_s"], r1["val_s"] + r1["fp_fidelity_s"]])
    round_excess = max(0.0, r1["train_s"] - len(steps) * t_med)
    rest = st["wall_s"] - (ts["teacher_cache_s"] + ts["observer_seed_s"] +
                           r0["val_s"] + r0["fp_fidelity_s"] + r1["val_s"] +
                           r1["fp_fidelity_s"] + r1["train_s"])
    cb = chk["B"]
    med = lambda ph: float(np.median(  # noqa: E731
        cb[ph]["rounds"][-1]["timing"]["step_s"][1:]))
    mirror_ratio = min(1.0, med("noupdate") / med("student"))
    s_extract = fj["wall_s"] / (fj["n_val"] + fj["n_test"])

    def train_h(t_step, cache, ratio=1.0):
        s = ((N_CACHE / rows_s if cache else 0.0) + ts["observer_seed_s"] +
             N_VAL_ROUNDS * val_round + N_ROUNDS * round_excess +
             N_STEPS * t_step * ratio + max(rest, 0.0))
        return s / 3600

    rows = []
    for label, t in (("median step", t_med), ("90th-percentile step", t_p90)):
        h_s, h_m = train_h(t, True), train_h(t, False, mirror_ratio)
        h_x = N_EXTRACT * s_extract / 3600
        rows.append({"basis": label, "s_per_step": round(t, 3),
                     "student_wall_h": round(h_s, 2), "mirror_wall_h": round(h_m, 2),
                     "extract_per_model_h": round(h_x, 2),
                     "gpu_h_training": round(GPUS * (h_s + h_m), 1),
                     "gpu_h_extraction": round(2 * h_x, 1),
                     "gpu_h_total": round(GPUS * (h_s + h_m) + 2 * h_x, 1)})
    inputs = {"s_per_step_median": t_med, "s_per_step_p90": t_p90,
              "data_wait_median_s": wait_med, "teacher_cache_rows_per_s": rows_s,
              "observer_seed_s": ts["observer_seed_s"], "val_round_s": float(val_round),
              "round_startup_excess_s": round_excess, "rest_s": rest,
              "mirror_step_ratio_2gpu": mirror_ratio, "extract_s_per_scan": s_extract,
              "extract_s_per_scan_check": chk.get("C", {}).get("s_per_scan_gpu_after_first"),
              "peak_gpu_gib": st.get("peak_gib"),
              "node_memory_peak_gib": st.get("node_memory_peak_gib"),
              "smoke_wall_s": st["wall_s"], "smoke_job": st.get("slurm_job")}
    json.dump({"inputs": inputs, "estimate": rows}, open(out / "smoke/estimate.json", "w"),
              indent=1)
    print("measured: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                                   for k, v in inputs.items()))
    print("\n| basis | s/step | student h | mirror h | extract h/model | GPU-h train | "
          "GPU-h extract | GPU-h total |\n|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['basis']} | {r['s_per_step']} | {r['student_wall_h']} | "
              f"{r['mirror_wall_h']} | {r['extract_per_model_h']} | {r['gpu_h_training']} | "
              f"{r['gpu_h_extraction']} | {r['gpu_h_total']} |")
    print(f"\n-> {out / 'smoke/estimate.json'}")


if __name__ == "__main__":
    main()

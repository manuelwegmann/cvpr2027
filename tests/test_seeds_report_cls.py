"""STL-10 cross-seed report (METHOD F0, F2): mean +/- s.d. over replicates and nothing else.

Planted per-replicate CSVs, so every aggregate can be recomputed by hand: the DiD and gap
come from each replicate's endpoints.csv, rho@10 student - teacher is differenced within a
replicate before averaging, and no interval or verdict appears anywhere.
"""

import numpy as np
import pandas as pd
import pytest

from rsqr_eval.seeds_report_cls import main

CONFIGS = ["fp", "w4a4", "w3a4"]
RHO_SCALE = {"fp": 1.1, "w4a4": 1.0, "w3a4": 0.8}      # so w4a4 is distinguishable
SWEPT_OFFSET = 0.05                                    # swept endpoint = nested + this


def write_replicate(root, rep, *, did, rho_t, rho_s, split_id, marginals=True,
                    naive=False):
    d = root / rep / "grid"
    (d / "report" / "spectrum").mkdir(parents=True)
    (d / "report" / "probe_rank_cls").mkdir(parents=True)
    np.savez(d / "features.npz", split_id=np.array(split_id), feature_set=np.array("holdout"))
    acc = {"teacher": {"fp": 0.90, "w4a4": 0.70, "w3a4": 0.60},
           "s_rand": {"fp": 0.89, "w4a4": 0.70 + did, "w3a4": 0.65}}
    rows = [dict(model=m, config=c, scheme="fp" if c == "fp" else "ptq_best",
                 acc_nested=a, acc=a + 0.01, drop_from_own_fp_nested=acc[m]["fp"] - a)
            for m, row in acc.items() for c, a in row.items()]
    if naive:                       # another scheme's row must be filtered out, not averaged
        rows.append(dict(model="teacher", config="w4a4", scheme="ptq_naive", acc_nested=0.0,
                         acc=0.0, drop_from_own_fp_nested=0.9))
    pd.DataFrame(rows).to_csv(d / "report" / "accuracy.csv", index=False)
    pd.DataFrame([dict(student="s_rand", config=c, estimator=est, endpoint=ep,
                       value=v + (SWEPT_OFFSET if est == "swept" else 0.0))
                  for c in ("w4a4", "w3a4") for est in ("nested", "swept")
                  for ep, v in (("did", did if c == "w4a4" else 0.1),
                                ("gap", did - 0.01 if c == "w4a4" else 0.05))]
                 ).to_csv(d / "report" / "endpoints.csv", index=False)
    pd.DataFrame([dict(model=m, config=c, rho_teacher_at_10=r * RHO_SCALE[c],
                       rho_own_at_10=r)
                  for m, r in (("teacher", rho_t), ("s_rand", rho_s)) for c in CONFIGS]
                 ).to_csv(d / "report" / "spectrum" / "spectrum_summary.csv", index=False)
    pd.DataFrame([dict(model=m, config=c, k=k, rho_vs_teacher_fp=0.5)
                  for m in ("teacher", "s_rand") for c in CONFIGS for k in (1, 2, 3)]
                 ).to_csv(d / "report" / "spectrum" / "spectrum.csv", index=False)
    pd.DataFrame([dict(model=m, config=c, k=k, cum_var=0.5, acc=0.5 + 0.1 * k, acc_sd=0.0)
                  for m in ("teacher", "s_rand") for c in CONFIGS for k in (5, 10)]
                 ).to_csv(d / "report" / "probe_rank_cls" / "probe_rank_cls_mean.csv",
                          index=False)
    if marginals:
        (d / "report" / "marginals").mkdir(parents=True)
        pd.DataFrame([dict(model=m, config=c, median_abs_shift_own_sd=0.1,
                           median_sd_ratio_own=1.0)
                      for m in ("teacher", "s_rand") for c in CONFIGS]
                     ).to_csv(d / "report" / "marginals" / "marginals_summary.csv",
                              index=False)
    return str(d)


PLANTED = [dict(did=0.10, rho_t=0.60, rho_s=0.90), dict(did=0.14, rho_t=0.50, rho_s=0.95),
           dict(did=0.12, rho_t=0.70, rho_s=0.92)]


def run(tmp_path, ids=("a", "b", "c"), marginals=(True, True, False), twice=False):
    dirs = [write_replicate(tmp_path, f"r{i + 1}", split_id=sid, marginals=m, naive=i == 0,
                            **p)
            for i, (p, sid, m) in enumerate(zip(PLANTED, ids, marginals))]
    if twice:
        dirs.append(dirs[0])
    out = tmp_path / "report"
    main(["--replicates", *dirs, "--student", "s_rand", "--out", str(out)])
    return out


def _row(agg, metric, config, model="s_rand"):
    r = agg[(agg.metric == metric) & (agg.model == model) & (agg.config == config)]
    assert len(r) == 1, (metric, config)
    return r.iloc[0]


def test_endpoints_and_rho_difference_are_mean_and_sd_over_replicates(tmp_path):
    agg = pd.read_csv(run(tmp_path) / "seeds_summary.csv")
    did = [p["did"] for p in PLANTED]
    r = _row(agg, "did_nested", "w4a4")
    assert (r["mean"], r["sd"], r["n"]) == pytest.approx((np.mean(did), np.std(did, ddof=1), 3))
    r = _row(agg, "did", "w4a4")
    assert r["mean"] == pytest.approx(np.mean(did) + SWEPT_OFFSET)
    r = _row(agg, "gap_nested", "w4a4")
    assert r["mean"] == pytest.approx(np.mean(did) - 0.01)
    r = _row(agg, "gap", "w4a4")
    assert r["mean"] == pytest.approx(np.mean(did) - 0.01 + SWEPT_OFFSET)
    diff = [p["rho_s"] - p["rho_t"] for p in PLANTED]
    r = _row(agg, "rho_diff_at_10", "w4a4")
    assert (r["mean"], r["sd"]) == pytest.approx((np.mean(diff), np.std(diff, ddof=1)))
    r = _row(agg, "rho_diff_at_10", "w3a4")
    assert r["mean"] == pytest.approx(0.8 * np.mean(diff))
    r = _row(agg, "acc_nested", "w4a4", model="teacher")     # r1's ptq_naive row filtered
    assert (r["mean"], r["n"]) == pytest.approx((0.70, 3))
    r = _row(agg, "marg_shift_own_sd", "w4a4")
    assert r["n"] == 2                                      # r3 lacks the arm


def test_the_summary_is_descriptive_and_names_every_f2_quantity(tmp_path):
    out = run(tmp_path)
    text = (out / "summary.txt").read_text()
    did = [p["did"] for p in PLANTED]
    diff = [p["rho_s"] - p["rho_t"] for p in PLANTED]
    sd = np.std(did, ddof=1)
    for needle in (f"DiD at w4a4: nested {np.mean(did):+.4f} ± {sd:.4f} (n=3)   swept "
                   f"{np.mean(did) + SWEPT_OFFSET:+.4f} ± {sd:.4f} (n=3)",
                   "quantized gap at w4a4", "DiD at w3a4", "quantized gap at w3a4",
                   f"rho@10 student - teacher at w4a4: {np.mean(diff):+.4f} ± "
                   f"{np.std(diff, ddof=1):.4f} (n=3)",
                   "r3: marginals"):
        assert needle in text, needle
    for banned in ("t-interval", "lower bound", "PASS", "FAIL", "retained"):
        assert banned not in text, banned
    assert {p.name for p in out.glob("fig_*.png")} == {
        "fig_accuracy.png", "fig_drop.png", "fig_rho10.png", "fig_rho_k.png",
        "fig_pc_accuracy_k.png"}


def test_the_same_replicate_twice_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, ids=("a", "b", "a"))


def test_the_same_directory_twice_is_refused(tmp_path):
    """Passing r1 twice would count it twice in some arms and once in others, with a
    false s.d. of 0; split_ids cannot catch it because they are keyed by replicate."""
    with pytest.raises(SystemExit, match="more than once"):
        run(tmp_path, twice=True)


def test_captions_do_not_claim_a_pilot_was_excluded():
    """STL-10 has no pilot; Pillar-0's report keeps its 'pilot excluded' note."""
    from rsqr_eval.seeds_report import caption_n
    agg = pd.DataFrame([dict(metric="m", n=3, replicates="r1,r2,r3")])
    assert "pilot" not in caption_n(agg, ["m"], pilot=False)
    assert "pilot excluded" in caption_n(agg, ["m"])

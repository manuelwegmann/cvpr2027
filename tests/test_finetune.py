"""Guards for the supervised finetune arm (`fit_head`, `finetune`, `analyze_ft`).

The failure mode this arm has to defend against is not a crash, it is a plausible-looking
null: `qit/scripts/run_qat_merlin.py` ran the same comparison on CT and produced two
near-chance numbers, and nothing in its output said whether the method had failed or the
setup had. So each test below plants a specific way the setup could be silently wrong.

  * a head whose scaler is folded with the wrong sign starts every run from garbage, and
    twenty hours later that reads as "finetuning does not help";
  * a stopping rule that never fires returns the most overfit checkpoint, which is exactly
    the train-0.998 / val-0.50 signature qit recorded;
  * a frozen backbone trains the head alone while every log line looks healthy.
"""

import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import finetune, fit_head, probing, splits


def _separable(n=400, d=32, seed=0, sep=1.2):
    """Features with a genuine linear class structure, plus a nuisance scale per dim.

    The per-dimension scale is the point: it is what `StandardScaler` removes and what the
    fold has to reproduce exactly.
    """
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    w = rng.normal(size=d)
    X = rng.normal(size=(n, d)) + sep * np.outer(y, w)
    return X * (10 ** rng.uniform(-1, 1, size=d)) + rng.uniform(-5, 5, size=d), y


# ── fit_head: the scaler fold ────────────────────────────────────────────────

def test_scaler_fold_reproduces_the_pipeline():
    """A folded head must score identically to the sklearn pipeline it came from.

    `finetune` runs the head as a single `nn.Linear`, so the StandardScaler is folded into
    the weights. A sign or reciprocal error here is invisible at fit time and shows up only
    as a finetune that starts far below its own floor.
    """
    X, y = _separable()
    pipe = probing.pipeline(1.0).fit(X, y)
    w, b = fit_head.fold_scaler(pipe)
    folded = X @ w.astype(np.float64) + float(b)
    assert np.abs(folded - pipe.decision_function(X)).max() < 1e-6
    assert probing.auc(y, folded) == pytest.approx(
        probing.auc(y, pipe.decision_function(X)), abs=1e-12)


def test_folded_head_round_trips_through_the_npz(tmp_path):
    """The saved head, reloaded as an nn.Linear, still reproduces the pipeline."""
    X, y = _separable()
    pipe = probing.pipeline(1.0).fit(X, y)
    w, b = fit_head.fold_scaler(pipe)
    path = tmp_path / "head_teacher_fp.npz"
    np.savez(path, w=w, b=b, C=np.float64(1.0), cell=np.array("teacher__fp"),
             condition=np.array("renal_cyst"), feat_dim=np.int64(X.shape[1]))

    head, cell, cond = finetune.load_head(str(path), X.shape[1])
    assert (cell, cond) == ("teacher__fp", "renal_cyst")
    with torch.no_grad():
        got = head(torch.from_numpy(X).float()).squeeze(-1).numpy()
    assert np.abs(got - pipe.decision_function(X)).max() < 1e-3


def test_head_dimension_mismatch_is_fatal(tmp_path):
    """A head from another backbone must fail loudly, not broadcast."""
    path = tmp_path / "head_teacher_fp.npz"
    np.savez(path, w=np.zeros(64, np.float32), b=np.float32(0.0), C=np.float64(1.0),
             cell=np.array("teacher__fp"), condition=np.array("x"),
             feat_dim=np.int64(64))
    with pytest.raises(SystemExit):
        finetune.load_head(str(path), 1152)


def test_cell_key_parsing():
    """FP cells carry no scheme suffix; quantized ones do. Both must parse."""
    assert fit_head.cell_config("teacher__fp") == "fp"
    assert fit_head.cell_model("teacher__fp") == "teacher"
    assert fit_head.cell_config("s_lr3e-5__w2a4__ptq_best") == "w2a4"
    assert fit_head.cell_model("s_lr3e-5__w2a4__ptq_best") == "s_lr3e-5"


# ── the labelled dataset: -1 never enters a split ────────────────────────────

def test_labelled_dataset_pairs_inputs_with_labels():
    base = [(torch.full((3,), float(i)), 0) for i in range(10)]
    ds = finetune._Labelled(base, [4, 2, 7], [1.0, 0.0, 1.0])
    assert len(ds) == 3
    xs = [float(ds[i][0][0]) for i in range(3)]
    ys = [float(ds[i][1]) for i in range(3)]
    assert xs == [4.0, 2.0, 7.0]
    assert ys == [1.0, 0.0, 1.0]


# ── the stopping rule ────────────────────────────────────────────────────────

class _Tiny(nn.Module):
    """A backbone-shaped module: one tensor in, [B, D] out."""

    def __init__(self, d_in=8, d_out=6):
        super().__init__()
        self.net = nn.Linear(d_in, d_out)

    def forward(self, x):
        return self.net(x)


def _run_phase_on_trace(aucs, floor, patience=5, window=3, margin=0.05):
    """Drive the selection logic over a planted val-AUROC trace.

    `run_phase` is a training loop, so rather than mock a GPU this replays the same
    smoothing / patience / collapse arithmetic the loop applies. Kept in lockstep with the
    loop by the two asserts at the end of `test_run_phase_matches_this_model`.
    """
    from collections import deque
    win, best, no_improve, below = deque(maxlen=window), -np.inf, 0, 0
    best_step, reason = 0, "budget"
    for step, a in enumerate(aucs, 1):
        win.append(a)
        sm = float(np.mean(win))
        if len(win) == window and sm > best:
            best, best_step, no_improve = sm, step, 0
        elif len(win) == window:
            no_improve += 1
        below = below + 1 if sm < floor - margin else 0
        if below >= 3:
            return best_step, "collapse", best
        if no_improve >= patience:
            return best_step, "patience", best
    return best_step, reason, best


def test_early_stop_fires_on_a_degrading_trace():
    """Improve, peak, then degrade: stop with `patience`, keep the peak."""
    trace = [0.80, 0.82, 0.84, 0.86, 0.88] + [0.70] * 10
    step, reason, best = _run_phase_on_trace(trace, floor=0.60)
    assert reason == "patience"
    assert step == 5, "the returned checkpoint must be the argmax of the smoothed curve"
    assert best == pytest.approx(np.mean([0.84, 0.86, 0.88]))


def test_collapse_abort_fires_below_the_floor():
    """The qit failure detector: fall through the floor and stop, not at patience."""
    trace = [0.80, 0.80, 0.80] + [0.40] * 6
    step, reason, _ = _run_phase_on_trace(trace, floor=0.80)
    assert reason == "collapse"


def test_a_healthy_trace_runs_to_budget():
    """Monotone improvement must not trip either guard."""
    _, reason, _ = _run_phase_on_trace(list(np.linspace(0.70, 0.95, 12)), floor=0.65)
    assert reason == "budget"


def test_run_phase_matches_this_model():
    """The replay above must not drift from the real loop.

    Pins the two constants the loop and the replay share: selection needs a FULL window
    (so a rising trace cannot be selected on its first, noisiest reading), and the collapse
    counter resets rather than accumulating across a recovery.
    """
    import inspect
    src = inspect.getsource(finetune.run_phase)
    assert "len(window) == window.maxlen and smoothed > best[\"auc\"]" in src
    assert "below_floor = below_floor + 1 if smoothed" in src
    assert "below_floor >= 3" in src
    # patience is gated on BOTH a non-zero setting and the min_steps floor
    assert "args.patience and step >= min_steps and no_improve >= args.patience" in src


# ── the head must stay outside the quantized scope ───────────────────────────

def test_head_is_not_quantized():
    """`quantized_forward` patches every Linear it can reach, so the head must not be
    inside the module it wraps -- otherwise the comparison quantizes the classifier too,
    which is not what qit's protocol does and not what a deployment would do."""
    from rsqr.ptq import QuantSpec, quantized_forward
    model, head = _Tiny(), nn.Linear(6, 1)
    before = head.weight.detach().clone()
    x = torch.randn(4, 8)
    spec = QuantSpec(w_bits=2, a_bits=None)
    with quantized_forward([model], spec):
        z = model(x)
    out = head(z.float())
    assert out.shape == (4, 1)
    assert torch.equal(head.weight, before)


def test_quant_ctx_is_a_noop_at_fp():
    """An FP run must not enter a fake-quant context at all."""
    model = _Tiny()
    x = torch.randn(4, 8)
    with torch.no_grad():
        ref = model(x)
        with finetune.quant_ctx(model, None, None, False, (), 8):
            got = model(x)
    assert torch.equal(ref, got)


# ── analyze_ft: the pairing ──────────────────────────────────────────────────

def _write_run(d, arm_init, config, y, s, floor=0.7):
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, "holdout_scores.npz"),
             names=np.array([f"AC{i:05d}" for i in range(len(y))]), y=y,
             logits_quant=s, logits_fp=s,
             auc_quant=np.float64(probing.auc(y, s)),
             auc_fp=np.float64(probing.auc(y, s)), floor=np.float64(floor),
             auc_frozen=np.float64(floor),
             config=np.array(config), init=np.array(arm_init),
             condition=np.array("renal_cyst"))
    return d


def test_analyze_ft_recovers_a_planted_difference(tmp_path, capsys):
    """A planted +0.05 gap must come back with an interval that excludes zero."""
    rng = np.random.default_rng(0)
    n = 800
    y = (rng.random(n) < 0.35).astype(int)
    weak = rng.normal(size=n) + 0.9 * y
    strong = rng.normal(size=n) + 1.6 * y

    _write_run(str(tmp_path / "qat_w2a4_teacher"),
               "runs/p/T_star.pt", "w2a4", y, weak)
    _write_run(str(tmp_path / "qat_w2a4_student"),
               "runs/p/s_rand_lr3e-5/checkpoint_best.pt", "w2a4", y, strong)

    sys.argv = ["analyze_ft", "--runs", str(tmp_path / "qat_w2a4_*"),
                "--out", str(tmp_path / "report"), "--n-boot", "400"]
    from rsqr_eval import analyze_ft
    analyze_ft.main()

    import pandas as pd
    dd = pd.read_csv(tmp_path / "report" / "paired_delta.csv")
    assert len(dd) == 1
    row = dd.iloc[0]
    assert row["arm"] == "s_rand_lr3e-5" and row["reference"] == "teacher"
    assert row["delta"] > 0.02
    assert row["ci_lo"] > 0, "a real gap must give an interval that excludes zero"
    assert "QAT-initialization arm, METHOD E" in capsys.readouterr().out


def test_analyze_ft_is_null_when_the_arms_are_identical(tmp_path):
    """Identical scores must give delta 0 and an interval containing it."""
    rng = np.random.default_rng(1)
    n = 500
    y = (rng.random(n) < 0.4).astype(int)
    s = rng.normal(size=n) + y
    _write_run(str(tmp_path / "a_teacher"), "runs/p/T_star.pt", "w4a4", y, s)
    _write_run(str(tmp_path / "a_student"), "runs/p/s_x/checkpoint_best.pt", "w4a4", y, s)

    sys.argv = ["analyze_ft", "--runs", str(tmp_path / "a_*"),
                "--out", str(tmp_path / "r"), "--n-boot", "200"]
    from rsqr_eval import analyze_ft
    analyze_ft.main()
    import pandas as pd
    row = pd.read_csv(tmp_path / "r" / "paired_delta.csv").iloc[0]
    assert row["delta"] == pytest.approx(0.0, abs=1e-12)
    assert row["ci_lo"] <= 0 <= row["ci_hi"]


def test_analyze_ft_refuses_mismatched_scan_sets(tmp_path):
    """Two arms that scored different scans cannot be paired, and must not be."""
    rng = np.random.default_rng(2)
    y1 = (rng.random(200) < 0.4).astype(int)
    y2 = (rng.random(150) < 0.4).astype(int)
    _write_run(str(tmp_path / "b_teacher"), "runs/p/T_star.pt", "w4a4",
               y1, rng.normal(size=200))
    _write_run(str(tmp_path / "b_student"), "runs/p/s_x/checkpoint_best.pt", "w4a4",
               y2, rng.normal(size=150))
    sys.argv = ["analyze_ft", "--runs", str(tmp_path / "b_*"),
                "--out", str(tmp_path / "r"), "--n-boot", "50"]
    from rsqr_eval import analyze_ft
    with pytest.raises(SystemExit):
        analyze_ft.main()


# ── fit_head end-to-end, and the guards that matter most ─────────────────────

def _write_features(path, names, X_by_cell, y, cond="renal_cyst", n_conds=3,
                    feature_set="fit", split_id="testsplit001"):
    """A features.npz in extract.py's layout, with `cond` as one of several columns.

    `feature_set` and `split_id` are the partition stamps extract writes; fit_head asserts
    them, so a holdout fixture must say so rather than inheriting the `fit` default.
    """
    labels = np.full((len(names), n_conds), -1.0, np.float32)
    labels[:, 1] = y
    conds = [f"other{i}" for i in range(n_conds)]
    conds[1] = cond
    payload = {"names": np.array(names), "labels": labels,
               "label_names": np.array(conds),
               "feature_set": np.array(feature_set),
               "split_id": np.array(split_id)}
    for cell, X in X_by_cell.items():
        payload[f"feat_{cell}"] = X.astype(np.float32)
    np.savez(path, **payload)


def _write_split(path, train, calib, dev, holdout):
    """A stamped derived split (METHOD H); returns `(path, split_id)`."""
    split = {"source_split": "synthetic", "seed": 0, "n_dataset": 0,
             "holdout_names": holdout, "calib_names": calib, "dev_names": dev,
             "train_names": train}
    splits.write_ptq_split(split, str(path))
    return path, splits.split_fingerprint(split)


def test_fit_head_end_to_end(tmp_path):
    """A planted separable condition: the head must beat chance on a held-out set it was
    never fit on, and write one head/floor pair per cell."""
    X, y = _separable(n=700, d=24, seed=3)
    fit_names = [f"F{i:04d}" for i in range(400)]
    ho_names = [f"H{i:04d}" for i in range(300)]
    split, sid = _write_split(tmp_path / "split.json", fit_names, [], [], ho_names)

    _write_features(tmp_path / "fit.npz", fit_names,
                    {"teacher__fp": X[:400],
                     "teacher__w2a4__ptq_best": X[:400] + 0.3}, y[:400], split_id=sid)
    _write_features(tmp_path / "ho.npz", ho_names,
                    {"teacher__fp": X[400:],
                     "teacher__w2a4__ptq_best": X[400:] + 0.3}, y[400:],
                    feature_set="holdout", split_id=sid)

    sys.argv = ["fit_head", "--split", str(split),
                "--fit-features", str(tmp_path / "fit.npz"),
                "--holdout-features", str(tmp_path / "ho.npz"),
                "--condition", "renal_cyst", "--out", str(tmp_path / "s0"),
                "--folds", "3", "--repeats", "1"]
    fit_head.main()

    import pandas as pd
    df = pd.read_csv(tmp_path / "s0" / "heads.csv")
    assert set(df["config"]) == {"fp", "w2a4"}
    assert (df["auc_holdout"] > 0.75).all(), "planted signal must survive to the holdout"
    assert (df["fold_max_abs_err"] < 1e-6).all()
    for cfg in ("fp", "w2a4"):
        assert (tmp_path / "s0" / f"head_teacher_{cfg}.npz").exists()
        floor = float((tmp_path / "s0" / f"floor_teacher_{cfg}.txt").read_text())
        assert floor == pytest.approx(
            float(df[df.config == cfg]["auc_holdout"].iloc[0]), abs=1e-6)


def test_fit_head_fits_on_train_names_only(tmp_path):
    """Regression for job 4847: the `fit` feature set is train + calib + dev, and calib +
    dev are the finetune's validation scans. A head fit on them inflated val AUROC to 0.93
    against a holdout 0.81 and biased early stopping. Only train rows may be used."""
    X, y = _separable(n=600, d=16, seed=6)
    train = [f"T{i:04d}" for i in range(200)]
    val = [f"V{i:04d}" for i in range(100)]
    ho = [f"H{i:04d}" for i in range(300)]
    split, sid = _write_split(tmp_path / "split.json", train, val[:50], val[50:], ho)
    _write_features(tmp_path / "fit.npz", train + val, {"teacher__fp": X[:300]}, y[:300],
                    split_id=sid)
    _write_features(tmp_path / "ho.npz", ho, {"teacher__fp": X[300:]}, y[300:],
                    feature_set="holdout", split_id=sid)
    sys.argv = ["fit_head", "--split", str(split),
                "--fit-features", str(tmp_path / "fit.npz"),
                "--holdout-features", str(tmp_path / "ho.npz"),
                "--condition", "renal_cyst", "--out", str(tmp_path / "s0"),
                "--folds", "3", "--repeats", "1"]
    fit_head.main()
    import pandas as pd
    assert int(pd.read_csv(tmp_path / "s0" / "heads.csv")["n_fit"].iloc[0]) == 200


def test_fit_head_refuses_overlapping_partitions(tmp_path):
    """A floor measured partly in-sample is not a floor. Fail rather than warn."""
    X, y = _separable(n=200, d=8, seed=4)
    shared = [f"S{i:04d}" for i in range(200)]
    split, sid = _write_split(tmp_path / "split.json", shared, [], [], shared)
    _write_features(tmp_path / "fit.npz", shared, {"teacher__fp": X}, y, split_id=sid)
    _write_features(tmp_path / "ho.npz", shared, {"teacher__fp": X}, y,
                    feature_set="holdout", split_id=sid)
    sys.argv = ["fit_head", "--split", str(split),
                "--fit-features", str(tmp_path / "fit.npz"),
                "--holdout-features", str(tmp_path / "ho.npz"),
                "--condition", "renal_cyst", "--out", str(tmp_path / "s0")]
    with pytest.raises(SystemExit, match="LEAKAGE"):
        fit_head.main()


def test_fit_head_C_is_chosen_without_the_holdout(tmp_path):
    """`choose_C` must be a function of the fit pool alone."""
    X, y = _separable(n=300, d=16, seed=5)
    a = fit_head.choose_C(X, y, folds=3, repeats=1, seed=0)
    b = fit_head.choose_C(X, y, folds=3, repeats=1, seed=0)
    assert a[0] == b[0] and a[1] == pytest.approx(b[1])


# ── quantizer plumbing: the fixes for jobs 4849/4850 ─────────────────────────

def test_observer_percentile_is_the_specs_own_clip():
    """Observers and ActHistogram share one two-sided percentile (METHOD C3), so the
    seeded observers take the spec's percentile unchanged; minmax is the 100 clip, and an
    mse clip has no observer equivalent."""
    from rsqr.ptq import QuantSpec
    assert finetune.observer_percentile(QuantSpec(w_bits=2, a_bits=4, a_percentile=99.9)) \
        == 99.9
    assert finetune.observer_percentile(
        QuantSpec(w_bits=2, a_bits=4, a_percentile=99.999)) == 99.999
    assert finetune.observer_percentile(
        QuantSpec(w_bits=2, a_bits=4, a_policy="minmax")) == 100.0
    mse = QuantSpec(w_bits=2, a_bits=4, a_policy="mse")
    assert finetune.observer_percentile(mse) is None          # METHOD E7: frozen ranges
    assert not finetune.tracks_ranges(mse)
    assert finetune.tracks_ranges(QuantSpec(w_bits=2, a_bits=4, a_percentile=99.9))


class _AttnBlock(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)

    def forward(self, x):                                    # x: [B, N, d]
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return torch.nn.functional.scaled_dot_product_attention(q, k, v).mean(1)


@pytest.mark.parametrize("spec_kw,pct", [(dict(a_percentile=99.999), 99.999),
                                         (dict(a_policy="minmax"), 100.0)])
def test_seeded_observers_track_the_specs_own_clip(spec_kw, pct):
    """Every seeded observer, the layers' and the attention sites' alike, must keep
    tracking with the spec's clip during QAT, not the observer default; and each starts
    at Stage 0's calibrated range for that spec."""
    from rsqr.ptq import QuantSpec, calibrate
    torch.manual_seed(0)
    m = _AttnBlock()
    calib = calibrate(m, [(torch.randn(2, 6, 8),) for _ in range(3)], n_batches=-1)
    spec = QuantSpec(w_bits=4, a_bits=4, **spec_kw)
    obs, n_layer, n_attn = finetune.seeded_observers(m, spec, calib)
    assert n_layer == 1 and n_attn == 4                 # q, k, v, P
    assert {o.percentile for o in obs.values()} == {pct}
    for key, o in obs.items():
        assert (o.lo, o.hi) == calib.hists[key].range_for(spec)


def test_observer_subsamples_before_upcasting():
    """The observer used to materialise a full float32 copy before subsampling -- the
    1.5 GiB allocation that OOMed jobs 4849/4850. The fix must not change the result."""
    from rsqr.ptq import EMAPercentileObserver, _QUANTILE_CAP
    x = torch.randn(_QUANTILE_CAP + 123457, dtype=torch.float32).to(torch.bfloat16)
    obs = EMAPercentileObserver(percentile=99.9)
    obs.observe(x)
    ref = x.detach().float().flatten()
    ref = ref[:: (ref.numel() // _QUANTILE_CAP) + 1]
    q = torch.quantile(ref, torch.tensor([0.0005, 0.9995]))
    assert (obs.lo, obs.hi) == (float(q[0]), float(q[1]))


def test_weight_range_cache_is_exact_inside_one_optimizer_step():
    """Caching the (MSE) weight range across the micro-batches of one step must give the
    identical forward AND gradient to deriving it fresh each time."""
    from rsqr.ptq import QuantSpec, quantized_forward
    torch.manual_seed(0)
    model = _Tiny()
    spec = QuantSpec(w_bits=2, a_bits=None, w_policy="mse")
    x = torch.randn(5, 8)

    def run(cache):
        model.zero_grad()
        with quantized_forward([model], spec, freeze_weights=cache is not None,
                               weight_range_cache=cache):
            out = model(x)
        out.square().sum().backward()
        return out.detach().clone(), model.net.weight.grad.clone()

    cache = {}
    out_c1, g_c1 = run(cache)
    assert len(cache) == 1, "the range must have been cached"
    out_c2, g_c2 = run(cache)                 # second micro-batch: served from cache
    out_f, g_f = run(None)
    assert torch.equal(out_c1, out_f) and torch.equal(out_c2, out_f)
    assert torch.equal(g_c1, g_f) and torch.equal(g_c2, g_f)


def test_selected_spec_reads_the_cell_policy_and_checks_bits(tmp_path):
    import json as _json
    (tmp_path / "ptq_selected.json").write_text(_json.dumps({"selected": {
        "teacher::w2a4": {"spec": {"w_bits": 2, "a_bits": 4, "w_policy": "mse",
                                   "a_policy": "percentile", "a_percentile": 99.999}},
        "teacher::w4a4": {"spec": {"w_bits": 2, "a_bits": 4, "w_policy": "mse",
                                   "a_policy": "percentile", "a_percentile": 99.9}}}}))
    spec, key = finetune.selected_spec(str(tmp_path), "teacher", 2, 4)
    assert key == "teacher::w2a4" and spec.w_policy == "mse" and spec.a_percentile == 99.999
    with pytest.raises(SystemExit, match="is for w2a4"):
        finetune.selected_spec(str(tmp_path), "teacher", 4, 4)
    with pytest.raises(SystemExit, match="no policy"):
        finetune.selected_spec(str(tmp_path), "student", 2, 4)


# ── the whole stage, end to end ──────────────────────────────────────────────
#
# Drives `finetune.main()` against a backbone-shaped test double with a REAL Stage 0:
# calibration histograms, a selected policy, and a head fit on features extracted under
# that policy -- the same three artifacts extract.py + fit_head.py hand the GPU run.

# holdout [0, HO), calib [HO, CAL), dev [CAL, DEV), train [DEV, N_SCANS)
HO, CAL, DEV = 150, 190, 230


def _tiny_split(tmp_path, tb):
    names = [f"T{i:05d}" for i in range(tb.N_SCANS)]
    split = {"source_split": "synthetic", "seed": 0, "n_dataset": tb.N_SCANS,
             "holdout_names": names[:HO], "calib_names": names[HO:CAL],
             "dev_names": names[CAL:DEV], "train_names": names[DEV:]}
    p = tmp_path / "ptq_split.json"
    splits.write_ptq_split(split, str(p))
    return p, names


def _tiny_stage0(tmp_path, tb, names, config, w_policy="mse", a_percentile=99.9,
                 selected_w_policy=None, a_policy="percentile"):
    """Calibrate, select, extract and fit a head exactly as Stage 0 does.

    `selected_w_policy` lets a test write a DIFFERENT policy into ptq_selected.json than
    the one the head's features were extracted under -- the jobs-4849/4850 bug, planted.
    Returns `(head_path, ptq_dir, floor)`.
    """
    import json as _json
    from rsqr.ptq import QuantSpec, calibrate, quantized_forward
    m = tb.build_model(None).eval()
    ds = tb.build_dataset()
    X = torch.stack([ds[i][0] for i in range(tb.N_SCANS)])
    y = tb.build_labels(names)[0][:, 0].astype(int)
    ptq_dir = tmp_path / "ptq"
    (ptq_dir / "calibration").mkdir(parents=True, exist_ok=True)
    # Stage 0 runs under the split _tiny_split wrote; extract leaves it beside the policy.
    split = splits.load_ptq_split(str(tmp_path / "ptq_split.json"))
    splits.write_ptq_split(split, str(ptq_dir / "ptq_split.json"))

    spec = None
    if config != "fp":
        w, a = int(config[1]), int(config[3])
        spec = QuantSpec(w_bits=w, a_bits=a, w_policy=w_policy, a_policy=a_policy,
                         a_percentile=a_percentile)
        with torch.no_grad():
            calib = calibrate(m, [(X[HO:CAL],)])
        calib.save(str(ptq_dir / "calibration" / "teacher.npz"))
        written = spec if selected_w_policy is None else QuantSpec(
            **{**spec.to_dict(), "w_policy": selected_w_policy})
        (ptq_dir / "ptq_selected.json").write_text(_json.dumps(
            {"selected": {f"teacher::{config}": {"spec": written.to_dict()}}}))

    with torch.no_grad():
        if spec is None:
            Fh = m(X).numpy()
        else:
            with quantized_forward([m], spec, calibration=calib):
                Fh = m(X).numpy()
    tr = list(range(DEV, tb.N_SCANS))                 # train_names only, as fit_head does
    pipe = probing.pipeline(1.0).fit(Fh[tr], y[tr])
    wv, b = fit_head.fold_scaler(pipe)
    floor = probing.auc(y[:HO], pipe.decision_function(Fh[:HO]))
    cell = "teacher__fp" if config == "fp" else f"teacher__{config}__ptq_best"
    path = tmp_path / f"head_teacher_{config}.npz"
    np.savez(path, w=wv, b=b, C=np.float64(1.0), cell=np.array(cell),
             condition=np.array("renal_cyst"), feat_dim=np.int64(Fh.shape[1]),
             split_id=np.array(split["split_id"]))
    return path, ptq_dir, floor


def _argv(tmp_path, tb, out, config, **extra):
    split, names = _tiny_split(tmp_path, tb)
    stage0_kw = {k: extra.pop(k) for k in ("w_policy", "selected_w_policy", "a_policy")
                 if k in extra}
    head, ptq_dir, floor = _tiny_stage0(tmp_path, tb, names, config, **stage0_kw)
    bits = ("fp", "fp") if config == "fp" else (config[1], config[3])
    argv = ["finetune", "--model", "_fixtures.tiny_backbone", "--init", "pretrained",
            "--split", str(split), "--condition", "renal_cyst",
            "--w-bits", bits[0], "--a-bits", bits[1], "--head-init", str(head),
            "--floor", str(extra.pop("floor", floor)),
            "--phase1-epochs", "1", "--phase2-epochs", "4", "--eval-every", "0.5",
            "--batch-size", "8", "--accum-steps", "2", "--num-workers", "0",
            "--device", "cpu", "--seed", "0", "--out", str(out)]
    if config != "fp" and not extra.pop("no_ptq_dir", False):
        argv += ["--ptq-dir", str(ptq_dir)]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    return argv, floor


def _run(tmp_path, tb, out, config, **extra):
    sys.argv, floor = _argv(tmp_path, tb, out, config, **extra)
    finetune.main()
    import json as _json
    return _json.loads((out / "results.json").read_text()), floor


@pytest.fixture
def tb():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    from _fixtures import tiny_backbone
    return tiny_backbone


def test_step0_reproduces_the_stage0_floor_under_the_selected_quantizer(tmp_path, tb):
    """THE regression test for jobs 4849/4850. With the policy and calibration Stage 0
    selected, the frozen head scored inside the run must reproduce Stage 0's holdout floor
    -- here exactly, since it is the same code on the same device."""
    res, floor = _run(tmp_path, tb, tmp_path / "w2a4", "w2a4",
                      phase1_epochs=0, phase2_epochs=0, floor_tol=1e-6)
    assert res["quant_spec"]["w_policy"] == "mse"
    assert res["step0_holdout_auc"] == pytest.approx(floor, abs=1e-6)


def test_step0_aborts_when_the_quantizer_does_not_reproduce_stage0(tmp_path, tb):
    """The head was fit under MSE weight clipping but the policy file says min-max -- the
    exact shape of the 4849/4850 bug. The run must stop at step 0, not train from it."""
    sys.argv, floor = _argv(tmp_path, tb, tmp_path / "bad", "w2a4",
                            selected_w_policy="minmax", floor_tol=1e-6)
    with pytest.raises(SystemExit, match="ABORT"):
        finetune.main()
    import json as _json
    bad = _json.loads((tmp_path / "bad" / "baseline_mismatch.json").read_text())
    assert bad["spec"]["w_policy"] == "minmax" and abs(bad["gap"]) > 1e-6


def test_step0_abort_fires_on_a_floor_that_does_not_reproduce(tmp_path, tb):
    """The mechanism itself, deterministically: a Stage-0 floor far from what the run
    measures must abort before any training step."""
    sys.argv, _ = _argv(tmp_path, tb, tmp_path / "x", "w2a4", floor=0.99)
    with pytest.raises(SystemExit, match="ABORT"):
        finetune.main()
    assert not (tmp_path / "x" / "checkpoint_best.pt").exists()


def test_quantized_run_requires_the_stage0_policy(tmp_path, tb):
    """No more quantizers chosen inside finetune: without --ptq-dir a quantized run exits."""
    sys.argv, _ = _argv(tmp_path, tb, tmp_path / "x", "w2a4", no_ptq_dir=True)
    with pytest.raises(SystemExit, match="--ptq-dir"):
        finetune.main()


def test_finetune_end_to_end_quantized(tmp_path, tb):
    """A W2A4 run trains the backbone, keeps quantized and FP logits distinct, stores the
    in-run frozen baseline next to the finetuned scores, and writes a usable checkpoint."""
    out = tmp_path / "w2a4"
    res, _ = _run(tmp_path, tb, out, "w2a4", lr=1e-3)
    assert res["config"] == "w2a4"
    assert res["trainable_params_phase2"] > 0, "phase 2 must unfreeze the backbone"
    assert res["trace"][0]["phase"] == 0 and len(res["trace"]) > 1
    assert res["stop_reason"] in ("budget", "patience", "collapse")

    blob = np.load(out / "holdout_scores.npz", allow_pickle=True)
    assert len(blob["names"]) == HO
    assert not np.allclose(blob["logits_quant"], blob["logits_fp"]), \
        "a quantized run whose FP and quantized logits agree is not quantizing"
    assert float(blob["auc_frozen"]) == pytest.approx(res["step0_holdout_auc"])
    ck = torch.load(out / "checkpoint_best.pt", weights_only=False)
    assert set(ck) == {"step", "student", "head"}


def _crash_in_scoring(out):
    """What job 6248 left behind, had training been saved: everything but the results."""
    for f in ("results.json", "holdout_scores.npz"):
        (out / f).unlink()
    assert (out / finetune.TRAIN_STATE).exists() and (out / "checkpoint_best.pt").exists()


def test_resume_scores_without_retraining_and_reproduces_the_run(tmp_path, tb, monkeypatch):
    """A run that crashed in the holdout pass is rescored, not retrained, and the rescore
    is the score the original run wrote -- which needs the SELECTED step's observer
    ranges (METHOD E6), not the calibration they were seeded from (W2A4, so observers are
    live)."""
    out = tmp_path / "w2a4"
    res, _ = _run(tmp_path, tb, out, "w2a4", lr=1e-3)
    blob = dict(np.load(out / "holdout_scores.npz", allow_pickle=True))
    _crash_in_scoring(out)

    def no_training(*a, **k):
        raise AssertionError("a resumed run must not train")
    monkeypatch.setattr(finetune, "run_phase", no_training)
    res2, _ = _run(tmp_path, tb, out, "w2a4", lr=1e-3)

    again = np.load(out / "holdout_scores.npz", allow_pickle=True)
    for k in ("logits_quant", "logits_fp", "logits_frozen"):
        assert np.array_equal(again[k], blob[k]), k
    drop = {"provenance"}
    assert {k: v for k, v in res2.items() if k not in drop} == \
        {k: v for k, v in res.items() if k not in drop}


def test_resume_refuses_different_arguments(tmp_path, tb):
    """Restored weights from one experiment must not be scored as another."""
    out = tmp_path / "fp"
    _run(tmp_path, tb, out, "fp", lr=1e-3)
    _crash_in_scoring(out)
    sys.argv, _ = _argv(tmp_path, tb, out, "fp", lr=2e-3)
    with pytest.raises(SystemExit, match="refusing to resume.*lr"):
        finetune.main()


def test_finetune_first_eval_is_the_frozen_head(tmp_path, tb):
    """Step 0 is recorded in the trace, and at FP it reproduces Stage 0 to float noise."""
    res, floor = _run(tmp_path, tb, tmp_path / "fp", "fp", floor_tol=1e-6)
    assert res["trace"][0] == {**res["trace"][0], "phase": 0, "step": 0}
    assert res["step0_holdout_auc"] == pytest.approx(floor, abs=1e-6)
    # The fixture's random tower keeps real but partial signal (~0.72 holdout), and val is
    # only 80 scans -- so the claim tested is "well clear of chance", not a fixed level.
    assert res["step0_holdout_auc"] > 0.65 and res["trace"][0]["val_auc"] > 0.6, \
        "a warm-started head must not begin near chance"


def test_finetune_collapse_abort_fires_in_a_real_run(tmp_path, tb):
    """The guard compares val against the frozen head's own val AUROC. A negative margin
    makes that line unreachable, so the run must stop with `collapse`."""
    res, _ = _run(tmp_path, tb, tmp_path / "c", "fp", collapse_margin=-0.5)
    assert res["stop_reason"] == "collapse"


def test_finetune_rejects_a_head_from_another_bit_width(tmp_path, tb):
    """A W2A4 backbone must not be warm-started from a head fit on FP features."""
    split, names = _tiny_split(tmp_path, tb)
    head, _, floor = _tiny_stage0(tmp_path, tb, names, "fp")
    sys.argv = ["finetune", "--model", "_fixtures.tiny_backbone", "--init", "pretrained",
                "--split", str(split), "--condition", "renal_cyst", "--w-bits", "2",
                "--a-bits", "4", "--head-init", str(head), "--floor", str(floor),
                "--device", "cpu", "--seed", "0", "--out", str(tmp_path / "x")]
    with pytest.raises(SystemExit, match="must match the bit-width"):
        finetune.main()


def test_finetune_head_scope_leaves_the_backbone_frozen(tmp_path, tb):
    """`--scope head` trains the head alone -- the control for 'did backbone training
    buy anything'. A silently-frozen backbone otherwise looks identical."""
    res, _ = _run(tmp_path, tb, tmp_path / "h", "fp", scope="head")
    assert res["scope"] == "head"
    assert res["trainable_params_phase2"] == 13, "12 weights + 1 bias, nothing else"


# ── the gate ─────────────────────────────────────────────────────────────────

def test_gate_verdict_is_paired_against_the_frozen_head():
    """A planted real gain passes; identical scores give delta 0 and must NOT pass."""
    rng = np.random.default_rng(0)
    y = (rng.random(800) < 0.35).astype(int)
    noise = rng.normal(size=800)
    frozen = noise + 0.8 * y
    better = noise + 1.8 * y
    v = finetune.gate_verdict(y, better, frozen, n_boot=400, seed=0)
    assert v["passed"] and v["ci_lo"] > 0 and v["delta"] > 0
    same = finetune.gate_verdict(y, frozen, frozen, n_boot=200, seed=0)
    assert same["delta"] == 0.0 and not same["passed"]


def test_gate_fails_the_job_when_nothing_was_learned(tmp_path, tb):
    """With no training at all the finetuned model IS the frozen head, so the paired
    difference is exactly zero: the gate must fail and the job must exit non-zero, which
    is what keeps an afterok chain from releasing Stage 2."""
    sys.argv, _ = _argv(tmp_path, tb, tmp_path / "g", "fp", phase1_epochs=0,
                        phase2_epochs=0, gate=True, gate_boot=200)
    with pytest.raises(SystemExit) as e:
        finetune.main()
    assert e.value.code != 0
    import json as _json
    verdict = _json.loads((tmp_path / "g" / "gate.json").read_text())
    assert verdict["passed"] is False and verdict["delta"] == 0.0


# ── extract --feature-set ────────────────────────────────────────────────────

def test_feature_set_fit_is_exactly_the_complement_of_the_holdout(tmp_path):
    """`fit` must be train + calib + dev, disjoint from the holdout, and together with it
    the whole split -- the reason Stage 0's features come from scans the holdout does not
    contain. On a split derived the way every replicate's is."""
    from rsqr_eval import extract
    names = [f"S{i:04d}" for i in range(300)]
    base = tmp_path / "base.json"
    base.write_text(__import__("json").dumps(splits.make_base_split(names, 100, seed=3)))
    sp = splits.resolve_split(str(base), 30, 40, seed=3)
    fit = extract.feature_names(sp, "fit")
    ho = extract.feature_names(sp, "holdout")
    assert len(fit) == len(set(fit)), "fit must not repeat a scan"
    assert not (set(fit) & set(ho))
    assert sorted(fit + ho) == sorted(names)
    assert set(fit) == set(extract.feature_names(sp, "train")) | set(
        extract.feature_names(sp, "calib")) | set(extract.feature_names(sp, "dev"))


def test_extract_declares_the_feature_set_choices():
    """The flag must offer exactly the partitions downstream code knows how to read."""
    import inspect
    from rsqr_eval import extract
    src = inspect.getsource(extract.main)
    assert '"holdout", "val", "train", "dev", "calib", "fit"' in src
    assert 'payload["feature_set"]' in src or '"feature_set": np.array(args.feature_set)' in src


# ── how much training each arm gets ──────────────────────────────────────────
#
# Early stopping decides run length, so on a two-arm comparison it decides how much
# training each arm receives. In the first complete chain (jobs 1890/1891) that turned the
# W2A4 endpoint into a comparison of budgets: 1 epoch of backbone updates against 4.7,
# settled by a 0.0013 margin on a val set whose AUROC standard error is ~0.04.

def test_patience_zero_runs_the_whole_budget(tmp_path, tb):
    """`--patience 0` disables early stopping, so every arm gets an identical budget."""
    out = tmp_path / "budget"
    res, _ = _run(tmp_path, tb, out, "fp", patience=0)
    assert res["stop_reason"] == "budget"
    last = [r for r in res["trace"] if r["phase"] == 2][-1]
    assert last["step"] == res["steps_per_epoch"] * 4, "must reach the full budget"


def test_patience_cannot_fire_before_min_epochs(tmp_path, tb):
    """A floor under the stopping rule: with patience 1 the run would stop almost at once,
    but --min-epochs holds it open."""
    res, _ = _run(tmp_path, tb, tmp_path / "floor", "fp", patience=1, min_epochs=3)
    last = [r for r in res["trace"] if r["phase"] == 2][-1]
    assert last["step"] >= res["steps_per_epoch"] * 3


def test_patience_still_fires_after_the_floor(tmp_path, tb):
    """The floor delays the rule, it does not remove it."""
    res, _ = _run(tmp_path, tb, tmp_path / "stop", "fp", patience=1, min_epochs=1,
                  phase2_epochs=8)
    last = [r for r in res["trace"] if r["phase"] == 2][-1]
    assert res["stop_reason"] == "patience"
    assert last["step"] < res["steps_per_epoch"] * 8, "must stop before the budget"


def test_selection_defaults_are_the_post_1891_ones():
    """Pin the defaults: a single noisy dip must not be able to end a run."""
    import argparse, contextlib, io
    ap = argparse.ArgumentParser()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            sys.argv = ["finetune", "--help"]
            finetune.main()
        except SystemExit:
            pass
    src = __import__("inspect").getsource(finetune.main)
    assert '"--window", type=int, default=5' in src
    assert '"--patience", type=int, default=10' in src
    assert '"--min-epochs", type=float, default=2.0' in src


# ── gradient accumulation consumes DISTINCT scans ────────────────────────────

def test_accumulation_consumes_distinct_scans_per_optimizer_step(tb):
    """Each of the `accum_steps` micro-batches in one optimizer step must be a NEW draw
    from the shuffled loader, not the same scan eight times.

    If the loop ever re-forwarded one batch, the effective batch would be 1 with eight
    times the compute, every run would be far noisier than its `effective_batch` field
    claims, and nothing in the loss curve would look wrong. Cheap to assert, impossible to
    spot afterwards.
    """
    from torch.utils.data import DataLoader
    import argparse

    base = tb.build_dataset()
    idx = list(range(DEV, tb.N_SCANS))
    y = tb.build_labels([f"T{i:05d}" for i in range(tb.N_SCANS)])[0][idx, 0]
    seen = []

    class Spy(finetune._Labelled):
        def __getitem__(self, i):
            seen.append(self.indices[i])
            return super().__getitem__(i)

    loader = DataLoader(Spy(base, idx, y), batch_size=1, shuffle=True, num_workers=0)
    model, head = _Tiny(d_in=tb.D_IN, d_out=tb.FEAT_DIM), nn.Linear(tb.FEAT_DIM, 1)
    args = argparse.Namespace(accum_steps=8, window=3, patience=0, collapse_margin=0.05,
                              scope="full", eval_every=1.0)
    opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=1e-4)
    trace = []
    finetune.run_phase(model, head, loader, loader, opt, None, None, None,
                       torch.device("cpu"), False, (), 8, torch.tensor([1.0]), args,
                       total_steps=3, eval_every=99, phase=2, trace=trace,
                       best={"auc": -1e9, "state": None, "step": 0, "stop_reason": "budget"},
                       val_floor=0.0, min_steps=0)

    train_draws = seen[:3 * args.accum_steps]      # validation reuses the same loader
    assert len(train_draws) == 24, "three steps must consume 8 micro-batches each"
    for s in range(3):
        step_draws = train_draws[s * 8:(s + 1) * 8]
        assert len(set(step_draws)) == 8, f"step {s} repeated a scan: {step_draws}"
    assert len(set(train_draws)) == 24, "steps must not re-draw each other's scans"


# ── --early-offsets: a diagnostic, never an endpoint ─────────────────────────
#
# For rare conditions (8-13 val positives) the question is how much the val-selected
# checkpoint differs from the weights a fixed number of evaluations before it. The flag
# must not change anything the run reports, and the weights it scores must be the ones it
# claims to be.

def _states_equal(a, b):
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_early_offsets_leave_the_run_bitwise_identical(tmp_path, tb):
    """Same seed with and without the flag: same checkpoint, same scores, same results."""
    plain, _ = _run(tmp_path, tb, tmp_path / "plain", "fp", lr=1e-3)
    diag, _ = _run(tmp_path, tb, tmp_path / "diag", "fp", lr=1e-3, early_offsets="1,2")
    a = torch.load(tmp_path / "plain" / "checkpoint_best.pt", weights_only=False)
    b = torch.load(tmp_path / "diag" / "checkpoint_best.pt", weights_only=False)
    assert a["step"] == b["step"]
    assert _states_equal(a["student"], b["student"]) and _states_equal(a["head"], b["head"])
    sa = np.load(tmp_path / "plain" / "holdout_scores.npz", allow_pickle=True)
    sb = np.load(tmp_path / "diag" / "holdout_scores.npz", allow_pickle=True)
    for k in ("logits_quant", "logits_fp", "logits_frozen"):
        assert np.array_equal(sa[k], sb[k]), k
    drop = {"provenance"}
    assert {k: v for k, v in plain.items() if k not in drop} == \
        {k: v for k, v in diag.items() if k not in drop}
    assert not (tmp_path / "plain" / "diagnostic_early.json").exists()
    assert (tmp_path / "diag" / "diagnostic_early.json").exists()


def test_early_checkpoint_is_the_weights_k_evaluations_before(tmp_path, tb, monkeypatch):
    """Record the weights at every val evaluation, then check each saved early checkpoint
    against the recording at the step it names -- and that the step is K evals back."""
    import json as _json
    recorded = []
    real_evaluate = finetune.evaluate

    def spy(model, head, loader, *a, **k):
        out = real_evaluate(model, head, loader, *a, **k)
        if len(loader.dataset) == recorded_n_val[0]:
            recorded.append({n: v.detach().cpu().clone()
                             for n, v in model.state_dict().items()})
        return out

    recorded_n_val = [None]
    sys.argv, _ = _argv(tmp_path, tb, tmp_path / "r", "fp", lr=1e-3, early_offsets="1,2",
                        patience=0)
    # val size of the tiny split, with -1 masked: learn it from a dry resolve below
    labels = tb.build_labels([f"T{i:05d}" for i in range(HO, DEV)])[0][:, 0]
    recorded_n_val[0] = int((labels != -1).sum())
    monkeypatch.setattr(finetune, "evaluate", spy)
    finetune.main()

    res = _json.loads((tmp_path / "r" / "results.json").read_text())
    diag = _json.loads((tmp_path / "r" / "diagnostic_early.json").read_text())
    assert len(recorded) == len(res["trace"]), "one recording per val evaluation"
    p2 = [i for i, t in enumerate(res["trace"]) if t["phase"] == 2]
    sel = next(i for i in p2 if res["trace"][i]["step"] == res["best_step"])
    assert [r["requested_offset"] for r in diag["early"]] == [1, 2], "vacuous otherwise"
    for row in diag["early"]:
        k = row["offset_used"]
        i = sel - k
        assert i in p2, "an early checkpoint must come from phase 2"
        assert res["trace"][i]["step"] == row["step"]
        assert row["val_auc"] == res["trace"][i]["val_auc"]
        ck = torch.load(tmp_path / "r" / f"checkpoint_early{row['requested_offset']}.pt",
                        weights_only=False)
        assert ck["step"] == row["step"]
        assert _states_equal(ck["student"], recorded[i])


def test_early_offsets_clamp_and_say_so():
    """Too little history: use the oldest snapshot and record the offset actually used."""
    from collections import deque
    hist = deque([{"step": s, "val_auc": 0.5, "val_auc_smoothed": 0.5, "state": s}
                  for s in (10, 20)], maxlen=4)
    e = finetune.early_from_history(hist, [1, 4])
    assert e[1]["step"] == 20 and not e[1]["clamped"] and e[1]["offset_used"] == 1
    assert e[4]["step"] == 10 and e[4]["clamped"] and e[4]["offset_used"] == 2
    assert finetune.early_from_history(deque(maxlen=4), [1]) == {}
    assert finetune.parse_offsets("4, 2,2") == [2, 4]
    with pytest.raises(SystemExit):
        finetune.parse_offsets("0")


def test_early_offsets_survive_a_crash_in_scoring(tmp_path, tb, monkeypatch):
    """The early checkpoints are saved with the best one, so a rescore reproduces them."""
    out = tmp_path / "w2a4"
    _run(tmp_path, tb, out, "w2a4", lr=1e-3, early_offsets="2")
    first = (out / "diagnostic_early.json").read_text()
    _crash_in_scoring(out)
    (out / "diagnostic_early.json").unlink()

    def no_training(*a, **k):
        raise AssertionError("a resumed run must not train")
    monkeypatch.setattr(finetune, "run_phase", no_training)
    _run(tmp_path, tb, out, "w2a4", lr=1e-3, early_offsets="2")
    assert (out / "diagnostic_early.json").read_text() == first


def test_unset_early_offsets_keep_old_states_resumable():
    """A state file from before the flag has no early_offsets in its signature."""
    import argparse
    a = argparse.Namespace(lr=1e-5, early_offsets="", out="x")
    b = argparse.Namespace(lr=1e-5, early_offsets="2,4", out="x")
    assert "early_offsets" not in finetune.run_signature(a)
    assert finetune.run_signature(b)["early_offsets"] == "2,4"


# ── split stamps (METHOD H) ──────────────────────────────────────────────────

def test_fit_head_refuses_a_split_from_another_partition(tmp_path):
    """Feature files of one split, --split of another: the train names would come from a
    different partition, and the head would be fit across that boundary."""
    X, y = _separable(n=400, d=8, seed=7)
    fit_names = [f"F{i:04d}" for i in range(200)]
    ho_names = [f"H{i:04d}" for i in range(200)]
    _, sid = _write_split(tmp_path / "a.json", fit_names, [], [], ho_names)
    other, _ = _write_split(tmp_path / "b.json", fit_names[:150], fit_names[150:], [],
                            ho_names)
    _write_features(tmp_path / "fit.npz", fit_names, {"teacher__fp": X[:200]}, y[:200],
                    split_id=sid)
    _write_features(tmp_path / "ho.npz", ho_names, {"teacher__fp": X[200:]}, y[200:],
                    feature_set="holdout", split_id=sid)
    sys.argv = ["fit_head", "--split", str(other),
                "--fit-features", str(tmp_path / "fit.npz"),
                "--holdout-features", str(tmp_path / "ho.npz"),
                "--condition", "renal_cyst", "--out", str(tmp_path / "s0")]
    with pytest.raises(SystemExit, match="another partition"):
        fit_head.main()


def test_finetune_refuses_a_head_without_a_split_stamp(tmp_path, tb):
    argv, _ = _argv(tmp_path, tb, tmp_path / "x", "fp")
    head = argv[argv.index("--head-init") + 1]
    blob = dict(np.load(head, allow_pickle=True))
    blob.pop("split_id")
    np.savez(head, **blob)
    sys.argv = argv
    with pytest.raises(SystemExit, match="carries no split_id"):
        finetune.main()


def test_finetune_refuses_a_ptq_dir_from_another_split(tmp_path, tb):
    """The Stage-0 policy and calibration must have been selected under --split."""
    argv, _ = _argv(tmp_path, tb, tmp_path / "x", "w4a4")
    ptq_dir = argv[argv.index("--ptq-dir") + 1]
    s = splits.load_ptq_split(os.path.join(ptq_dir, "ptq_split.json"))
    s["calib_names"], s["dev_names"] = s["dev_names"], s["calib_names"]
    splits.write_ptq_split(s, os.path.join(ptq_dir, "ptq_split.json"))
    sys.argv = argv
    with pytest.raises(SystemExit, match="was selected under split"):
        finetune.main()
    os.remove(os.path.join(ptq_dir, "ptq_split.json"))
    with pytest.raises(SystemExit, match="cannot be verified"):
        finetune.main()



def test_fit_head_refuses_fit_and_holdout_files_of_different_splits(tmp_path):
    X, y = _separable(n=400, d=8, seed=7)
    fit_names = [f"F{i:04d}" for i in range(200)]
    ho_names = [f"H{i:04d}" for i in range(200)]
    split, sid = _write_split(tmp_path / "a.json", fit_names, [], [], ho_names)
    _write_features(tmp_path / "fit.npz", fit_names, {"teacher__fp": X[:200]}, y[:200],
                    split_id="another_split")
    _write_features(tmp_path / "ho.npz", ho_names, {"teacher__fp": X[200:]}, y[200:],
                    feature_set="holdout", split_id=sid)
    sys.argv = ["fit_head", "--split", str(split), "--fit-features", str(tmp_path / "fit.npz"),
                "--holdout-features", str(tmp_path / "ho.npz"), "--condition", "renal_cyst",
                "--out", str(tmp_path / "s0")]
    with pytest.raises(SystemExit, match="different partitions"):
        fit_head.main()


def test_fit_head_stamps_the_head_with_the_split_id(tmp_path):
    """The head fit_head writes is the one finetune checks against --split."""
    X, y = _separable(n=400, d=8, seed=8)
    fit_names = [f"F{i:04d}" for i in range(200)]
    ho_names = [f"H{i:04d}" for i in range(200)]
    split, sid = _write_split(tmp_path / "a.json", fit_names, [], [], ho_names)
    _write_features(tmp_path / "fit.npz", fit_names, {"teacher__fp": X[:200]}, y[:200],
                    split_id=sid)
    _write_features(tmp_path / "ho.npz", ho_names, {"teacher__fp": X[200:]}, y[200:],
                    feature_set="holdout", split_id=sid)
    sys.argv = ["fit_head", "--split", str(split), "--fit-features", str(tmp_path / "fit.npz"),
                "--holdout-features", str(tmp_path / "ho.npz"), "--condition", "renal_cyst",
                "--out", str(tmp_path / "s0"), "--folds", "3", "--repeats", "1"]
    fit_head.main()
    heads = sorted((tmp_path / "s0").glob("head_*.npz"))
    assert heads
    for f in heads:
        assert finetune.head_meta(str(f))[3] == sid


def test_finetune_refuses_a_head_of_another_split(tmp_path, tb):
    argv, _ = _argv(tmp_path, tb, tmp_path / "x", "fp")
    head = argv[argv.index("--head-init") + 1]
    blob = dict(np.load(head, allow_pickle=True))
    blob["split_id"] = np.array("0123456789ab")
    np.savez(head, **blob)
    sys.argv = argv
    with pytest.raises(SystemExit, match="was fit under split"):
        finetune.main()


def _two_arms(tmp_path, auc_frozen):
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.4).astype(int)
    s = rng.normal(size=300) + y
    for arm, init in (("teacher", "runs/p/T_star.pt"),
                      ("student", "runs/p/s_x/checkpoint_best.pt")):
        d = _write_run(str(tmp_path / f"a_{arm}"), init, "w4a4", y, s, floor=0.70)
        p = os.path.join(d, "holdout_scores.npz")
        z = dict(np.load(p))
        if auc_frozen is None:
            z.pop("auc_frozen")
        else:
            z["auc_frozen"] = np.float64(auc_frozen)
        np.savez(p, **z)
    sys.argv = ["analyze_ft", "--runs", str(tmp_path / "a_*"), "--out", str(tmp_path / "rep"),
                "--n-boot", "50"]


def test_analyze_ft_baseline_is_the_in_run_frozen_head(tmp_path):
    """Stage 0's floor is only the reproduction reference; the baseline is auc_frozen."""
    import pandas as pd
    from rsqr_eval import analyze_ft
    _two_arms(tmp_path, 0.75)
    analyze_ft.main()
    df = pd.read_csv(tmp_path / "rep" / "finetune_runs.csv")
    assert np.allclose(df["frozen_head_floor"], 0.75)
    assert np.allclose(df["stage0_floor"], 0.70)


def test_analyze_ft_refuses_a_run_without_the_in_run_floor(tmp_path):
    from rsqr_eval import analyze_ft
    _two_arms(tmp_path, None)
    with pytest.raises(KeyError):
        analyze_ft.main()


def _base_split(tmp_path, tb):
    ds = tb.build_dataset()
    names = [tb.sample_name(ds, i) for i in range(len(ds))]
    path = tmp_path / "base.json"
    path.write_text(__import__("json").dumps(
        splits.make_base_split(names, len(names) // 3, seed=1)))
    return str(path)


def test_fold_bn_on_a_base_split_needs_the_split_seed(tmp_path, monkeypatch, tb):
    from rsqr_eval import fold_bn
    monkeypatch.setitem(sys.modules, "rsqr_eval.models.tiny_x", tb)
    monkeypatch.setattr(sys, "argv", ["fold_bn", "--model", "tiny_x",
                                      "--split", _base_split(tmp_path, tb),
                                      "--out", str(tmp_path / "T"), "--allow-cpu"])
    with pytest.raises(SystemExit, match="there is no default"):
        fold_bn.main()


def test_extract_on_a_base_split_needs_the_split_seed(tmp_path, monkeypatch, tb):
    """The split is resolved before any CUDA work, so the GPU guard is stubbed."""
    from rsqr_eval import extract
    monkeypatch.setattr(extract.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "argv", ["extract", "--model", "_fixtures.tiny_backbone",
                                      "--split", _base_split(tmp_path, tb),
                                      "--out", str(tmp_path / "E"), "--ckpt", "teacher"])
    with pytest.raises(SystemExit, match="there is no default"):
        extract.main()


def test_extract_refuses_to_reuse_a_policy_without_its_split(tmp_path, monkeypatch, tb):
    """A copied calibration/ or ptq_selected.json is trusted only beside the ptq_split.json
    it was selected under (METHOD H)."""
    from rsqr_eval import extract
    split, _ = _tiny_split(tmp_path, tb)
    out = tmp_path / "E"
    (out / "calibration").mkdir(parents=True)
    monkeypatch.setattr(extract.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "argv", ["extract", "--model", "_fixtures.tiny_backbone",
                                      "--split", str(split), "--out", str(out),
                                      "--ckpt", "teacher"])
    with pytest.raises(SystemExit, match="no ptq_split.json"):
        extract.main()


def test_train_refuses_a_seed_the_split_was_not_carved_with(tmp_path, monkeypatch, tb):
    """METHOD C8: one replicate seed carves the split and seeds training."""
    from rsqr_eval import train
    split, _ = _tiny_split(tmp_path, tb)          # carved with seed 0
    monkeypatch.setattr(sys, "argv", ["train", "--model", "_fixtures.tiny_backbone",
                                      "--split", str(split), "--seed", "4",
                                      "--out", str(tmp_path / "s")])
    with pytest.raises(SystemExit, match="carved with seed 0"):
        train.main()



# ── unit A: fp32 scoring (B8), selected-step ranges (E6), frozen mse ranges (E7) ────

def test_every_scored_pass_runs_in_fp32(tb):
    """METHOD B8: evaluate never autocasts, whatever precision training runs in."""
    flags = []
    real = finetune._forward

    def spy(model, x, ctx, use_amp):
        flags.append(use_amp)
        return real(model, x, ctx, use_amp)

    m = tb.build_model(None).eval()
    head = nn.Linear(m(torch.stack([tb.build_dataset()[0][0]])).shape[1], 1)
    xs = torch.stack([tb.build_dataset()[i][0] for i in range(8)])
    loader = [(xs, torch.tensor([0, 1] * 4))]
    import unittest.mock as um
    with um.patch.object(finetune, "_forward", spy):
        finetune.evaluate(m, head, loader, None, None, torch.device("cpu"), (), 8,
                          torch.tensor([1.0]))
    assert flags == [False]
    import inspect
    assert "use_amp" not in inspect.signature(finetune.evaluate).parameters


def _ranges_by_call(monkeypatch, falling_val=False):
    """Observer ranges seen by every evaluate() call, in order, with the loader size.

    `falling_val` replaces each validation AUROC after step 0 by a slowly falling value,
    so the selected checkpoint is early and training continues past it."""
    calls = []
    real = finetune.evaluate

    def spy(model, head, loader, spec, observers, *a, **k):
        calls.append((len(loader.dataset), finetune.snapshot_ranges(observers)))
        out = real(model, head, loader, spec, observers, *a, **k)
        if falling_val and len(calls) > 2 and len(loader.dataset) == calls[0][0]:
            out = (out[0], 0.99 - 0.001 * len(calls), out[2], out[3])
        return out

    monkeypatch.setattr(finetune, "evaluate", spy)
    return calls


def test_the_holdout_is_scored_with_the_selected_steps_ranges(tmp_path, tb, monkeypatch):
    """METHOD E6: restore the weights AND the observer ranges the selected checkpoint was
    validated with; the archive scored with the end-of-training ranges."""
    import json as _json
    calls = _ranges_by_call(monkeypatch, falling_val=True)
    sys.argv, _ = _argv(tmp_path, tb, tmp_path / "e6", "w2a4", lr=1e-3, patience=0)
    finetune.main()
    res = _json.loads((tmp_path / "e6" / "results.json").read_text())
    n_val = calls[0][0]
    val = [r for n, r in calls[2:] if n == n_val]       # after the two step-0 passes
    trace = [t for t in res["trace"] if t["phase"] != 0]   # phase 0 is the step-0 record
    assert len(val) == len(trace)
    sel = next(i for i, t in enumerate(trace) if t["phase"] == 2
               and t["step"] == res["best_step"])
    holdout = [r for n, r in calls[2:] if n != n_val]
    assert holdout[0] == val[sel], "holdout must be scored with the selected step's ranges"
    assert val[sel] != val[-1], "vacuous: the ranges did not move after the selected step"
    state = torch.load(tmp_path / "e6" / finetune.TRAIN_STATE, weights_only=False)
    assert state["observers"] == val[sel]


def test_early_checkpoints_carry_and_use_their_own_ranges(tmp_path, tb, monkeypatch):
    calls = _ranges_by_call(monkeypatch, falling_val=True)
    sys.argv, _ = _argv(tmp_path, tb, tmp_path / "eo", "w2a4", lr=1e-3, patience=0,
                        early_offsets="2")
    finetune.main()
    import json as _json
    ck = torch.load(tmp_path / "eo" / "checkpoint_early2.pt", weights_only=False)
    res = _json.loads((tmp_path / "eo" / "results.json").read_text())
    n_val = calls[0][0]
    val = [r for n, r in calls[2:] if n == n_val]
    steps = [t["step"] for t in res["trace"] if t["phase"] != 0]
    assert len(val) == len(steps)
    own = val[max(i for i, st in enumerate(steps) if st == ck["step"])]
    assert ck["observers"] == own, "the ranges its own validation pass used"
    selected = calls[-3][1]                  # holdout quant, holdout fp, then the early one
    assert calls[-1][1] == ck["observers"], "the early checkpoint is scored with its ranges"
    assert ck["observers"] != selected, "vacuous: same ranges as the selected checkpoint"


def test_an_mse_activation_clip_keeps_stage0_ranges_frozen(tmp_path, tb):
    """METHOD E7 (open question 5): no observer can track an mse clip, so the ranges stay
    at Stage 0's calibrated values for the whole run; a percentile clip tracks them."""
    import json as _json
    from rsqr.ptq import Calibration, QuantSpec
    (tmp_path / "m").mkdir()
    (tmp_path / "p").mkdir()
    res, _ = _run(tmp_path / "m", tb, tmp_path / "m" / "out", "w4a4", lr=1e-3,
                  a_policy="mse", patience=0)
    assert res["activation_ranges"] == "frozen"
    calib = Calibration.load(str(tmp_path / "m" / "ptq" / "calibration" / "teacher.npz"))
    spec = QuantSpec(**res["quant_spec"])
    want = {k: tuple(h.range_for(spec)) for k, h in calib.hists.items()}
    state = torch.load(tmp_path / "m" / "out" / finetune.TRAIN_STATE, weights_only=False)
    assert {k: tuple(v) for k, v in state["observers"].items()} == want
    res2, _ = _run(tmp_path / "p", tb, tmp_path / "p" / "out", "w4a4", lr=1e-3, patience=0)
    assert res2["activation_ranges"] == "tracked"
    state2 = torch.load(tmp_path / "p" / "out" / finetune.TRAIN_STATE, weights_only=False)
    calib2 = Calibration.load(str(tmp_path / "p" / "ptq" / "calibration" / "teacher.npz"))
    spec2 = QuantSpec(**res2["quant_spec"])
    assert {k: tuple(v) for k, v in state2["observers"].items()} != {
        k: tuple(h.range_for(spec2)) for k, h in calib2.hists.items()}


def test_outputs_carry_the_split_id_and_the_seed_is_required(tmp_path, tb):
    import json as _json
    res, _ = _run(tmp_path, tb, tmp_path / "s", "fp", lr=1e-3)
    sid = splits.load_ptq_split(str(tmp_path / "ptq_split.json"))["split_id"]
    assert res["split_id"] == sid
    assert str(np.load(tmp_path / "s" / "holdout_scores.npz")["split_id"]) == sid
    argv, _ = _argv(tmp_path, tb, tmp_path / "t", "fp")
    i = argv.index("--seed")
    sys.argv = argv[:i] + argv[i + 2:]
    with pytest.raises(SystemExit):
        finetune.main()



def test_an_early_checkpoint_between_two_bests_keeps_its_own_ranges(tmp_path, tb, monkeypatch):
    """E6 for the diagnostic: an early checkpoint that was NOT a best, taken while an
    earlier best existed, must still carry the ranges of its own validation pass -- not the
    earlier best's. Window 1 and a sawtooth val AUROC put the early step between two bests."""
    import json as _json
    calls = []
    real = finetune.evaluate

    def spy(model, head, loader, spec, observers, *a, **k):
        calls.append((len(loader.dataset), finetune.snapshot_ranges(observers)))
        out = real(model, head, loader, spec, observers, *a, **k)
        if len(calls) > 2 and len(loader.dataset) == calls[0][0]:
            i = len(calls)
            out = (out[0], 0.95 + 0.0001 * i + (0.03 if i % 3 == 0 else 0.0), out[2], out[3])
        return out

    monkeypatch.setattr(finetune, "evaluate", spy)
    sys.argv, _ = _argv(tmp_path, tb, tmp_path / "saw", "w2a4", lr=1e-3, patience=0,
                        window=1, early_offsets="2")
    finetune.main()
    res = _json.loads((tmp_path / "saw" / "results.json").read_text())
    ck = torch.load(tmp_path / "saw" / "checkpoint_early2.pt", weights_only=False)
    n_val = calls[0][0]
    val = [r for n, r in calls[2:] if n == n_val]
    trace = [t for t in res["trace"] if t["phase"] != 0]
    i_early = max(i for i, t in enumerate(trace) if t["step"] == ck["step"])
    p2 = [i for i, t in enumerate(trace) if t["phase"] == 2]
    bests = [i for i in p2 if trace[i]["val_auc"] == max(trace[j]["val_auc"]
                                                           for j in p2 if j <= i)]
    earlier = [i for i in bests if i < i_early]
    assert i_early not in bests and earlier, "vacuous: the early step must sit between bests"
    assert ck["observers"] == val[i_early]
    assert ck["observers"] != val[earlier[-1]]

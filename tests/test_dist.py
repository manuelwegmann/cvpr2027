"""Several GPUs computing one batch (rsqr.dist, METHOD §3), checked on CPU with gloo.

The claim under test: G processes at batch 1 each compute what one process computes at batch
G. tests/_dist_toy.py runs the same rsqr.fit (private BN, MSE weight clip, observers,
attention) both ways; the trained weights, every private BN statistic, every observer range,
the teacher cache and the loss curve must agree to float rounding. A float-rounding level
difference (summation order across processes) is expected; a wrong batch statistic, a
missing gradient average or a different data order is not, and moves these numbers far more.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKER = str(ROOT / "tests" / "_dist_toy.py")


def _run(out, mode, g, *extra, check=True):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "RSQR_PROGRESS_INTERVAL": "0",
           "PYTHONPATH": str(ROOT)}
    if mode == "single":
        cmd = [sys.executable, WORKER, "--out", str(out), "--mode", mode, "--g", str(g), *extra]
    else:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc-per-node={g}", WORKER, "--out", str(out), "--mode", mode, *extra]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900)
    if check and p.returncode != 0:
        raise AssertionError(f"{mode} failed:\n{p.stdout[-3000:]}\n{p.stderr[-6000:]}")
    return p


@pytest.mark.parametrize("g", [2, 4])
def test_dist_pieces_match_their_one_process_definitions(tmp_path, g):
    _run(tmp_path, "units", g)
    r = json.load(open(tmp_path / "units.json"))
    assert r["stride_subsample"], "the observer subsample differs from the whole batch's"
    assert r["bn_out"] < 1e-5 and r["bn_grad"] < 1e-6 and r["bn_running"] < 1e-6, r
    assert r["reduce_grads"] and r["share"] and r["gather_rows"] and \
        r["check_identical_raises"], r


@pytest.fixture(scope="module", params=[2, 4])
def both(request, tmp_path_factory):
    g = request.param
    base = tmp_path_factory.mktemp(f"g{g}")
    _run(base / "single", "single", g)
    _run(base / "several", "several", g)
    load = lambda d: (torch.load(d / "final.pt", weights_only=False),  # noqa: E731
                      json.load(open(d / "results.json")),
                      torch.load(d / "cache.pt", weights_only=True))
    return g, load(base / "single"), load(base / "several")


LR, STEPS = 1e-3, 6                     # as in tests/_dist_toy.py


def _rel(a, b):
    return float((a - b).abs().max()) / (float(a.abs().max()) + 1e-30)


def test_every_steps_gradient_is_the_whole_batchs(both):
    """The applied gradient (after the average over processes) equals the one-process batch
    gradient. Step 0 starts from the same state in both runs: equal to float rounding (1e-5
    of each tensor's scale). Later steps start from states that differ by rounding, which
    fake quantization (rounding jumps) and Adam (it scales a gradient of pure rounding noise
    to a full step) let grow: equal to 1e-2. A different batch, cell, BN statistic or a
    missing average gives differences of order 1."""
    g, (one, _, _), (many, _, _) = both
    assert len(one["grads"]) == len(many["grads"]) == STEPS
    for t, (a, b) in enumerate(zip(one["grads"], many["grads"])):
        assert a.keys() == b.keys()
        tol = 1e-5 if t == 0 else 1e-2
        for k in a:
            assert _rel(a[k], b[k]) <= tol, (t, k, _rel(a[k], b[k]))


def test_several_processes_train_the_same_student_as_one_batch(both):
    """Weights agree to 1e-2 of how far training moved them (see the gradient test), except
    where the gradient itself is rounding noise (|g| at most 1e-8 of its tensor's largest at
    every step; e.g. the attention key bias, whose gradient is analytically ~0): Adam turns
    such a gradient into a step of up to the learning rate, so there they may differ by up to
    LR per step. Private BN statistics agree to 1e-3."""
    g, (one, res1, _), (many, resg, _) = both
    s1, sg, init = one["state"], many["state"], one["init"]
    assert s1.keys() == sg.keys()
    for k in s1:
        if not s1[k].is_floating_point():
            assert torch.equal(s1[k], sg[k]), k
            continue
        d = (s1[k] - sg[k]).abs()
        if k in one["grads"][0]:                                   # a trained weight
            moved = float((s1[k] - init[k]).abs().max())
            ok = d <= 1e-2 * moved + 1e-7
            G = torch.stack([gr[k] for gr in one["grads"]]).abs()
            ok |= (G <= 1e-8 * G.max()).all(0) & (d <= LR * STEPS)
        else:                                                      # statistics, frozen
            ok = d <= 1e-3 * s1[k].abs() + 1e-6
        assert bool(ok.all()), (k, float(d.max()))
    # and the weights moved: the comparison is not between two untouched copies
    init = one["init"]
    assert any(not torch.equal(s1[k], init[k]) for k in s1 if k.endswith("weight"))


def test_private_statistics_updated_once_per_step_over_the_whole_batch(both):
    """The drawn cells' private statistics moved, the undrawn ones and the published ones did
    not, in both runs alike (the cell sequence is rank 0's, seeded alike)."""
    g, (one, _, _), (many, _, _) = both
    s1, sg = one["state"], many["state"]
    moved = lambda s, k: not torch.allclose(s[k], s[k.rsplit(".", 1)[0] + (  # noqa: E731
        ".running_mean" if ".mean_w" in k else ".running_var")])
    cells1 = {k for k in s1 if (".mean_w" in k or ".var_w" in k) and moved(s1, k)}
    cellsg = {k for k in sg if (".mean_w" in k or ".var_w" in k) and moved(sg, k)}
    assert cells1 and cells1 == cellsg


def test_observer_ranges_match(both):
    g, (one, _, _), (many, _, _) = both
    r1, rg = one["observers"]["ranges"], many["observers"]["ranges"]
    assert r1.keys() == rg.keys() and any(k.endswith("::q") for k in r1)   # attention too
    for k in r1:
        for e in ("lo", "hi"):
            a, b = r1[k][e], rg[k][e]
            assert abs(a - b) <= 1e-3 * max(1.0, abs(a)), (k, e, a, b)


def test_teacher_cache_and_losses_match(both):
    g, (_, res1, c1), (_, resg, cg) = both
    assert torch.allclose(c1, cg, rtol=1e-5, atol=1e-6)
    assert resg["world_size"] == g and resg["global_batch"] == g
    assert [r.get("step") for r in res1["loss_curve"]] == [r.get("step") for r in resg["loss_curve"]]
    for a, b in zip(res1["loss_curve"], resg["loss_curve"]):
        for k in ("train_loss", "val_loss", "val_fp_cos", "val_fp_cos_centred"):
            if a.get(k) is not None:
                assert abs(a[k] - b[k]) < 1e-4, (k, a[k], b[k])
    assert all("timing" in r for r in resg["loss_curve"])
    assert all(len(r["timing"]["step_s"]) == 3 for r in resg["loss_curve"][1:])
    assert "world_size" not in res1                     # one process: results.json as before


def test_a_rank_that_drifts_stops_the_run(tmp_path):
    p = _run(tmp_path, "several", 2, "--perturb", check=False)
    assert p.returncode != 0
    assert "differ from rank 0" in p.stderr


# ── the test can tell: deliberately wrong variants ─────────────────────────

def test_batch_one_bn_on_each_rank_is_stopped_by_the_guard(tmp_path):
    """Each rank normalising with its own scan's statistics (what batch 1 does) leaves the
    ranks with different private statistics after the first step: the per-step guard
    stops the run."""
    p = _run(tmp_path, "several", 2, "--mutate", "local_bn", check=False)
    assert p.returncode != 0 and "differ from rank 0" in p.stderr


@pytest.mark.parametrize("kind", ["grad_sum", "same_scan"])
def test_a_wrong_gradient_or_batch_fails_the_gradient_comparison(tmp_path, kind):
    """Gradients summed instead of averaged, or every rank on the same scan: the ranks stay
    identical (the guard is silent), and the comparison with one process must fail."""
    _run(tmp_path / "single", "single", 2)
    _run(tmp_path / "several", "several", 2, "--mutate", kind)
    a = torch.load(tmp_path / "single" / "final.pt", weights_only=False)["grads"][0]
    b = torch.load(tmp_path / "several" / "final.pt", weights_only=False)["grads"][0]
    assert max(_rel(a[k], b[k]) for k in a) > 0.05

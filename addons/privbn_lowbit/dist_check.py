"""Two-GPU check of the several-GPU Pillar-0 training (METHOD §3), before the 8-GPU smoke.
Run under torchrun with 2 processes (submit_pillar0_check.sh). Writes
<out>/dist_check/report.json and fails the job if any check fails.

A. The rsqr.dist pieces on GPU (NCCL), against what one GPU holding the whole batch
   computes: torch's SyncBatchNorm kernel (the CUDA path of private BN; CPU tests cover the
   reference implementation) in fp32 and under bf16 autocast, the observer subsample,
   gather / share. Small tensors, seconds.
B. Pillar-0 itself on 2 GPUs (batch 2, one scan each): STEPS optimizer steps of rsqr.fit with
   the add-on's quantizer (MSE clip shared across GPUs), private BN, observers seeded on 2
   batches, validation on 70 es scans (35 cells x 2). On top of rsqr.fit's own guard
   (every GPU's weights, statistics and ranges compared after every step), every private
   BN update is recomputed independently: forward hooks sum each BN's input over its
   channels in float64 on each GPU, the sums are combined, and the cell's running
   statistics after the step must equal (1 - m) * before + m * (batch mean, unbiased batch
   variance) of the whole batch; the same comparison against this GPU's scan alone shows
   how far a per-scan (batch 1) update would be. Then NOUPD_STEPS steps of the no-update
   mirror (the optimizer's step removed), which must leave the weights bitwise unchanged.
   Measured: s/step, time waiting for data, peak GPU memory, the job's peak host memory,
   teacher-cache and validation times.
C. Extraction cost on one GPU (rank 0): N_EXTRACT scans through the trained check student
   as `extract --ranges observers` runs them (fp32, fp + the four evaluation cells).
"""
import argparse
import json
import os
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import private_bn as pbn
import privbn_lowbit as P

STEPS, NOUPD_STEPS, N_ES_CHECK, N_EXTRACT = 8, 4, 70, 6
TOL_MEAN, TOL_VAR = 1e-3, 1e-3       # BN update: |error| / published sigma, relative var


def part_a(dev):
    """rsqr.dist on GPU against the whole batch on one GPU."""
    from rsqr import dist as D
    r, g, res = D.rank(), D.world(), {}
    torch.manual_seed(5)
    x = (torch.randn(g, 64, 24, 24, 24, device=dev) * 1.7 + 0.4)
    wt = torch.linspace(-1, 1, x.numel(), device=dev).view_as(x)
    w, b = torch.rand(64, device=dev) + 0.5, torch.randn(64, device=dev) * 0.1
    rm0, rv0 = torch.randn(64, device=dev) * 0.2, torch.rand(64, device=dev) + 0.5
    for name, amp in (("fp32", False), ("bf16", True)):
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if amp else nullcontext()
        xin = x.to(torch.bfloat16) if amp else x
        xw = xin.detach().clone().requires_grad_(True)
        rm, rv = rm0.clone(), rv0.clone()
        with ctx:
            y = F.batch_norm(xw, rm, rv, w, b, True, 0.1, 1e-4)
        (y.float() * wt).sum().backward()
        out = {}
        for path in ("kernel", "reference"):
            xs = xin[r:r + 1].detach().clone().requires_grad_(True)
            rm2, rv2 = rm0.clone(), rv0.clone()
            fn = D.sync_batch_norm if path == "kernel" else D._reference_sync_batch_norm
            with ctx:
                ys = fn(xs, w, b, rm2, rv2, 1e-4, 0.1)
            (ys.float() * wt[r:r + 1]).sum().backward()
            out[path] = {
                "out": float((ys.float() - y.float()[r:r + 1]).abs().max()),
                "grad": float((xs.grad.float() - xw.grad.float()[r:r + 1]).abs().max() /
                              xw.grad.float().abs().max()),
                "running_mean": float((rm2 - rm).abs().max() / rv.sqrt().min()),
                "running_var": float(((rv2 - rv).abs() / rv).max())}
        res[name] = out
    tol = {"fp32": 1e-4, "bf16": 2e-2}
    res["bn_ok"] = all(v <= tol[n] for n in ("fp32", "bf16") for p in res[n].values()
                       for v in p.values())
    ok = True
    for n, cap, dt in ((100003, 4096, torch.bfloat16), (5000, 1 << 22, torch.float32)):
        whole = torch.randn(g * n, device=dev).to(dt)
        got = D.stride_subsample(whole[r * n:(r + 1) * n], cap)
        want = whole[::(whole.numel() // cap) + 1] if whole.numel() > cap else whole
        ok &= torch.equal(got, want)
    res["subsample_ok"] = bool(ok)
    rows = D.gather_rows(torch.full((r + 2, 3), float(r), device=dev))
    vals = D.share([lambda i=i: torch.full((4, 1), i + 0.5, device=dev) for i in range(5)],
                   [torch.Size((4, 1))] * 5, torch.float32, dev)
    res["gather_share_ok"] = [t.shape[0] for t in rows] == [i + 2 for i in range(g)] and \
        all(torch.equal(v, torch.full((4, 1), i + 0.5, device=dev)) for i, v in enumerate(vals))
    return res


class BNCheck:
    """Recompute every private BN update of the training forward (see module docstring)."""

    def __init__(self):
        self.student, self.rows, self.acc = None, [], {}

    def attach(self, student):
        if self.student is student:
            return
        self.student = student
        self.bns = [(n, m) for n, m in student.named_modules() if isinstance(m, pbn.PrivateBN)]
        for n, m in self.bns:
            m.register_forward_pre_hook(self._hook(n))
        self.prev = self._snap()

    def _snap(self):
        return {n: {c: tuple(t.detach().double().clone() for t in m.stats(c)) for c in m.cells}
                for n, m in self.bns}

    def _hook(self, name):
        def f(m, inp):
            if not (m.training and pbn.Cell.now is not None and torch.is_grad_enabled()):
                return
            x = inp[0].detach()
            dims = [0] + list(range(2, x.dim()))
            s = x.sum(dims, dtype=torch.float64)
            ss = (x.float() ** 2).sum(dims, dtype=torch.float64)
            self.acc[name] = (tuple(pbn.Cell.now), s, ss, float(x.numel() // x.shape[1]))
        return f

    def after_step(self):
        import torch.distributed as tdist
        now, row = self._snap(), {"err_mean": 0.0, "err_var": 0.0, "local_mean": 0.0,
                                  "local_var": 0.0, "others_unchanged": True}
        for name, m in self.bns:
            c, s, ss, n = self.acc[name]
            loc = torch.cat([s, ss, torch.tensor([n], dtype=torch.float64, device=s.device)])
            tot = loc.clone()
            tdist.all_reduce(tot)
            pm, pv = self.prev[name][c]
            sd = pv.sqrt()
            for which, t in (("", tot), ("local_", loc)):
                C = s.numel()
                N = t[-1]
                mu = t[:C] / N
                var = (t[C:2 * C] / N - mu * mu) * N / (N - 1)
                em = (1 - m.momentum) * pm + m.momentum * mu
                ev = (1 - m.momentum) * pv + m.momentum * var
                am, av = now[name][c]
                k1 = "err_mean" if not which else "local_mean"
                k2 = "err_var" if not which else "local_var"
                row[k1] = max(row[k1], float(((am - em).abs() / sd).max()))
                row[k2] = max(row[k2], float(((av - ev).abs() / ev).max()))
            for cc in m.cells:
                if cc != c and not all(torch.equal(a, b) for a, b in
                                       zip(now[name][cc], self.prev[name][cc])):
                    row["others_unchanged"] = False
            row["cell"] = list(c)
        self.rows.append(row)
        self.prev, self.acc = now, {}


def _scans(names):
    from bbc import models
    from bbc.extract import _Scans
    return _Scans(names, P._paths(), models.get(P.BACKBONE).preprocess)


def part_b(args, lists, odir, dev, build=None, scans=_scans):
    """Pillar-0 on 2 GPUs: STEPS steps (BN updates recomputed), then the no-update mirror.
    `build` and `scans` (model and dataset makers) are replaced by the CPU test."""
    from rsqr import dist as D
    rf = P._fit()
    build = build or (lambda: P.build("student"))
    cuda = dev.type == "cuda"
    train = lists["train"][:STEPS * P.WORLD]
    es = lists["es"][:N_ES_CHECK]
    P.patch_fit()
    rf._OBS_INIT_BATCHES = 2
    chk = BNCheck()
    ctx0 = rf._quant_ctx

    def ctx(student, *a, **kw):
        chk.attach(student)
        return ctx0(student, *a, **kw)
    rf._quant_ctx = ctx
    adam = torch.optim.Adam

    class CheckAdam(adam):
        def step(self, closure=None):
            out = super().step(closure)
            chk.after_step()
            return out
    out = {}
    for phase, steps, no_upd in (("student", STEPS, False), ("noupdate", NOUPD_STEPS, True)):
        pdir = odir / phase
        pdir.mkdir(parents=True, exist_ok=True)
        if no_upd and D.is_main():       # the student phase's cache: same scans, same key
            for f in ("teacher_cache.pt", "teacher_cache.pt.key"):
                shutil.copy2(odir / "student" / f, pdir / f)
        D.check_identical(torch.zeros(1, device=dev), "barrier")
        P.WRANGE.reset()
        model = build()
        ref = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        torch.optim.Adam = CheckAdam if not no_upd else adam
        t0 = time.time()
        try:
            with (P.no_weight_updates() if no_upd else nullcontext({})) as rec:
                # Both phases over the same scans (so the mirror reuses the cache); the
                # mirror stops after its first NOUPD_STEPS steps.
                st = rf.fit(model, scans(train),
                            w_bits=P.W_GRID, a_bits=P.A_GRID, lr=P.LR, batch_size=1,
                            n_train=len(train), max_steps=steps, val_every=steps,
                            val_window=2, val_dataset=scans(es), device=dev,
                            early_stopping=False, teacher_cache_path=str(pdir / "teacher_cache.pt"),
                            output_dir=str(pdir), seed=P.SEED, exempt=P.EXEMPT,
                            exempt_bits=P.EXEMPT_BITS, bn="private", w_clip=P.W_POLICY,
                            num_workers=args.workers, prefetch_factor=1, pin_memory=False)
        finally:
            torch.optim.Adam = adam
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
        got = [None] * P.WORLD
        import torch.distributed as tdist
        tdist.all_gather_object(got, peak)
        res = {"wall_s": round(time.time() - t0, 1), "peak_gib": got}
        if D.is_main():
            r = json.load(open(pdir / "results.json"))
            res["timing_setup"] = r.get("timing")
            res["rounds"] = r["loss_curve"]
            if no_upd:
                res["weights_unchanged"] = P._weights_unchanged(st, ref, pdir / "checkpoint_best.pt")
                res["optimizer_steps_skipped"] = rec.get("optimizer_steps")
        out[phase] = res
    rf._quant_ctx = ctx0
    rows = chk.rows
    out["bn_updates"] = rows
    out["bn_ok"] = len(rows) == STEPS and all(
        r["err_mean"] <= TOL_MEAN and r["err_var"] <= TOL_VAR and r["others_unchanged"]
        for r in rows)
    return out


def part_c(args, lists, odir, dev):
    """Rank 0: the extraction loop of `extract --ranges observers`, timed per scan."""
    from rsqr.ptq import QuantSpec, quantized_forward
    P._device(argparse.Namespace(allow_cpu=False))
    net = P.build("student")
    ck = torch.load(odir / "student" / "checkpoint_best.pt", map_location="cpu",
                    weights_only=True)
    net.load_state_dict(ck["student"], strict=True)
    net.to(dev).eval()
    obs = P.restore_observers(net, ck["observers"])
    specs = {c: QuantSpec(w_bits=c[0], a_bits=c[1], w_policy=P.W_POLICY, a_policy="percentile",
                          a_percentile=float(ck["observers"]["percentile"]))
             for c in P.EVAL_CELLS}
    loader = P._loader(lists["val"][:N_EXTRACT], argparse.Namespace(workers=4, prefetch=1), 1)
    times, wcache, cos = [], {}, {P.key(c): [] for c in P.EVAL_CELLS}
    t_ask = time.time()
    waits = []
    with torch.no_grad():
        for x, _ in loader:
            waits.append(time.time() - t_ask)
            t = time.time()
            x = x.to(dev)
            pbn.Cell.now = None
            fp = net(x).float()
            for c in P.EVAL_CELLS:
                pbn.Cell.now = c
                try:
                    with quantized_forward([net], specs[c], None, observers=obs,
                                           weight_range_cache=wcache, exempt=P.EXEMPT,
                                           exempt_bits=P.EXEMPT_BITS):
                        z = net(x).float()
                finally:
                    pbn.Cell.now = None
                cos[P.key(c)].append(float(F.cosine_similarity(fp, z).mean()))
            torch.cuda.synchronize()
            times.append(time.time() - t)
            t_ask = time.time()
    return {"scans": len(times), "s_per_scan_gpu": times, "data_wait_s": waits,
            "cos_fp_cell": {k: float(np.mean(v)) for k, v in cos.items()},
            "s_per_scan_gpu_after_first": float(np.mean(times[1:])) if len(times) > 1 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    pbn.quiet()
    P.configure("pillar0")
    P.WORLD = 2                                  # the check runs on 2 GPUs, batch 2
    lists = json.load(open(Path(args.out) / "scans.json"))
    P._check_setup(lists, Path(args.out) / "scans.json")
    several = P._init_several()
    assert several
    from rsqr import dist as D
    main_rank = D.is_main()
    dev = torch.device("cuda", torch.cuda.current_device())
    odir = Path(args.out) / "dist_check"
    odir.mkdir(parents=True, exist_ok=True)
    rep = {"host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "torch": torch.__version__, "world": D.world(), "workers_per_gpu": args.workers}
    try:
        rep["A"] = part_a(dev)
        print(f"[dist_check] A: {json.dumps(rep['A'])}", flush=True)
        if not (rep["A"]["bn_ok"] and rep["A"]["subsample_ok"] and rep["A"]["gather_share_ok"]):
            raise SystemExit("[dist_check] part A failed; Pillar-0 not run")
        rep["B"] = part_b(args, lists, odir, dev)
        if D.is_main():
            print(f"[dist_check] B: bn_ok {rep['B']['bn_ok']}; " + json.dumps(
                rep["B"]["bn_updates"]), flush=True)
            rep["C"] = part_c(args, lists, odir, dev)
            print(f"[dist_check] C: {json.dumps(rep['C'])}", flush=True)
        D.check_identical(torch.zeros(1, device=dev), "barrier")
        rep["node_memory_peak_gib"] = P.node_memory_peak_gib()
    finally:
        if main_rank:
            json.dump(rep, open(odir / "report.json", "w"), indent=1)
            print(f"[dist_check] -> {odir / 'report.json'}", flush=True)
        import torch.distributed as tdist
        tdist.destroy_process_group()
    if main_rank:
        b = rep.get("B", {})
        bad = [k for k, ok in (("bn updates", b.get("bn_ok")),
                               ("no-update weights", (b.get("noupdate", {}).get(
                                   "weights_unchanged") or {}).get("saved")))
               if not ok]
        if bad:
            raise SystemExit(f"[dist_check] FAILED: {bad}")
        print("[dist_check] all checks passed", flush=True)


if __name__ == "__main__":
    main()

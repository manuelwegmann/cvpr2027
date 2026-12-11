"""Worker for tests/test_dist.py: one rsqr.fit run of a toy network, either in one process at
batch G (--mode single) or in G processes at batch 1 each (--mode several, under torchrun,
gloo on CPU). Writes what the test compares into --out (rank 0).

The toy holds what Pillar-0's step exercises: Conv3d -> private BN -> ReLU twice (BN
statistics combined across ranks, gradients through them), Linear layers, and
F.scaled_dot_product_attention (attention observers, which observe and use their range in
the same forward). Every rank seeds Python's `random` alike; only rank 0's draws are used.

--mode units: the rsqr.dist pieces against their one-process definitions (no fit).
--perturb: rank 1 nudges one weight after its first optimizer step; the run must stop.
--mutate: a deliberately wrong variant (see `mutate`); the tests must tell.
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib  # noqa: E402

from rsqr import dist as D  # noqa: E402
from rsqr.private_bn import PrivateBN, add_private_bn  # noqa: E402

rf = importlib.import_module("rsqr.fit")


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv3d(2, 6, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm3d(6)
        self.c2 = nn.Conv3d(6, 8, 3, stride=2, padding=1, bias=False)
        self.b2 = nn.BatchNorm3d(8)
        self.proj = nn.Linear(8, 16)
        self.qkv = nn.Linear(16, 48)
        self.out = nn.Linear(16, 12)

    def forward(self, x):
        x = F.relu(self.b1(self.c1(x)))
        x = F.relu(self.b2(self.c2(x)))                     # [B, 8, 4, 4, 4]
        t = self.proj(x.flatten(2).transpose(1, 2))         # [B, 64, 16]
        q, k, v = self.qkv(t).chunk(3, dim=-1)
        sh = lambda z: z.reshape(z.shape[0], z.shape[1], 2, 8).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v))  # [B, 2, 64, 8]
        return self.out(a.transpose(1, 2).reshape(a.shape[0], 64, 16).mean(1))


def toy():
    torch.manual_seed(0)
    m = Toy()
    with torch.no_grad():                                    # non-trivial "published" BN
        for bn in (m.b1, m.b2):
            bn.running_mean.uniform_(-0.3, 0.3)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.2, 0.2)
    return m.eval()


class Vols(Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 2, 8, 8, 8, generator=g) * 1.5 + 0.2

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], 0


CELLS = [(w, a) for w in (4, 5) for a in (4, 5)]


def mutate(kind):
    """Deliberately wrong variants, to show the test can tell (tests/test_dist.py)."""
    if kind == "local_bn":          # each rank normalises with its own scans' statistics
        D.sync_batch_norm = lambda x, w, b, rm, rv, eps, mom: F.batch_norm(
            x, rm, rv, w, b, True, mom, eps)
    elif kind == "grad_sum":        # gradients summed over ranks instead of averaged
        orig = D.reduce_grads

        def summed(params):
            orig(params)
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(D.world())
        D.reduce_grads = summed
    elif kind == "same_scan":       # every rank takes rank 0's slice of each batch
        orig_slice = rf._rank_slice

        def same(items, global_batch, per_rank):
            items = list(items)
            return [items[k + j] for k in range(0, len(items), global_batch)
                    for j in range(per_rank)]
        rf._rank_slice = same


def run_fit(args, g):
    several = args.mode == "several"
    if args.mutate:
        mutate(args.mutate)
    m = toy()
    add_private_bn(m, CELLS)
    init = {k: v.clone() for k, v in m.state_dict().items()}
    rf._OBS_INIT_BATCHES = 3              # 3 batches of g: fewer than the 8 the data holds
    if args.perturb and D.rank() == 1:
        adam = torch.optim.Adam

        class Nudge(adam):
            n = 0

            def step(self, closure=None):
                out = super().step(closure)
                Nudge.n += 1
                if Nudge.n == 1:
                    with torch.no_grad():
                        self.param_groups[0]["params"][0].view(-1)[0] += 1e-6
                return out
        torch.optim.Adam = Nudge
    # Every optimizer step's gradients (after the average over ranks), in parameter order.
    grads, base = [], torch.optim.Adam

    class Rec(base):
        def step(self, closure=None):
            grads.append([None if p.grad is None else p.grad.detach().clone()
                          for p in self.param_groups[0]["params"]])
            return super().step(closure)
    torch.optim.Adam = Rec
    random.seed(123)
    out = Path(args.out)
    student = rf.fit(m, Vols(8 * g, 1), val_dataset=Vols(4 * g, 2), w_bits=(4, 5),
                     a_bits=(4, 5), lr=1e-3, batch_size=1 if several else g, max_steps=6,
                     val_every=3, val_window=3, early_stopping=False, checkpoint="final",
                     w_clip="mse", seed=7, num_workers=0, device=torch.device("cpu"),
                     output_dir=str(out), teacher_cache_path=str(out / "cache.pt"))
    if D.is_main():
        names = [n for n, _ in student.named_parameters()]
        torch.save({"state": student.state_dict(), "init": init,
                    "grads": [{n: g for n, g in zip(names, gs) if g is not None}
                              for gs in grads],
                    "observers": student.rsqr_quant["observers"]}, out / "final.pt")


def units(args, g):
    """Each rsqr.dist piece against what one process holding the whole batch computes."""
    r, res = D.rank(), {}
    torch.manual_seed(1)
    # stride_subsample: for several sizes and caps (cap below, at and above the total)
    ok = True
    for n, cap in ((1000, 64), (1001, 97), (7, 3), (50, 1000), (12, 12 * g), (33, 33 * g - 1)):
        whole = torch.randn(g * n)
        mine = whole[r * n:(r + 1) * n]
        got = D.stride_subsample(mine, cap)
        want = whole[::(whole.numel() // cap) + 1] if whole.numel() > cap else whole
        ok &= torch.equal(got, want)
    res["stride_subsample"] = bool(ok)
    # the batch-wide BN (CPU reference) against F.batch_norm on the whole batch:
    # output, input gradient, running statistics
    x = (torch.randn(g * 2, 5, 6, 6, 4) * 2 + 0.7).requires_grad_(True)
    w, b = torch.rand(5) + 0.5, torch.randn(5) * 0.1
    rm0, rv0 = torch.randn(5) * 0.2, torch.rand(5) + 0.5
    rm, rv = rm0.clone(), rv0.clone()
    y = F.batch_norm(x, rm, rv, w, b, True, 0.1, 1e-5)
    (y * torch.linspace(-1, 1, y.numel()).view_as(y)).sum().backward()
    xs = x.detach()[r * 2:(r + 1) * 2].clone().requires_grad_(True)
    rm2, rv2 = rm0.clone(), rv0.clone()
    ys = D.sync_batch_norm(xs, w, b, rm2, rv2, 1e-5, 0.1)
    wt = torch.linspace(-1, 1, y.numel()).view_as(y)[r * 2:(r + 1) * 2]
    (ys * wt).sum().backward()
    res["bn_out"] = float((ys.detach() - y.detach()[r * 2:(r + 1) * 2]).abs().max())
    res["bn_grad"] = float((xs.grad - x.grad[r * 2:(r + 1) * 2]).abs().max())
    res["bn_running"] = float(max((rm2 - rm).abs().max(), (rv2 - rv).abs().max()))
    # reduce_grads: the mean of the ranks' gradients
    p = nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([1.0, 2.0, 3.0]) * (r + 1)
    D.reduce_grads([p])
    res["reduce_grads"] = bool(torch.allclose(p.grad, torch.tensor([1.0, 2.0, 3.0]) *
                                              (g + 1) / 2))
    # share: item i computed on rank i % G only, every rank gets all
    calls = []

    def f(i):
        def fn():
            calls.append(i)
            return torch.full((2, 1), float(i) + 0.25)
        return fn
    got = D.share([f(i) for i in range(5)], [torch.Size((2, 1))] * 5, torch.float32,
                  torch.device("cpu"))
    res["share"] = all(torch.equal(t, torch.full((2, 1), i + 0.25)) for i, t in enumerate(got)) \
        and calls == [i for i in range(5) if i % g == r]
    # gather_rows: unequal row counts, rank order
    rows = D.gather_rows(torch.full((r + 1, 2), float(r)))
    res["gather_rows"] = [t.shape[0] for t in rows] == list(range(1, g + 1)) and \
        all(bool((t == i).all()) for i, t in enumerate(rows))
    # check_identical: passes on equal state, raises on a difference
    D.check_identical(torch.ones(4), "ones")
    try:
        D.check_identical(torch.ones(4) * (1 + (r == 1)), "differs on rank 1")
        res["check_identical_raises"] = False
    except RuntimeError:
        res["check_identical_raises"] = True
    if D.is_main():
        json.dump(res, open(Path(args.out) / "units.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("single", "several", "units"), required=True)
    ap.add_argument("--g", type=int, default=2, help="batch (single) / ranks (several)")
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--mutate", choices=("local_bn", "grad_sum", "same_scan"), default=None)
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.mode != "single":
        torch.distributed.init_process_group("gloo")
        g = torch.distributed.get_world_size()
    else:
        g = a.g
    Path(a.out).mkdir(parents=True, exist_ok=True)
    try:
        units(a, g) if a.mode == "units" else run_fit(a, g)
    finally:
        if a.mode != "single":
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()

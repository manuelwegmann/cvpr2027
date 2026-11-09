"""GPU smoke test on the real backbones (ROADMAP "Before publishing"; METHOD B1b, C4).

    python scripts/gpu_smoke.py --model pillar0
    python scripts/gpu_smoke.py --model stl10_vit_b16

The CPU suite runs the coverage guard and the stochastic-layer check on a tiny backbone and
on a CPU ViT; this runs them on the real models, on a GPU, on real inputs, through the same
code paths training and extraction use. Per model:

  c4        no active dropout / stochastic-depth layer (what `rsqr.fit` refuses)
  calib     static calibration on N real inputs reaches every executed layer
  eval      W4A4 forward under the coverage guard, fp32 and bf16 autocast, with the
            adapter's high-precision exemptions; reports cosine to the FP features
  guard     negative control: an unquantized matmul planted in the forward MUST raise
  train     one bf16 training step at W4A4 with seeded EMA observers (as `rsqr.fit`
            does it): finite loss, gradient on every trainable tensor
  cost      median W4A4 forward time with and without the guard (the open decision on
            the guard's cost), and peak GPU memory

Run it as the training jobs run (examples/pillar0_seeds.sh), with
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True: without it fragmentation alone can push the
Pillar-0 training step over an A40's memory.

Pillar-0 is built from the published weights with their own BatchNorm statistics folded
(exact algebra), i.e. the same architecture as a T*, which is what every Pillar-0 job trains
and evaluates (METHOD C6). It matters for memory: the stem's BatchNorms sit on
full-resolution activations of the 384^3 volume and each saves its fp32 input for backward;
unfolded, the training step does not fit on an A40 (jobs 6250, 6256), folded it is the
step the archive's replicates trained with on A40s. Exits non-zero if any check fails.
Writes nothing.
"""

import argparse
import contextlib
import copy
import gc
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn

from rsqr import ptq
from rsqr.fit import _active_stochastic_layers, _freeze_bn, _init_observers, _quant_ctx
from rsqr_eval import models


class _Indexed(torch.utils.data.Dataset):
    """The first n samples as (input, position), the shape `rsqr.fit`'s loaders yield."""

    def __init__(self, ds, n):
        self.ds, self.n = ds, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.ds[i][0], i


class _PlantedMatmul(nn.Module):
    """The real model, plus one matmul outside any quantized site (the guard's target)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        z = self.inner(x)
        return z @ z.transpose(0, 1)


def _sync(what="sync"):
    """CUDA bookkeeping, a no-op under --cpu-check."""
    if not _sync.cuda:
        return 0.0
    if what == "sync":
        torch.cuda.synchronize()
    elif what == "reset":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif what == "peak":
        return torch.cuda.max_memory_allocated() / 2**30
    return 0.0


_sync.cuda = True


def _time(fn, reps):
    fn()                                                       # warm-up
    _sync()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        _sync()
        out.append(time.perf_counter() - t)
    return statistics.median(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="pillar0 | stl10_vit_b16 | stl10_resnet18")
    ap.add_argument("--n", type=int, default=2, help="real inputs (batches) to calibrate on")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="default 1 for pillar0, 8 otherwise")
    ap.add_argument("--reps", type=int, default=3, help="timed forwards per arm")
    ap.add_argument("--cpu-check", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    cuda = not args.cpu_check            # --cpu-check: exercise this script's logic only
    if cuda and not torch.cuda.is_available():
        sys.exit("[smoke] no GPU visible (a driver that failed to initialise looks the same)")
    dev = torch.device("cuda" if cuda else "cpu")
    _sync.cuda = cuda
    print(f"[smoke] {args.model} on {torch.cuda.get_device_name(0) if cuda else 'CPU'}, "
          f"torch {torch.__version__}")
    bf16 = lambda: torch.amp.autocast(dev.type, dtype=torch.bfloat16)      # noqa: E731

    backbone = models.load(args.model)
    exempt = tuple(getattr(backbone, "HIGH_PRECISION_LAYERS", ()))
    exempt_bits = int(getattr(backbone, "HIGH_PRECISION_BITS", 8))
    bs = args.batch_size or (1 if args.model == "pillar0" else 8)
    results = {}

    def check(name, ok, detail=""):
        results[name] = ok
        print(f"[smoke] {name:<8} {'PASS' if ok else 'FAIL'}  {detail}", flush=True)

    t0 = time.perf_counter()
    model = backbone.build_model().to(dev).eval()     # adapter asserts (SDPA / fused) run here
    if args.model == "pillar0":                       # T*'s architecture (see the docstring)
        print(f"[smoke] folded {ptq.fold_batchnorm(model)} BatchNorm layers (published stats)")
    # The student is copied BEFORE any forward, as `rsqr.fit` copies it from a fresh model:
    # Pillar-0's RelativePosEmb memoizes its cpb_mlp output on the first eval-mode forward
    # (METHOD B6), and a copy carrying that memo would skip cpb_mlp while the observers are
    # seeded, then run it unseeded once training mode clears the memo.
    student = copy.deepcopy(model)
    print(f"[smoke] built in {time.perf_counter() - t0:.0f} s, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
          f"exempt {exempt or '()'} @ {exempt_bits} bits")

    stoch = _active_stochastic_layers(model)
    check("c4", not stoch, f"{len(stoch)} active stochastic layer(s) {stoch[:3]}")

    ds = _Indexed(backbone.build_dataset(), args.n * bs)
    loader = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)
    t0 = time.perf_counter()
    batches = [x for x, _ in loader]
    print(f"[smoke] loaded {len(ds)} real inputs {tuple(batches[0].shape)} "
          f"in {time.perf_counter() - t0:.0f} s")

    with torch.no_grad():
        calib = ptq.calibrate(model, [(x,) for x in batches], n_batches=0, device=dev)
        n_quant = sum(isinstance(m, ptq.QUANTIZABLE) for m in model.modules())
        n_attn = sum(1 for k in calib.hists if "::" in k)
        check("calib", len(calib.hists) > 0,
              f"{len(calib.hists)} ranges ({n_attn} attention), {n_quant} quantizable layers")

        x = batches[0].to(dev)
        ref = model(x).float()
        spec = ptq.QuantSpec(w_bits=4, a_bits=4)
        ctx = lambda m=model: ptq.quantized_forward(          # noqa: E731
            [m], spec, calibration=calib, exempt=exempt, exempt_bits=exempt_bits)
        for label, amp in (("fp32", contextlib.nullcontext()),
                           ("bf16", bf16())):
            try:
                with amp, ctx():
                    out = model(x).float()
                cos = F.cosine_similarity(out, ref, dim=-1).mean().item()
                check(f"eval_{label}", bool(torch.isfinite(out).all()),
                      f"w4a4 cosine to FP {cos:.4f}")
            except Exception as exc:                                       # noqa: BLE001
                check(f"eval_{label}", False, f"{type(exc).__name__}: {exc}")

        planted = _PlantedMatmul(model)
        try:
            with ptq.quantized_forward([planted], spec, calibration=_prefixed(calib, "inner."),
                                       exempt=tuple(f"inner.{p}" for p in exempt),
                                       exempt_bits=exempt_bits):
                planted(x)
            check("guard", False, "a planted unquantized matmul did NOT raise")
        except Exception as exc:                                           # noqa: BLE001
            check("guard", "outside every quantized site" in str(exc),
                  f"raised {type(exc).__name__}: {str(exc).splitlines()[0][:120]}")

        _sync("reset")

        def fwd():
            with bf16(), ctx():
                model(x)
        t_guard = _time(fwd, args.reps)
        orig = ptq._guarded
        ptq._guarded = lambda modules: contextlib.nullcontext()
        try:
            t_bare = _time(fwd, args.reps)
        finally:
            ptq._guarded = orig
        eval_mem = _sync("peak")

    # Free the evaluation model before training, as `rsqr.fit` never holds a second copy on
    # the GPU: Pillar-0's quantized training step peaks at ~42 GiB of an A40's 44.4. The
    # planted wrapper and the two closures also reference it.
    del model, planted, ctx, fwd
    gc.collect()
    _sync("reset")
    try:
        _freeze_bn(student)
        observers = ptq.attach_observers(student)
        _init_observers(student, loader, observers, dev, cuda, args.n,
                        exempt=exempt, exempt_bits=exempt_bits)
        student.train()
        _freeze_bn(student)
        trainable = [(n, p) for n, p in student.named_parameters() if p.requires_grad]

        def step(quantized):
            student.zero_grad(set_to_none=True)
            q = (_quant_ctx(student, 4, 4, observers, True, exempt, exempt_bits)
                 if quantized else contextlib.nullcontext())
            with bf16(), q:
                out = student(x)
            loss = (1 - F.cosine_similarity(out.float(), ref, dim=-1)).mean()
            loss.backward()
            live = {n for n, p in trainable if p.grad is not None and p.grad.abs().sum() > 0}
            loss = loss.item()
            student.zero_grad(set_to_none=True)
            peak = _sync("peak")
            _sync("reset")
            return loss, live, peak

        # The quantized step first, on a clean GPU: it is exactly `rsqr.fit`'s training
        # step, so its peak is the training memory. Then an FP step, only as the reference
        # for which tensors should get a gradient (tensors off the executed path, e.g.
        # another modality's patch embed, get none in FP either).
        loss_q, live_q, peak_q = step(True)
        print(f"[smoke] train    w4a4 step peak {peak_q:.1f} GiB", flush=True)
        # GPU time of one training step with the input already on the card: the floor under
        # which more dataloader workers stop helping (the step itself is the bound).
        t_step = _time(lambda: step(True), args.reps)
        print(f"[smoke] train    w4a4 step time {t_step:.2f} s (median of {args.reps}, input "
              f"on the GPU; dataloading excluded)", flush=True)
        _, live_fp, peak_fp = step(False)
        lost = sorted(live_fp - live_q)
        check("train", torch.isfinite(torch.tensor(loss_q)).item() and not lost
              and len(live_fp) > 0,
              f"w4a4 loss {loss_q:.4f}; {len(live_q)}/{len(trainable)} trainable tensors with "
              f"gradient ({len(live_fp)} in FP); peak w4a4 step {peak_q:.1f} GiB, FP step "
              f"{peak_fp:.1f} GiB{'; lost ' + str(lost[:3]) if lost else ''}")
    except Exception as exc:                                               # noqa: BLE001
        check("train", False, f"{type(exc).__name__}: {str(exc)[:300]}")
    train_mem = _sync("peak")

    print(f"[smoke] cost     w4a4 bf16 forward {t_bare:.3f} s bare, {t_guard:.3f} s with "
          f"guard (+{100 * (t_guard / t_bare - 1):.0f}%), batch {bs}; peak memory "
          f"eval {eval_mem:.1f} GiB, train step {train_mem:.1f} GiB")
    failed = [k for k, ok in results.items() if not ok]
    if failed:
        sys.exit(f"[smoke] {args.model}: FAILED {failed}")
    print(f"[smoke] {args.model}: all checks passed")


def _prefixed(calib, prefix):
    """The same calibration, keyed for the model wrapped one level deeper."""
    out = ptq.Calibration()
    # Layer ranges are keyed by module path; attention sites by call ordinal (sdpa#N[...]),
    # which does not change when the model is wrapped.
    out.hists = {(k if "::" in k else prefix + k): v for k, v in calib.hists.items()}
    out.n_batches = calib.n_batches
    return out


if __name__ == "__main__":
    main()

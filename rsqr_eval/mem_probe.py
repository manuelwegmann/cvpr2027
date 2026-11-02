"""Measure forward+backward memory, to decide whether batch size 1 is forced.

Batch size 1 has been the default since CT-CLIP, on memory grounds rather than a measured
one. It is worth separating two questions that get conflated:

**Correctness.** Batch size 1 does *not* bias anything in this pipeline, and that is by
construction rather than luck. `collect_bn_stats` accumulates per-channel sum /
sum-of-squares / count over the whole calibration set, so N=1 and N=32 give the same
answer -- unlike PyTorch's `running_var`, which averages per-batch variances and at N=1
never sees the between-sample variance of the channel means. `ActHistogram` likewise
accumulates across batches and re-bins when its range grows, so it is independent of both
batch size and batch order. And after `fold_bn` there is no BatchNorm in the graph at all,
so the classic small-batch pathology cannot arise.

**Optimization.** This one is real. At batch size 1 the gradient of the cosine objective is
noisy, and Pillar-0's val loss was still falling at epoch 20 (0.00923), i.e. the run is not
converged. A larger batch would give better-conditioned steps.

Whether it buys wall time is a separate matter, and the measured evidence says probably
not: on CT-CLIP, forward-only caching ran at 1.05 s/scan and forward+backward training at
1.05 s/scan -- identical, meaning the job is entirely dataloader-bound and the GPU work
hides inside the data wait. Pillar-0 volumes are 2.49 GB each. So expect a bigger batch to
improve gradient quality, not throughput.

This script reports peak memory for fwd+bwd at several batch sizes so the choice is made on
numbers, and optionally wraps the encoder stages in `torch.utils.checkpoint` -- reporting
whether the wrapper actually fired, since a checkpoint that silently never runs looks
exactly like one that does not help.

    python -m rsqr_eval.mem_probe --submit
    python -m rsqr_eval.mem_probe --grad-checkpoint --submit
    python -m rsqr_eval.mem_probe --model nnfoundation_vit --quantized --forward-only

`--model` picks any backbone exposing IN_CHANS / IMAGE_SIZE (default pillar0, so existing
invocations are unchanged). `s/step` is one timed pass including the first call's kernel
warm-up, so read it as an upper bound.
"""

import argparse
import sys

import torch
import torch.nn.functional as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pillar0", help="backbone module in rsqr_eval/models")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--forward-only", action="store_true",
                    help="measure a no_grad forward (what extract does) instead of fwd+bwd")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--ckpt", default=None, help="teacher checkpoint (T*)")
    ap.add_argument("--quantized", action="store_true",
                    help="measure fwd+bwd INSIDE quantized_forward with observers, i.e. "
                         "what _train_epoch actually does. The plain measurement uses the "
                         "fused SDPA kernel and so misses the attention math path entirely "
                         "-- which is how a 32.9 GiB training step was mistaken for one "
                         "with 7 GiB of headroom.")
    ap.add_argument("--w-bits", type=int, default=4)
    ap.add_argument("--a-bits", type=int, default=4,
                    help="-1 for a weight-only probe (full-precision activations): "
                         "attention runs the FP kernel; with the observers updating, P is "
                         "also computed explicitly at every site to be observed")
    ap.add_argument("--stage-class", default="AtlasStage",
                    help="class name to wrap in torch.utils.checkpoint")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--sbatch", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    if args.grad_checkpoint and args.quantized and args.a_bits >= 0:
        # The non-reentrant recompute re-enters the patched SDPA after the per-forward site
        # ordinal has moved on, so it asks for attention sites that were never seeded and
        # raises. Before step-4 unit 1b it silently seeded new observers from the quantized
        # recompute (wrong ranges, no error). Supporting it needs site keys that are stable
        # under recompute.
        sys.exit("--grad-checkpoint with a quantized-activation probe is not supported: "
                 "checkpoint recompute renumbers the attention sites")

    if args.submit:
        from rsqr_eval import _slurm
        print(_slurm.submit("mem_probe", dict(kv.split("=", 1) for kv in args.sbatch)))
        return

    import importlib
    import time
    pillar0 = importlib.import_module(f"rsqr_eval.models.{args.model}")   # the backbone

    dev = torch.device("cuda")
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"[mem] {torch.cuda.get_device_name(0)}  {total:.1f} GiB total")

    model = pillar0.build_model(args.ckpt).to(dev).train()
    print(f"[mem] model={args.model} teacher: {args.ckpt or 'pretrained'}  "
          f"quantized={args.quantized}  forward_only={args.forward_only}  "
          f"input={(pillar0.IN_CHANS, *pillar0.IMAGE_SIZE)}")

    ctx_for = None
    if args.quantized:
        from rsqr.ptq import QuantSpec, attach_observers, quantized_forward
        exempt = tuple(getattr(pillar0, "HIGH_PRECISION_LAYERS", ()))
        ebits = int(getattr(pillar0, "HIGH_PRECISION_BITS", 8))
        obs = attach_observers(model)
        # Seed exactly as _init_observers does: FP spec, update_observers=True. This is
        # also what creates the attention observers (q, k, v, P per site), which only
        # exist after a forward.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(2):
                with quantized_forward([model], QuantSpec(), None, observers=obs,
                                       update_observers=True, exempt=exempt,
                                       exempt_bits=ebits):
                    model(torch.randn(1, pillar0.IN_CHANS, *pillar0.IMAGE_SIZE,
                                      device=dev))
        ready = sum(1 for o in obs.values() if o.ready)
        n_attn = sum(1 for k in obs if k.startswith("sdpa#"))
        print(f"[mem] observers: {ready}/{len(obs)} ready, {n_attn} of them attention sites")
        spec = QuantSpec(w_bits=args.w_bits,
                         a_bits=None if args.a_bits < 0 else args.a_bits,
                         a_policy="percentile")
        ctx_for = lambda: quantized_forward([model], spec, None, observers=obs,
                                            update_observers=True, exempt=exempt,
                                            exempt_bits=ebits)
        torch.cuda.empty_cache()

    fired = {"n": 0}
    if args.grad_checkpoint:
        from torch.utils.checkpoint import checkpoint
        wrapped = 0
        for name, mod in model.named_modules():
            if type(mod).__name__ != args.stage_class:
                continue
            orig = mod.forward

            def ckpt_forward(*a, _orig=orig, **kw):
                fired["n"] += 1
                return checkpoint(_orig, *a, use_reentrant=False, **kw)
            mod.forward = ckpt_forward
            wrapped += 1
        print(f"[mem] wrapped {wrapped} module(s) of class {args.stage_class!r} "
              f"in torch.utils.checkpoint")
        if wrapped == 0:
            print("[mem] WARNING nothing matched — the run below is NOT checkpointed")

    # "fits here" is the column that matters when the probe is run to decide whether a
    # given card class is viable; the fixed 40G/80G columns answer that only by accident,
    # and answer it wrong on a 48G A40 or L40S.
    here = f"fits {total:.0f}G"
    print(f"\n[mem] {'batch':>6s} {'fwd peak':>11s} {'fwd+bwd peak':>14s} "
          f"{'per-sample':>12s} {here:>9s} {'fits 40G':>9s} {'fits 80G':>9s} {'s/step':>8s}")
    fits = []
    for bs in args.batch_sizes:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs, pillar0.IN_CHANS, *pillar0.IMAGE_SIZE,
                            device=dev, dtype=torch.float32)
            import contextlib
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.bfloat16), \
                    (ctx_for() if ctx_for else contextlib.nullcontext()), \
                    (torch.no_grad() if args.forward_only else contextlib.nullcontext()):
                out = model(x)
                fwd = torch.cuda.max_memory_allocated() / 2**30
                target = torch.randn_like(out)
                loss = (1 - F.cosine_similarity(out.float(), target.float(),
                                                dim=-1)).mean()
                if not args.forward_only:
                    loss.backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30
            model.zero_grad(set_to_none=True)
            del x, out, target, loss
            print(f"[mem] {bs:6d} {fwd:8.2f} GiB {peak:11.2f} GiB "
                  f"{peak / bs:9.2f} GiB {'yes' if peak < total - 2 else 'NO':>9s} "
                  f"{'yes' if peak < 38 else 'NO':>9s} "
                  f"{'yes' if peak < 78 else 'NO':>9s} {dt:8.2f}")
            fits.append(bs)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[mem] {bs:6d} {'OOM':>8s}     {'OOM':>11s}")
            break

    if args.grad_checkpoint:
        print(f"\n[mem] checkpoint wrapper fired {fired['n']} time(s) "
              f"{'— real' if fired['n'] else '— NEVER RAN, numbers are unchecpointed'}")
    print("\n[mem] note: batch size does not bias BN statistics or activation histograms "
          "(both accumulate raw moments across batches), and after fold_bn there is no "
          "BatchNorm at all. This is an optimization-quality question, not correctness.")

    # Exit code, not just a printed row: this probe is used as an `afterok` gate ahead of
    # a 40h training chain, so "no batch size at all fits on this card" has to be a
    # failure the scheduler can see. Note the *smallest* requested batch OOMing is the
    # failure -- bs=1 fitting while bs=4 does not is a successful measurement.
    if not fits:
        sys.exit(f"[mem] FAIL: no batch size in {args.batch_sizes} fits in "
                 f"{total:.1f} GiB — this card class cannot run the stage")


if __name__ == "__main__":
    main()

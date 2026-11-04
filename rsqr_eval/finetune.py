"""Supervised task-loss finetuning of a backbone, optionally under fake-quant.

This is the one place in the project that trains against labels. `rsqr.fit` matches
features and never sees a label; that stays true -- the task loss lives here, in the
harness, so the package's cosine objective is untouched.

    Stage 1   --w-bits fp --a-bits fp     can this backbone be refined at all?
    Stage 2   --w-bits 2  --a-bits 4      QAT from two different initializations

The experiment it exists for: **is an RSQR student a better starting point for downstream
QAT than the teacher it was distilled from?** Two runs differ only in `--init`, and the
difference in holdout AUROC is the endpoint. `qit/scripts/run_qat.py` is the same A/B on
STL-10, where it is worth +34 points of accuracy at W4A4.

Three things are the way they are because `qit/scripts/run_qat_merlin.py` already tried
this on CT and got a null -- train AUROC 0.998 against val ~0.50:

1. **The head arrives converged** (`--head-init`, required). A random head sends its own
   error into the backbone for the first few hundred steps.
2. **Phase 1 trains the head alone** before the backbone unfreezes.
3. **Early stopping can actually fire**: val AUROC, several evaluations per epoch,
   smoothed, with a hard abort if the run falls through its starting point.

And two things are the way they are because the first Pillar-0 Stage-2 attempt (jobs
4849/4850) started both W2A4 arms at val AUROC 0.51 against Stage-0 floors of 0.745/0.788:

4. **The quantizer is the one Stage 0 selected, not one chosen here.** That run hardcoded
   min-max weight clipping while Stage 0's policy search had picked MSE clipping for both
   W2A4 cells, so the head was fit under one quantizer and trained under another -- at two
   bits that difference is the whole representation. `--ptq-dir` now supplies the per-cell
   spec (`ptq_selected.json`) and the activation ranges (`calibration/<model>.npz`), so the
   network at step 0 is, layer for layer, the network Stage 0 extracted features from.
5. **The frozen-head baseline is measured inside the run, on its own GPU.** Low-bit
   extraction is not bitwise reproducible across GPU architectures (CLAUDE.md), and
   quantized training does not fit the 40GB cards Stage 0 ran on. So before any step the
   run scores its own head on val and holdout. The holdout number must reproduce Stage 0's
   floor within `--floor-tol` or the run aborts in minutes -- the check that would have
   caught (4) in one evaluation instead of a lost weekend. The in-run numbers, not the
   Stage-0 file, are what the gate and the collapse guard compare against.

The head is a full-precision `nn.Linear(D, 1)` held OUTSIDE the quantized scope, matching
qit's convention: `quantized_forward` patches every Linear/Conv it can reach.
"""

import argparse
import contextlib
import json
import math
import os
import sys
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr._provenance import provenance                                    # noqa: E402
from rsqr.ptq import (Calibration, EMAPercentileObserver, QuantSpec,       # noqa: E402
                      attach_observers, quantized_forward)
from rsqr_eval import _slurm, labels as labels_mod, models, probing, stats  # noqa: E402
from rsqr_eval.splits import (assert_checkpoint_split,                     # noqa: E402
                              load_ptq_split, split_fingerprint)


class _Labelled(Dataset):
    """`(input, label)` for one condition.

    The backbone datasets return `(volume, 0)` -- a placeholder, not a label -- so the
    label has to come from the shared table, matched by scan name. Rows carrying `-1` are
    dropped by the caller before this wrapper is built, never folded into the negative
    class: PROTOCOL.md §3 records that `-1` holds affirmative findings.
    """

    def __init__(self, base, indices, y):
        assert len(indices) == len(y)
        self.base, self.indices, self.y = base, list(indices), np.asarray(y, np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base[self.indices[i]][0], self.y[i]


def head_meta(path):
    """`(cell, condition, feat_dim, split_id)` of a Stage-0 head, without building it.

    A head without a `split_id` is refused (METHOD H: there is no unstamped path).
    """
    blob = np.load(path, allow_pickle=True)
    if "split_id" not in blob.files or not str(blob["split_id"]):
        sys.exit(f"[finetune] {path} carries no split_id; refit it with fit_head")
    split_id = str(blob["split_id"])
    return (str(blob["cell"]), str(blob["condition"]), int(blob["feat_dim"]), split_id)


def load_head(path, feat_dim):
    """Rebuild the Stage-0 head as a single Linear.

    `fit_head` already folded the StandardScaler into the weights, so there is no separate
    normalisation step here to keep in sync -- which is the point of folding it there.
    """
    blob = np.load(path, allow_pickle=True)
    if int(blob["feat_dim"]) != feat_dim:
        sys.exit(f"head is {int(blob['feat_dim'])}-d but the backbone emits {feat_dim}-d")
    head = nn.Linear(feat_dim, 1)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(blob["w"]).float().view(1, -1))
        head.bias.copy_(torch.tensor([float(blob["b"])]))
    return head, str(blob["cell"]), str(blob["condition"])


def selected_spec(ptq_dir, cell_model, w_bits, a_bits):
    """The QuantSpec Stage 0's policy search chose for this (model, bit-width) cell.

    Keyed `<model>::<tag>` exactly as `extract.py` writes it. The bit-widths are checked
    against the request rather than trusted, so a head, a policy and a run can never
    silently describe three different cells.
    """
    tag = QuantSpec(w_bits=w_bits, a_bits=a_bits).tag
    path = os.path.join(ptq_dir, "ptq_selected.json")
    if not os.path.exists(path):
        sys.exit(f"no {path}: quantized runs need the Stage-0 extract directory as --ptq-dir")
    selected = json.load(open(path))["selected"]
    key = f"{cell_model}::{tag}"
    if key not in selected:
        sys.exit(f"{path} has no policy for {key!r}; it has {sorted(selected)}")
    spec = QuantSpec(**selected[key]["spec"])
    if (spec.w_bits, spec.a_bits) != (w_bits, a_bits):
        sys.exit(f"policy {key!r} is for w{spec.w_bits}a{spec.a_bits}, "
                 f"this run is w{w_bits}a{a_bits}")
    return spec, key


def observer_percentile(spec):
    """The observer percentile that reproduces the spec's activation clip.

    Observer and `ActHistogram.percentile` share one two-sided definition (METHOD C3), so
    this is the spec's own percentile; minmax is the 100 clip. Before C3 the observer took
    one-sided tails and this function converted between the two.
    """
    if spec.a_policy == "minmax":
        return 100.0
    if spec.a_policy == "percentile":
        return spec.a_percentile
    return None


def tracks_ranges(spec):
    """Whether the activation ranges follow the activations during QAT (METHOD B11).

    An `mse` clip has no running-observer equivalent, so its ranges stay frozen at Stage
    0's calibrated values for the whole run (METHOD E7, open question 5, 2026-11-04).
    """
    return observer_percentile(spec) is not None


def seeded_observers(model, spec, calibration):
    """Observers whose ranges START at Stage 0's calibrated ranges for this spec.

    Seeding from the calibration histograms, rather than from a few FP batches, is what
    makes step 0 the same quantized network Stage 0 extracted the head's features from.
    Attention sites are not `named_modules()`, so `attach_observers` cannot create them;
    they are created here from the histogram keys instead. During phase 2 the observers
    keep tracking the moving activations by EMA, from that starting point -- unless the
    clip is `mse` (`tracks_ranges` is False): then they hold Stage 0's ranges and are never
    updated, and their percentile is a placeholder.
    """
    pct = observer_percentile(spec)
    pct = 100.0 if pct is None else pct
    observers = attach_observers(model, percentile=pct)
    n_layer = n_attn = 0
    for key, hist in calibration.hists.items():
        obs = observers.get(key)
        if obs is None:
            obs = observers[key] = EMAPercentileObserver(percentile=pct)
            n_attn += 1
        else:
            n_layer += 1
        obs.lo, obs.hi = hist.range_for(spec)
    return observers, n_layer, n_attn


def snapshot_ranges(observers):
    """`{key: (lo, hi)}` of every observer, or None for a run without observers."""
    return None if observers is None else {k: (o.lo, o.hi) for k, o in observers.items()}


def set_ranges(observers, ranges):
    """Put a `snapshot_ranges` record back (METHOD E6: score with the selected step's)."""
    if observers is None:
        return
    if set(ranges or {}) != set(observers):
        sys.exit("[finetune] saved observer ranges do not match this model's layers")
    for k, (lo, hi) in ranges.items():
        observers[k].lo, observers[k].hi = lo, hi


def quant_ctx(model, spec, observers, update_observers, exempt, exempt_bits,
              weight_range_cache=None):
    """Fake-quant context, or a no-op when the run is full precision.

    `freeze_weights=True` with a caller-owned cache means "these weights will not change
    for as long as this cache lives". The caller scopes the cache to one optimizer step
    (training) or one evaluation pass, both of which make that literally true -- so the
    MSE clip search, ~28x the cost of min-max, runs once per step instead of once per
    micro-batch, and the result is exact rather than approximate.
    """
    if spec is None:
        return contextlib.nullcontext()
    return quantized_forward([model], spec, calibration=None, observers=observers,
                             update_observers=update_observers,
                             freeze_weights=weight_range_cache is not None,
                             weight_range_cache=weight_range_cache,
                             exempt=exempt, exempt_bits=exempt_bits)


# ── resuming after a crash in the final holdout pass ─────────────────────────
#
# Training is saved BEFORE the holdout is scored: the best weights to checkpoint_best.pt
# and everything else scoring needs to TRAIN_STATE. Job 6248 trained for 13.5 h, early-
# stopped, and then died reading one scan off a flaky NFS node during scoring -- with
# nothing on disk. Rerunning the same command now finds TRAIN_STATE without results.json
# and only scores. Three things besides the weights must come back for that score to be
# the one the original run would have written:
#   * the observers' ranges at the SELECTED step (METHOD E6) -- they track activations by
#     EMA and the holdout pass reads them; re-seeding from calibration would score another
#     quantizer;
#   * the step-0 frozen-head scores (the in-run baseline and the gate's paired reference);
#   * the selection record (best step, stop reason, trace) that results.json reports.
# The arguments must match the original run's, or the restored state belongs to a
# different experiment.
TRAIN_STATE = "train_state.pt"
RESUME_IGNORED = {"out", "submit", "sbatch", "num_workers", "device"}


def run_signature(args):
    """The arguments that define the experiment; resume refuses if any differs.

    `early_offsets` is left out when unset, so a state file written before the flag
    existed still resumes under the default.
    """
    return {k: v for k, v in sorted(vars(args).items())
            if k not in RESUME_IGNORED and not (k == "early_offsets" and not v)}


def parse_offsets(spec):
    """'2,4' -> [2, 4]. Offsets count evaluations, not optimizer steps."""
    out = sorted({int(t) for t in str(spec or "").split(",") if t.strip()})
    if any(k < 1 for k in out):
        sys.exit(f"--early-offsets must be positive evaluation counts, got {spec!r}")
    return out


def load_resume(args):
    """The saved training state if this run finished training but never wrote results.

    None for a fresh run, and also for a finished one (results.json present), which is
    re-run from scratch exactly as before.
    """
    state_p = os.path.join(args.out, TRAIN_STATE)
    if (os.path.exists(os.path.join(args.out, "results.json"))
            or not os.path.exists(state_p)):
        return None
    if not os.path.exists(os.path.join(args.out, "checkpoint_best.pt")):
        sys.exit(f"[finetune] {state_p} exists without checkpoint_best.pt; cannot resume")
    state = torch.load(state_p, map_location="cpu", weights_only=False)
    now = run_signature(args)
    diff = sorted(k for k in set(state["signature"]) | set(now)
                  if state["signature"].get(k) != now.get(k))
    if diff:
        sys.exit(f"[finetune] refusing to resume {args.out}: arguments differ from the run "
                 f"that trained it ({', '.join(diff)}). Move the directory aside to start "
                 f"fresh.")
    return state


def _forward(model, x, ctx, use_amp):
    if use_amp:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16), ctx:
            return model(x)
    with ctx:
        return model(x)


@torch.no_grad()
def evaluate(model, head, loader, spec, observers, device,
             exempt, exempt_bits, pos_weight):
    """Mean BCE and AUROC over a loader. Observers are read, never updated.

    Always fp32 (METHOD B8): every scored pass -- step 0, validation, holdout -- is
    computed in fp32, whatever precision training runs in.
    """
    model.eval()
    head.eval()
    scores, ys, loss_sum, n = [], [], 0.0, 0
    # Weights do not move inside one evaluation pass, so their ranges are derived once.
    # Deliberately local: a cache outliving the call would hand a later pass stale ranges.
    wcache = {}
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).float()
        z = _forward(model, x, quant_ctx(model, spec, observers, False, exempt,
                                         exempt_bits, wcache), False)
        logit = head(z.float()).squeeze(-1)
        loss_sum += float(F.binary_cross_entropy_with_logits(
            logit, y, pos_weight=pos_weight, reduction="sum"))
        n += y.numel()
        scores.append(logit.detach().float().cpu().numpy())
        ys.append(y.detach().cpu().numpy())
    s = np.concatenate(scores)
    yy = np.concatenate(ys).astype(int)
    return loss_sum / max(n, 1), probing.auc(yy, s), yy, s


def gate_verdict(y, s_finetuned, s_frozen, n_boot, seed):
    """Paired bootstrap on AUROC(finetuned) - AUROC(frozen head), same scans, same run.

    Both score vectors come from this run on this GPU, so the difference is paired scan
    for scan and the shared resample indices make the interval correct rather than
    conservative. Passes only if the lower bound is strictly above zero.
    """
    idx = stats.bootstrap_indices(y, n_boot, seed)
    diffs = np.array([probing.auc(y[b], s_finetuned[b]) - probing.auc(y[b], s_frozen[b])
                      for b in idx])
    delta = probing.auc(y, s_finetuned) - probing.auc(y, s_frozen)
    lo, hi = (float(v) for v in np.percentile(diffs, [2.5, 97.5]))
    return {"delta": float(delta), "ci_lo": lo, "ci_hi": hi, "passed": bool(lo > 0)}


def early_from_history(history, offsets):
    """The snapshots `offsets` evaluations before the current one (the new best).

    `history` holds the evaluations BEFORE the current one, newest last. When it is
    shorter than an offset, the oldest snapshot is used and `clamped` says so -- the
    record carries the step actually used, never the one requested.
    """
    out = {}
    for k in offsets:
        if not history:
            continue
        snap = history[-k] if len(history) >= k else history[0]
        out[k] = {"requested_offset": k, "offset_used": min(k, len(history)),
                  "clamped": len(history) < k, "step": snap["step"],
                  "val_auc": snap["val_auc"], "val_auc_smoothed": snap["val_auc_smoothed"],
                  "state": snap["state"]}
    return out


def score_early(early, model, head, test_loader, spec, observers, device,
                exempt, exempt_bits, pos_weight, y_ref, s_selected, n_boot, seed):
    """Holdout AUROC of each earlier checkpoint, paired against the selected one.

    DIAGNOSTIC. Each checkpoint is scored with the observer ranges it was validated with
    (METHOD E6), as the selected one is. Leaves `model`/`head`/`observers` holding the
    last early checkpoint scored.
    """
    rows, scores = [], {}
    for k in sorted(early):
        e = early[k]
        model.load_state_dict({n: v.to(device) for n, v in e["state"]["model"].items()})
        head.load_state_dict({n: v.to(device) for n, v in e["state"]["head"].items()})
        set_ranges(observers, e["state"]["observers"])
        _, auc_k, y_k, s_k = evaluate(model, head, test_loader, spec, observers, device,
                                      exempt, exempt_bits, pos_weight)
        assert np.array_equal(y_k, y_ref), "holdout order changed between passes"
        v = gate_verdict(y_ref, s_k, s_selected, n_boot, seed)
        rows.append({**{f: e[f] for f in ("requested_offset", "offset_used", "clamped",
                                           "step", "val_auc", "val_auc_smoothed")},
                     "holdout_auc": float(auc_k),
                     "early_minus_selected": v["delta"],
                     "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"]})
        scores[f"logits_early{k}"] = s_k
    return rows, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--init", required=True,
                    help="backbone checkpoint. 'pretrained' is accepted but means the "
                         "UNFOLDED pretrained backbone -- a different architecture from "
                         "T_star.pt, and not a valid arm of this comparison")
    ap.add_argument("--split", required=True, help="ptq_split.json")
    ap.add_argument("--condition", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-bits", default="fp")
    ap.add_argument("--a-bits", default="fp")
    ap.add_argument("--head-init", required=True,
                    help="head_{model}_{config}.npz from rsqr_eval.fit_head. Required: a "
                         "run started from a random head is not a run of this experiment")
    ap.add_argument("--ptq-dir", default=None,
                    help="the Stage-0 extract output dir (ptq_selected.json + "
                         "calibration/). Required for quantized runs: the quantizer is "
                         "the one Stage 0 selected for this cell, never one chosen here")
    ap.add_argument("--floor", type=float, required=True,
                    help="Stage-0 frozen-head holdout AUROC for this cell. The run "
                         "re-measures it at step 0 and aborts if it does not reproduce")
    ap.add_argument("--floor-tol", type=float, default=0.03,
                    help="max |step-0 holdout AUROC - --floor| before aborting")
    ap.add_argument("--scope", default="full", choices=["full", "head"])
    ap.add_argument("--phase1-epochs", type=float, default=1.0)
    ap.add_argument("--phase2-epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-5, help="backbone LR")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=float, default=0.25,
                    help="validate every this many epochs (0.25 = 4x per epoch)")
    ap.add_argument("--window", type=int, default=5,
                    help="evaluations in the moving average that selection reads. At the "
                         "default --eval-every 0.25 that is 1.25 epochs of smoothing")
    ap.add_argument("--patience", type=int, default=10,
                    help="stop after this many non-improving windows; 0 disables early "
                         "stopping entirely and runs the full --phase2-epochs budget. "
                         "Raised from 5 after the W2A4 student (job 1891) was stopped "
                         "while recovering, 0.0013 short of its own best on a val set "
                         "whose AUROC standard error is ~0.04")
    ap.add_argument("--min-epochs", type=float, default=2.0,
                    help="patience cannot fire before this many epochs of phase 2. The "
                         "collapse abort is unaffected and can still fire immediately")
    ap.add_argument("--collapse-margin", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--accum-steps", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, required=True,
                    help="the replicate seed (METHOD C8); no default")
    ap.add_argument("--max-samples", type=int, default=-1, help="cap scans per split (smoke)")
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--gate", action="store_true",
                    help="exit non-zero unless the finetuned model beats this run's own "
                         "frozen head on the holdout, paired bootstrap lower bound > 0. "
                         "Stage 1 is a gate: an afterok dependency should not release "
                         "four more twenty-hour jobs behind a failure")
    ap.add_argument("--gate-boot", type=int, default=10000)
    ap.add_argument("--early-offsets", default="",
                    help="DIAGNOSTIC, never an endpoint: comma-separated evaluation counts, "
                         "e.g. '2,4'. Also keeps the weights from that many evaluations "
                         "before the selected checkpoint and scores them on the holdout "
                         "after the real result is written (diagnostic_early.json). "
                         "Selection, stopping and results.json are untouched")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                    help="'auto' requires a GPU. 'cpu' exists for smoke tests only")
    _slurm.add_argument(ap)
    args = ap.parse_args()
    if _slurm.handle(args, "finetune"):
        return

    if args.device == "cpu":
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            sys.exit("no GPU visible; the CT backbones have no CPU path "
                     "(--device cpu exists for smoke tests only)")
        device = torch.device("cuda")
    use_amp = args.amp and device.type == "cuda"      # bf16 autocast is CUDA-only here
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    w_bits = None if args.w_bits.lower() in ("fp", "none") else int(args.w_bits)
    a_bits = None if args.a_bits.lower() in ("fp", "none") else int(args.a_bits)
    config_tag = QuantSpec(w_bits=w_bits, a_bits=a_bits).tag

    head_cell, head_cond, _, head_split = head_meta(args.head_init)
    cell_model, cell_config = head_cell.split("__")[0], head_cell.split("__")[1]
    if head_cond != args.condition:
        sys.exit(f"head was fit for {head_cond!r}, this run is {args.condition!r}")
    if cell_config != config_tag:
        sys.exit(f"head is for cell {head_cell!r} but this run is {config_tag}; the head "
                 f"must match the bit-width the backbone will run at")

    spec, policy_key = None, None
    if config_tag != "fp":
        if args.ptq_dir is None:
            sys.exit("quantized runs require --ptq-dir: the quantizer must be the one "
                     "Stage 0 selected and calibrated for this cell")
        spec, policy_key = selected_spec(args.ptq_dir, cell_model, w_bits, a_bits)
        print(f"[finetune] quantizer {policy_key}: {spec.to_dict()}", flush=True)

    backbone = models.load(args.model)
    split = load_ptq_split(args.split)

    # The Stage-0 policy and calibration were selected on a dev set; extract writes the
    # split it ran under beside them. Another replicate's --ptq-dir would quantize this
    # run with ranges calibrated on scans that may sit in this holdout.
    if args.ptq_dir is not None:
        ptq_split = os.path.join(args.ptq_dir, "ptq_split.json")
        if not os.path.exists(ptq_split):
            sys.exit(f"[finetune] no {ptq_split}: the --ptq-dir policy cannot be verified "
                     f"against --split (METHOD H)")
        if split_fingerprint(load_ptq_split(ptq_split)) != split_fingerprint(split):
            sys.exit(f"[finetune] --ptq-dir {args.ptq_dir} was selected under split "
                     f"{split_fingerprint(load_ptq_split(ptq_split))}, but --split is "
                     f"{split_fingerprint(split)}")

    # The head carries the split it was fit under. A head from another replicate has the
    # right shape, loads without complaint and scores plausibly, because it is a valid
    # probe -- just for a different train/holdout boundary. Twenty GPU-hours later that is
    # indistinguishable from "finetuning does not help".
    want_split = str(split["split_id"])
    if head_split != want_split:
        sys.exit(f"[finetune] {args.head_init} was fit under split {head_split} but "
                 f"--split {args.split} is {want_split}. The head's train/holdout "
                 f"boundary is not this run's; refusing to train against it.")

    # The init backbone must come from this split too: a student from another replicate
    # has trained on scans in this holdout, and QAT would then be scored on them.
    if args.init != "pretrained":
        assert_checkpoint_split(args.init, split, tag="finetune")

    dataset = backbone.build_dataset()
    by_name = {backbone.sample_name(dataset, i): i for i in range(len(dataset))}

    # ── splits, by name, with -1 masked ───────────────────────────────────
    # val is calib + dev: dev alone leaves ~105 labelled scans for this condition, too
    # noisy to select on. calib's labels are used nowhere else. The Stage-0 head must be
    # fit on train_names ONLY (fit_head --split) or every val reading is inflated by a
    # head that has seen those scans.
    def resolve(names):
        present = [n for n in names if n in by_name]
        if hasattr(backbone, "build_labels"):
            y_all, conds = backbone.build_labels(present)
        else:
            y_all, conds = labels_mod.load(present)
        conds = list(conds)
        if args.condition not in conds:
            sys.exit(f"no condition {args.condition!r}; have {conds[:8]}")
        y = y_all[:, conds.index(args.condition)]
        keep = np.flatnonzero(y != labels_mod.MISSING)
        return ([by_name[present[i]] for i in keep], y[keep].astype(np.float32),
                [present[i] for i in keep])

    tr_idx, tr_y, _ = resolve(split["train_names"])
    va_idx, va_y, _ = resolve(list(split["calib_names"]) + list(split["dev_names"]))
    te_idx, te_y, te_names = resolve(split["holdout_names"])
    if args.max_samples > 0:
        tr_idx, tr_y = tr_idx[:args.max_samples], tr_y[:args.max_samples]
        va_idx, va_y = va_idx[:args.max_samples], va_y[:args.max_samples]
        te_idx, te_y, te_names = (te_idx[:args.max_samples], te_y[:args.max_samples],
                                  te_names[:args.max_samples])
    for tag, y in (("train", tr_y), ("val", va_y), ("test", te_y)):
        if len(np.unique(y)) < 2:
            sys.exit(f"{tag} split is single-class for {args.condition}")
    print(f"[finetune] {args.condition} @ {config_tag} | "
          f"train {len(tr_y)} ({int(tr_y.sum())}+) | val {len(va_y)} "
          f"({int(va_y.sum())}+) | test {len(te_y)} ({int(te_y.sum())}+)", flush=True)

    def loader_for(idx, y, shuffle):
        return DataLoader(_Labelled(dataset, idx, y), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.num_workers,
                          pin_memory=device.type == "cuda", drop_last=False)

    train_loader = loader_for(tr_idx, tr_y, True)
    val_loader = loader_for(va_idx, va_y, False)
    test_loader = loader_for(te_idx, te_y, False)

    # ── model, head, quantizer ────────────────────────────────────────────
    model = backbone.build_model(None if args.init == "pretrained" else args.init).to(device)
    exempt = tuple(getattr(backbone, "HIGH_PRECISION_LAYERS", ()))
    exempt_bits = int(getattr(backbone, "HIGH_PRECISION_BITS", 8))
    feat_dim = int(getattr(backbone, "FEAT_DIM", 0))
    if not feat_dim:
        with torch.no_grad():
            feat_dim = int(model(dataset[tr_idx[0]][0][None].to(device)).shape[-1])
    head, _, _ = load_head(args.head_init, feat_dim)
    head = head.to(device)
    print(f"[finetune] init={args.init}\n[finetune] head={args.head_init} "
          f"(cell {head_cell}, Stage-0 floor {args.floor:.4f})", flush=True)

    n_bn = sum(1 for m in model.modules()
               if isinstance(m, nn.modules.batchnorm._BatchNorm))
    if n_bn:
        print(f"[finetune] WARNING: {n_bn} BatchNorm layers present and LIVE", flush=True)

    observers = None
    if spec is not None and spec.a_bits is not None:
        calib_path = os.path.join(args.ptq_dir, "calibration", f"{cell_model}.npz")
        if not os.path.exists(calib_path):
            sys.exit(f"no {calib_path}: activation ranges must come from Stage 0's "
                     f"calibration of this exact model")
        observers, n_layer, n_attn = seeded_observers(model, spec,
                                                      Calibration.load(calib_path))
        print(f"[finetune] observers seeded from {calib_path}: {n_layer} layers + "
              f"{n_attn} attention tensors; "
              + (f"tracking at percentile={observer_percentile(spec):g}" if tracks_ranges(spec)
                 else f"FROZEN at Stage 0's {spec.a_policy} ranges (no observer equivalent, "
                      f"METHOD E7)"), flush=True)

    pos = float(tr_y.sum())
    pos_weight = torch.tensor([(len(tr_y) - pos) / max(pos, 1.0)], device=device)

    resume = load_resume(args)
    # ── step 0: this run's own frozen-head baseline ───────────────────────
    if resume is None:
        v0_loss, v0_auc, _, _ = evaluate(model, head, val_loader, spec, observers, device,
                                         exempt, exempt_bits, pos_weight)
        _, h0_auc, y_ho0, s_frozen = evaluate(model, head, test_loader, spec, observers, device,
                                              exempt, exempt_bits, pos_weight)
        gap = h0_auc - args.floor
        print(f"[finetune] step 0 (frozen head, this GPU): val_auc={v0_auc:.4f}  "
              f"holdout_auc={h0_auc:.4f}  Stage-0 floor={args.floor:.4f}  gap={gap:+.4f}",
              flush=True)
        if abs(gap) > args.floor_tol:
            with open(os.path.join(args.out, "baseline_mismatch.json"), "w") as fh:
                json.dump({"step0_holdout_auc": h0_auc, "stage0_floor": args.floor,
                           "gap": gap, "tol": args.floor_tol, "policy": policy_key,
                           "spec": spec.to_dict() if spec else None}, fh, indent=2)
            sys.exit(f"[finetune] ABORT: the frozen head scores {h0_auc:.4f} on the holdout "
                     f"here but {args.floor:.4f} in Stage 0 (gap {gap:+.4f} > {args.floor_tol}). "
                     f"This run is not quantizing the network the head was fit on -- a "
                     f"policy/calibration mismatch, or a GPU-architecture difference large "
                     f"enough to matter. Training from here would compare against the wrong "
                     f"baseline.")
    else:
        s0 = resume["step0"]
        v0_loss, v0_auc, h0_auc = s0["val_loss"], s0["val_auc"], s0["holdout_auc"]
        y_ho0, s_frozen = s0["y"], s0["scores"]
        print(f"[finetune] RESUMING {args.out}: training finished in an earlier job (best "
              f"step {resume['best']['step']}, {resume['best']['stop_reason']}). Step 0, "
              f"both phases and the observers are restored from {TRAIN_STATE}; only the "
              f"holdout is scored.", flush=True)
        print(f"[finetune] step 0 (restored): val_auc={v0_auc:.4f}  "
              f"holdout_auc={h0_auc:.4f}  Stage-0 floor={args.floor:.4f}", flush=True)

    n_backbone = sum(p.numel() for p in model.parameters())
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.accum_steps))
    eval_every = max(1, int(round(args.eval_every * steps_per_epoch)))
    total_steps = args.phase2_epochs * steps_per_epoch
    print(f"[finetune] {n_backbone / 1e6:.2f}M backbone params | "
          f"pos_weight={float(pos_weight):.3f}", flush=True)
    # Spell out the arithmetic: every later number in this log is in optimizer steps, and
    # a step is `accum_steps` micro-batches, so "epoch" is a derived unit here, not a
    # given one. 835 train scans / (1 x 8) = 105 steps per epoch on Pillar-0.
    print(f"[finetune] 1 epoch = ceil({len(train_loader)} batches / {args.accum_steps} "
          f"accum) = {steps_per_epoch} optimizer steps "
          f"(batch {args.batch_size} x accum {args.accum_steps} = effective batch "
          f"{args.batch_size * args.accum_steps} scans per step; gradient accumulation, "
          f"not checkpointing)", flush=True)
    print(f"[finetune] budget {args.phase2_epochs} epochs = {total_steps} steps | "
          f"eval every {args.eval_every:g} epoch = {eval_every} steps", flush=True)

    min_steps = int(round(args.min_epochs * steps_per_epoch))
    if args.patience:
        rule = (f"patience {args.patience} evals = {args.patience * args.eval_every:g} "
                f"epochs without improvement; earliest possible stop at "
                f"min-epochs {args.min_epochs:g} = step {min_steps}")
    else:
        rule = (f"early stopping DISABLED (--patience 0): the full {total_steps}-step "
                f"budget runs and the best window inside it is kept")
    print(f"[finetune] selection: best {args.window}-eval moving average of val AUROC "
          f"(= {args.window * args.eval_every:g} epochs of smoothing); {rule}", flush=True)

    ckpt_path = os.path.join(args.out, "checkpoint_best.pt")
    if resume is None:
        trace = [{"phase": 0, "step": 0, "train_loss": None, "val_loss": v0_loss,
                  "val_auc": v0_auc, "val_auc_smoothed": v0_auc, "lr": 0.0}]
        val_floor = v0_auc

        # ── phase 1: head only ────────────────────────────────────────────────
        model.requires_grad_(False)
        head.requires_grad_(True)
        opt = torch.optim.Adam(head.parameters(), lr=args.head_lr)
        p1_steps = int(round(args.phase1_epochs * steps_per_epoch))
        print(f"[finetune] phase 1: head only, {sum(p.numel() for p in head.parameters())} "
              f"trainable params, {p1_steps} steps", flush=True)
        run_phase(model, head, train_loader, val_loader, opt, None, spec, observers, device,
                  use_amp, exempt, exempt_bits, pos_weight, args, p1_steps, eval_every,
                  phase=1, trace=trace, best=None, val_floor=val_floor, min_steps=0)

        # ── phase 2: the backbone joins ───────────────────────────────────────
        if args.scope == "full":
            model.requires_grad_(True)
        n_train_params = (sum(p.numel() for p in model.parameters() if p.requires_grad)
                          + sum(p.numel() for p in head.parameters()))
        print(f"[finetune] phase 2: scope={args.scope}, {n_train_params / 1e6:.2f}M "
              f"trainable params, {total_steps} steps", flush=True)
        groups = [{"params": list(head.parameters()), "lr": args.head_lr}]
        backbone_params = [p for p in model.parameters() if p.requires_grad]
        if backbone_params:                      # --scope head leaves this empty
            groups.insert(0, {"params": backbone_params, "lr": args.lr})
        opt = torch.optim.Adam(groups)
        # T_max is the epoch BUDGET, not the stop: an early stop selects at a non-annealed LR.
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
                 if total_steps > 0 else None)

        best = {"auc": -np.inf, "state": None, "step": 0, "stop_reason": "budget"}
        run_phase(model, head, train_loader, val_loader, opt, sched, spec, observers, device,
                  use_amp, exempt, exempt_bits, pos_weight, args, total_steps, eval_every,
                  phase=2, trace=trace, best=best, val_floor=val_floor, min_steps=min_steps)

        # ── restore the best checkpoint and score the holdout ─────────────────
        if best["state"] is not None:
            model.load_state_dict({k: v.to(device) for k, v in best["state"]["model"].items()})
            head.load_state_dict({k: v.to(device) for k, v in best["state"]["head"].items()})
            set_ranges(observers, best["state"]["observers"])
            print(f"[finetune] restored best: step {best['step']} "
                  f"val_auc(smoothed)={best['auc']:.4f}, with its observer ranges", flush=True)

        # Save BEFORE scoring, so a crash in the holdout pass costs that pass, not the
        # training (see TRAIN_STATE). The checkpoint goes first: the state file is what
        # marks a run resumable, so it must never exist beside a half-written checkpoint.
        torch.save({"step": best["step"],
                    "student": best["state"]["model"] if best["state"] else model.state_dict(),
                    "head": best["state"]["head"] if best["state"] else head.state_dict()},
                   ckpt_path)
        # Diagnostic early checkpoints, also before the state file (see TRAIN_STATE).
        early = best.get("early") or {}
        for k, e in early.items():
            torch.save({"step": e["step"], "student": e["state"]["model"],
                        "head": e["state"]["head"], "observers": e["state"]["observers"]},
                       os.path.join(args.out, f"checkpoint_early{k}.pt"))
        early_meta = {k: {f: v for f, v in e.items() if f != "state"}
                      for k, e in early.items()}
        state_p = os.path.join(args.out, TRAIN_STATE)
        torch.save({"signature": run_signature(args),
                    "best": {k: best[k] for k in ("auc", "step", "stop_reason")},
                    "early": early_meta,
                    "trace": trace, "n_train_params": n_train_params,
                    # the SELECTED step's ranges, restored above (METHOD E6)
                    "observers": snapshot_ranges(observers),
                    "step0": {"val_loss": v0_loss, "val_auc": v0_auc,
                              "holdout_auc": h0_auc, "y": y_ho0, "scores": s_frozen}},
                   state_p + ".tmp")
        os.replace(state_p + ".tmp", state_p)
    else:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["student"])
        head.load_state_dict(ck["head"])
        set_ranges(observers, resume["observers"])
        best = {**resume["best"], "state": None}
        early = {}
        for k, meta in (resume.get("early") or {}).items():
            ek = torch.load(os.path.join(args.out, f"checkpoint_early{k}.pt"),
                            map_location="cpu", weights_only=False)
            early[k] = {**meta, "state": {"model": ek["student"], "head": ek["head"],
                                          "observers": ek["observers"]}}
        trace, n_train_params = resume["trace"], resume["n_train_params"]
        print(f"[finetune] restored best: step {best['step']} "
              f"val_auc(smoothed)={best['auc']:.4f}", flush=True)

    q_loss, q_auc, y_ho, s_q = evaluate(model, head, test_loader, spec, observers,
                                        device, exempt, exempt_bits, pos_weight)
    assert np.array_equal(y_ho, y_ho0), "holdout order changed between passes"
    # The same weights in full precision: separates "QAT adapted the model" from "QAT
    # damaged the representation".
    _, fp_auc, _, s_fp = evaluate(model, head, test_loader, None, observers,
                                  device, exempt, exempt_bits, pos_weight)

    print(f"\n[finetune] HOLDOUT {config_tag}: auc={q_auc:.4f}  (fp eval of the same "
          f"weights: {fp_auc:.4f})  frozen head, this run: {h0_auc:.4f}", flush=True)

    np.savez(os.path.join(args.out, "holdout_scores.npz"),
             names=np.array(te_names), y=y_ho, logits_quant=s_q, logits_fp=s_fp,
             logits_frozen=s_frozen,
             auc_quant=np.float64(q_auc), auc_fp=np.float64(fp_auc),
             auc_frozen=np.float64(h0_auc), floor=np.float64(args.floor),
             config=np.array(config_tag), init=np.array(args.init),
             condition=np.array(args.condition), split_id=np.array(want_split))
    verdict = None
    if args.gate:
        verdict = gate_verdict(y_ho, s_q, s_frozen, args.gate_boot, args.seed)
        with open(os.path.join(args.out, "gate.json"), "w") as fh:
            json.dump({**verdict, "auc_finetuned": q_auc, "auc_frozen_this_run": h0_auc,
                       "stage0_floor": args.floor}, fh, indent=2)

    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump({
            "condition": args.condition, "config": config_tag, "init": args.init,
            "head_init": args.head_init, "scope": args.scope,
            "quant_policy": policy_key, "quant_spec": spec.to_dict() if spec else None,
            "split_id": want_split,
            # METHOD E7: an mse activation clip has no observer, so its ranges stay frozen.
            "activation_ranges": (None if spec is None or spec.a_bits is None else
                                  "tracked" if tracks_ranges(spec) else "frozen"),
            "stage0_floor": args.floor, "step0_holdout_auc": h0_auc,
            "step0_val_auc": v0_auc,
            "n_train": len(tr_y), "n_val": len(va_y), "n_test": len(te_y),
            "steps_per_epoch": steps_per_epoch, "eval_every_steps": eval_every,
            "effective_batch": args.batch_size * args.accum_steps,
            "trainable_params_phase2": int(n_train_params),
            "best_step": best["step"], "best_val_auc_smoothed": best["auc"],
            "stop_reason": best["stop_reason"],
            "lr_schedule_note": ("CosineAnnealingLR T_max is the epoch budget, not the "
                                 "stop step; an early stop selects at a non-annealed LR"),
            "holdout_auc_quant": q_auc, "holdout_auc_fp": fp_auc,
            "holdout_loss_quant": q_loss, "gate": verdict,
            "trace": trace,
            "provenance": provenance(config=vars(args), seeds={"finetune": args.seed}),
        }, fh, indent=2)
    print(f"[finetune] wrote {args.out}/results.json", flush=True)

    # ── DIAGNOSTIC: holdout at earlier checkpoints (--early-offsets) ─────────
    # After results.json on purpose: the reported result never waits on, or depends on,
    # this. It answers one question -- how much the val-selected checkpoint differs from
    # the weights a fixed number of evaluations before it -- and is never a substitute
    # for the selected checkpoint's number.
    if early:
        rows, early_scores = score_early(
            early, model, head, test_loader, spec, observers, device, exempt,
            exempt_bits, pos_weight, y_ho, s_q, args.gate_boot, args.seed)
        with open(os.path.join(args.out, "diagnostic_early.json"), "w") as fh:
            json.dump({"note": "DIAGNOSTIC, not an endpoint: holdout AUROC of the weights "
                               "N evaluations before the val-selected checkpoint",
                       "selected_step": best["step"], "selected_holdout_auc": q_auc,
                       "eval_every_steps": eval_every, "early": rows}, fh, indent=2)
        np.savez(os.path.join(args.out, "diagnostic_scores.npz"),
                 names=np.array(te_names), y=y_ho, logits_selected=s_q, **early_scores)
        for r in rows:
            print(f"[finetune] DIAGNOSTIC (not an endpoint): {r['offset_used']} evals "
                  f"earlier, step {r['step']}: holdout {r['holdout_auc']:.4f}, "
                  f"early - selected {r['early_minus_selected']:+.4f} "
                  f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
                  f"{'  (clamped)' if r['clamped'] else ''}", flush=True)

    if verdict is not None:
        print(f"[finetune] GATE: finetuned {q_auc:.4f} - frozen {h0_auc:.4f} = "
              f"{verdict['delta']:+.4f}, paired 95% CI [{verdict['ci_lo']:+.4f}, "
              f"{verdict['ci_hi']:+.4f}] -> {'PASS' if verdict['passed'] else 'FAIL'}",
              flush=True)
        if not verdict["passed"]:
            sys.exit("[finetune] GATE FAILED: finetuning did not beat this backbone's own "
                     "frozen head on the holdout, so there is nothing for a QAT comparison "
                     "to measure. Stopping the chain here is the point.")


def run_phase(model, head, train_loader, val_loader, opt, sched, spec, observers, device,
              use_amp, exempt, exempt_bits, pos_weight, args, total_steps, eval_every,
              phase, trace, best, val_floor, min_steps=0):
    """Train for `total_steps` optimizer steps, validating every `eval_every`.

    Selection is on a moving average of val AUROC, not val loss: AUROC is the endpoint,
    and under class imbalance the loss can drift while the ranking does not. The collapse
    guard compares against `val_floor`, the frozen head's val AUROC measured at step 0 --
    same scans, same GPU, same quantizer -- never against a holdout number.

    **Early stopping decides how much training each arm receives, so a stopping rule that
    fires on noise silently turns a two-arm comparison into a comparison of run lengths.**
    That is what happened at W2A4 in the first complete chain: both arms dipped after step
    104, the teacher posted an improvement on its fourth non-improving evaluation and reset
    the counter, the student missed by 0.0013 and was stopped -- after 1 epoch of backbone
    updates against the teacher's 4.7. Hence a longer window, a longer patience, and
    `min_steps`, below which patience cannot fire at all. `patience=0` disables it outright
    and gives every arm exactly the same budget, which is the cleanest thing to do when the
    runs are being compared to each other.
    """
    window = deque(maxlen=args.window)
    no_improve, below_floor, step = 0, 0, 0
    # --early-offsets: CPU copies of the last max(offsets) evaluations' weights, so that
    # when a new best is found the weights K evaluations before it are still at hand.
    # Read only by the diagnostic after training; nothing here feeds back into selection.
    offsets = parse_offsets(getattr(args, "early_offsets", ""))
    history = deque(maxlen=max(offsets)) if offsets and best is not None else None
    it = iter(train_loader)
    train_backbone = phase == 2 and args.scope == "full"
    model.train(train_backbone)
    head.train()

    while step < total_steps:
        opt.zero_grad(set_to_none=True)
        # Weights change only at opt.step(), so one range cache per optimizer step is
        # exact across its micro-batches -- and saves the MSE clip search 7 times in 8.
        wcache = {}
        train_loss, micro = 0.0, 0
        for _ in range(args.accum_steps):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(train_loader)
                x, y = next(it)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()
            ctx = quant_ctx(model, spec, observers,
                            phase == 2 and spec is not None and tracks_ranges(spec),
                            exempt, exempt_bits, wcache)
            z = _forward(model, x, ctx, use_amp)
            logit = head(z.float()).squeeze(-1)
            loss = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
            (loss / args.accum_steps).backward()
            train_loss += float(loss.detach())
            micro += 1
        opt.step()
        if sched is not None:
            sched.step()
        step += 1

        if step % eval_every and step != total_steps:
            continue

        v_loss, v_auc, _, _ = evaluate(model, head, val_loader, spec, observers, device,
                                       exempt, exempt_bits, pos_weight)
        model.train(train_backbone)
        head.train()
        window.append(v_auc)
        smoothed = float(np.mean(window))
        trace.append({"phase": phase, "step": step, "train_loss": train_loss / micro,
                      "val_loss": v_loss, "val_auc": v_auc, "val_auc_smoothed": smoothed,
                      "lr": opt.param_groups[0]["lr"]})
        print(f"[finetune] p{phase} step {step:4d}/{total_steps}  "
              f"train={train_loss / micro:.4f}  val={v_loss:.4f}  "
              f"val_auc={v_auc:.4f}  smooth={smoothed:.4f}", flush=True)

        if best is None:                       # phase 1 never selects a checkpoint
            continue

        if len(window) == window.maxlen and smoothed > best["auc"]:
            best.update(auc=smoothed, step=step, state={
                "model": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
                "head": {k: v.detach().cpu().clone()
                         for k, v in head.state_dict().items()},
                # The ranges this checkpoint was validated with (METHOD E6).
                "observers": snapshot_ranges(observers),
            })
            if history is not None:
                best["early"] = early_from_history(history, offsets)
            no_improve = 0
        elif len(window) == window.maxlen:
            no_improve += 1
        if history is not None:
            history.append({"step": step, "val_auc": v_auc, "val_auc_smoothed": smoothed,
                            "state": best["state"] if best["step"] == step else {
                                "model": {k: v.detach().cpu().clone()
                                          for k, v in model.state_dict().items()},
                                "head": {k: v.detach().cpu().clone()
                                         for k, v in head.state_dict().items()},
                                "observers": snapshot_ranges(observers)}})

        below_floor = below_floor + 1 if smoothed < val_floor - args.collapse_margin else 0
        if below_floor >= 3:
            best["stop_reason"] = "collapse"
            print(f"[finetune] COLLAPSE: smoothed val AUROC {smoothed:.4f} is below the "
                  f"frozen head's {val_floor:.4f} - {args.collapse_margin} for 3 "
                  f"evaluations. Stopping.", flush=True)
            return
        if args.patience and step >= min_steps and no_improve >= args.patience:
            best["stop_reason"] = "patience"
            print(f"[finetune] early stop: {no_improve} non-improving windows", flush=True)
            return


if __name__ == "__main__":
    main()

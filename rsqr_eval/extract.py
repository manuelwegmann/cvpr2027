"""Stage 2 — standardized features across the quantization grid, for any backbone.

    python -m rsqr_eval.extract --model pillar0 --split runs/<rN>/ptq_split.json \
        --ckpt teacher=runs/<rN>/T_star.pt --ckpt s_rand=runs/<rN>/<student>/checkpoint_best.pt \
        --ckpt rand_s0=random@runs/<rN>/T_star.pt#0 --out runs/<rN>/grid

Three stages in one GPU job, because they share the expensive thing — reading CT volumes:

  E1  calibrate   activation histograms for every quantized model, on the calib scans
  E2  select      per (model, bit-config), the PTQ policy that best preserves that
                  model's OWN full-precision features, scored on the dev scans. Label-free
                  and test-free. This is what stops the baseline being a strawman: the
                  teacher gets the best PTQ an honest search finds, not a coded default.
  E3  extract     [N, D] features for every (model, config, scheme) over the test scans

Floor nets (`name=random[@ref.pt][#seed]`, METHOD D6) skip E1 and E2 and get the fp cell
only. Otherwise every stage runs all models and all configs against each batch while it
is resident.
Measured on this workload: caching (forward-only) and training (forward+backward) both ran
at 1.05 s/scan, i.e. the job is entirely dataloader-bound and GPU work hides inside the
data wait. One pass per config would cost roughly the config count in wall time for
identical results.

Nothing a model gets here depends on which other models share the job: its calibration
(own hooks and SDPA patch per model), its policy search (own loader pass and weight-range
cache) and its features (the shared weight-range cache is keyed by layer object) are
computed per model. The one exception is agreement.csv's teacher-FP columns, which need the
teacher's FP cell in the same payload. So a replicate's grid may be extracted in two jobs on
one GPU type, teacher + floor nets and then the student (METHOD A9, 2026-11-11), and joined
by `merge_features`, which recomputes agreement.csv on the merged grid.

Test scans come from split.json by NAME, never by re-deriving a permutation — the dataset
drops scans without a labels row, so an index-based selection would shift silently if the
discovered count ever changed.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr._provenance import provenance                                    # noqa: E402
from rsqr.fit import LOADER_TIMEOUT                                        # noqa: E402
from rsqr.ptq import (Calibration, QuantSpec, calibrate_many,             # noqa: E402
                      parse_bits, quantized_forward, select_policy)
from rsqr_eval import _slurm, labels as labels_mod, models   # noqa: E402
from rsqr_eval.splits import (assert_checkpoint_split,  # noqa: E402
                              resolve_and_persist, split_fingerprint)

# METHOD D3: w3a4 and w3a3 sit just below the training range [4, 8].
DEFAULT_CONFIGS = "fp,w8a8,w6a6,w4a4,w3a4,w3a3"
DEFAULT_SCHEMES = "ptq_best"

# `--ckpt name=random[@ref.pt][#seed]` builds the backbone's architecture with untrained
# weights instead of loading a checkpoint. See parse_random() for what `@ref.pt` is for.
# Such a net is a FLOOR (METHOD D6): it is extracted at fp only, in the same job and file
# as the grid, gets no calibration or policy search, and is listed in the payload's
# `floor_models` so the analysis never treats it as a student.
RANDOM_INIT = "random"


def parse_random(path):
    """`random`, `random#7`, `random@ref.pt`, `random@ref.pt#7` -> (reference, seed) or None.

    **`@ref.pt` is not a convenience, and leaving it off is a real trap.** The control is
    only a control if it has the same architecture as the models it is a floor for, and
    "the architecture" is not fixed by the backbone alone: a BatchNorm-folded checkpoint
    has no BatchNorm and its convolutions carry a bias, so `build_model(None)` against a
    folded teacher produces a *structurally different* network — different module list,
    different quantization scope — while looking perfectly healthy. Pillar-0's `T_star.pt`
    is folded, so this is the normal case here, not a corner case.

    Naming a reference checkpoint routes the build through `build_model(ref)`, which
    already detects folding from the state dict, and the weights are then thrown away by
    `randomize`. So the control inherits the reference's structure by construction rather
    than by a flag someone has to remember to match.
    """
    if path.split("@")[0].split("#")[0] != RANDOM_INIT:
        return None
    rest = path[len(RANDOM_INIT):]
    seed = 0
    if "#" in rest:
        rest, _, seed_s = rest.partition("#")
        seed = int(seed_s)
    return (rest[1:] if rest.startswith("@") else None), seed


def randomize(model, seed: int):
    """Re-initialize every parameter in place, keeping the architecture.

    The control this exists for asks whether a quantized teacher retains any of its
    original geometry, and that question only has an answer against a floor: a network of
    the same shape, fed the same scans, that has learned nothing. Two properties matter and
    both are asserted rather than assumed.

    **Every parameter is actually reset.** `reset_parameters()` is the module's own
    published initializer, so calling it reproduces the distribution the architecture would
    have been trained from -- not a distribution chosen here. But it is a *module* method,
    so bare `nn.Parameter` attributes (positional embeddings, class tokens, LayerScale
    gammas) are not covered by it and would otherwise stay PRETRAINED, quietly leaving real
    learned structure in a cell labelled "untrained". Those are re-drawn from a Gaussian
    matched to the tensor's own std, which keeps the network in the activation regime its
    trained counterpart occupies instead of a scale this function invented. A tensor whose
    std is 0 (a zero-initialized gate or bias) stays 0, which is what its initializer would
    have produced anyway. The split is printed so a backbone where the bare-parameter share
    is large enough to matter is visible rather than inferred.

    **Buffers are reset too**, via `_BatchNorm.reset_parameters`, which calls
    `reset_running_stats`. A random-weight network carrying pretrained BatchNorm statistics
    is neither trained nor untrained.

    The result is reproducible given `(starting model, seed)` rather than the seed alone,
    since the bare-parameter path reads the scale it is matching off the incoming tensor.
    In use the starting model is `build_model(ref)`, which is deterministic, so a rerun
    with the same seed reproduces the control exactly.
    """
    torch.manual_seed(seed)                       # reset_parameters() draws from global RNG
    covered = set()
    for mname, mod in model.named_modules():
        if callable(getattr(mod, "reset_parameters", None)):
            mod.reset_parameters()
            covered.update(f"{mname}.{pn}" if mname else pn
                           for pn, _ in mod.named_parameters(recurse=False))
    gen = torch.Generator().manual_seed(seed + 1)
    n_bare = 0
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if pname in covered:
                continue
            n_bare += p.numel()
            std = float(p.detach().float().std()) if p.numel() > 1 else 0.0
            p.copy_(torch.normal(0.0, std, p.shape, generator=gen).to(p.dtype)
                    if std > 0 else torch.zeros_like(p))
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[extract] randomize(seed={seed}): {(n_all - n_bare) / 1e6:.3f}M params via "
          f"reset_parameters(), {n_bare / 1e6:.3f}M bare tensors via scale-matched normal "
          f"({100 * n_bare / n_all:.2f}%)")
    return model


# ── feature-agreement metrics (post-hoc, on the extracted matrices) ────────────
# Mean per-scan cosine to a reference is misleading on its own for this model: these are
# l2-normed CLIP latents sharing one dominant direction, and the dataset-mean feature is
# ~0.75 of a typical feature's norm, so an output collapsing toward that mean scores ~0.75
# while carrying no scan-specific information. A previous student hit raw cos 0.754 at W4A2
# while retaining 1.3% of the teacher's scan-to-scan variance and probing at chance. The
# mean-removed quantities caught it; raw cosine did not.

def _centred(X):
    return X - X.mean(axis=0, keepdims=True)


def mean_cosine(A, B):
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return float(np.mean((A * B).sum(axis=1) / np.maximum(den, 1e-12)))


def linear_cka(X, Y):
    """Rotation/scale/translation-invariant agreement of scan-by-scan geometry."""
    X, Y = _centred(X), _centred(Y)
    cross = np.linalg.norm(X.T @ Y, "fro") ** 2
    denom = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(cross / max(denom, 1e-30))


# effective_rank is the participation ratio of the centred covariance spectrum, i.e.
# exp(Renyi entropy) of order alpha=2 of the normalised eigenvalues. alpha=2 discounts
# the small-eigenvalue tail, so the number counts the directions that carry the variance,
# and centring keeps the shared mean direction (see the note above _centred) from
# counting as one.

def _svals(X):
    """Singular values, descending."""
    return np.linalg.svd(X, compute_uv=False)


def _participation_ratio(s):
    lam = s ** 2
    return float(lam.sum() ** 2 / max((lam ** 2).sum(), 1e-30))


def effective_rank(X):
    """Participation ratio of the centred covariance spectrum; ~1 means total collapse."""
    return _participation_ratio(_svals(_centred(X)))


def variance_kept(X, ref):
    return float((_centred(X) ** 2).sum() / max((_centred(ref) ** 2).sum(), 1e-30))


def _spread(X):
    """Between-scan structure as a fraction of the constant part: mean||x-mu|| / ||mu||.

    The only column in this table that a *full-precision* row can fail. Every other
    statistic here is relative to an FP reference, so the FP row reads 1.0 by construction
    and a broken teacher looks perfect -- which is exactly how a Merlin T* that emitted the
    same vector for every scan (spread 1.1e-3, against 0.21 for the same encoder in
    `../qit`) got all the way to a finished features.npz. Scale-free, label-free, and
    meaningful for an l2-normed backbone too, where it reduces to the mean distance to the
    centroid divided by the centroid's norm -- Pillar-0's teacher FP reads 0.662. There is
    no universal threshold; compare a cell against the FP row of the same backbone.
    """
    mu = X.mean(0)
    return float(np.linalg.norm(X - mu, axis=1).mean() / max(np.linalg.norm(mu), 1e-12))


def plan_cells(models, floors, configs, schemes, teacher="teacher"):
    """Which cells each model gets: (model_configs, cells).

    A floor net (METHOD D6) gets the fp cell only; every other model the whole grid, with
    one cell per scheme for each quantized config. `configs` is [(tag, w_bits, a_bits)];
    `cells` is [(model, config, scheme, key)], FP cells keyed without a scheme.
    """
    if teacher in floors:
        raise ValueError(f"the teacher {teacher!r} cannot be a random-init floor net: it "
                         f"would get the fp cell only, and analyze refuses it")
    if floors and "fp" not in {t for t, _, _ in configs}:
        raise ValueError("floor nets are extracted at fp, and the analysis compares them with "
                         "the teacher's fp cell: include 'fp' in --configs")
    model_configs = {m: ([c for c in configs if c[0] == "fp"] if m in floors else list(configs))
                     for m in models}
    cells = []
    for m in models:
        for tag, w, a in model_configs[m]:
            if w is None and a is None:
                cells.append((m, tag, "fp", f"feat_{m}__{tag}"))
            else:
                for sch in schemes:
                    cells.append((m, tag, sch, f"feat_{m}__{tag}__{sch}"))
    return model_configs, cells


def agreement_table(payload, cells):
    """One row per (model, config, scheme), against teacher-FP and against own-FP.

    Both references matter and answer different questions: teacher-FP is fidelity to the
    original model, own-FP is quantization robustness of whatever that model became.

    Runs the linear algebra single-threaded on purpose. The wheel's OpenBLAS is built
    NO_AFFINITY with MAX_THREADS=64, so on a smaller cpuset it spawns threads that thrash
    rather than help: one [2500, 512] SVD measured 20.8 s multi-threaded against 0.15 s
    pinned to one thread, i.e. this whole table went from ~45 min to ~30 s. Scoped here
    rather than set as an env var so nothing else in the process is affected.
    """
    rows = []
    teacher_fp = payload.get("feat_teacher__fp")
    for model, config, scheme, key in cells:
        X = payload[key].astype(np.float64)
        own_fp = payload.get(f"feat_{model}__fp")

        # A cell whose quantization overflowed poisons every metric here, and LAPACK's SVD
        # answers a non-finite matrix with LinAlgError rather than NaN -- which used to
        # take the whole stage down *after* E3 had finished, discarding the summary for 67
        # healthy cells because one had died (a Merlin w3a4 cell, 4.6M NaN over 2496 of
        # 2500 rows). One dead cell is a finding about that cell, not a reason to lose the
        # other 67, so it is recorded as NaN and named loudly instead.
        n_bad = int((~np.isfinite(X)).any(axis=1).sum())
        if n_bad:
            print(f"[extract] WARNING {key}: {n_bad}/{len(X)} rows non-finite — that cell "
                  f"overflowed. Its agreement metrics are NaN; every other cell is "
                  f"unaffected. Do not quote it, and find out why it overflowed before "
                  f"relying on that cell.")
            rows.append(dict(model=model, config=config, scheme=scheme,
                             effective_rank=np.nan, spread=np.nan,
                             n_nonfinite_rows=n_bad))
            continue
        with threadpool_limits(limits=1):
            rank = effective_rank(X)
        row = dict(model=model, config=config, scheme=scheme,
                   effective_rank=rank,
                   spread=_spread(X))
        if teacher_fp is not None:
            t = teacher_fp.astype(np.float64)
            # No raw (uncentred) cosine: it saturates near 1 whenever the features share
            # a mean direction (METHOD D8, question 13). The policy search keeps it.
            row.update(cos_centred_teacher_fp=mean_cosine(_centred(X), _centred(t)),
                       cka_teacher_fp=linear_cka(X, t),
                       var_kept_teacher_fp=variance_kept(X, t))
        if own_fp is not None:
            o = own_fp.astype(np.float64)
            row.update(cos_centred_own_fp=mean_cosine(_centred(X), _centred(o)),
                       cka_own_fp=linear_cka(X, o),
                       var_kept_own_fp=variance_kept(X, o))
        row["n_nonfinite_rows"] = 0
        rows.append(row)
    return pd.DataFrame(rows)


def feature_names(ptq_split, feature_set):
    """The scans a `--feature-set` extracts; `fit` is train + calib + dev. `val` is Merlin's
    official val, where the Pillar-0 probes are fit (METHOD D4); only a split drawn from
    the official column has it."""
    if feature_set == "val":
        if "val_names" not in ptq_split:
            sys.exit("[extract] --feature-set val needs a split drawn from Merlin's official "
                     "column (splits --official); this one has no val_names")
        return list(ptq_split["val_names"])
    return {
        "holdout": list(ptq_split["holdout_names"]),
        "train": list(ptq_split["train_names"]),
        "dev": list(ptq_split["dev_names"]),
        "calib": list(ptq_split["calib_names"]),
        "fit": (list(ptq_split["train_names"]) + list(ptq_split["calib_names"])
                + list(ptq_split["dev_names"])),
    }[feature_set]


def require_p_ranges(calib, path):
    """Exit if a calibration has attention sites but no P ranges.

    Archive calibrations under the retired log2 P quantizer recorded q/k/v only. Reusing
    one would make every quantized attention site raise at E2, after the policy search
    has started; this says why, before.
    """
    hk = calib.hists
    if any(k.endswith("::q") for k in hk) and not any(k.endswith("::p") for k in hk):
        sys.exit(f"{path} has no attention-probability (P) ranges: it predates linear P "
                 f"(METHOD B5). Use a fresh --out.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="backbone module name (see rsqr_eval/models/)")
    ap.add_argument("--split", required=True,
                    help="base split.json, or the ptq_split.json the models being "
                         "extracted were built under — the latter is used as-is and is "
                         "what keeps calib/dev identical to what they trained with")
    ap.add_argument("--ckpt", action="append", required=True,
                    help="'teacher', 'name=path/to/checkpoint_best.pt', or "
                         "'name=random[@ref.pt][#seed]' for an untrained "
                         "same-architecture floor net, extracted at fp only (D6; name the "
                         "reference checkpoint whenever the models compared against it "
                         "are BatchNorm-folded); repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None,
                    help="label CSV; default data/merlin (RSQR_DATA)")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--schemes", default=DEFAULT_SCHEMES)
    ap.add_argument("--n-calib", type=int, default=64)
    ap.add_argument("--n-dev", type=int, default=128)
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for carving calib/dev out of a BASE split's fit pool; must "
                         "match the one the models were built under, and is required with "
                         "a base split (no default, METHOD C8). Ignored when --split is "
                         "already a derived ptq_split.json, which is the safe form.")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-scans", type=int, default=-1, help="cap test scans (smoke runs)")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="permit a CPU extraction; for test backbones, not real ones")
    ap.add_argument("--feature-set", default="holdout",
                    choices=["holdout", "val", "train", "dev", "calib", "fit"],
                    help="which partition to extract features over. Default 'holdout' is "
                         "the test set every probe result is measured on (Pillar-0: "
                         "Merlin's official test). 'val' is official val, where the "
                         "Pillar-0 probes are fit (METHOD D4). "
                         "'fit' = train + calib + dev (everything but holdout and val), "
                         "and exists so a probe can be FIT on one partition and SCORED on "
                         "the holdout instead of cross-validated inside it. Calibration "
                         "and PTQ policy selection always read calib/dev regardless of "
                         "this flag -- it changes only which scans E3 extracts.")
    ap.add_argument("--skip-selection", action="store_true",
                    help="reuse an existing ptq_selected.json instead of re-searching")
    ap.add_argument("--stop-after-selection", action="store_true",
                    help="exit once ptq_selected.json is written, before E3. On an A40 a "
                         "full Pillar-0 grid (E1 ~3h + E2 ~34h + E3 ~12.5h) exceeds the "
                         "48h partition cap, so it runs as two jobs: this one, then an "
                         "afterok one with --skip-selection.")
    _slurm.add_argument(ap)
    args = ap.parse_args()
    # Checked here, not in spec_for: an unknown scheme would otherwise surface only after
    # calibration and the policy search, hours into the job.
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
    if set(schemes) - {"ptq_best"}:
        ap.error(f"--schemes {args.schemes!r}: the only extraction scheme is ptq_best")

    if _slurm.handle(args, "extract"):
        return

    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("no GPU visible; the CT backbones have no CPU path")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    backbone = models.load(args.model)

    configs = [(t.strip(), *parse_bits(t.strip())) for t in args.configs.split(",") if t.strip()]

    dataset = backbone.build_dataset()
    print(f"[extract] backbone={args.model} | dataset: {len(dataset)} scans discovered")

    # ── E0: splits ────────────────────────────────────────────────────────
    # `--split` takes either a base split.json or the ptq_split.json a replicate was
    # trained under. The second form is the one to prefer: re-deriving calib/dev here with
    # a seed that does not match the student's puts the PTQ policy on scans it trained on.
    # A calibration or a selected policy already in --out is reused below. It can be
    # trusted only if the split it was made under is there too, and resolve_and_persist
    # then checks that split against --split (METHOD H).
    had_split = os.path.exists(os.path.join(args.out, "ptq_split.json"))
    ptq_split = resolve_and_persist(args.split, args.out, args.n_calib, args.n_dev,
                                    args.split_seed, tag="extract")
    reusable = [p for p in (os.path.join(args.out, "calibration"),
                            os.path.join(args.out, "ptq_selected.json")) if os.path.exists(p)]
    if reusable and not had_split:
        sys.exit(f"[extract] {args.out} holds {[os.path.basename(p) for p in reusable]} "
                 f"but no ptq_split.json: the split they were selected under cannot be "
                 f"verified against --split (METHOD H). Copy the ptq_split.json with them.")
    split_id = split_fingerprint(ptq_split)
    print(f"[extract] split: test={len(ptq_split['holdout_names'])} "
          f"calib={len(ptq_split['calib_names'])} dev={len(ptq_split['dev_names'])} "
          f"train={len(ptq_split['train_names'])}  (disjointness asserted)")

    name_to_idx = {backbone.sample_name(dataset, i): i for i in range(len(dataset))}

    def indices_for(names):
        idx = [name_to_idx[n] for n in names if n in name_to_idx]
        if len(idx) != len(names):
            print(f"[extract] WARNING: {len(names) - len(idx)} scans from the split were "
                  f"not found in the dataset")
        return idx

    def make_loader(names, cap=-1, shuffle=False):
        idx = indices_for(names)
        if cap > 0:
            idx = idx[:cap]
        return DataLoader(
            Subset(dataset, idx), batch_size=args.batch_size, shuffle=shuffle,
            num_workers=4, pin_memory=True,
            timeout=LOADER_TIMEOUT,          # a hung worker fails the job, not holds it
            collate_fn=lambda items: (torch.stack([it[0] for it in items]),)), idx

    # ── models ────────────────────────────────────────────────────────────
    nets, floors = {}, []
    for entry in args.ckpt:
        name, _, path = entry.partition("=")
        spec_rand = parse_random(path)
        if spec_rand is not None:
            floors.append(name)
            ref, seed = spec_rand
            # build_model(ref) for the STRUCTURE only; randomize() discards the weights.
            m = randomize(backbone.build_model(ref), seed)
            print(f"[extract] {name}: RANDOM INIT (seed {seed}) — untrained control, "
                  f"architecture from {ref or 'the pretrained backbone'}")
        else:
            # A random-init control has seen no data, so only trained checkpoints are
            # checked. A student from another replicate trained on scans in THIS holdout.
            if path:
                assert_checkpoint_split(path, ptq_split, tag="extract")
            m = backbone.build_model(path or None)
            print(f"[extract] {name}: {'student ' + path if path else 'pretrained backbone'}")
        nets[name] = m.to(device).eval()
    # Floor nets get the fp cell only (D6); everything else gets the whole grid.
    try:
        model_configs, cells = plan_cells(list(nets), floors, configs, schemes)
    except ValueError as e:
        sys.exit(f"[extract] {e}")
    quantized_nets = [n for n in nets if n not in floors]

    # Informational. A backbone computing a matmul outside rsqr.ptq.QUANTIZABLE modules and
    # SDPA no longer runs it silently in FP: the coverage guard (METHOD B1b) refuses it at
    # the first quantized forward. This print says how much of the model the patched
    # modules own.
    from rsqr.ptq import QUANTIZABLE
    # Layers the backbone declares as high-precision (e.g. the stem conv, whose input IS
    # the image). Empty for backbones that declare nothing, so this is a no-op elsewhere.
    exempt = tuple(getattr(backbone, "HIGH_PRECISION_LAYERS", ()))
    exempt_bits = int(getattr(backbone, "HIGH_PRECISION_BITS", 8))
    print(f"[extract] high-precision layers: {exempt or '(none)'} @ {exempt_bits} bits")
    _probe = next(iter(nets.values()))
    n_q = sum(1 for m in _probe.modules() if isinstance(m, QUANTIZABLE))
    n_all = sum(1 for _ in _probe.modules())
    # Report PARAMETER coverage, not module counts. The module denominator includes
    # containers (Sequential, BasicBlock, the model itself) and parameter-free ops (ReLU,
    # pooling, Identity left behind by BatchNorm folding), none of which have weights to
    # quantize -- so it reads as poor coverage when there is none missing. A folded
    # ResNet18 is "20 of 69 modules" and 100.00% of parameters.
    p_all = sum(p.numel() for p in _probe.parameters())
    p_q = sum(p.numel() for m in _probe.modules() if isinstance(m, QUANTIZABLE)
              for p in m.parameters(recurse=False))
    outside = [n for n, m in _probe.named_modules()
               if not isinstance(m, QUANTIZABLE) and any(True for _ in m.parameters(recurse=False))]
    print(f"[extract] quantization scope: {p_q / 1e6:.3f}M of {p_all / 1e6:.3f}M params "
          f"= {100 * p_q / p_all:.2f}%  ({n_q} quantizable modules of {n_all} total, "
          f"the rest being containers and parameter-free ops)")
    if outside:
        print(f"[extract]   parameters left FP by design in {len(outside)} module(s): "
              f"{', '.join(sorted({type(dict(_probe.named_modules())[n]).__name__ for n in outside}))}")

    # ── E1: calibrate ─────────────────────────────────────────────────────
    calib_path = os.path.join(args.out, "calibration")
    os.makedirs(calib_path, exist_ok=True)
    calibs = {}
    missing = [n for n in quantized_nets if not os.path.exists(f"{calib_path}/{n}.npz")]
    if missing:
        loader, _ = make_loader(ptq_split["calib_names"])
        print(f"[extract] E1 calibrating {len(missing)} models on "
              f"{len(ptq_split['calib_names'])} scans...")
        fresh = calibrate_many({n: nets[n] for n in missing}, loader,
                               n_batches=-1, device=device)
        for n, c in fresh.items():
            c.save(f"{calib_path}/{n}.npz")
    for n in quantized_nets:
        calibs[n] = Calibration.load(f"{calib_path}/{n}.npz")
        require_p_ranges(calibs[n], f"{calib_path}/{n}.npz")
        print(f"[extract] E1 {n}: {len(calibs[n].hists)} layers calibrated "
              f"over {calibs[n].n_batches} batches")

    # ── E2: policy selection on dev ───────────────────────────────────────
    selected_path = os.path.join(args.out, "ptq_selected.json")
    if args.skip_selection and os.path.exists(selected_path):
        with open(selected_path) as fh:
            selected_blob = json.load(fh)
        print(f"[extract] E2 reusing {selected_path}")
    else:
        dev_loader, _ = make_loader(ptq_split["dev_names"])
        selected_blob = {"provenance": provenance(config=vars(args)), "selected": {}}
        print(f"[extract] E2 selecting PTQ policy on {len(ptq_split['dev_names'])} dev "
              f"scans (label-free, scored vs each model's own FP output)")
        for mname in quantized_nets:
            model = nets[mname]
            for tag, w, a in configs:
                if w is None and a is None:
                    continue
                best, grid = select_policy(model, dev_loader, calibs[mname], w, a,
                                           exempt=exempt, exempt_bits=exempt_bits,
                                           device=device)
                selected_blob["selected"][f"{mname}::{tag}"] = {
                    "spec": best.to_dict(),
                    "grid": [{k: v for k, v in r.items() if k != "spec"} for r in grid],
                }
                runner_up = grid[1]["cosine"] if len(grid) > 1 else float("nan")
                print(f"[extract] E2 {mname:10s} {tag:6s} -> w={best.w_policy} "
                      f"a={best.a_policy}({best.a_percentile:g})  "
                      f"cos={grid[0]['cosine']:.4f} (next {runner_up:.4f})")
        with open(selected_path, "w") as fh:
            json.dump(selected_blob, fh, indent=2)
        print(f"[extract] wrote {selected_path}")
    if args.stop_after_selection:
        print("[extract] --stop-after-selection: E1/E2 done, exiting before E3")
        return

    # ── E3: extract over the requested partition ──────────────────────────
    #
    # Default is the holdout, which is what every probe result in the project is measured
    # on. `--feature-set fit` extracts the complement instead, so a probe can be fit on the
    # train pool and scored once on the holdout rather than cross-validated inside it --
    # the estimator a downstream finetune has to be compared against, since the finetune
    # also trains on the train pool. E1/E2 are untouched: calibration histograms and the
    # PTQ policy still come from calib/dev, so a `fit` extraction reuses the *same*
    # per-model quantization policy the holdout extraction used.
    test_loader, test_idx = make_loader(feature_names(ptq_split, args.feature_set),
                                        cap=args.max_scans)
    names = [backbone.sample_name(dataset, i) for i in test_idx]
    print(f"[extract] E3 extracting {len(quantized_nets)} models x {len(configs)} configs x "
          f"{len(schemes)} schemes"
          + (f" + {len(floors)} floor nets at fp" if floors else "")
          + f" over {len(names)} {args.feature_set} scans")

    def spec_for(mname, tag, w, a, scheme):
        if scheme == "ptq_best":
            return QuantSpec(**selected_blob["selected"][f"{mname}::{tag}"]["spec"])
        raise ValueError(scheme)

    from rsqr.fit import _pbar
    acc = {key: [] for _, _, _, key in cells}
    # Weight clipping ranges are identical on every batch, and the context below is entered
    # once per batch per cell, so this cache turns the per-cell MSE range search into a
    # one-off. Ranges are a few hundred floats per layer, unlike the ~700MB quantized
    # weights, so holding them for every cell is free.
    wcache = {}
    for batch in _pbar(test_loader, desc="extracting"):
        x = batch[0].to(device, non_blocking=True)
        with torch.no_grad():
            for mname, model in nets.items():
                for tag, w, a in model_configs[mname]:
                    if w is None and a is None:
                        acc[f"feat_{mname}__{tag}"].append(model(x).float().cpu())
                        continue
                    for sch in schemes:
                        key = f"feat_{mname}__{tag}__{sch}"
                        with quantized_forward([model],
                                               spec_for(mname, tag, w, a, sch),
                                               calibs[mname],
                                               weight_range_cache=wcache,
                                               exempt=exempt,
                                               exempt_bits=exempt_bits):
                            f = model(x)
                        acc[key].append(f.float().cpu())

    # A backbone that owns its labels (image-classification datasets: the class index is
    # part of the dataset) supplies them directly. The CT backbones do not -- their labels
    # live in a separate report-derived CSV matched by scan name -- so those fall through
    # to the table. Checked by capability rather than by backbone name so a new dataset
    # needs no branch here.
    if hasattr(backbone, "build_labels"):
        labels, label_names = backbone.build_labels(names)
        print(f"[extract] labels from backbone: {labels.shape} over "
              f"{len(label_names)} classes")
    else:
        labels, label_names = labels_mod.load(names, args.labels)
    print(f"[extract] labels: {labels.shape} over {len(label_names)} conditions")

    payload = {
        "names": np.array(names),
        "labels": labels,
        "label_names": np.array(label_names),
        "models": np.array(list(nets)),
        "configs": np.array([t for t, _, _ in configs]),
        "schemes": np.array(schemes),
        "cells": np.array([f"{m}|{c}|{s}|{k}" for m, c, s, k in cells]),
        # Which partition these rows are. Stored because a `fit` features.npz looks exactly
        # like a holdout one and probing it as if it were the holdout would cross-validate
        # inside the training pool without any error being raised. Enforced by
        # `_analysis.open_features`, which every loader in the project goes through.
        "feature_set": np.array(args.feature_set),
        # WHICH partition, not just which part of it. Two extractions can agree on
        # `names` and still have been quantized under policies selected on different dev
        # sets, which `names` cannot see. Carried into merges and checked by every
        # consumer, so cells from different replicates cannot be compared by accident.
        "split_id": np.array(split_id),
        # The untrained floor nets (D6), fp only. Every analysis stage excludes them from
        # the students; carried by merge_features.
        "floor_models": np.array(floors, dtype=str),
    }
    for key, chunks in acc.items():
        payload[key] = torch.cat(chunks).numpy().astype(np.float32)

    out_npz = os.path.join(args.out, "features.npz")
    np.savez_compressed(out_npz, **payload)
    print(f"[extract] wrote {out_npz} ({os.path.getsize(out_npz) / 1e6:.1f} MB)")

    with open(os.path.join(args.out, "extract_provenance.json"), "w") as fh:
        json.dump(provenance(config=vars(args)), fh, indent=2)

    write_agreement(payload, cells, floors, args.out)


def write_agreement(payload, cells, floors, out_dir, tag="extract"):
    """Write `out_dir/agreement.csv` (METHOD D8) for `cells` of `payload`, and print it.

    Shared with `merge_features`, which recomputes the table on a grid merged from separate
    extract jobs (METHOD A9, 2026-11-11): a job without the teacher cannot fill the
    teacher-FP columns, so the table has to be rebuilt once every cell is in one payload.
    """
    df = agreement_table(payload, cells)
    agree_csv = os.path.join(out_dir, "agreement.csv")
    df.to_csv(agree_csv, index=False)
    print(f"[{tag}] wrote {agree_csv}\n")

    show = ["model", "config", "scheme", "spread", "cos_centred_own_fp",
            "cka_teacher_fp", "var_kept_teacher_fp", "effective_rank"]
    print(df[[c for c in show if c in df.columns]].to_string(index=False, float_format="%.4f"))

    # Floor nets are untrained by design; their low variance is the point, not a warning.
    collapsed = df[((df.get("var_kept_teacher_fp", 1) < 0.25) | (df.effective_rank < 2.0))
                   & ~df.model.isin(floors)]
    if len(collapsed):
        print(f"\n[{tag}] WARNING: {len(collapsed)} cells look collapsed (variance kept "
              f"< 0.25 or effective rank < 2) — expect chance-level probes:")
        print(collapsed[["model", "config", "scheme"]].to_string(index=False))
    return df


if __name__ == "__main__":
    main()

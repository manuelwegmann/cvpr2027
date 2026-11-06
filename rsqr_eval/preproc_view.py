"""Ask the published Pillar-0 weights whether they expect the input we feed them (METHOD A7).

    python -m rsqr_eval.preproc_view --split runs/pillar0_seeds/r1/ptq_split.json \
        --n 2 --out runs/preproc_view

CPU only, ~2.5 GB per volume, a minute or two per scan. Run it before the first fold and
whenever the preprocessing in `rsqr_eval/models/pillar0.py` changes: in the archive it would
have caught a wrong normalisation before 22 GPU-minutes and a collapsed T* were spent.

The first two BatchNorms sit behind the stem convolution, so their PUBLISHED running
statistics describe the input the model was trained on. For each scan this prints how far
those layers' input means sit from the stored means, in stored standard deviations, and the
median variance ratio, for the official input and for the official input with
pillar-pretrain's (x - 0.289) / 0.198 applied (the step deliberately NOT used). The input the
model was trained on reads a fraction of one s.d. (archive, 2026-11-03: 0.17-0.24 s.d.,
variance ratio 0.5-0.6); the normalised one read 5-6 s.d. It also writes the mid-slices of
the soft-tissue channel in the three array planes, to look at, and `bn_fit.json`.

Ported from the archive's preproc_view.py without its reconstructed-vs-official orientation
search (there is only one pipeline now).
"""

import argparse
import json
import os
import time

import torch

CH = 2                          # rave's "abdomen" 40/400 window


def bn_fit(model, x):
    """{layer: (median |input mean - running_mean| / running_sd, median var / running_var)}."""
    cd = model.visual.patch_embeds.abdomen_ct.conv_down
    out = {}
    with torch.no_grad():
        h = cd[0](x[None])
        for name, i in (("conv_down.1", 1), ("conv_down.4", 4)):
            if i == 4:
                h = cd[3](cd[2](cd[1](h)))
            bn = cd[i]
            mu, var = h.mean(dim=(0, 2, 3, 4)), h.var(dim=(0, 2, 3, 4))
            sd = (bn.running_var + bn.eps).sqrt()
            out[name] = (float(((mu - bn.running_mean).abs() / sd).median()),
                         float((var / bn.running_var).median()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", required=True, help="a ptq_split.json; its first holdout scans")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2)
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rsqr_eval.models import pillar0

    os.makedirs(args.out, exist_ok=True)
    names = json.load(open(args.split))["holdout_names"][:args.n]
    ds = pillar0.build_dataset()
    pos = {pillar0.sample_name(ds, i): i for i in range(len(ds))}
    model = pillar0.build_model(None).eval()            # pretrained, published statistics
    report = []
    for name in names:
        t0 = time.time()
        x = ds[pos[name]][0]
        fit = {"official": bn_fit(model, x),
               "official+norm": bn_fit(model, (x - 0.289) / 0.198)}
        print(f"{name}: preprocessed in {time.time() - t0:.0f} s")
        for lab, s in fit.items():
            print(f"  BN fit {lab:14s} " + "  ".join(
                f"{k}: shift {d:5.2f} sd, var ratio {r:6.3f}" for k, (d, r) in s.items()),
                flush=True)
        report.append({"name": name, "bn_fit": fit})

        fig, ax = plt.subplots(1, 3, figsize=(10, 3.6))
        v = x[CH]
        for col in range(3):
            ax[col].imshow(v.select(col, v.shape[col] // 2).numpy(), cmap="gray", vmin=0, vmax=1)
            ax[col].set_title(f"mid-slice of array axis {col}", fontsize=9)
            ax[col].axis("off")
        fig.suptitle(f"{name}  (channel {CH}, 40/400 window; array axes as fed to the model)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{name}.png"), dpi=80)
        plt.close(fig)
    with open(os.path.join(args.out, "bn_fit.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Worker for test_dist_check.py (2 processes, gloo, CPU): dist_check's part B with a toy
network and toy scans in place of Pillar-0, and prefill_shared against a direct search."""
import argparse
import json
import sys
import zlib
from pathlib import Path

import torch
import torch.nn as nn

import dist_check as DC
import private_bn as pbn
import privbn_lowbit as P


def toy():
    torch.manual_seed(0)
    m = nn.Sequential(nn.Conv3d(2, 4, 3, padding=1, bias=False), nn.BatchNorm3d(4), nn.ReLU(),
                      nn.Conv3d(4, 6, 3, padding=1, bias=False), nn.BatchNorm3d(6), nn.ReLU(),
                      nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(6, 5))
    with torch.no_grad():
        for bn in (m[1], m[4]):
            bn.running_mean.uniform_(-0.3, 0.3)
            bn.running_var.uniform_(0.5, 2.0)
    pbn.add_private_bn(m, P.GRID_CELLS)
    return m.eval()


class Scans(torch.utils.data.Dataset):
    """Each name a fixed volume; scans differ in mean and spread, so one scan's BN
    statistics are far from the batch's (what makes the per-scan comparison informative)."""

    def __init__(self, names):
        self.names = list(names)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        s = zlib.crc32(self.names[i].encode())
        g = torch.Generator().manual_seed(s)
        x = torch.randn(2, 6, 6, 6, generator=g) * (0.5 + (s % 7) / 4) + (s % 5) / 2 - 1
        return x, self.names[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(1)
    P.configure("pillar0")
    P.WORLD = 2
    torch.distributed.init_process_group("gloo")
    from rsqr import dist as D
    from rsqr.ptq import QUANTIZABLE, QuantSpec, layer_spec, weight_absmax
    DC.STEPS, DC.NOUPD_STEPS = 4, 2
    out = Path(a.out)
    lists = {"train": [f"t{i}" for i in range(40)], "es": [f"e{i}" for i in range(80)]}
    rep = {"B": DC.part_b(argparse.Namespace(workers=0), lists, out, torch.device("cpu"),
                          build=toy, scans=Scans)}
    # prefill_shared: every layer's range, each searched on one rank, equals a direct search
    st = toy()
    P.WRANGE.reset()
    P.WRANGE.bind(st)
    spec = QuantSpec(w_bits=3, a_bits=4, w_policy="mse")
    P.prefill_shared(st, spec, ("0",), 8)
    ok, n = True, 0
    for name, layer in st.named_modules():
        if isinstance(layer, QUANTIZABLE):
            sp = layer_spec(name, spec, ("0",), 8)
            ok &= torch.equal(P.WRANGE[(id(layer), sp)], weight_absmax(layer.weight, sp))
            n += 1
    rep["prefill_exact"], rep["prefill_layers"] = bool(ok), n
    if D.is_main():
        json.dump(rep, open(out / "report.json", "w"), indent=1, default=str)
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())

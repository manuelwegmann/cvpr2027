"""N Merlin forward passes on one GPU (random input of Merlin's shape). Run under the
carbontracker CLI to measure the energy, see submit.sh."""
import sys

import torch

from bbc.models import merlin

n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
net = merlin.build().cuda().eval()
x = torch.rand(1, 1, 224, 224, 160, device="cuda")

with torch.inference_mode():
    for i in range(n):
        net(x)
    torch.cuda.synchronize()
print(f"{n} forward passes done")

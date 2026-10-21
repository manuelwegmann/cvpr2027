"""A backbone-shaped test double: satisfies the models/ contract, runs on a CPU in ms.

Exists so `rsqr_eval.finetune` can be driven end to end -- splits, labels, head warm start,
observers, both phases, early stopping, holdout scoring -- without a GPU allocation. The
real backbones are 79M-parameter 3D towers reading 2.49GB volumes.
"""

import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

N_SCANS = 480
D_IN = 16
FEAT_DIM = 12
HIGH_PRECISION_LAYERS = ()
HIGH_PRECISION_BITS = 8

# One planted linear direction, shared by the dataset and the label table below, so the
# task is genuinely learnable and a collapse is genuinely a collapse.
_RNG = np.random.default_rng(11)
_W = _RNG.normal(size=D_IN)
_X = _RNG.normal(size=(N_SCANS, D_IN))
_Y = ((_X @ _W + 0.35 * _RNG.normal(size=N_SCANS)) > 0).astype(np.float32)


class _DS(Dataset):
    @property
    def samples(self):
        return [(f"T{i:05d}",) for i in range(N_SCANS)]

    def __len__(self):
        return N_SCANS

    def __getitem__(self, i):
        return torch.from_numpy(_X[i]).float(), 0


def build_dataset():
    return _DS()


def sample_name(dataset, i):
    return f"T{i:05d}"


def build_labels(names):
    """The backbone owns its labels, so no CSV is needed (extract.py's capability path)."""
    idx = [int(n[1:]) for n in names]
    return _Y[idx][:, None].astype(np.float32), ["renal_cyst"]


class _Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(D_IN, 24)
        self.b = nn.Linear(24, FEAT_DIM)

    def forward(self, x):
        return torch.nn.functional.normalize(self.b(torch.relu(self.a(x))), dim=-1)


def build_model(checkpoint=None):
    torch.manual_seed(3)
    m = _Tower()
    if checkpoint is not None and checkpoint != "pretrained":
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        m.load_state_dict(blob["student"] if isinstance(blob, dict) and "student" in blob
                          else blob)
    return m

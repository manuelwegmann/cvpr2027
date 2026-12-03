"""Running a trained RSQR student at a bit-width cell.

    student = rsqr.fit(model, dataset, ...)          # or rsqr.load_student(model, path)
    with rsqr.quantized(student, w_bits=4, a_bits=4):
        z = student(x)                               # features under W4A4

A student carries its own quantizer (`student.rsqr_quant`): the activation ranges its
observers held at the end of training (or at the selected checkpoint), the weight clip it
was trained with, and the layers held at higher precision. Inside `quantized`, every
weight and every activation entering a matmul is fake-quantized with those settings, and
private BNs use the cell's own statistics. Outside it, the student runs in full precision
with the published BN statistics.
"""

import copy
from contextlib import contextmanager

import torch
import torch.nn as nn

from .fit import _in_cell
from .private_bn import add_private_bn, cells_in
from .ptq import QuantSpec, attach_observers, quantized_forward


def _observers(student, state):
    """EMA observers restored from a saved state, one per quantizable layer, frozen."""
    obs = attach_observers(student, momentum=state["momentum"],
                           percentile=state["percentile"])
    if set(obs) != set(state["ranges"]):
        missing = sorted(set(obs) - set(state["ranges"]))[:3]
        raise ValueError(f"the saved activation ranges do not match the model's quantizable "
                         f"layers (e.g. no range for {missing})")
    for k, o in obs.items():
        o.lo, o.hi = state["ranges"][k]["lo"], state["ranges"][k]["hi"]
    return obs


@contextmanager
def quantized(student: nn.Module, w_bits: int, a_bits: int):
    """Run `student` fake-quantized at (w_bits, a_bits) inside the block.

    The weight clipping range is searched once on entry, so wrap the whole loop, not
    each batch. The student must be in eval mode (in train mode a private BN would
    normalise with batch statistics and update them). A cell without private statistics
    (outside the training grid) raises on the first forward.
    """
    q = getattr(student, "rsqr_quant", None)
    if q is None:
        raise ValueError("this model carries no RSQR quantizer settings; use the student "
                         "returned by rsqr.fit or rsqr.load_student")
    if student.training:
        raise RuntimeError("call student.eval() before rsqr.quantized")
    obs = _observers(student, q["observers"])
    spec = QuantSpec(w_bits=int(w_bits), a_bits=int(a_bits), w_policy=q["w_policy"],
                     a_policy="percentile", a_percentile=float(q["observers"]["percentile"]))
    with _in_cell((int(w_bits), int(a_bits)), quantized_forward(
            [student], spec, None, observers=obs, update_observers=False,
            exempt=tuple(q["exempt"]), exempt_bits=int(q["exempt_bits"]))):
        yield student


def load_student(model: nn.Module, path, *, w_clip=None, exempt=None, exempt_bits=None,
                 map_location="cpu") -> nn.Module:
    """The student saved by `rsqr.fit(..., output_dir=...)` (`checkpoint_best.pt`), built
    on a copy of `model` (the original network, as passed to `fit`), in eval mode.

    Private BNs are added for the cells the checkpoint holds statistics for. The quantizer
    settings come from the checkpoint; `w_clip`, `exempt` and `exempt_bits` are needed only
    for checkpoints written before they were saved there, and must then match training.
    """
    ck = torch.load(path, map_location=map_location, weights_only=True)
    if "observers" not in ck:
        raise ValueError(f"{path} holds no activation ranges (observers)")
    student = copy.deepcopy(model)
    cells = cells_in(ck["student"])
    if cells:
        add_private_bn(student, cells)
    student.load_state_dict(ck["student"], strict=True)
    saved = ck.get("quant") or {}
    given = {"w_policy": w_clip, "exempt": exempt, "exempt_bits": exempt_bits}
    quant = {}
    for k, v in given.items():
        if v is not None and k in saved and (list(v) if k == "exempt" else v) != saved[k]:
            raise ValueError(f"{k}={v!r} differs from the checkpoint's {saved[k]!r}")
        quant[k] = saved.get(k, v)
        if quant[k] is None:
            raise ValueError(f"{path} predates saved quantizer settings: pass w_clip=, "
                             f"exempt= and exempt_bits= as used in training")
    quant["exempt"] = list(quant["exempt"])
    student.eval()
    student.rsqr_quant = {"observers": ck["observers"], **quant}
    return student

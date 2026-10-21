"""RSQR — Random Sampling Quantization Robustness.

Fine-tune a trained model to preserve its feature representation under randomly
sampled weight/activation bit-widths, making it robust to low-bit quantization.

    import rsqr
    student = rsqr.fit(model, dataset, w_bits=(4, 8), a_bits=(4, 8), epochs=15)

`quantized_forward` is exposed as the companion for *evaluating* a robust model, with
`QuantSpec` naming the cell and `calibrate` supplying its activation ranges:

    from rsqr import QuantSpec, calibrate, quantized_forward
    calib = calibrate(student, loader, n_batches=64, device=device)
    spec = QuantSpec(w_bits=4, a_bits=4)
    with quantized_forward([student], spec, calib):
        feats = student(x)   # features under W4A4 fake-quantization
"""

from .fit import fit
from .ptq import QuantSpec, calibrate, quantized_forward

__all__ = ["fit", "quantized_forward", "QuantSpec", "calibrate"]
__version__ = "0.1.0"

"""RSQR — Random Sampling Quantization Robustness.

Fine-tune a trained model to preserve its feature representation under randomly
sampled weight/activation bit-widths, making it robust to low-bit quantization.

    import rsqr
    student = rsqr.fit(model, dataset, bn="private", w_clip="mse", ...)
    with rsqr.quantized(student, w_bits=4, a_bits=4):
        feats = student(x)   # features under W4A4 fake-quantization

`rsqr.load_student` rebuilds a saved student. `quantized_forward`, `QuantSpec` and
`calibrate` are the lower-level post-training quantizer (calibrated activation ranges).
"""

from .deploy import load_student, quantized
from .fit import fit
from .private_bn import PrivateBN
from .ptq import QuantSpec, calibrate, quantized_forward

__all__ = ["fit", "quantized", "load_student", "PrivateBN", "quantized_forward",
           "QuantSpec", "calibrate"]
__version__ = "0.1.0"

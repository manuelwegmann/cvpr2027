"""RSQR — Random Sampling Quantization Robustness.

Fine-tune a trained model to preserve its feature representation under randomly
sampled weight/activation bit-widths, making it robust to low-bit quantization.

    import rsqr
    student = rsqr.fit(model, dataset, w_bits=(2, 8), a_bits=(4, 8), epochs=15)

`quantized_forward` is exposed as the companion for *evaluating* a robust model:

    from rsqr import quantized_forward
    with quantized_forward([student], w_bits=2, a_bits=4):
        feats = student(x)   # features under W2A4 fake-quantization
"""

from ._quant import quantized_forward
from .fit import fit

__all__ = ["fit", "quantized_forward"]
__version__ = "0.1.0"

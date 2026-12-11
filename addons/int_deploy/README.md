# Integer deployment of the low_1pass student (add-on)

A small side experiment (METHOD §8): the low_1pass Merlin student at W4A4 and W2A2 run as
real low-bit integer kernels on one H100, against the same network in bf16 (cuDNN,
channels-last, `cudnn.benchmark`), for memory and latency at batch 1, 2, 4 and 8; and a
check that its features are the ones the fake-quant evaluation reported.

In one sentence: weights and activation codes are *stored* at 4 or 2 bits (packed 2 or 4 per
byte) and *multiplied* on the H100's 8-bit integer tensor cores (it has none for 4 or 2 bits);
integer sums are exact, and BN, residual, ReLU and the rounding onto the next layer's grid
happen in each convolution's epilogue.

Files:
- `kernels.py`: Triton kernels: the implicit-GEMM convolution on packed codes (1×1×1 and
  3×3×3, any stride), the 8-bit stem, the max pool on codes; `pack_codes` / `unpack_codes`.
- `int_merlin.py`: `export` (student + cell + observer ranges -> `IntMerlin`, every number
  from `rsqr.ptq`), `IntMerlin.forward`, `baseline` (bf16 copy with published BN), the
  fake-quant reference and the per-layer code check.
- `run.py`: check + bench, writes `runs/int_deploy/low_1pass/{check.json, bench.json,
  summary.md}`.
- `submit_run.sh`: the job (`--smoke` for a short first run; `--submit` queues it).
- `test_kernels.py`, `test_int_merlin.py`: CPU tests in the Triton interpreter
  (`TRITON_INTERPRET=1`, set by the tests): each kernel against float64 torch, and a small
  Merlin-shaped network end to end against `rsqr.ptq.quantized_forward`.

The residual stream (block outputs, downsample outputs) is benchmarked in bf16 and in fp32:
storing it in bf16 moves values that lie near a rounding boundary of the next layer's grid,
and on a random test network that changed the features markedly (min cosine 0.98 at W4A4,
0.80 at W2A2), so the check reports both against the stored features.

Interpreter note: the Triton interpreter rounds fp32 -> bf16 toward zero (a GPU rounds to
nearest even); the bf16 test emulates that.

Tests (~9 min on CPU):

```bash
(cd addons/int_deploy && PYTHONPATH=.:../backbone_compare:../backbone_compare/.pylib:../.. \
  ../../.venv/bin/python -m pytest -q -p no:cacheprovider)
```

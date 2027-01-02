# C1BQ — The published files on three GPU EPs, and the overflow test

**Status:** evidence, 2027-01-01 (request of the skellytracker session).

## Decision

This entry is a measurement. Each fp32 file passes on `trt-rtx`, `cuda` and `directml`. Each fp16 file passes on `trt-rtx`
and `cuda`, and passes the overflow test. No fp16 file opens on `directml`.

## Evidence

**Method.** `decisions/scripts/C1BQ_gpu_and_overflow.py`, by "Opset and GPU placement" of
[skellyspecs](https://github.com/domisjustanumber/skellyspecs/blob/667fd9316195bd0f0397a23bcb8ba14d84b73b89/model-sidecars/model-addition-workflow/validation-and-publishing.md).
The inputs are the 14 input tensors of [ADR-6KHN](6KHN-export-error-against-the-original.md), at batch 3, with another image in
each slot. ONNX Runtime 1.30.0, EP packs `trt-rtx` 0.5.0 and `cuda` 0.2.0, `directml` of ONNX Runtime, RTX 3070, driver
610.88. skellytracker `db6483ca9ebd72d813825f3182eaae4074007410`. Each session got the device key of the RTX 3070. One run.
The limits are 0.05 for the mean score difference, 10 % of the positions and no lost input. Each box is in pixels of the
model input. No file lost an input. In each case, the rows of the next image failed the comparison, as they must.

**fp32 on the GPU EP against fp32 on the CPU EP.** Each file passes.

| EP | Size | Pairs | Mean score difference | Positions that fail, one-side detections | Largest box, score | Nodes on the CPU |
|---|---|---|---|---|---|---|
| `trt-rtx` | nano | 58 | 0.00061 | 0 of 58 (0.0 %), 0 | 0.2965, 0.00616 | 0 |
| `trt-rtx` | small | 65 | 0.00159 | 1 of 66 (1.5 %), 1 | 3.0976, 0.02683 | 0 |
| `trt-rtx` | medium | 69 | 0.00143 | 0 of 69 (0.0 %), 0 | 0.4222, 0.02973 | 0 |
| `trt-rtx` | large | 72 | 0.00227 | 0 of 72 (0.0 %), 0 | 2.8857, 0.07382 | 0 |
| `cuda` | nano | 58 | 0.00046 | 0 of 58 (0.0 %), 0 | 0.1366, 0.00211 | 0 |
| `cuda` | small | 66 | 0.00186 | 0 of 66 (0.0 %), 0 | 18.5308, 0.03506 | 0 |
| `cuda` | medium | 69 | 0.00112 | 0 of 69 (0.0 %), 0 | 1.1676, 0.01115 | 0 |
| `cuda` | large | 71 | 0.00125 | 1 of 72 (1.4 %), 1 | 0.5052, 0.01012 | 0 |
| `directml` | nano | 58 | 0.00001 | 0 of 58 (0.0 %), 0 | 0.0017, 0.00008 | 14 |
| `directml` | small | 66 | 0.00000 | 0 of 66 (0.0 %), 0 | 0.0019, 0.00018 | 15 |
| `directml` | medium | 69 | 0.00000 | 0 of 69 (0.0 %), 0 | 0.0001, 0.00000 | 16 |
| `directml` | large | 72 | 0.00000 | 0 of 72 (0.0 %), 0 | 0.0074, 0.00015 | 16 |

- The nodes on the CPU with `directml` are `Gelu` and `GridSample`. The count is a record: no limit applies to this EP.
- The box of 18.53 px on `cuda` is one pair. The IoU of its two boxes is 0.9 or larger, so the position does not fail.

**fp16 against fp32 on the same GPU EP.** Each file passes.

| EP | Size | Pairs | Mean score difference | Positions that fail, one-side detections | Largest box, score | Nodes on the CPU |
|---|---|---|---|---|---|---|
| `trt-rtx` | nano | 58 | 0.00220 | 0 of 58 (0.0 %), 0 | 0.5111, 0.01506 | 0 |
| `trt-rtx` | small | 64 | 0.00745 | 3 of 66 (4.5 %), 2 | 4.8824, 0.28208 | 0 |
| `trt-rtx` | medium | 67 | 0.00296 | 3 of 70 (4.3 %), 3 | 6.6180, 0.02305 | 0 |
| `trt-rtx` | large | 71 | 0.00370 | 3 of 74 (4.1 %), 3 | 14.4305, 0.04191 | 0 |
| `cuda` | nano | 58 | 0.00130 | 0 of 58 (0.0 %), 0 | 0.3835, 0.00610 | 0 |
| `cuda` | small | 66 | 0.00295 | 0 of 66 (0.0 %), 0 | 2.0765, 0.06301 | 0 |
| `cuda` | medium | 68 | 0.00210 | 2 of 70 (2.9 %), 2 | 0.3913, 0.01821 | 0 |
| `cuda` | large | 71 | 0.00261 | 0 of 71 (0.0 %), 0 | 1.8792, 0.02271 | 0 |

**fp16 on `directml`.** ONNX Runtime does not build the session of any of the 4 files: `DmlGraphFusionHelper.cpp(614)`,
`80070057 The parameter is incorrect`. `directml` is not a deciding EP for fp16, so this is a record. No run used a GPU of
another maker, and no run looked for the operator that causes the error.

**Overflow test of the fp16 files.** The largest absolute value in the fp32 twin is 8659.6 for each size. The limit is
32752. The tensor is the constant `/transformer/decoder/Constant_40_output_0`, and two other constants have the same value.
The test read 1208 (nano), 1315 (small), 1422 (medium) and 1422 (large) float16 tensors. Each one has a twin.

**Parity with the new skellytracker.** `roboflow_exporter/parity/host.py` ran again on the commit above. Each of the 184 arrays of
each size is bit-identical to the array of [ADR-6KHN](6KHN-export-error-against-the-original.md).

## Open work

[open-work.md](../open-work.md)

# R47F — Parity with the upstream model, and the GPU placement

**Status:** evidence; used by [957B](957B-export-tool-opset-fp16-and-licence.md), 2026-12-21.

## Decision

This entry is a measurement. The fp32 files are as exact as the upstream model in float32. The fp16
files are not in the limits of the spec. The upstream model in float16 is not in these limits either.

## Evidence

**Method.** `roboflow_exporter/parity/reference.py` ran `rfdetr` 1.13.2 on the 13 standard parity
images and on one flat image with no object. `roboflow_exporter/parity/compare.py` ran the sidecar in
skellytracker with ONNX Runtime 1.30.0. It paired the detections of a class by the nearest box. "Export" is the
ONNX file on the upstream input tensor. "Chain" is skellytracker on the image. One run.

**Limits.** They come from the spec, and were set before the run: 0.05 px and 0.0001 for fp32, 1.0 px
and 0.002 for fp16. The limit of the input tensor is 0.05 / 57.12 = 8.8e-4.

**CPU EP.** Each cell is the largest box difference in pixels of the model input, and the largest
score difference.

| Size | Precision | Detections | Export | Chain | No pair | Result |
|---|---|---|---|---|---|---|
| nano | fp32 | 58 | 0.0011, 3.5e-5 | 0.0107, 8.7e-5 | 0 | pass |
| small | fp32 | 66 | 0.0006, 2.4e-5 | 0.0006, 1.3e-5 | 0 | pass |
| medium | fp32 | 69 | 0.0211, 3.8e-4 | 0.0177, 3.7e-4 | 0 | score over the limit |
| large | fp32 | 72 | 0.0001, 5.3e-6 | 0.0370, 1.6e-4 | 0 | score over the limit |
| nano | fp16 | 58 | 0.78, 0.012 | 0.22, 0.027 | 0 | over the limit |
| small | fp16 | 66 | 4.28, 0.184 | 2.84, 0.089 | 0 | over the limit |
| medium | fp16 | 69 | 0.55, 0.010 | 1.40, 0.011 | 1 | over the limit |
| large | fp16 | 72 | 1.48, 0.014 | 0.70, 0.008 | 1 | over the limit |

The largest input difference was 2.3e-4, in the limit. A row with no pair had a score of 0.502, near
`min_score`.

**Noise of the upstream model.** `decisions/scripts/R47F_precision_floor.py` changed only the float
type of PyTorch 2.14.1, on the CPU, and compared the result with float32. No ONNX file is in this
measurement.

| Size | float64: box, score | float16: box, score | float16: no pair |
|---|---|---|---|
| nano | 0.0009, 2.4e-5 | 0.42, 0.021 | 0 |
| small | 0.0006, 1.0e-4 | 3.22, 0.21 | 1 |
| medium | 0.0211, 3.8e-4 | 1.25, 0.019 | 0 |
| large | 0.0238, 4.9e-5 | 1.00, 0.009 | 3 |

- The export error of medium in fp32 is equal to the float32 noise of the upstream model.
- The fp16 error has the size of the float16 error of the upstream model.
- The model selects 300 of its proposals with `TopK`. This selection is a possible cause of the
  sensitivity. No run tested it.

**GPU placement.** `decisions/scripts/R47F_gpu_placement.py`, RTX 3070, fp16 at batch 1 and 3. On
`trt-rtx`, no node was on the CPU. On `cuda`, 2 to 4 `GridSample` nodes of each file were on the CPU.
After the change of [ADR-957B](957B-export-tool-opset-fp16-and-licence.md) item 4, no node was on the CPU, on both EPs.

**fp32 on `cuda`.** The largest score change against the CPU was 2.6e-3 to 7.8e-3. With the option
`use_tf32=0` it was 1.0e-6 to 3.8e-4. So TF32 of the EP causes this change, and not the file.

## Not repeated

- Do not look for one operator that causes the fp16 error. A test on nano kept different parts of the
  graph in float32. Each part added a part of the error.

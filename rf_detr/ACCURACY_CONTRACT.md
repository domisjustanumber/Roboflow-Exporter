# Accuracy Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to `rf_detr/benchmark_contract.py`, `rf_detr/python_inference.py`, `rf_detr/coco_format.py`, and `pipeline/accuracy.py`.

## Device

- Accuracy must use the device from `rf_detr/benchmark_contract.py`.
- For `rfdetr==1.11.2`, the benchmark uses `CUDAExecutionProvider` at `cuda:0`.
- CPU is used only when the source benchmark uses CPU.
- An unknown `rfdetr` version must fail closed.
- If the `rfdetr` version changes, review and update `benchmark_contract.py`.
- If CUDA is necessary but unavailable, write the accuracy report with `status: "unavailable"` and a reason.
- Do not run CPU as a comparable substitute.

## Passes

Each accuracy pass scores one subject and writes one accuracy benchmark report.
For each size and batch, the run uses these passes:

1. `source`: the checkpoint in PyTorch (`torch-cuda`).
2. `fp32`: the fp32 artifact in ONNX Runtime (`cuda`).
3. `fp16`: the fp16 artifact in ONNX Runtime (`cuda`), when fp16 is requested.

Run the passes one after another, not interleaved.
Free each model before the next one loads.

All passes of one size and batch must use the same:

- run
- images and image order
- static batch chunks
- preprocessing
- evaluation settings
- physical device (the same GPU UUID)

The execution provider can differ between passes.

A model report pairs its own pass with the pass of its parent:

- The parent of `fp32` is `source`.
- The parent of `fp16` is `fp32`.

The Python pass must use the raw model forward.
Do not use a `predict()` fallback.
Raise an error when the raw output is missing or has the wrong shape.

The ONNX pass must use ONNX Runtime raw inference.
Do not use a decoded output from another package.

Write the predictions file of a pass before you score it.
Score the stored predictions.

## Evaluation

Use these settings:

- `threshold=0.0`
- `max_dets=100`
- `num_select=300`
- `background=None`

`skellybench` must score every pass with the same annotation file.
Score only the image IDs that the run evaluated.
Do not fabricate metrics when the annotation file is missing.

## Decode

The Python decoder is `rf_detr/coco_format.py`.
Read [`rf_detr/DECODE_RULES.md`](DECODE_RULES.md).
The ONNX decoder must stay in lockstep.

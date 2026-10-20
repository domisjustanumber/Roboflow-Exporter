# Accuracy Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to `rf_detr/benchmark_contract.py`, `rf_detr/python_inference.py`, and `rf_detr/coco_format.py`.

## Device

- Accuracy must use the device from `rf_detr/benchmark_contract.py`.
- For `rfdetr==1.11.2`, the benchmark uses `CUDAExecutionProvider` at `cuda:0`.
- CPU is used only when the source benchmark uses CPU.
- An unknown `rfdetr` version must fail closed.
- If the `rfdetr` version changes, review and update `benchmark_contract.py`.
- If CUDA is necessary but unavailable, record `accuracy.status = "unavailable"` with a reason.
- Do not run CPU as a comparable substitute.

## Passes

Accuracy must use exactly two passes: `python` and `onnx`.

Both passes must use the same:

- images
- static batch chunks
- preprocessing
- evaluation settings
- device

The Python pass must use the raw model forward.
Do not use a `predict()` fallback.
Raise an error when the raw output is missing or has the wrong shape.

The ONNX pass must use ONNX Runtime raw inference.
Do not use a decoded output from another package.

## Evaluation

Use these settings:

- `threshold=0.0`
- `max_dets=100`
- `num_select=300`
- `background=None`

`skellybench` must score both passes with the same annotation file.
Score only the image IDs that the run evaluated.
Do not fabricate metrics when the annotation file is missing.

## Decode

The Python decoder is `rf_detr/coco_format.py`.
Read [`rf_detr/DECODE_RULES.md`](DECODE_RULES.md).
The ONNX decoder must stay in lockstep.

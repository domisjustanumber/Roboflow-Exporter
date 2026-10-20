# ONNX Decode Rules

This document uses ASD-STE100 Simplified Technical English.

`onnx_runtime/convert_rf_detr_coco.py` is the ONNX copy of the RF-DETR COCO decoder.
Read [`rf_detr/DECODE_RULES.md`](../rf_detr/DECODE_RULES.md) for the full decode contract.

## Lockstep rule

- If you change a decode rule in this module, change `rf_detr/coco_format.py` in the same change.
- Update `tests/test_onnx_runtime.py` and `tests/test_rf_detr_adapters.py` in the same change.
- Do not import the Python decoder from this package.
- Do not add a runtime cross-check.

The two copies must stay independent.

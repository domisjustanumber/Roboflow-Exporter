# RF-DETR COCO Decode Rules

This document uses ASD-STE100 Simplified Technical English.

## Scope

This document applies to two independent decoders:

- `rf_detr/coco_format.py` for the Python pass
- `onnx_runtime/convert_rf_detr_coco.py` for the ONNX pass

## Rules

- Apply a per-class sigmoid to the `labels` logits.
- Exclude the background slot when the model uses one.
- Select the top `num_select` query and class pairs before thresholding.
- Break score ties with the flattened index.
- Convert normalized `cxcywh` boxes to pixel `xyxy` and `xywh`.
- Use the original image size for each image.
- Clip boxes to the image bounds.
- Use `background_class_id=None` for the sparse COCO class map.

## Lockstep rule

If you change a decode rule in one file, apply the same change to the other file in the same change.
Update both tests in the same change:

- `tests/test_onnx_runtime.py`
- `tests/test_rf_detr_adapters.py`

The `decode` block in `rf_detr/sidecar.py` declares these rules to skellytracker.
If you change a decode rule, update that block and `tests/test_sidecar.py` in the same change.

Do not replace one copy with an import from the other package.
Do not add a runtime cross-check.

The packages are independent on purpose.
An ONNX runtime bug must not hide a Python decode bug.
A Python decode bug must not hide an ONNX runtime bug.

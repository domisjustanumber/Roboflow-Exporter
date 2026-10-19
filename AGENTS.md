# Repository instructions

## Duplicated RF-DETR COCO decoders

`onnx_runtime/convert_rf_detr_coco.py` and `rf_detr/coco_format.py` intentionally contain
independent copies of the same RF-DETR decode rules:

- per-class sigmoid over `labels` logits,
- background-slot exclusion,
- deterministic top-`num_select` query/class selection before thresholding,
- normalized `cxcywh` to pixel `xyxy`/`xywh` conversion against each image's original size.

They cover different runtimes and have no runtime cross-check. **Any change to the decode rules in
one file must be applied to the other in the same change**, along with the corresponding tests in
`tests/test_onnx_runtime.py` and `tests/test_rf_detr_adapters.py`.

Do not replace either copy with an import from the other package, and do not add a runtime
cross-check: the packages are deliberately independent so an ONNX runtime bug cannot hide a Python
decode bug (or vice versa).

# RF-DETR ONNX with in-graph preprocessing

Tier 1 moves ImageNet normalization (`/255`, mean, std) into the ONNX graph. The host still performs stretch resize, BGR→RGB, and HWC→NCHW.

## Export (this repo)

```bash
uv run python export_all.py
```

Produces, for each size:

| File | Input contract |
|------|----------------|
| `exports/{size}/rfdetr-{size}.onnx` | `pre_normalized` — float32 NCHW, already normalized |
| `exports/{size}/rfdetr-{size}.preprocess_fp32.onnx` | `float_rgb_nchw_0_255` — float32 NCHW, RGB pixels in `[0, 255]` |

Metadata key: `rfdetr_input_contract`.

## Standalone prepend

```python
from rfdetr_onnx_preprocess import (
    RFDetrInputContract,
    ensure_rfdetr_preprocess_onnx,
)

ensure_rfdetr_preprocess_onnx(
    "exports/medium/rfdetr-medium.onnx",
    contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
    target_hw=(576, 576),
)
```

## PyTorch re-export (optional)

To bake preprocessing into the trace (no ONNX surgery), wrap the model before `torch.onnx.export`:

1. `Resize` to `(H, W)` (stretch)
2. `ToTensor` (scale to `[0, 1]` — then multiply by 255 in-graph if you want the `[0, 255]` contract)
3. `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`

The default RF-DETR export traces `model(pre_normalized_input)`; this repo’s prepend step is equivalent for fixed `(N, 3, H, W)` inputs.

## Integrators (Skellycam / skellytracker)

- Use `.preprocess_fp32.onnx` (or `ensure_rfdetr_preprocess_onnx` at load time).
- Host path: resize BGR → RGB → NCHW float `[0, 255]` — skip CPU mean/std.
- Invalidate TensorRT / ORT engine caches when switching from legacy ONNX (input layout changed).

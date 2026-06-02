# RF-DETR ONNX Exporter

Export RF-DETR detection models (Nano through Large) to ONNX format, matching the benchmark input resolutions from the [rf-detr](https://github.com/roboflow/rf-detr) repo.

## Setup

```bash
uv sync
```

Requires Python >= 3.11. The dependencies are declared in `pyproject.toml` (uses `rfdetr`, `onnx`, and `onnxruntime` directly to avoid the deprecated `onnxsim` package which requires `cmake` to build).

## Usage

The script exports all four models at their benchmark resolutions:

```bash
uv run python export_all.py
```

Exports use `batch_size=1` for tracing and `dynamic_batch=True` so ONNX I/O shapes are `(batch, 3, H, W)` with a free batch dimension.

Output:

```
exports/
├── nano/rfdetr-nano.onnx                    # 384×384, pre-normalized float32
├── nano/rfdetr-nano.preprocess_fp32.onnx    # Tier-1: float RGB NCHW [0, 255]
├── small/rfdetr-small.onnx                  # 512×512
├── small/rfdetr-small.preprocess_fp32.onnx
├── medium/rfdetr-medium.onnx                # 576×576
├── medium/rfdetr-medium.preprocess_fp32.onnx
├── large/rfdetr-large.onnx                  # 704×704
└── large/rfdetr-large.preprocess_fp32.onnx
```

### Tier-1 in-graph preprocessing

ImageNet normalization (`/255`, mean, std) is prepended to each exported ONNX graph. The host still does stretch resize, BGR→RGB, and HWC→NCHW; see [plans/rf-detr_in-graph_preprocess.md](plans/rf-detr_in-graph_preprocess.md).

| Contract | File | Host feeds |
|----------|------|------------|
| `pre_normalized` | `rfdetr-*.onnx` | float32 NCHW, already normalized (legacy) |
| `float_rgb_nchw_0_255` | `rfdetr-*.preprocess_fp32.onnx` | float32 NCHW RGB in `[0, 255]` |

```python
from rfdetr_onnx_preprocess import ensure_rfdetr_preprocess_onnx, RFDetrInputContract

ensure_rfdetr_preprocess_onnx(
    "exports/medium/rfdetr-medium.onnx",
    contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
    target_hw=(576, 576),
)
```

Tests: `uv run pytest tests/test_rfdetr_onnx_preprocess.py`

## Per-Model Examples

| Model | Benchmark Resolution | Class |
|-------|---------------------|-------|
| RF-DETR-N | 384×384 | `RFDETRNano` |
| RF-DETR-S | 512×512 | `RFDETRSmall` |
| RF-DETR-M | 576×576 | `RFDETRMedium` |
| RF-DETR-L | 704×704 | `RFDETRLarge` |

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium()
model.export(shape=(576, 576), output_dir="exports/medium", batch_size=1, dynamic_batch=True)
```

### Custom Checkpoint

```python
from rfdetr import RFDETRMedium

model = RFDETRMedium(pretrain_weights="path/to/checkpoint.pth")
model.export(shape=(576, 576), output_dir="exports/medium", batch_size=1, dynamic_batch=True)
```

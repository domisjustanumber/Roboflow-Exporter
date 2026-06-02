from pathlib import Path

from rfdetr import RFDETRLarge, RFDETRMedium, RFDETRNano, RFDETRSmall

from rfdetr_onnx_preprocess import (
    RFDetrInputContract,
    ensure_rfdetr_preprocess_onnx,
)

MODELS = [
    ("nano", RFDETRNano, 384),
    ("small", RFDETRSmall, 512),
    ("medium", RFDETRMedium, 576),
    ("large", RFDETRLarge, 704),
]

PREPROCESS_CONTRACT = RFDetrInputContract.FLOAT_RGB_NCHW_0_255


def _onnx_path(export_dir: Path, name: str) -> Path:
    return export_dir / f"rfdetr-{name}.onnx"


for name, cls, size in MODELS:
    out = Path(f"exports/{name}")
    print(f"Exporting {name} ({size}x{size}) -> {out}/")
    model = cls()
    model.export(
        shape=(size, size),
        output_dir=str(out),
        batch_size=1,
        dynamic_batch=True,
    )

    raw_onnx = _onnx_path(out, name)
    if not raw_onnx.is_file():
        candidates = sorted(out.glob("*.onnx"))
        raw_onnx = candidates[0] if candidates else raw_onnx

    prep_path = ensure_rfdetr_preprocess_onnx(
        raw_onnx,
        contract=PREPROCESS_CONTRACT,
        target_hw=(size, size),
    )
    print(
        f"  Tier-1 preprocess ONNX ({PREPROCESS_CONTRACT.value}) -> {prep_path.name}"
    )

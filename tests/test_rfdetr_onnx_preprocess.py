"""Parity tests for RF-DETR in-graph preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from rfdetr_onnx_preprocess import (
    METADATA_CONTRACT_KEY,
    RFDetrInputContract,
    cpu_normalize_rgb_nchw_0_255,
    ensure_rfdetr_preprocess_onnx,
    has_dynamic_batch_onnx,
    infer_rfdetr_input_contract,
    probe_preprocess_onnx,
)

ROOT = Path(__file__).resolve().parents[1]
EXPORTS = {
    "nano": (ROOT / "exports" / "nano" / "rfdetr-nano.onnx", 384),
    "small": (ROOT / "exports" / "small" / "rfdetr-small.onnx", 512),
    "medium": (ROOT / "exports" / "medium" / "rfdetr-medium.onnx", 576),
    "large": (ROOT / "exports" / "large" / "rfdetr-large.onnx", 704),
}


def _legacy_session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"],
    )


@pytest.mark.parametrize("name,size", [(k, v[1]) for k, v in EXPORTS.items()])
def test_prepend_parity(name: str, size: int, tmp_path: Path) -> None:
    path, _ = EXPORTS[name]
    if not path.is_file():
        pytest.skip(f"missing {path}")

    prep_path = ensure_rfdetr_preprocess_onnx(
        path,
        contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
        target_hw=(size, size),
    )
    assert prep_path.is_file()
    assert probe_preprocess_onnx(prep_path)

    legacy = _legacy_session(path)
    updated = ort.InferenceSession(str(prep_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(42 + size)
    raw = rng.uniform(0, 255, (1, 3, size, size)).astype(np.float32)
    pre_norm = cpu_normalize_rgb_nchw_0_255(raw)

    leg_out = legacy.run(None, {"input": pre_norm})
    new_out = updated.run(None, {"input": raw})

    for a, b in zip(leg_out, new_out, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("name,size", [(k, v[1]) for k, v in EXPORTS.items()])
def test_infer_input_contract(name: str, size: int) -> None:
    path, _ = EXPORTS[name]
    if not path.is_file():
        pytest.skip(f"missing {path}")

    prep_path = ensure_rfdetr_preprocess_onnx(
        path,
        contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
        target_hw=(size, size),
    )
    sess = ort.InferenceSession(str(prep_path), providers=["CPUExecutionProvider"])
    assert infer_rfdetr_input_contract(sess) == RFDetrInputContract.FLOAT_RGB_NCHW_0_255
    assert sess.get_modelmeta().custom_metadata_map[METADATA_CONTRACT_KEY] == (
        RFDetrInputContract.FLOAT_RGB_NCHW_0_255.value
    )

    legacy = _legacy_session(path)
    assert infer_rfdetr_input_contract(legacy) == RFDetrInputContract.PRE_NORMALIZED


def test_dynamic_batch_dim() -> None:
    path, size = EXPORTS["medium"]
    if not path.is_file():
        pytest.skip(f"missing {path}")
    if not has_dynamic_batch_onnx(path):
        pytest.skip("re-export with dynamic_batch=True (uv run python export_all.py)")

    prep_path = ensure_rfdetr_preprocess_onnx(
        path,
        contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
        target_hw=(size, size),
    )

    for onnx_path in (path, prep_path):
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        assert sess.get_inputs()[0].shape[0] in ("batch", None)

    legacy = _legacy_session(path)
    updated = ort.InferenceSession(str(prep_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(99)
    n = 2
    raw = rng.uniform(0, 255, (n, 3, size, size)).astype(np.float32)
    pre_norm = cpu_normalize_rgb_nchw_0_255(raw)

    leg_out = legacy.run(None, {"input": pre_norm})
    new_out = updated.run(None, {"input": raw})
    assert leg_out[0].shape[0] == n
    assert new_out[0].shape[0] == n


def test_cpu_preprocess_matches_legacy_feed() -> None:
    path, size = EXPORTS["medium"]
    if not path.is_file():
        pytest.skip(f"missing {path}")

    legacy = _legacy_session(path)
    rng = np.random.default_rng(7)
    raw = rng.uniform(0, 255, (1, 3, size, size)).astype(np.float32)
    pre_norm = cpu_normalize_rgb_nchw_0_255(raw)
    out = legacy.run(None, {"input": pre_norm})
    assert out[0].shape[0] == 1

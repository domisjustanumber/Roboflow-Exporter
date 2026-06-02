"""Compare host-side normalization cost: legacy vs Tier-1 (norm only in ONNX)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from rfdetr_onnx_preprocess import (
    RFDetrInputContract,
    cpu_normalize_rgb_nchw_0_255,
    ensure_rfdetr_preprocess_onnx,
)

ROOT = Path(__file__).resolve().parents[1]
MEDIUM = ROOT / "exports" / "medium" / "rfdetr-medium.onnx"
SIZE = 576
N = 200


def main() -> None:
    if not MEDIUM.is_file():
        raise SystemExit(f"Missing {MEDIUM}; run: uv run python export_all.py")

    prep = ensure_rfdetr_preprocess_onnx(
        MEDIUM,
        contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
        target_hw=(SIZE, SIZE),
    )
    legacy = ort.InferenceSession(str(MEDIUM), providers=["CPUExecutionProvider"])
    updated = ort.InferenceSession(str(prep), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 255, (1, 3, SIZE, SIZE)).astype(np.float32)

    t0 = time.perf_counter()
    for _ in range(N):
        cpu_normalize_rgb_nchw_0_255(raw)
    host_norm_ms = (time.perf_counter() - t0) * 1000 / N

    pre_norm = cpu_normalize_rgb_nchw_0_255(raw)
    t0 = time.perf_counter()
    for _ in range(N):
        legacy.run(None, {"input": pre_norm})
    legacy_infer_ms = (time.perf_counter() - t0) * 1000 / N

    t0 = time.perf_counter()
    for _ in range(N):
        updated.run(None, {"input": raw})
    tier1_infer_ms = (time.perf_counter() - t0) * 1000 / N

    print(f"Host ImageNet norm only ({N} iters): {host_norm_ms:.3f} ms")
    print(f"Legacy ONNX (host norm + infer):     {legacy_infer_ms:.3f} ms")
    print(f"Tier-1 ONNX (raw [0,255] infer):   {tier1_infer_ms:.3f} ms")
    print(f"  (norm moved in-graph; host saves ~{host_norm_ms:.3f} ms per frame)")


if __name__ == "__main__":
    main()

"""Hermetic tests for validation plumbing: cache keys, drop-last math, metric naming."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import rfdetr_validation as validation
from rfdetr_validation import (
    BASELINE_DEVICE,
    COCO_STAT_KEYS,
    FP32_FAIL_ABS_AP_DELTA,
    FP32_MAX_ABS_AP_DELTA,
    ValidationContext,
    ValidationResult,
    assess_delta,
    assert_model_device,
    baseline_cache_path,
    build_baseline_key,
    compare_metrics,
    compute_drop_last_stats,
    count_val_images,
    get_onnx_static_batch_size,
    iter_complete_batches,
    metrics_from_stats,
    read_cached_baseline,
    sha256_file,
    store_cached_baseline,
)
from rfdetr_sidecar import identity_for


def _context(tmp_path: Path, *, batch_size: int = 1, limit: int | None = None) -> ValidationContext:
    return ValidationContext(
        identity=identity_for("nano"),
        dataset=Any,  # type: ignore[arg-type]  # only used for annotation_file below
        batch_size=batch_size,
        weights_path=tmp_path / "w.pth",
        weights_sha256="deadbeef",
        annotation_sha256="cafebabe",
        image_id_by_name={},
        paths=tuple(Path(f"{index:012d}.jpg") for index in range(10)),
        limit=limit,
    )


# --------------------------------------------------------------------------- metric naming


def test_metrics_from_stats_names_all_twelve_slots() -> None:
    stats = [0.1 * index for index in range(12)]
    metrics = metrics_from_stats(stats)

    assert tuple(metrics) == COCO_STAT_KEYS
    assert len(COCO_STAT_KEYS) == 12
    assert metrics["ap"] == pytest.approx(0.0)
    assert metrics["ar100"] == pytest.approx(0.8)
    assert metrics["ar_large"] == pytest.approx(1.1)
    assert "ar" not in metrics, "there is no overall-AR slot; publish AR100 instead"


def test_metrics_from_stats_rejects_short_stats() -> None:
    with pytest.raises(ValueError, match="expected 12 COCO stats"):
        metrics_from_stats([1.0, 2.0])


# --------------------------------------------------------------------------- drop last


@pytest.mark.parametrize(
    ("num_images", "batch", "evaluated", "dropped", "drop_last"),
    [
        (5000, 1, 5000, 0, False),
        (5000, 2, 5000, 0, False),
        (5000, 3, 4998, 2, True),
        (10, 4, 8, 2, True),
        (3, 5, 0, 3, True),
    ],
)
def test_compute_drop_last_stats(num_images: int, batch: int, evaluated: int, dropped: int, drop_last: bool) -> None:
    stats = compute_drop_last_stats(num_images, batch)
    assert stats == {
        "num_images": num_images,
        "batch_size": batch,
        "images_evaluated": evaluated,
        "images_dropped": dropped,
        "drop_last": drop_last,
    }


def test_compute_drop_last_stats_rejects_zero_batch() -> None:
    with pytest.raises(ValueError):
        compute_drop_last_stats(10, 0)


def test_iter_complete_batches_drops_the_remainder() -> None:
    batches = list(iter_complete_batches(list(range(7)), 3))
    assert batches == [[0, 1, 2], [3, 4, 5]]


def test_iter_complete_batches_rejects_zero_batch() -> None:
    with pytest.raises(ValueError):
        list(iter_complete_batches([1, 2], 0))


# --------------------------------------------------------------------------- hashing


def test_sha256_file_changes_when_content_changes(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"one")
    first = sha256_file(path)
    path.write_bytes(b"two")
    second = sha256_file(path)
    assert first != second


def test_sha256_file_is_memoised(tmp_path: Path) -> None:
    path = tmp_path / "blob.bin"
    path.write_bytes(b"stable" * 200_000)  # >= the small-file threshold, so caching applies
    validation._HASH_CACHE.clear()
    sha256_file(path)
    validation._HASH_CACHE.clear()
    sha256_file(path)
    assert len(validation._HASH_CACHE) == 1
    sha256_file(path)
    assert len(validation._HASH_CACHE) == 1


def test_count_val_images_only_counts_jpegs(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.JPEG").write_bytes(b"x")
    (tmp_path / "c.txt").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    assert count_val_images(tmp_path) == 2


# --------------------------------------------------------------------------- cache keys


def test_baseline_cache_path_encodes_size_and_batch(tmp_path: Path) -> None:
    path = baseline_cache_path(tmp_path, "nano", 3)
    assert path.name == "nano.fp32_cuda0_coco_val2017_b3.report.json"
    assert path.parent == tmp_path.resolve()


def test_baseline_key_records_every_constant_that_changes_metrics(tmp_path: Path) -> None:
    key = build_baseline_key(_context(tmp_path))
    assert key["device"] == BASELINE_DEVICE == "cuda:0"
    assert key["decode_background"] is None
    assert key["num_select"] == 300
    assert key["threshold"] == validation.DEFAULT_THRESHOLD
    assert key["max_dets"] == validation.DEFAULT_MAX_DETS
    assert key["image_count"] == 10
    for field in ("weights_sha256", "rfdetr_version", "torch_version", "annotation_sha256", "resolution"):
        assert field in key


def test_model_device_guard_accepts_cuda_zero_and_rejects_cpu() -> None:
    class Parameter:
        device = "cuda:0"

    class InnerModel:
        @staticmethod
        def parameters() -> list[Parameter]:
            return [Parameter()]

    class ModelContext:
        device = "cuda:0"
        model = InnerModel()

    class Model:
        model = ModelContext()

    assert_model_device(Model(), device=BASELINE_DEVICE, label="test model")

    Model.model.device = "cpu"
    with pytest.raises(RuntimeError, match="not cuda:0"):
        assert_model_device(Model(), device=BASELINE_DEVICE, label="test model")


def test_baseline_key_includes_the_image_limit(tmp_path: Path) -> None:
    """A truncated baseline must never satisfy a full sweep."""
    full = build_baseline_key(_context(tmp_path))
    limited = build_baseline_key(_context(tmp_path, limit=40))
    assert full["limit"] is None
    assert limited["limit"] == 40
    assert full != limited


def test_context_truncated_flag(tmp_path: Path) -> None:
    assert _context(tmp_path).truncated is False
    assert _context(tmp_path, limit=5).truncated is True


def _result(ap: float = 0.5) -> ValidationResult:
    return ValidationResult(
        metrics={"ap": ap, "ap50": ap},
        fps=12.0,
        timings={"total_ms": 1000.0},
        meta={"method": "pytorch_predict"},
    )


def test_baseline_cache_roundtrip(tmp_path: Path) -> None:
    cache_file = tmp_path / "baseline.json"
    key = {"device": "cpu", "limit": None}

    store_cached_baseline(cache_file, key, _result(0.42))
    cached = read_cached_baseline(cache_file, key)

    assert cached is not None
    assert cached.metrics["ap"] == pytest.approx(0.42)
    assert cached.meta["cached"] is True
    assert cached.meta["method"] == "pytorch_predict"


def test_baseline_cache_rejects_a_different_key(tmp_path: Path) -> None:
    cache_file = tmp_path / "baseline.json"
    store_cached_baseline(cache_file, {"device": "cpu", "limit": None}, _result())
    assert read_cached_baseline(cache_file, {"device": "cpu", "limit": 40}) is None


def test_baseline_cache_rejects_an_empty_metric_set(tmp_path: Path) -> None:
    cache_file = tmp_path / "baseline.json"
    cache_file.write_text(json.dumps({"key": {"a": 1}, "metrics": {}}), encoding="utf-8")
    assert read_cached_baseline(cache_file, {"a": 1}) is None


def test_baseline_cache_rejects_corrupt_json(tmp_path: Path) -> None:
    cache_file = tmp_path / "baseline.json"
    cache_file.write_text("{{{", encoding="utf-8")
    assert read_cached_baseline(cache_file, {}) is None


# --------------------------------------------------------------------------- comparison


def test_compare_metrics_reports_signed_deltas() -> None:
    baseline = {"ap": 0.5, "ap50": 0.7, "ar100": 0.8}
    converted = {"ap": 0.48, "ap50": 0.7, "ar100": 0.79}
    deltas = compare_metrics(baseline, converted)

    assert deltas["delta_ap"] == pytest.approx(-0.02)
    assert deltas["delta_ap50"] == pytest.approx(0.0)
    assert deltas["delta_ar100"] == pytest.approx(-0.01)


@pytest.mark.parametrize(
    ("delta", "is_control", "expected"),
    [
        (0.001, True, "ok"),
        (FP32_MAX_ABS_AP_DELTA + 0.001, True, "warn"),
        (FP32_FAIL_ABS_AP_DELTA + 0.001, True, "fail"),
        (-0.20, False, "ok"),  # non-control deltas are recorded, not policed
    ],
)
def test_assess_delta_applies_the_control_thresholds(delta: float, is_control: bool, expected: str) -> None:
    assessment = assess_delta({"ap": 0.5}, {"ap": 0.5 + delta}, is_control=is_control)
    assert assessment["status"] == expected
    assert assessment["control"] is is_control


# --------------------------------------------------------------------------- onnx batch


def test_get_onnx_static_batch_size_reads_the_graph(tmp_path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["input"], ["dets"])],
            "g",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [7, 3, 32, 32])],
            [helper.make_tensor_value_info("dets", TensorProto.FLOAT, [7, 3, 32, 32])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    path = tmp_path / "batch7.onnx"
    onnx.save(model, str(path))

    assert get_onnx_static_batch_size(path) == 7


def test_validate_onnx_artifact_uses_cuda_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from onnx_runtime.providers import ProviderResolution

    context = _context(tmp_path)
    image_path = tmp_path / "image.jpg"
    context = replace(context, paths=(image_path,), image_id_by_name={image_path.name: 1})
    resolution = ProviderResolution(True, "available", None, None, "CUDAExecutionProvider")
    session = SimpleNamespace(
        get_outputs=lambda: [SimpleNamespace(name="dets"), SimpleNamespace(name="labels")],
        run=lambda _outputs, _feeds: [
            np.zeros((1, 1, 4), dtype=np.float32),
            np.zeros((1, 1, 2), dtype=np.float32),
        ],
    )
    evaluator = SimpleNamespace(update=lambda _chunk: None)
    create_session_calls: list[dict[str, Any]] = []
    unregister_calls: list[tuple[str, ProviderResolution]] = []

    def fake_create_session(_artifact: Path, **kwargs: Any) -> Any:
        create_session_calls.append(kwargs)
        return SimpleNamespace(session=session, input_name="input")

    import onnx_runtime.providers as providers
    import onnx_runtime.session as session_module

    monkeypatch.setattr(providers, "resolve_provider", lambda _provider: resolution)
    monkeypatch.setattr(
        providers,
        "unregister_provider",
        lambda provider, info: unregister_calls.append((provider, info)),
    )
    monkeypatch.setattr(session_module, "create_session", fake_create_session)
    monkeypatch.setattr(validation, "_load_decoder", lambda: lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        validation,
        "infer_rfdetr_input_contract",
        lambda *_args, **_kwargs: validation.RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
    )
    monkeypatch.setattr(validation, "get_onnx_static_batch_size", lambda _artifact: 1)
    monkeypatch.setattr(validation, "_new_evaluator", lambda *_args: evaluator)
    monkeypatch.setattr(validation, "_finalise", lambda _evaluator: {"ap": 0.5})
    monkeypatch.setattr(
        validation,
        "_validation_meta",
        lambda _context, *, method, device, extra=None: {"device": device},
    )
    monkeypatch.setattr(validation, "iter_complete_batches", lambda _paths, _batch_size: [[image_path]])
    monkeypatch.setattr(validation, "load_rgb_image", lambda _path: SimpleNamespace(width=20, height=10))
    monkeypatch.setattr(
        validation,
        "_preprocess_batch",
        lambda *_args: np.zeros((1, 3, 32, 32), dtype=np.float32),
    )
    monkeypatch.setattr(validation, "_decoded_to_torch", lambda _decoded, _torch: {})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _device: None)

    result = validation.validate_onnx_artifact(context, tmp_path / "artifact.onnx", coco_gt=object())

    assert create_session_calls[0]["provider"] == "cuda"
    assert create_session_calls[0]["device_id"] == 0
    assert create_session_calls[0]["strict"] is True
    assert result.meta["device"] == BASELINE_DEVICE
    assert unregister_calls == [("cuda", resolution)]


# --------------------------------------------------------------------------- pinned imports


def test_decode_detections_is_importable() -> None:
    """Guards the private import the ONNX path depends on."""
    decode_detections = validation._load_decoder()
    assert callable(decode_detections)


def test_coco_evaluator_is_importable_from_coco_eval() -> None:
    """``rfdetr.evaluation`` does not export it; ``rfdetr.evaluation.coco_eval`` does."""
    evaluator = validation._load_evaluator()
    assert evaluator.__name__ == "CocoEvaluator"

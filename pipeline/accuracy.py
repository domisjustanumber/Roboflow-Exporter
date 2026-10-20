"""Apples-to-apples Python vs ONNX accuracy run."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from onnx_runtime.inference import run_raw
from onnx_runtime.preprocess import preprocess_batch as onnx_preprocess_batch
from onnx_runtime.providers import sanitize_provider_options
from onnx_runtime.session import create_session
from onnx_runtime.throughput import build_record
from report_core import sha256_file
from rf_detr.benchmark_contract import accuracy_device
from rf_detr.coco_format import convert_python_outputs
from rf_detr.identity import RfdetrModelIdentity, source_library_version
from rf_detr.preprocess import load_image
from rf_detr.preprocess import preprocess_batch as python_preprocess_batch
from rf_detr.python_inference import raw_forward
from skellybench import (
    ACCURACY_SCENARIO,
    BenchmarkProtocol,
    comparison_key,
    input_signature_id,
    sanitize_prediction_store,
    score_accuracy,
)

from .metadata import ep_report_metadata
from .run_context import hardware_environment_ids


@dataclass(frozen=True)
class AccuracyRun:
    """Result of one artifact's full-dataset accuracy pass."""

    accuracy: dict[str, Any]
    performance: dict[str, Any] | None
    prediction_files: tuple[Path, ...]
    images_evaluated: int
    timings: dict[str, dict[str, float]]


def _sync(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timing(preprocess_s: float, inference_s: float, postprocess_s: float, images: int) -> dict[str, float]:
    total = preprocess_s + inference_s + postprocess_s
    return {
        "preprocess_ms": round(preprocess_s * 1000.0, 3),
        "inference_ms": round(inference_s * 1000.0, 3),
        "postprocess_ms": round(postprocess_s * 1000.0, 3),
        "total_ms": round(total * 1000.0, 3),
        "images_per_second": round(1000.0 * images / (total * 1000.0), 3) if total > 0 else 0.0,
        "ms_per_image": round(total * 1000.0 / images, 4) if images else 0.0,
    }


def _unavailable(device: dict[str, Any], reason: str) -> AccuracyRun:
    return AccuracyRun(
        accuracy={
            "scenario": ACCURACY_SCENARIO,
            "status": "unavailable",
            "reason": reason,
            "device": device,
            "scoring": "unavailable",
            "passes": [],
        },
        performance=None,
        prediction_files=(),
        images_evaluated=0,
        timings={},
    )


def _write_records(handle: Any, records: list[dict[str, Any]]) -> int:
    for record in records:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    return len(records)


def _prediction_store(path: Path, count: int) -> dict[str, Any]:
    return {
        "format": "coco_detection_results",
        "storage": "jsonl",
        "path": str(path),
        "sha256": sha256_file(path),
        "record_count": count,
    }


def run_accuracy(
    identity: RfdetrModelIdentity,
    artifact_path: str | Path,
    *,
    source_model: Any | None,
    batch_size: int,
    dataset: Any,
    image_id_by_name: MappingLike,
    prediction_dir: str | Path,
    artifact_sha256: str,
    run: MappingLike,
    precision: str = "fp32",
    limit: int | None = None,
    plugin_paths: MappingLike | None = None,
) -> AccuracyRun:
    """Run both accuracy passes over the same images and score them.

    Returns an unavailable accuracy section (rather than fabricating metrics) when CUDA, the source
    model, or the ONNX session cannot start.
    """
    device = accuracy_device()
    if source_model is None:
        return _unavailable(device, f"source model could not be loaded on {device['torch_device']}")

    paths = sorted(
        path
        for path in Path(dataset.images_dir).iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        paths = paths[:limit]
    usable = (len(paths) // batch_size) * batch_size
    if usable == 0:
        raise ValueError(f"need at least {batch_size} images for one complete batch")
    paths = paths[:usable]

    try:
        provider_key = "cuda" if device.get("type") == "cuda" else "cpu"
        provider_label = "CUDA" if provider_key == "cuda" else "CPU"
        device_index = int(device.get("index", 0)) if provider_key == "cuda" else 0
        session_bundle = create_session(
            artifact_path,
            provider=provider_key,
            device_id=device_index,
            precision=precision,
            batch_size=batch_size,
            plugin_paths=plugin_paths,
            run_first_inference=False,
            strict=True,
        )
    except Exception as exc:
        return _unavailable(
            device,
            f"ONNX {device.get('ort_provider')} session could not start: {type(exc).__name__}: {exc}",
        )

    prediction_root = Path(prediction_dir)
    prediction_root.mkdir(parents=True, exist_ok=True)
    stem = Path(artifact_path).stem
    python_path = prediction_root / f"{stem}.python.coco.jsonl"
    onnx_path = prediction_root / f"{stem}.onnx.coco.jsonl"
    evaluated_image_ids: list[int] = []
    python_count = onnx_count = 0
    python_pre = python_inf = python_post = 0.0
    onnx_pre = onnx_inf = onnx_post = 0.0

    height, width = identity.target_hw
    try:
        with open(python_path, "w", encoding="utf-8", newline="\n") as python_handle, open(
            onnx_path, "w", encoding="utf-8", newline="\n"
        ) as onnx_handle:
            for start in range(0, len(paths), batch_size):
                batch_paths = paths[start : start + batch_size]
                images = [load_image(path) for path in batch_paths]
                image_ids = [int(image_id_by_name[path.name]) for path in batch_paths]
                evaluated_image_ids.extend(image_ids)
                original_sizes = [(image.width, image.height) for image in images]

                started = time.perf_counter()
                python_batch = python_preprocess_batch(images, height, width)
                _sync(device["torch_device"])
                python_pre += time.perf_counter() - started

                started = time.perf_counter()
                python_raw = raw_forward(source_model, python_batch, device=device["torch_device"])
                _sync(device["torch_device"])
                python_inf += time.perf_counter() - started

                started = time.perf_counter()
                python_records = convert_python_outputs(
                    python_raw,
                    image_ids=image_ids,
                    original_sizes=original_sizes,
                    threshold=0.0,
                    num_select=identity.num_select,
                    background_class_id=identity.decode_background,
                )
                python_count += _write_records(python_handle, python_records)
                python_post += time.perf_counter() - started

                started = time.perf_counter()
                onnx_batch = onnx_preprocess_batch(images, height, width)
                _sync(device["torch_device"])
                onnx_pre += time.perf_counter() - started

                started = time.perf_counter()
                onnx_raw = run_raw(session_bundle.session, onnx_batch)
                _sync(device["torch_device"])
                onnx_inf += time.perf_counter() - started

                started = time.perf_counter()
                onnx_records = convert_rfdetr_coco_for_accuracy(
                    onnx_raw,
                    image_ids=image_ids,
                    original_sizes=original_sizes,
                    identity=identity,
                )
                onnx_count += _write_records(onnx_handle, onnx_records)
                onnx_post += time.perf_counter() - started
    except Exception as exc:
        return _unavailable(device, f"accuracy inference failed: {type(exc).__name__}: {exc}")

    python_timing = _timing(python_pre, python_inf, python_post, usable)
    onnx_timing = _timing(onnx_pre, onnx_inf, onnx_post, usable)
    signature = identity.source_input_signature(batch_size)
    protocol = BenchmarkProtocol(
        scenario=ACCURACY_SCENARIO,
        images=usable,
        warmup_passes=0,
        passes=1,
        min_pass_seconds=0.0,
        max_pass_seconds=0.0,
        timing_scope="end_to_end",
    )
    protocol_block = protocol.payload(signature_id=input_signature_id(signature))
    hardware_id, environment_id = hardware_environment_ids(run)
    key = comparison_key(
        artifact_sha256=artifact_sha256,
        hardware_id=hardware_id,
        environment_id=environment_id,
        protocol_id=str(protocol_block["protocol_id"]),
        provider=provider_key,
        mode="host",
    )
    ep_package, ep_plugin = ep_report_metadata(provider_key, session_bundle)
    performance_record = build_record(
        onnx_timing,
        provider=provider_key,
        provider_label=provider_label,
        ep_name=device["ort_provider"],
        mode="host",
        scenario=ACCURACY_SCENARIO,
        timing_scope="end_to_end",
        hardware_id=hardware_id,
        environment_id=environment_id,
        artifact_sha256=artifact_sha256,
        protocol_id=str(protocol_block["protocol_id"]),
        comparison_key=key,
        device={
            "type": "gpu" if provider_key == "cuda" else "cpu",
            "index": device_index if provider_key == "cuda" else None,
            "name": "internal benchmark device",
        },
        session={
            "create_ms": round(session_bundle.create_ms, 3),
            "providers": session_bundle.providers,
        },
        ep_package=ep_package,
        ep_plugin=ep_plugin,
        provider_options=sanitize_provider_options(session_bundle.provider_options),
        input_signature_id=input_signature_id(signature),
    )
    performance = {
        "scenario": ACCURACY_SCENARIO,
        "protocol": protocol_block,
        "records": [performance_record],
        "unavailable": [],
    }

    accuracy: dict[str, Any] = {
        "scenario": ACCURACY_SCENARIO,
        "status": "measured",
        "device": device,
        "evaluation": {
            "iou_type": "bbox",
            "max_dets": 100,
            "score_threshold": 0.0,
            "num_select": identity.num_select,
            "limit": limit,
            "images_evaluated": usable,
            "decode": {"box_format": "cxcywh", "background": "none"},
        },
        "passes": [
            {
                "pass_id": "python",
                "producer": "rf_detr",
                "origin": "python_model",
                "status": "measured",
                "predictions": _prediction_store(python_path, python_count),
                "timing": python_timing,
                "provenance": {
                    "device": device["torch_device"],
                    "provider": "torch",
                    "tools": {"rfdetr": source_library_version()},
                },
            },
            {
                "pass_id": "onnx",
                "producer": "onnx_runtime",
                "origin": "onnx_model",
                "status": "measured",
                "predictions": _prediction_store(onnx_path, onnx_count),
                "timing": onnx_timing,
                "provenance": {
                    "device": device["torch_device"],
                    "provider": device["ort_provider"],
                    "tools": {
                        "onnxruntime": (
                            (run.get("libraries") or {}).get("packages", {}).get("onnxruntime")
                            or (run.get("libraries") or {})
                            .get("packages", {})
                            .get("onnxruntime-gpu")
                        )
                    },
                },
            },
        ],
        "comparisons": [],
    }
    try:
        scored = score_accuracy(
            accuracy,
            annotation_path=dataset.annotation_file,
            image_ids=evaluated_image_ids,
        )
    except Exception as exc:
        safe_passes = []
        for pass_entry in accuracy.get("passes") or []:
            safe_entry = dict(pass_entry)
            if "predictions" in safe_entry:
                sanitized = sanitize_prediction_store(safe_entry["predictions"])
                if sanitized is None:
                    safe_entry.pop("predictions", None)
                else:
                    safe_entry["predictions"] = sanitized
            safe_passes.append(safe_entry)
        return AccuracyRun(
            accuracy={
                **accuracy,
                "status": "unavailable",
                "reason": f"accuracy scoring failed: {type(exc).__name__}: {exc}",
                "scoring": "unavailable",
                "passes": safe_passes,
                "comparisons": [],
            },
            performance=performance,
            prediction_files=(python_path, onnx_path),
            images_evaluated=len(evaluated_image_ids) or usable,
            timings={"python": python_timing, "onnx": onnx_timing},
        )

    return AccuracyRun(
        accuracy=scored,
        performance=performance,
        prediction_files=(python_path, onnx_path),
        images_evaluated=usable,
        timings={"python": python_timing, "onnx": onnx_timing},
    )


def convert_rfdetr_coco_for_accuracy(
    raw_outputs: Any,
    *,
    image_ids: Any,
    original_sizes: Any,
    identity: RfdetrModelIdentity,
) -> list[dict[str, Any]]:
    """Local import boundary for the ONNX converter (keeps ACCURACY imports explicit)."""
    from onnx_runtime.convert_rf_detr_coco import convert_rfdetr_coco

    return convert_rfdetr_coco(
        raw_outputs,
        image_ids=image_ids,
        original_sizes=original_sizes,
        threshold=0.0,
        num_select=identity.num_select,
        background_class_id=identity.decode_background,
    )


MappingLike = dict[str, Any]

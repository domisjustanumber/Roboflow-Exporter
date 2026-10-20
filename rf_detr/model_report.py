"""RF-DETR-specific data for the generic model-report package."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from report_core import describe_file, project_version

from skellybench import (
    ModelReportIdentity,
    build_model_report,
    detect_hardware,
    detect_libraries,
)

from .identity import (
    RfdetrModelIdentity,
    checkpoint_provenance,
    onnx_model_id,
    source_library_version,
    source_model_id,
)

DEFAULT_TRACKED_PACKAGES: tuple[str, ...] = (
    "rfdetr",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxconverter-common",
    "numpy",
    "torch",
    "torchvision",
    "faster-coco-eval",
    "pillow",
)


def onnx_model_metadata(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    precision: str,
    artifact_path: str | Path,
    source_fp32_sha256: str | None = None,
) -> dict[str, Any]:
    """Build the ``model`` section for an exported ONNX artifact."""
    description = describe_file(artifact_path)
    artifact = {
        "filename": description["filename"],
        "sha256": description["sha256"],
        "size_bytes": description["size_bytes"],
        "filesize_human": description["filesize_human"],
    }
    if source_fp32_sha256:
        artifact["source_fp32_sha256"] = source_fp32_sha256
    return {
        "model_id": identity.model_id,
        "runtime": "onnx",
        "precision": precision,
        "batch_size": batch_size,
        "input_signature": identity.source_input_signature(batch_size),
        "artifact": artifact,
        "metadata": {
            "resolution": identity.resolution,
            "num_queries": identity.num_queries,
            "num_select": identity.num_select,
            "decode_background_id": identity.decode_background,
        },
    }


def source_model_metadata(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the ``model`` section for a source checkpoint at one batch."""
    artifact: dict[str, Any] = {"filename": identity.weights}
    if checkpoint_path is not None:
        description = describe_file(checkpoint_path)
        artifact.update(
            {
                "sha256": description["sha256"],
                "size_bytes": description["size_bytes"],
                "filesize_human": description["filesize_human"],
            }
        )
    return {
        "model_id": identity.model_id,
        "runtime": "rfdetr",
        "precision": "fp32",
        "batch_size": batch_size,
        "input_signature": identity.source_input_signature(batch_size),
        "artifact": artifact,
        "metadata": {
            "resolution": identity.resolution,
            "num_queries": identity.num_queries,
            "num_select": identity.num_select,
            "decode_background_id": identity.decode_background,
        },
    }


def rfdetr_provenance(
    identity: RfdetrModelIdentity,
    *,
    origin: str,
    command: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    tools: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build provenance with upstream checkpoint URL + md5, never a local path."""
    tool_versions = {
        "rfdetr": source_library_version(),
        "exporter": project_version(),
    }
    tool_versions.update(dict(tools or {}))
    return {
        "origin": origin,
        "source": checkpoint_provenance(identity),
        "tools": tool_versions,
        "command": dict(command or {}),
        "config": {
            "model_id": identity.model_id,
            "resolution": identity.resolution,
            "num_classes": identity.num_classes,
            "num_class_logits": identity.num_class_logits,
            **dict(config or {}),
        },
    }


def build_onnx_model_report(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    precision: str,
    artifact_path: str | Path,
    accuracy: Mapping[str, Any] | None = None,
    performance: Mapping[str, Any] | None = None,
    source_fp32_sha256: str | None = None,
    command: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    generated_at: datetime | str | None = None,
) -> dict[str, Any]:
    """Build a validated model report for one exported ONNX artifact."""
    return build_model_report(
        report_id=onnx_model_id(identity, batch_size, precision),
        model=onnx_model_metadata(
            identity,
            batch_size=batch_size,
            precision=precision,
            artifact_path=artifact_path,
            source_fp32_sha256=source_fp32_sha256,
        ),
        provenance=rfdetr_provenance(identity, origin="onnx_model", command=command, config=config),
        accuracy=accuracy,
        performance=performance,
        environment=dict(environment)
        if environment is not None
        else {
            "hardware": detect_hardware(),
            "libraries": detect_libraries(DEFAULT_TRACKED_PACKAGES),
        },
        generated_at=generated_at,
    )


def build_source_model_report(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    checkpoint_path: str | Path | None = None,
    accuracy: Mapping[str, Any] | None = None,
    performance: Mapping[str, Any] | None = None,
    command: Mapping[str, Any] | None = None,
    config: Mapping[str, Any] | None = None,
    environment: Mapping[str, Any] | None = None,
    generated_at: datetime | str | None = None,
) -> dict[str, Any]:
    """Build a validated model report for the source checkpoint at one batch."""
    return build_model_report(
        report_id=source_model_id(identity, batch_size),
        model=source_model_metadata(
            identity,
            batch_size=batch_size,
            checkpoint_path=checkpoint_path,
        ),
        provenance=rfdetr_provenance(identity, origin="python_model", command=command, config=config),
        accuracy=accuracy,
        performance=performance,
        environment=dict(environment)
        if environment is not None
        else {
            "hardware": detect_hardware(),
            "libraries": detect_libraries(DEFAULT_TRACKED_PACKAGES),
        },
        generated_at=generated_at,
    )


def model_report_identity(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    precision: str,
    artifact_sha256: str | None = None,
    source_fp32_sha256: str | None = None,
) -> ModelReportIdentity:
    """Create the identity used by the generate-once gate."""
    return ModelReportIdentity(
        report_id=onnx_model_id(identity, batch_size, precision),
        model_id=identity.model_id,
        runtime="onnx",
        precision=precision,
        batch_size=batch_size,
        artifact_sha256=artifact_sha256,
        source_fp32_sha256=source_fp32_sha256,
    )


__all__ = [
    "DEFAULT_TRACKED_PACKAGES",
    "build_onnx_model_report",
    "build_source_model_report",
    "model_report_identity",
    "onnx_model_metadata",
    "rfdetr_provenance",
    "source_model_metadata",
]

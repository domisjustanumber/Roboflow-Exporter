"""RF-DETR data for skellybench reports.

This module builds plain dictionaries: the ``subject`` of a benchmark, the ``model`` block of a
model report, and the creation steps and source of each artifact. It does not import skellybench.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .identity import (
    FAMILY_MODEL_ID,
    RfdetrModelIdentity,
    checkpoint_provenance,
    onnx_model_id,
    source_library_version,
)

TASK = "object-detection"
CHECKPOINT_FORMAT = "pytorch_checkpoint"
ONNX_FORMAT = "onnx"


def artifact_block(filename: str, sha256: str, size_bytes: int | None) -> dict[str, Any]:
    return {"filename": filename, "sha256": sha256, "size_bytes": size_bytes}


def input_block(identity: RfdetrModelIdentity) -> dict[str, int]:
    """The input image size, which is all a report needs about the input."""
    height, width = identity.target_hw
    return {"width": width, "height": height}


def variant_block(identity: RfdetrModelIdentity, *, precision: str, batch_size: int | None) -> dict[str, Any]:
    """The ``model.variant`` block that the family overview groups by."""
    return {
        "family": FAMILY_MODEL_ID,
        "size": identity.size_key,
        "size_rank": identity.size_rank,
        "precision": precision,
        "batch_size": batch_size,
    }


def decode_block(identity: RfdetrModelIdentity) -> dict[str, Any]:
    return {
        "num_queries": identity.num_queries,
        "num_select": identity.num_select,
        "num_classes": identity.num_classes,
        "num_class_logits": identity.num_class_logits,
        "background_id": identity.decode_background,
    }


def onnx_subject(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    precision: str,
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """The benchmark ``subject`` for a published ONNX artifact."""
    stem = onnx_model_id(identity, batch_size, precision)
    return {
        "subject_id": stem,
        "model_report_id": stem,
        "model_id": identity.model_id,
        "format": ONNX_FORMAT,
        "precision": precision,
        "batch_size": batch_size,
        "batch_agnostic": False,
        "artifact": dict(artifact),
        "input": input_block(identity),
    }


def source_subject(identity: RfdetrModelIdentity, *, batch_size: int, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The benchmark ``subject`` for the source checkpoint at one batch size."""
    return {
        "subject_id": identity.source_subject,
        "model_report_id": identity.source_subject,
        "model_id": identity.model_id,
        "format": CHECKPOINT_FORMAT,
        "precision": "fp32",
        "batch_size": batch_size,
        "batch_agnostic": True,
        "artifact": dict(checkpoint),
        "input": input_block(identity),
    }


def onnx_model_block(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    precision: str,
    artifact: Mapping[str, Any],
    outputs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The ``model`` block of an ONNX model report."""
    return {
        "model_id": identity.model_id,
        "display_name": identity.display_name,
        "task": TASK,
        "format": ONNX_FORMAT,
        "precision": precision,
        "batch_size": batch_size,
        "variant": variant_block(identity, precision=precision, batch_size=batch_size),
        "input": input_block(identity),
        "outputs": [dict(output) for output in outputs],
        "artifact": dict(artifact),
        "decode": decode_block(identity),
    }


def source_model_block(identity: RfdetrModelIdentity, *, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """The ``model`` block of a source checkpoint report. A checkpoint has no fixed batch size."""
    return {
        "model_id": identity.model_id,
        "display_name": identity.display_name,
        "task": TASK,
        "format": CHECKPOINT_FORMAT,
        "precision": "fp32",
        "batch_size": None,
        "variant": variant_block(identity, precision="fp32", batch_size=None),
        "input": input_block(identity),
        "outputs": [],
        "artifact": dict(checkpoint),
        "decode": decode_block(identity),
    }


def checkpoint_source(identity: RfdetrModelIdentity, *, sha256: str) -> dict[str, Any]:
    """The lineage root: upstream URL and MD5 from rfdetr, plus the SHA-256 of the downloaded file."""
    provenance = checkpoint_provenance(identity)
    return {
        "kind": "checkpoint",
        "filename": provenance["filename"],
        "url": provenance["url"],
        "md5": provenance["md5"],
        "sha256": sha256,
    }


def download_step(identity: RfdetrModelIdentity, *, sha256: str) -> dict[str, Any]:
    provenance = checkpoint_provenance(identity)
    return {
        "step": "download",
        "tool": "rfdetr",
        "version": source_library_version(),
        "params": {"url": provenance["url"], "md5": provenance["md5"]},
        "output_sha256": sha256,
    }


def export_step(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    params: Mapping[str, Any],
    checkpoint_sha256: str,
    raw_sha256: str,
) -> dict[str, Any]:
    """``model.export()`` from the checkpoint to the raw fp32 graph."""
    return {
        "step": "export",
        "tool": "rfdetr",
        "version": source_library_version(),
        "params": {"class": identity.class_name, "batch_size": batch_size, **dict(params)},
        "input_sha256": checkpoint_sha256,
        "output_sha256": raw_sha256,
    }


def publish_step(*, sha256: str) -> dict[str, Any]:
    """The byte-identical copy of the raw export to the published fp32 path."""
    return {
        "step": "publish_fp32",
        "tool": "roboflow-exporter",
        "params": {"byte_identical": True},
        "output_sha256": sha256,
    }


def fp16_step(
    *,
    tool_version: str | None,
    params: Mapping[str, Any],
    repairs: Mapping[str, int],
    parent_sha256: str,
    output_sha256: str,
) -> dict[str, Any]:
    """The fp32 -> fp16 conversion of the published fp32 artifact."""
    return {
        "step": "fp16_convert",
        "tool": "onnxconverter-common",
        "version": tool_version,
        "params": dict(params),
        "repairs": dict(repairs),
        "input_sha256": parent_sha256,
        "output_sha256": output_sha256,
    }


def accuracy_evaluation(identity: RfdetrModelIdentity) -> dict[str, Any]:
    """The evaluation settings from ``rf_detr/ACCURACY_CONTRACT.md``."""
    return {
        "iou_type": "bbox",
        "max_dets": 100,
        "score_threshold": 0.0,
        "num_select": identity.num_select,
        "background": identity.decode_background,
        "box_format": "cxcywh",
    }


__all__ = [
    "CHECKPOINT_FORMAT",
    "ONNX_FORMAT",
    "accuracy_evaluation",
    "artifact_block",
    "checkpoint_source",
    "decode_block",
    "download_step",
    "export_step",
    "fp16_step",
    "input_block",
    "onnx_model_block",
    "onnx_subject",
    "publish_step",
    "source_model_block",
    "source_subject",
    "variant_block",
]

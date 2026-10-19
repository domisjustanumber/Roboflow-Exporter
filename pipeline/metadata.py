"""Plain metadata adapters between RF-DETR artifacts and skellybench reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from report_core import describe_file
from rf_detr.identity import RfdetrModelIdentity
from skellybench.protocol import input_signature_id


def benchmark_model_metadata(
    identity: RfdetrModelIdentity,
    *,
    artifact_path: str | Path,
    batch_size: int,
    precision: str,
) -> dict[str, Any]:
    """Build the skellybench ``model`` section for an ONNX artifact."""
    description = describe_file(artifact_path)
    signature = identity.source_input_signature(batch_size)
    return {
        "id": identity.model_id,
        "display_name": identity.display_name,
        "task": "object-detection",
        "format": "onnx",
        "precision": precision,
        "artifact": {
            "filename": description["filename"],
            "sha256": description["sha256"],
            "bytes": description["size_bytes"],
        },
        "input_signature": signature,
        "input_signature_id": "sha256:" + input_signature_id(signature),
        "metadata": {
            "resolution": identity.resolution,
            "num_queries": identity.num_queries,
            "num_select": identity.num_select,
            "decode_background_id": identity.decode_background,
        },
    }


def snapshot_entry(
    report: dict[str, Any],
    *,
    report_path: str | Path,
    run_id: str,
) -> dict[str, Any]:
    """Build a model-report performance snapshot entry from a benchmark report."""
    description = describe_file(report_path)
    return {
        "run_id": run_id,
        "scenario": (report.get("performance") or {}).get("scenario"),
        "report_id": report.get("report_id"),
        "filename": description["filename"],
        "sha256": description["sha256"],
        "snapshot": report,
    }


def model_report_link(
    *,
    report_id: str,
    filename: str,
    sha256: str | None = None,
) -> dict[str, Any]:
    """Build a benchmark report's link back to its model report."""
    link: dict[str, Any] = {"report_id": report_id, "filename": filename}
    if sha256:
        link["sha256"] = sha256
    return link


__all__ = ["benchmark_model_metadata", "model_report_link", "snapshot_entry"]

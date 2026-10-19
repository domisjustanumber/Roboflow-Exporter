"""Source-model export and byte-identical fp32 publication."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .identity import RfdetrModelIdentity


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_raw_model(
    model: Any,
    *,
    output_dir: str | Path,
    output_name: str,
    target_hw: tuple[int, int],
    batch_size: int,
    opset_version: int = 17,
    notes: Mapping[str, Any] | None = None,
) -> Path:
    """Call ``model.export()`` and return the written artifact.

    This is a pass-through: no graph edits and no in-graph preprocessing. The published fp32 file
    is byte-identical to the exporter's output.
    """
    if "." in output_name:
        raise ValueError(f"output_name must not contain dots: {output_name!r}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written = model.export(
        shape=target_hw,
        output_dir=str(output),
        output_name=output_name,
        batch_size=batch_size,
        dynamic_batch=False,
        opset_version=opset_version,
        verbose=False,
        notes=dict(notes or {}),
    )
    path = Path(written)
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"export() reported {path} but no non-empty artifact exists")
    return path


def export_source_model(
    identity: RfdetrModelIdentity,
    weights_path: str | Path,
    *,
    output_dir: str | Path,
    output_name: str,
    batch_size: int,
    target_hw: tuple[int, int] | None = None,
    device: str = "cpu",
    opset_version: int = 17,
    notes: Mapping[str, Any] | None = None,
) -> Path:
    """Construct one RF-DETR model and export its raw graph."""
    model = identity.model_cls(pretrain_weights=str(weights_path), device=device)
    return export_raw_model(
        model,
        output_dir=output_dir,
        output_name=output_name,
        target_hw=target_hw or identity.target_hw,
        batch_size=batch_size,
        opset_version=opset_version,
        notes=notes,
    )


def publish_fp32(raw_path: str | Path, artifact_path: str | Path) -> Path:
    """Copy the raw export to the published fp32 path and verify byte identity.

    Raises:
        RuntimeError: When the copied artifact's sha256 differs from the source.
    """
    source = Path(raw_path)
    destination = Path(artifact_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_sha = _sha256(source)
    shutil.copyfile(source, destination)
    destination_sha = _sha256(destination)
    if source_sha != destination_sha:
        raise RuntimeError(
            f"published fp32 artifact is not byte-identical: {source_sha} != {destination_sha}"
        )
    return destination


__all__ = [
    "export_raw_model",
    "export_source_model",
    "publish_fp32",
]

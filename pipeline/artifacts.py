"""Artifact staging: raw export, byte-identical fp32 publication, and fp16 conversion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import onnx

from onnx_convert import export_fp16
from onnx_runtime.contract import (
    assert_fixed_batch,
    assert_fixed_batch_model,
    dims,
    dtype_name,
    load_model,
    output_names,
    tensor_inputs,
)
from report_core import sha256_file
from rf_detr.export import export_source_model, publish_fp32
from rf_detr.identity import RfdetrModelIdentity, ensure_checkpoint, export_dir


@dataclass(frozen=True)
class ArtifactSpec:
    identity: RfdetrModelIdentity
    batch_size: int
    precision: str

    @property
    def stem(self) -> str:
        return self.identity.artifact_stem(self.batch_size, self.precision)

    def artifact_path(self, exports_root: str | Path) -> Path:
        return self.identity.artifact_path(exports_root, self.batch_size, self.precision)


@dataclass(frozen=True)
class ArtifactInfo:
    spec: ArtifactSpec
    path: Path
    raw_path: Path
    sha256: str
    source_fp32_sha256: str | None


def raw_export_path(build_root: str | Path, identity: RfdetrModelIdentity, batch_size: int) -> Path:
    """Raw ``model.export()`` path, shared by every precision at this size/batch."""
    return Path(build_root) / "raw" / f"{identity.artifact_stem(batch_size, 'fp32')}.onnx"


def validate_artifact_model(model: onnx.ModelProto, batch_size: int, *, source: str | Path) -> None:
    """Assert an in-memory published graph meets the artifact contract.

    Raises:
        RuntimeError: When the graph breaks the contract.
    """
    initializers = {initializer.name for initializer in model.graph.initializer}
    for initializer in ("rfdetr_prep_scale", "rfdetr_prep_bias"):
        if initializer in initializers:
            raise RuntimeError(
                f"{source} contains legacy in-graph preprocessing ({initializer}); "
                "published artifacts must use the raw export contract"
            )
    assert_fixed_batch_model(model, batch_size, source=source)
    names = [value_info.name for value_info in model.graph.output]
    if names != ["dets", "labels"]:
        raise RuntimeError(f"{source} outputs are {names}, expected ['dets', 'labels']")
    inputs = tensor_inputs(model.graph)
    if len(inputs) != 1:
        raise RuntimeError(f"expected exactly 1 graph input in {source}, found {len(inputs)}")
    shape = dims(inputs[0])
    if len(shape) != 4 or not all(isinstance(dim, int) for dim in shape[2:]):
        raise RuntimeError(f"expected a static rank-4 NCHW input in {source}, got {shape!r}")
    # fp16 artifacts also keep float32 I/O; no graph edits are permitted here.
    for role, value_infos in (("input", inputs), ("output", model.graph.output)):
        for value_info in value_infos:
            dtype = dtype_name(value_info)
            if dtype != "float32":
                raise RuntimeError(f"{source} {role} {value_info.name!r} is {dtype}, expected float32")


def _validate_artifact(path: Path, batch_size: int, *, precision: str) -> None:
    validate_artifact_model(load_model(path), batch_size, source=path)


def ensure_raw_export(
    identity: RfdetrModelIdentity,
    *,
    batch_size: int,
    build_root: str | Path,
    cache_root: str | Path,
    force: bool = False,
    exporter_version: str | None = None,
) -> Path:
    """Export or reuse the raw ``model.export()`` graph."""
    raw = raw_export_path(build_root, identity, batch_size)
    if raw.is_file() and raw.stat().st_size > 0 and not force:
        return raw
    weights = ensure_checkpoint(identity, cache_root)
    raw.parent.mkdir(parents=True, exist_ok=True)
    written = export_source_model(
        identity,
        weights,
        output_dir=raw.parent,
        output_name=raw.stem,
        batch_size=batch_size,
        device="cpu",
        notes={
            "exporter": "roboflow-exporter",
            "exporter_version": exporter_version or "",
            "model_id": identity.model_id,
            "batch_size": batch_size,
            "resolution": identity.resolution,
            "device": "cpu",
        },
    )
    assert_fixed_batch(written, batch_size)
    if output_names(written) != ["dets", "labels"]:
        raise RuntimeError(f"raw export {written} does not expose dets/labels")
    return written


def ensure_artifact(
    spec: ArtifactSpec,
    *,
    exports_root: str | Path,
    build_root: str | Path,
    cache_root: str | Path,
    force: bool = False,
    exporter_version: str | None = None,
) -> ArtifactInfo:
    """Produce one published artifact and return its identity."""
    artifact = spec.artifact_path(exports_root)
    raw = raw_export_path(build_root, spec.identity, spec.batch_size)

    if artifact.is_file() and artifact.stat().st_size > 0 and not force:
        _validate_artifact(artifact, spec.batch_size, precision=spec.precision)
    else:
        raw = ensure_raw_export(
            spec.identity,
            batch_size=spec.batch_size,
            build_root=build_root,
            cache_root=cache_root,
            force=force,
            exporter_version=exporter_version,
        )
        artifact.parent.mkdir(parents=True, exist_ok=True)
        if spec.precision == "fp32":
            publish_fp32(raw, artifact)
        elif spec.precision == "fp16":
            export_fp16(raw, artifact)
        else:  # pragma: no cover
            raise ValueError(f"unsupported precision {spec.precision!r}")
        _validate_artifact(artifact, spec.batch_size, precision=spec.precision)

    source_sha = sha256_file(raw) if spec.precision == "fp16" and raw.is_file() else None
    return ArtifactInfo(
        spec=spec,
        path=artifact,
        raw_path=raw,
        sha256=sha256_file(artifact),
        source_fp32_sha256=source_sha,
    )


def family_dir(exports_root: str | Path) -> Path:
    """Return the RF-DETR family artifact directory."""
    return export_dir(exports_root)


__all__ = [
    "ArtifactInfo",
    "ArtifactSpec",
    "ensure_artifact",
    "ensure_raw_export",
    "family_dir",
    "raw_export_path",
    "validate_artifact_model",
]

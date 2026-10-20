"""Artifact staging: raw export, byte-identical fp32 publication, and fp16 conversion.

Lineage: checkpoint -> raw export -> published fp32 (byte-identical copy) -> fp16.
The fp16 artifact is converted from the published fp32 file, never from ``build/raw``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import onnx

from onnx_convert import FP16_CONVERSION_PARAMS, export_fp16_with_record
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
from rf_detr.model_report import artifact_block, download_step, export_step, fp16_step, publish_step

EXPORT_OPSET = 17
EXPORT_DEVICE = "cpu"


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
class CheckpointInfo:
    """The downloaded source checkpoint."""

    identity: RfdetrModelIdentity
    path: Path
    sha256: str
    size_bytes: int

    @property
    def artifact(self) -> dict[str, Any]:
        return artifact_block(self.path.name, self.sha256, self.size_bytes)


@dataclass(frozen=True)
class ArtifactInfo:
    """One published artifact.

    ``created`` is true when this run wrote the file. Only a created artifact has ``steps``, because
    a run cannot recreate the creation record of a file it did not write.
    """

    spec: ArtifactSpec
    path: Path
    sha256: str
    size_bytes: int
    created: bool
    parent_sha256: str
    steps: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    @property
    def artifact(self) -> dict[str, Any]:
        return artifact_block(self.path.name, self.sha256, self.size_bytes)


def raw_export_path(build_root: str | Path, identity: RfdetrModelIdentity, batch_size: int) -> Path:
    """Raw ``model.export()`` path for one size and batch."""
    return Path(build_root) / "raw" / f"{identity.artifact_stem(batch_size, 'fp32')}.onnx"


_checkpoint_cache: dict[tuple[str, int, int], CheckpointInfo] = {}


def ensure_checkpoint_info(identity: RfdetrModelIdentity, cache_root: str | Path) -> CheckpointInfo:
    """Download the checkpoint when absent and return its SHA-256 (cached per file)."""
    path = ensure_checkpoint(identity, cache_root)
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in _checkpoint_cache:
        _checkpoint_cache[key] = CheckpointInfo(identity, path, sha256_file(path), stat.st_size)
    return _checkpoint_cache[key]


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


def _validate_artifact(path: Path, batch_size: int) -> None:
    validate_artifact_model(load_model(path), batch_size, source=path)


def graph_outputs(path: str | Path) -> list[dict[str, Any]]:
    """Return the output names, shapes, and dtypes of a published graph."""
    model = load_model(Path(path))
    return [
        {"name": value_info.name, "shape": list(dims(value_info)), "dtype": dtype_name(value_info)}
        for value_info in model.graph.output
    ]


def export_params(batch_size: int, identity: RfdetrModelIdentity) -> dict[str, Any]:
    height, width = identity.target_hw
    return {
        "shape": [height, width],
        "batch_size": batch_size,
        "dynamic_batch": False,
        "opset_version": EXPORT_OPSET,
        "device": EXPORT_DEVICE,
    }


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
        device=EXPORT_DEVICE,
        opset_version=EXPORT_OPSET,
        notes={
            "exporter": "roboflow-exporter",
            "exporter_version": exporter_version or "",
            "model_id": identity.model_id,
            "batch_size": batch_size,
            "resolution": identity.resolution,
            "device": EXPORT_DEVICE,
        },
    )
    assert_fixed_batch(written, batch_size)
    if output_names(written) != ["dets", "labels"]:
        raise RuntimeError(f"raw export {written} does not expose dets/labels")
    return written


def _onnxconverter_version() -> str | None:
    try:
        return version("onnxconverter-common")
    except PackageNotFoundError:
        return None


def ensure_artifact(
    spec: ArtifactSpec,
    *,
    exports_root: str | Path,
    build_root: str | Path,
    cache_root: str | Path,
    force: bool = False,
    exporter_version: str | None = None,
) -> ArtifactInfo:
    """Produce or reuse one published artifact.

    A new fp32 artifact always comes from a fresh raw export in this run, so its creation record
    describes this run. An fp16 artifact needs the published fp32 artifact of the same size and
    batch; the caller ensures fp32 first.
    """
    artifact = spec.artifact_path(exports_root)
    identity = spec.identity
    checkpoint = ensure_checkpoint_info(identity, cache_root)
    fp32_path = identity.artifact_path(exports_root, spec.batch_size, "fp32")

    if artifact.is_file() and artifact.stat().st_size > 0 and not force:
        _validate_artifact(artifact, spec.batch_size)
        parent_sha = checkpoint.sha256 if spec.precision == "fp32" else sha256_file(fp32_path)
        return ArtifactInfo(spec, artifact, sha256_file(artifact), artifact.stat().st_size, False, parent_sha)

    artifact.parent.mkdir(parents=True, exist_ok=True)
    if spec.precision == "fp32":
        raw = ensure_raw_export(
            identity,
            batch_size=spec.batch_size,
            build_root=build_root,
            cache_root=cache_root,
            force=True,
            exporter_version=exporter_version,
        )
        raw_sha = sha256_file(raw)
        publish_fp32(raw, artifact)
        _validate_artifact(artifact, spec.batch_size)
        sha = sha256_file(artifact)
        steps = (
            download_step(identity, sha256=checkpoint.sha256),
            export_step(
                identity,
                batch_size=spec.batch_size,
                params=export_params(spec.batch_size, identity),
                checkpoint_sha256=checkpoint.sha256,
                raw_sha256=raw_sha,
            ),
            publish_step(sha256=sha),
        )
        return ArtifactInfo(spec, artifact, sha, artifact.stat().st_size, True, checkpoint.sha256, steps)

    if spec.precision == "fp16":
        if not fp32_path.is_file():
            raise RuntimeError(f"fp16 needs the published fp32 artifact {fp32_path.name}; export fp32 first")
        parent_sha = sha256_file(fp32_path)
        _, repairs = export_fp16_with_record(fp32_path, artifact)
        _validate_artifact(artifact, spec.batch_size)
        sha = sha256_file(artifact)
        steps = (
            fp16_step(
                tool_version=_onnxconverter_version(),
                params=FP16_CONVERSION_PARAMS,
                repairs=repairs,
                parent_sha256=parent_sha,
                output_sha256=sha,
            ),
        )
        return ArtifactInfo(spec, artifact, sha, artifact.stat().st_size, True, parent_sha, steps)
    raise ValueError(f"unsupported precision {spec.precision!r}")  # pragma: no cover


def family_dir(exports_root: str | Path) -> Path:
    """Return the RF-DETR family artifact directory."""
    return export_dir(exports_root)


__all__ = [
    "ArtifactInfo",
    "ArtifactSpec",
    "CheckpointInfo",
    "ensure_artifact",
    "ensure_checkpoint_info",
    "ensure_raw_export",
    "export_params",
    "family_dir",
    "graph_outputs",
    "raw_export_path",
    "validate_artifact_model",
]

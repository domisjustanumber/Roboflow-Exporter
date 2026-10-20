"""Family sidecar publication beside the ONNX artifacts.

The writer scans the family directory for published artifacts.
It loads each graph once and validates the graph against the artifact contract.
It lists only the artifacts that pass.
It also leaves out an artifact when its accuracy comparison failed, or when the comparison of an
ancestor failed. The caller passes these artifacts in ``blocked``.
A partial run therefore keeps the sizes and batches that are already on disk.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path

import onnx

from onnx_runtime.contract import dims, dtype_name, load_model, tensor_inputs
from report_core import atomic_write_text
from rf_detr.identity import FAMILY_MODEL_ID, PRECISIONS, SIZE_ORDER, identity_for
from rf_detr.sidecar import (
    GraphTensor,
    SidecarArtifact,
    build_sidecar,
    class_id_map_path,
    coco91_class_id_map,
    render_class_id_map,
    render_sidecar,
    sidecar_path,
)

from .artifacts import family_dir, validate_artifact_model

LOGGER = logging.getLogger("rfdetr_exporter")

_ARTIFACT_NAME = re.compile(
    rf"{re.escape(FAMILY_MODEL_ID)}-(?P<size>{'|'.join(SIZE_ORDER)})"
    rf"_b(?P<batch>[1-9][0-9]*)_(?P<precision>{'|'.join(PRECISIONS)})\.onnx"
)


def _tensor(value_info: onnx.ValueInfoProto) -> GraphTensor:
    return GraphTensor(
        name=value_info.name,
        dtype=dtype_name(value_info),
        shape=tuple(dims(value_info)),
    )


def inspect_artifact(path: Path, *, size_key: str, batch_size: int, precision: str) -> SidecarArtifact:
    """Validate one published artifact and read its graph boundary.

    Raises:
        RuntimeError: When the graph breaks the artifact contract.
    """
    model = load_model(path)
    validate_artifact_model(model, batch_size, source=path)
    (input_info,) = tensor_inputs(model.graph)
    return SidecarArtifact(
        identity=identity_for(size_key),
        batch_size=batch_size,
        precision=precision,
        filename=path.name,
        input=_tensor(input_info),
        outputs=tuple(_tensor(value_info) for value_info in model.graph.output),
    )


def discover_artifacts(
    exports_root: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
) -> list[SidecarArtifact]:
    """Return every contract-valid artifact in the family directory.

    Args:
        blocked: ``{artifact filename: reason}`` to leave out, for example artifacts whose accuracy
            comparison (or an ancestor's) failed.
    """
    directory = family_dir(exports_root)
    if not directory.is_dir():
        return []
    found: list[SidecarArtifact] = []
    for path in sorted(directory.iterdir()):
        match = _ARTIFACT_NAME.fullmatch(path.name)
        if match is None or not path.is_file() or path.stat().st_size == 0:
            continue
        if blocked and path.name in blocked:
            LOGGER.warning("sidecar skips %s: %s", path.name, blocked[path.name])
            continue
        try:
            found.append(
                inspect_artifact(
                    path,
                    size_key=match["size"],
                    batch_size=int(match["batch"]),
                    precision=match["precision"],
                )
            )
        except Exception as exc:  # An unreadable or off-contract graph is not listed.
            LOGGER.warning("sidecar skips %s: %s", path.name, exc)
    return found


def write_family_sidecar(
    exports_root: str | Path,
    *,
    blocked: Mapping[str, str] | None = None,
) -> Path | None:
    """Write ``rfdetr.yaml`` and its class-id fragment. Return ``None`` when no artifact is valid."""
    artifacts = discover_artifacts(exports_root, blocked=blocked)
    if not artifacts:
        LOGGER.warning("sidecar not written: no valid artifacts in %s", family_dir(exports_root))
        return None
    document = build_sidecar(artifacts)
    atomic_write_text(class_id_map_path(exports_root), render_class_id_map(coco91_class_id_map()))
    return atomic_write_text(sidecar_path(exports_root), render_sidecar(document))


__all__ = ["discover_artifacts", "inspect_artifact", "write_family_sidecar"]

"""RF-DETR family identity, artifact discovery, graph inspection and sidecar emission.

This module is the single source of truth for *what* gets exported and *where* it lives:

* :class:`RfdetrModelIdentity` -- one frozen record per RF-DETR size, carrying the resolution, the
  pretrained weight filename, the model class and the decode policy. Validation, quantization and
  reporting all read their parameters from here rather than restating constants.
* :func:`export_dir` -- the family directory layout, mirroring the Ultralytics-Exporter convention
  ``<root>/detectors/object_detectors/<family>``.
* :func:`inspect_onnx_graph` -- structural invariants an artifact must satisfy before it is
  published (one input, ``dets`` + ``labels`` outputs, static batch on every boundary).
* :func:`find_family_artifacts` / :func:`write_family_sidecar` -- a **disk scan** build of
  ``rfdetr.yaml``, so a run restricted to one size (or a fully resumed run) never truncates the
  sidecar to the subset it happened to touch.

Importing this module must not pull in ``torch`` or ``rfdetr``; model classes are resolved lazily
so hermetic tests stay fast and dependency-free.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import onnx
import yaml
from onnx import TensorProto

from rfdetr_onnx_preprocess import IMAGENET_MEAN, IMAGENET_STD

RGB_MEAN: tuple[float, ...] = tuple(round(float(value), 6) for value in IMAGENET_MEAN.flatten())
RGB_STD: tuple[float, ...] = tuple(round(float(value), 6) for value in IMAGENET_STD.flatten())
"""ImageNet normalization constants, shared with the in-graph preprocessing math."""

SCHEMA_VERSION = "v2024.09.1019"
"""Sidecar schema id, shared verbatim with the Ultralytics exporter so consumers see one version.

This is a *schema* version, not a model release.
"""

DETECTOR_ROLE = "object_detector"
_ROLE_BRANCHES: dict[str, tuple[str, ...]] = {DETECTOR_ROLE: ("detectors", "object_detectors")}

FAMILY_MODEL_ID = "rfdetr"
SIDECAR_FILENAME = "rfdetr.yaml"

PRECISIONS: tuple[str, ...] = ("fp32", "fp16")
"""Supported precisions. ``int8`` was measured, rejected and removed -- see the README."""
SIZE_ORDER: tuple[str, ...] = ("nano", "small", "medium", "large")

DETECTION_OUTPUTS: tuple[str, ...] = ("dets", "labels")
"""Output tensor names ``prepare_export_graph`` uses for detection-only models.

Segmentation and keypoint variants add ``masks`` / ``keypoints``; they are out of scope, so an
artifact carrying them is rejected rather than silently mis-described.
"""

DEFAULT_CONFIDENCE_THRESHOLD = 0.5
"""``RFDETR.predict()``'s default. The Ultralytics sidecar's ``0.7`` does not transfer."""


# --------------------------------------------------------------------------- identity


@dataclass(frozen=True)
class RfdetrModelIdentity:
    """Everything about one RF-DETR size that the export pipeline needs to agree on."""

    size_key: str
    display_name: str
    weights: str
    resolution: int
    class_name: str
    num_classes: int = 80
    num_class_logits: int = 91
    num_queries: int = 300
    num_select: int = 300
    decode_background: int | None = None
    """``background_class_id`` passed to ``decode_detections``.

    Locked to ``None`` for exact ``PostProcess`` parity: ``prepare_for_coco_detection`` resolves
    each label through the GT category table and drops unknown ids, so the unused slot 0 never
    reaches ``COCOeval``. The decoder's own default of ``-1`` would silently drop COCO category 90.
    """

    confidence_threshold_default: float = DEFAULT_CONFIDENCE_THRESHOLD

    @property
    def family_model_id(self) -> str:
        return FAMILY_MODEL_ID

    @property
    def model_id(self) -> str:
        return f"{FAMILY_MODEL_ID}-{self.size_key}"

    @property
    def target_hw(self) -> tuple[int, int]:
        return (self.resolution, self.resolution)

    @property
    def model_cls(self) -> type:
        """The ``rfdetr`` model class, imported lazily to keep this module torch-free."""
        import rfdetr

        return getattr(rfdetr, self.class_name)

    def artifact_stem(self, batch: int, precision: str) -> str:
        return f"{self.model_id}_b{batch}_{precision}"

    def artifact_filename(self, batch: int, precision: str) -> str:
        return f"{self.artifact_stem(batch, precision)}.onnx"

    def artifact_path(self, root: str | Path, batch: int, precision: str) -> Path:
        return export_dir(root) / self.artifact_filename(batch, precision)


RFDETR_MODELS: tuple[RfdetrModelIdentity, ...] = (
    RfdetrModelIdentity("nano", "RF-DETR Nano", "rf-detr-nano.pth", 384, "RFDETRNano"),
    RfdetrModelIdentity("small", "RF-DETR Small", "rf-detr-small.pth", 512, "RFDETRSmall"),
    RfdetrModelIdentity("medium", "RF-DETR Medium", "rf-detr-medium.pth", 576, "RFDETRMedium"),
    RfdetrModelIdentity("large", "RF-DETR Large", "rf-detr-large-2026.pth", 704, "RFDETRLarge"),
)
"""Resolution is fixed per size by the pretrained checkpoint; ``patch_size`` is 16 for all four."""

RFDETR_BY_SIZE: dict[str, RfdetrModelIdentity] = {identity.size_key: identity for identity in RFDETR_MODELS}


def identity_for(size_key: str) -> RfdetrModelIdentity:
    """Look up an identity, raising a helpful error for an unknown size."""
    try:
        return RFDETR_BY_SIZE[size_key]
    except KeyError:
        valid = ", ".join(SIZE_ORDER)
        raise KeyError(f"unknown RF-DETR size {size_key!r}; expected one of {valid}") from None


# --------------------------------------------------------------------------- paths


def export_dir(root: str | Path) -> Path:
    """Family directory for RF-DETR artifacts under an exports/build root.

    ``root`` is whatever the CLI resolved (``exports/``, ``build/``), never hardcoded.
    """
    path = Path(root)
    for branch in _ROLE_BRANCHES[DETECTOR_ROLE]:
        path = path / branch
    return path / FAMILY_MODEL_ID


_ARTIFACT_NAME_RE = re.compile(
    r"^rfdetr-(?P<size>" + "|".join(SIZE_ORDER) + r")_b(?P<batch>[1-9]\d*)_(?P<precision>"
    + "|".join(PRECISIONS)
    + r")\.onnx$"
)


def parse_artifact_name(filename: str) -> tuple[str, int, str] | None:
    """Return ``(size, batch, precision)`` for an artifact filename, else ``None``.

    Fully anchored, so ``*.report.json`` siblings, ``*.tmp`` write artifacts and raw staging graphs
    (``<root>/raw/<stem>.onnx``) never match.
    """
    match = _ARTIFACT_NAME_RE.match(filename)
    if match is None:
        return None
    return match.group("size"), int(match.group("batch")), match.group("precision")


def find_family_artifacts(root: str | Path) -> dict[str, dict[int, dict[str, Path]]]:
    """Scan the family directory into ``{size: {batch: {precision: path}}}``.

    Never raises for a missing directory: an absent family simply yields an empty mapping, so
    callers can distinguish "nothing published yet" from a broken layout.
    """
    directory = export_dir(root)
    found: dict[str, dict[int, dict[str, Path]]] = {}
    if not directory.is_dir():
        return found

    for entry in sorted(directory.iterdir()):
        if not entry.is_file():
            continue
        parsed = parse_artifact_name(entry.name)
        if parsed is None:
            continue
        size, batch, precision = parsed
        found.setdefault(size, {}).setdefault(batch, {})[precision] = entry
    return found


# --------------------------------------------------------------------------- graph inspection

_DTYPE_NAMES = {
    TensorProto.FLOAT: "float32",
    TensorProto.FLOAT16: "float16",
    TensorProto.UINT8: "uint8",
    TensorProto.INT8: "int8",
    TensorProto.INT64: "int64",
}


def dtype_name(elem_type: int) -> str:
    return _DTYPE_NAMES.get(elem_type, TensorProto.DataType.Name(elem_type).lower())


@dataclass(frozen=True)
class TensorSummary:
    name: str
    dtype: str
    shape: tuple[int | str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"dtype": self.dtype, "shape": list(self.shape)}


@dataclass(frozen=True)
class OnnxGraphSummary:
    input: TensorSummary
    outputs: tuple[TensorSummary, ...]
    batch_size: int
    file_size_bytes: int

    def output(self, name: str) -> TensorSummary:
        for tensor in self.outputs:
            if tensor.name == name:
                return tensor
        raise KeyError(f"graph has no output named {name!r}")


def _shape_of(value_info: onnx.ValueInfoProto) -> tuple[int | str, ...]:
    return tuple(dim.dim_param or dim.dim_value for dim in value_info.type.tensor_type.shape.dim)


def _tensor_inputs(graph: onnx.GraphProto) -> list[onnx.ValueInfoProto]:
    initializers = {initializer.name for initializer in graph.initializer}
    return [value_info for value_info in graph.input if value_info.name not in initializers]


def inspect_onnx_graph(
    path: str | Path,
    *,
    expected_outputs: tuple[str, ...] = DETECTION_OUTPUTS,
) -> OnnxGraphSummary:
    """Validate an artifact's structure and summarise its boundary tensors.

    Invariants enforced (all of them are things a consumer relies on):

    * exactly one runtime input, rank 4, float32;
    * output names exactly ``expected_outputs``;
    * every output float32;
    * a concrete, identical, non-zero batch dimension on the input and every output.

    Raises:
        ValueError: on any violation, naming the offending tensor.
    """
    path = Path(path)
    model = onnx.load(str(path))
    inputs = _tensor_inputs(model.graph)
    if len(inputs) != 1:
        raise ValueError(f"{path.name}: expected exactly 1 graph input, found {len(inputs)}")

    input_tensor = TensorSummary(
        name=inputs[0].name,
        dtype=dtype_name(inputs[0].type.tensor_type.elem_type),
        shape=_shape_of(inputs[0]),
    )
    if len(input_tensor.shape) != 4:
        raise ValueError(f"{path.name}: input {input_tensor.name!r} is rank {len(input_tensor.shape)}, expected 4 (NCHW)")
    if input_tensor.dtype != "float32":
        raise ValueError(f"{path.name}: input {input_tensor.name!r} is {input_tensor.dtype}, expected float32")

    outputs = tuple(
        TensorSummary(
            name=value_info.name,
            dtype=dtype_name(value_info.type.tensor_type.elem_type),
            shape=_shape_of(value_info),
        )
        for value_info in model.graph.output
    )
    output_names = tuple(tensor.name for tensor in outputs)
    if output_names != expected_outputs:
        raise ValueError(f"{path.name}: outputs are {output_names}, expected {expected_outputs}")

    batch = input_tensor.shape[0]
    if not isinstance(batch, int) or batch < 1:
        raise ValueError(f"{path.name}: input batch dimension {batch!r} is not a positive integer")
    for tensor in outputs:
        if tensor.dtype != "float32":
            raise ValueError(f"{path.name}: output {tensor.name!r} is {tensor.dtype}, expected float32")
        if tensor.shape[:1] != (batch,):
            raise ValueError(
                f"{path.name}: output {tensor.name!r} batch dim is {tensor.shape[:1]}, expected ({batch},)"
            )

    return OnnxGraphSummary(
        input=input_tensor,
        outputs=outputs,
        batch_size=batch,
        file_size_bytes=path.stat().st_size,
    )


# --------------------------------------------------------------------------- sidecar


def _input_section(identity: RfdetrModelIdentity) -> dict[str, Any]:
    return {
        "name": "input",
        "dtype": "float32",
        "layout": "NCHW",
        "color_order": "RGB",
        "normalization": {
            "location": "in_graph",
            "mean": list(RGB_MEAN),
            "std": list(RGB_STD),
        },
        "input_range": [0, 255],
        "resize": {
            "mode": "stretch",
            "keep_aspect": False,
            "interpolation": "linear",
            "antialias": False,
        },
    }


def _outputs_section(identity: RfdetrModelIdentity) -> dict[str, Any]:
    return {
        "dets": {
            "role": "boxes",
            "box_format": "cxcywh_normalized",
            "shape": ["batch", identity.num_queries, 4],
        },
        "labels": {
            "role": "class_logits",
            "activation": "sigmoid",
            "num_classes": identity.num_classes,
            "logit_slots": identity.num_class_logits,
            "class_id_space": "coco_category_id",
            "class_id_range": [1, 90],
            "slot_0": "unused",
            "shape": ["batch", identity.num_queries, identity.num_class_logits],
        },
    }


def _decode_section(identity: RfdetrModelIdentity) -> dict[str, Any]:
    return {
        "box_format": "cxcywh_normalized",
        "score_source": "sigmoid_logits",
        "background": "none",
        "num_select": identity.num_select,
        "max_detections": identity.num_select,
        "requires_nms": False,
        "confidence_threshold_default": identity.confidence_threshold_default,
    }


def _size_section(
    identity: RfdetrModelIdentity,
    artifacts: dict[int, dict[str, Path]],
) -> dict[str, Any]:
    batch_artifacts: dict[str, Any] = {}
    for batch in sorted(artifacts):
        precisions = artifacts[batch]
        reference = precisions.get("fp32") or next(iter(precisions.values()))
        summary = inspect_onnx_graph(reference)
        batch_artifacts[str(batch)] = {
            "input": summary.input.as_dict(),
            "outputs": {tensor.name: tensor.as_dict() for tensor in summary.outputs},
            "precision_artifacts": {
                precision: {"filename": path.name}
                for precision, path in sorted(precisions.items())
            },
        }

    return {
        "display_name": identity.display_name,
        "model_id": identity.model_id,
        "resolution": identity.resolution,
        "weights": identity.weights,
        "num_queries": identity.num_queries,
        "onnx": {"batch_artifacts": batch_artifacts},
    }


def build_family_sidecar(
    root: str | Path,
    *,
    generated_at: datetime | None = None,
    exporter_version: str | None = None,
) -> dict[str, Any]:
    """Build the ``rfdetr.yaml`` payload by scanning ``root`` for artifacts.

    The payload always describes **everything on disk**, not the variants a particular run touched.
    """
    found = find_family_artifacts(root)
    sizes: dict[str, Any] = {}
    for size_key in SIZE_ORDER:
        if size_key not in found:
            continue
        sizes[size_key] = _size_section(identity_for(size_key), found[size_key])

    stamp = generated_at or datetime.now(UTC)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": stamp.isoformat(),
        "family_model_id": FAMILY_MODEL_ID,
        "role": DETECTOR_ROLE,
        "precisions": list(PRECISIONS),
        "batching": {"batch_axis": 0, "static": True},
        "input": _input_section(identity_for(SIZE_ORDER[0])),
        "outputs": _outputs_section(identity_for(SIZE_ORDER[0])),
        "decode": _decode_section(identity_for(SIZE_ORDER[0])),
        "sizes": sizes,
    }
    if exporter_version:
        payload["exporter_version"] = exporter_version

    if not sizes:
        payload["warning"] = "no rfdetr artifacts found"
    return payload


def write_family_sidecar(
    root: str | Path,
    *,
    generated_at: datetime | None = None,
    exporter_version: str | None = None,
) -> Path:
    """Write ``rfdetr.yaml`` into the family directory and return its path."""
    directory = export_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / SIDECAR_FILENAME
    payload = build_family_sidecar(root, generated_at=generated_at, exporter_version=exporter_version)

    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, default_flow_style=False, allow_unicode=True)
    os.replace(tmp, target)
    return target


# --------------------------------------------------------------------------- weights


def ensure_weights(identity: RfdetrModelIdentity, cache_root: str | Path) -> Path:
    """Download ``identity.weights`` into ``cache_root`` if absent and return the absolute path.

    ``download_pretrain_weights`` resolves registry entries by basename but writes to the exact path
    it is given, and returns silently for unknown names -- hence the explicit existence check.
    """
    target = Path(cache_root).resolve() / identity.weights
    target.parent.mkdir(parents=True, exist_ok=True)

    if not target.is_file() or target.stat().st_size == 0:
        from rfdetr.assets.model_weights import download_pretrain_weights

        download_pretrain_weights(str(target))

    if not target.is_file() or target.stat().st_size == 0:
        raise FileNotFoundError(
            f"could not obtain pretrained weights for {identity.size_key} ({identity.weights})"
        )
    return target

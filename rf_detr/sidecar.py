"""RF-DETR family sidecar for the skellytracker model sidecar spec.

This module builds one ``rfdetr.yaml`` document for all sizes, batches, and precisions.
It uses plain data that the caller reads from the published graphs.
It checks each graph against the RF-DETR contract before it lists the graph.
It also builds the shared ``coco91.yaml`` class-id fragment.

The ``decode`` block declares the rules in ``rf_detr/DECODE_RULES.md``.
If you change a decode rule, change this module in the same change.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .identity import (
    DETECTION_OUTPUTS,
    FAMILY_MODEL_ID,
    PRECISIONS,
    RFDETR_MODELS,
    RfdetrModelIdentity,
    export_dir,
)

# The spec revision that adds stretch resize, class_logits, and top-k selection.
# Replace it with the skellytracker release that ships that revision.
SCHEMA_VERSION = "vNEXT"
DISPLAY_NAME = "RF-DETR"
SIDECAR_FILENAME = f"{FAMILY_MODEL_ID}.yaml"
CLASS_ID_MAP_FILENAME = "coco91.yaml"
# Relative to the sidecar directory: detectors/object_detectors/rfdetr -> detectors/shared/class_ids.
CLASS_ID_MAP_REF = f"../../shared/class_ids/{CLASS_ID_MAP_FILENAME}"
COCO_PERSON_CATEGORY_ID = 1
# The 80 COCO category ids. The other slots of the 91-slot logits are unused.
COCO_CATEGORY_IDS: tuple[int, ...] = (
    *range(1, 12),
    *range(13, 26),
    27,
    28,
    *range(31, 45),
    *range(46, 66),
    67,
    70,
    *range(72, 83),
    *range(84, 91),
)
INPUT_DTYPES = frozenset({"float32", "float16", "uint8", "int8"})
FLOAT_DTYPES = frozenset({"float32", "float16"})

BOXES_OUTPUT, CLASS_LOGITS_OUTPUT = DETECTION_OUTPUTS


@dataclass(frozen=True)
class GraphTensor:
    """One graph input or output as the published ONNX file declares it."""

    name: str
    dtype: str
    shape: tuple[int | str, ...]


@dataclass(frozen=True)
class SidecarArtifact:
    """One published artifact and its graph boundary."""

    identity: RfdetrModelIdentity
    batch_size: int
    precision: str
    filename: str
    input: GraphTensor
    outputs: tuple[GraphTensor, ...]


def sidecar_path(root: str | Path) -> Path:
    """Return the family sidecar path under the exports *root*."""
    return export_dir(root) / SIDECAR_FILENAME


def class_id_map_path(root: str | Path) -> Path:
    """Return the shared class-id fragment path under the exports *root*."""
    return Path(root) / "detectors" / "shared" / "class_ids" / CLASS_ID_MAP_FILENAME


def coco91_class_id_map() -> list[int]:
    """Map each logit slot to its COCO category id, or to ``-1`` for an unused slot."""
    valid = set(COCO_CATEGORY_IDS)
    return [slot if slot in valid else -1 for slot in range(91)]


def _decode_settings(identity: RfdetrModelIdentity) -> tuple[Any, ...]:
    return (
        identity.num_queries,
        identity.num_class_logits,
        identity.num_select,
        identity.decode_background,
        identity.confidence_threshold_default,
    )


def _family_identity(artifacts: Sequence[SidecarArtifact]) -> RfdetrModelIdentity:
    first = artifacts[0].identity
    for artifact in artifacts:
        identity = artifact.identity
        if _decode_settings(identity) != _decode_settings(first):
            raise ValueError(
                f"{identity.model_id} decode settings differ from {first.model_id}; "
                "a sidecar family has one decode contract"
            )
    if first.decode_background is not None:
        # A class_id_map applies after top-k. It cannot express a slot exclusion before top-k.
        raise ValueError("the sidecar cannot declare a background slot excluded before top-k")
    if first.num_class_logits != len(coco91_class_id_map()):
        raise ValueError(
            f"class_id_map has {len(coco91_class_id_map())} slots, "
            f"but the model has {first.num_class_logits} class logits"
        )
    return first


def _check_graph(artifact: SidecarArtifact) -> None:
    identity = artifact.identity
    batch = artifact.batch_size
    if artifact.precision not in PRECISIONS:
        raise ValueError(f"unsupported precision {artifact.precision!r}")
    expected_filename = identity.artifact_filename(batch, artifact.precision)
    if artifact.filename != expected_filename:
        raise ValueError(f"artifact {artifact.filename!r} must be named {expected_filename!r}")
    expected_input = (batch, 3, identity.resolution, identity.resolution)
    if artifact.input.shape != expected_input:
        raise ValueError(
            f"{artifact.filename} input shape is {list(artifact.input.shape)}, "
            f"expected {list(expected_input)}"
        )
    names = tuple(output.name for output in artifact.outputs)
    if names != DETECTION_OUTPUTS:
        raise ValueError(f"{artifact.filename} outputs are {list(names)}, expected {list(DETECTION_OUTPUTS)}")
    expected_outputs = (
        (batch, identity.num_queries, 4),
        (batch, identity.num_queries, identity.num_class_logits),
    )
    for output, expected in zip(artifact.outputs, expected_outputs, strict=True):
        if output.shape != expected:
            raise ValueError(
                f"{artifact.filename} output {output.name!r} shape is {list(output.shape)}, "
                f"expected {list(expected)}"
            )


def _dtype_by_precision(
    artifacts: Sequence[SidecarArtifact],
    read: Callable[[SidecarArtifact], str],
    *,
    label: str,
    allowed: frozenset[str],
) -> dict[str, str]:
    dtypes: dict[str, str] = {}
    for precision in PRECISIONS:
        found = {read(artifact) for artifact in artifacts if artifact.precision == precision}
        if not found:
            continue
        if len(found) != 1:
            raise ValueError(f"{precision} artifacts disagree on the {label} dtype: {sorted(found)}")
        (dtype,) = found
        if dtype not in allowed:
            raise ValueError(f"{precision} {label} dtype {dtype!r} is not one of {sorted(allowed)}")
        dtypes[precision] = dtype
    return dtypes


def _sizes(artifacts: Sequence[SidecarArtifact]) -> dict[str, Any]:
    sizes: dict[str, Any] = {}
    for identity in RFDETR_MODELS:
        members = [artifact for artifact in artifacts if artifact.identity == identity]
        if not members:
            continue
        batch_artifacts: dict[str, Any] = {}
        for batch in sorted({artifact.batch_size for artifact in members}):
            group = {artifact.precision: artifact for artifact in members if artifact.batch_size == batch}
            first = next(iter(group.values()))
            batch_artifacts[str(batch)] = {
                "precision_artifacts": {
                    precision: {"filename": group[precision].filename}
                    for precision in PRECISIONS
                    if precision in group
                },
                "output_shapes": [list(output.shape) for output in first.outputs],
            }
        resolution = identity.resolution
        sizes[identity.size_key] = {
            "input": {
                "shape": [-1, 3, resolution, resolution],
                "resize": {"target_size": [resolution, resolution]},
            },
            "onnx": {"batch_artifacts": batch_artifacts},
        }
    return sizes


def build_sidecar(artifacts: Sequence[SidecarArtifact]) -> dict[str, Any]:
    """Build the ``rfdetr.yaml`` document for *artifacts*.

    Raises:
        ValueError: When there are no artifacts, or when an artifact breaks the RF-DETR contract.
    """
    if not artifacts:
        raise ValueError("a sidecar needs at least one artifact")
    family = _family_identity(artifacts)
    seen: set[tuple[str, int, str]] = set()
    for artifact in artifacts:
        _check_graph(artifact)
        key = (artifact.identity.size_key, artifact.batch_size, artifact.precision)
        if key in seen:
            raise ValueError(f"duplicate artifact for {key}")
        seen.add(key)
    input_names = {artifact.input.name for artifact in artifacts}
    if len(input_names) != 1:
        raise ValueError(f"artifacts disagree on the input name: {sorted(input_names)}")
    (input_name,) = input_names

    output_dtypes = [
        _dtype_by_precision(
            artifacts,
            lambda artifact, index=index: artifact.outputs[index].dtype,
            label=f"output {name!r}",
            allowed=FLOAT_DTYPES,
        )
        for index, name in enumerate(DETECTION_OUTPUTS)
    ]
    num_queries = family.num_queries
    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": FAMILY_MODEL_ID,
        "display_name": DISPLAY_NAME,
        "role": ["object_detector"],
        "input": {
            "name": input_name,
            "dtype": _dtype_by_precision(
                artifacts,
                lambda artifact: artifact.input.dtype,
                label="input",
                allowed=INPUT_DTYPES,
            ),
            "layout": "NCHW",
            "color_format": "rgb",
            "normalization": "imagenet_rgb",
            "resize": {"method": "stretch", "interpolation": "linear"},
        },
        "batching": {"batch_axis": 0},
        "outputs": [
            {
                "name": BOXES_OUTPUT,
                "dtype": output_dtypes[0],
                "shape": [-1, num_queries, 4],
                "rank": 3,
                "semantic": "boxes",
            },
            {
                "name": CLASS_LOGITS_OUTPUT,
                "dtype": output_dtypes[1],
                "shape": [-1, num_queries, family.num_class_logits],
                "rank": 3,
                "semantic": "class_logits",
                "class_axis": -1,
            },
        ],
        "decode": {
            "selection": "top_k",
            "top_k": family.num_select,
            "boxes_output": BOXES_OUTPUT,
            "class_logits_output": CLASS_LOGITS_OUTPUT,
            "box_format": "cxcywh",
            "box_scale": "normalized_01",
            "score_activation": "sigmoid",
            "class_id_map": {"$ref": CLASS_ID_MAP_REF},
            "person_class_id": COCO_PERSON_CATEGORY_ID,
            "is_person_only": False,
            "confidence_threshold_default": family.confidence_threshold_default,
            "clamp_boxes": True,
        },
        "sizes": _sizes(artifacts),
    }


class _SidecarDumper(yaml.SafeDumper):
    """Indent block sequences and keep short scalar collections on one line."""

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        return super().increase_indent(flow, False)


def _is_scalar(value: Any) -> bool:
    return not isinstance(value, (dict, list, tuple))


def _represent_list(dumper: yaml.SafeDumper, data: list[Any]) -> yaml.Node:
    flow = all(_is_scalar(item) for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


def _represent_dict(dumper: yaml.SafeDumper, data: dict[str, Any]) -> yaml.Node:
    flow = bool(data) and all(_is_scalar(value) for value in data.values())
    return dumper.represent_mapping("tag:yaml.org,2002:map", data, flow_style=flow)


_SidecarDumper.add_representer(list, _represent_list)
_SidecarDumper.add_representer(dict, _represent_dict)


def render_sidecar(document: dict[str, Any]) -> str:
    """Serialize a sidecar document as spec-style YAML."""
    body = yaml.dump(
        document,
        Dumper=_SidecarDumper,
        sort_keys=False,
        allow_unicode=True,
        width=120,
    )
    header = (
        "---\n"
        "# RF-DETR model sidecar. Generated by roboflow-exporter. Do not edit by hand.\n"
        "# Spec: skellytracker specs/sidecar-spec.md\n"
    )
    return header + body


def render_class_id_map(class_id_map: Sequence[int]) -> str:
    """Serialize the class-id map as a ``$ref`` fragment."""
    lines = [
        "---",
        "# RF-DETR 91-slot logits to COCO category ids. Generated by roboflow-exporter.",
        "# Index = model slot. Value = emitted COCO category id. -1 = ignore.",
    ]
    for slot, value in enumerate(class_id_map):
        if value >= 0:
            lines.append(f"- {value}")
        else:
            reason = "unused" if slot == 0 else "COCO id gap"
            lines.append(f"- {value}  # slot {slot}: {reason}")
    return "\n".join(lines) + "\n"


__all__ = [
    "CLASS_ID_MAP_REF",
    "COCO_CATEGORY_IDS",
    "SCHEMA_VERSION",
    "SIDECAR_FILENAME",
    "GraphTensor",
    "SidecarArtifact",
    "build_sidecar",
    "class_id_map_path",
    "coco91_class_id_map",
    "render_class_id_map",
    "render_sidecar",
    "sidecar_path",
]

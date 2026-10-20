"""Family sidecar tests against the skellytracker sidecar spec (vNEXT)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper, numpy_helper

from pipeline.sidecar import discover_artifacts, write_family_sidecar
from rf_detr.identity import PRECISIONS, RfdetrModelIdentity, export_dir, identity_for
from rf_detr.sidecar import (
    CLASS_ID_MAP_REF,
    GraphTensor,
    SidecarArtifact,
    build_sidecar,
    class_id_map_path,
    coco91_class_id_map,
    render_class_id_map,
    render_sidecar,
    sidecar_path,
)

# The RF-DETR reference example from skellytracker specs/sidecar-spec.md, nano only.
SPEC_REFERENCE = """
---
schema_version: "vNEXT"
model_id: rfdetr
display_name: RF-DETR
role: [object_detector]

input:
  name: input
  dtype: {fp32: float32, fp16: float32}
  layout: NCHW
  color_format: rgb
  normalization: imagenet_rgb
  resize: {method: stretch, interpolation: linear}

batching: {batch_axis: 0}

outputs:
  - name: dets
    dtype: {fp32: float32, fp16: float32}
    shape: [-1, 300, 4]
    rank: 3
    semantic: boxes
  - name: labels
    dtype: {fp32: float32, fp16: float32}
    shape: [-1, 300, 91]
    rank: 3
    semantic: class_logits
    class_axis: -1

decode:
  selection: top_k
  top_k: 300
  boxes_output: dets
  class_logits_output: labels
  box_format: cxcywh
  box_scale: normalized_01
  score_activation: sigmoid
  class_id_map: {$ref: ../../shared/class_ids/coco91.yaml}
  person_class_id: 1          # COCO category id of person
  is_person_only: false
  confidence_threshold_default: 0.5
  clamp_boxes: true

sizes:
  nano:
    input:
      shape: [-1, 3, 384, 384]
      resize:
        target_size: [384, 384]
    onnx:
      batch_artifacts:
        "1":
          precision_artifacts:
            fp32: {filename: rfdetr-nano_b1_fp32.onnx}
            fp16: {filename: rfdetr-nano_b1_fp16.onnx}
          output_shapes:
            - [1, 300, 4]
            - [1, 300, 91]
        "2":
          precision_artifacts:
            fp32: {filename: rfdetr-nano_b2_fp32.onnx}
            fp16: {filename: rfdetr-nano_b2_fp16.onnx}
          output_shapes:
            - [2, 300, 4]
            - [2, 300, 91]
        "3":
          precision_artifacts:
            fp32: {filename: rfdetr-nano_b3_fp32.onnx}
            fp16: {filename: rfdetr-nano_b3_fp16.onnx}
          output_shapes:
            - [3, 300, 4]
            - [3, 300, 91]
"""

COCO_ID_GAPS = (0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83)


def _artifact(
    identity: RfdetrModelIdentity,
    batch: int,
    precision: str,
    *,
    input_dtype: str = "float32",
    output_shapes: tuple[tuple[int, ...], ...] | None = None,
) -> SidecarArtifact:
    shapes = output_shapes or (
        (batch, identity.num_queries, 4),
        (batch, identity.num_queries, identity.num_class_logits),
    )
    return SidecarArtifact(
        identity=identity,
        batch_size=batch,
        precision=precision,
        filename=identity.artifact_filename(batch, precision),
        input=GraphTensor("input", input_dtype, (batch, 3, identity.resolution, identity.resolution)),
        outputs=(
            GraphTensor("dets", "float32", shapes[0]),
            GraphTensor("labels", "float32", shapes[1]),
        ),
    )


def _assert_spec_rules(document: dict[str, Any]) -> None:
    """Check the spec validation rules that apply to this sidecar."""
    declared = set()
    outputs = document["outputs"]
    assert len({output["name"] for output in outputs}) == len(outputs)
    for size in document["sizes"].values():
        assert set(size) <= {"input", "onnx"}
        assert set(size["input"]) <= {"shape", "resize"}
        assert set(size["input"].get("resize", {})) <= {"target_size"}
        assert size["input"]["shape"][0] == -1
        assert size["input"]["shape"][2:4] == size["input"]["resize"]["target_size"]
        batch_artifacts = size["onnx"]["batch_artifacts"]
        assert batch_artifacts
        for key, group in batch_artifacts.items():
            assert isinstance(key, str) and key.isdigit() and int(key) > 0
            assert group["precision_artifacts"]
            assert set(group["precision_artifacts"]) <= {"fp32", "fp16", "int8"}
            declared |= set(group["precision_artifacts"])
            if len(batch_artifacts) > 1:
                assert len(group["output_shapes"]) == len(outputs)
            for shape, output in zip(group["output_shapes"], outputs, strict=True):
                assert shape[0] == int(key)
                assert shape[1:] == output["shape"][1:]
    assert declared <= set(document["input"]["dtype"])
    for output in outputs:
        assert declared <= set(output["dtype"])
        assert output["rank"] == len(output["shape"])
    decode = document["decode"]
    assert decode["selection"] == "top_k"
    assert decode["top_k"] > 0
    for forbidden in ("nms", "max_detections", "scores_output", "score_field", "requires_nms"):
        assert forbidden not in decode
    logits = next(output for output in outputs if output["semantic"] == "class_logits")
    boxes = next(output for output in outputs if output["semantic"] == "boxes")
    assert decode["class_logits_output"] == logits["name"]
    assert decode["boxes_output"] == boxes["name"]
    assert boxes["shape"][-1] == 4
    assert logits["shape"][:2] == boxes["shape"][:2]


def test_nano_sidecar_matches_spec_reference_example() -> None:
    nano = identity_for("nano")
    artifacts = [_artifact(nano, batch, precision) for batch in (1, 2, 3) for precision in PRECISIONS]

    document = build_sidecar(artifacts)

    assert document == yaml.safe_load(SPEC_REFERENCE)
    assert yaml.safe_load(render_sidecar(document)) == document
    _assert_spec_rules(document)


def test_full_matrix_lists_sizes_in_order_with_their_resolutions() -> None:
    artifacts = [
        _artifact(identity_for(size), batch, precision)
        for size in ("large", "nano", "medium", "small")
        for batch in (3, 1, 2)
        for precision in ("fp16", "fp32")
    ]

    document = build_sidecar(artifacts)

    assert list(document["sizes"]) == ["nano", "small", "medium", "large"]
    for size, resolution in (("nano", 384), ("small", 512), ("medium", 576), ("large", 704)):
        entry = document["sizes"][size]
        assert entry["input"]["shape"] == [-1, 3, resolution, resolution]
        assert entry["input"]["resize"]["target_size"] == [resolution, resolution]
        assert list(entry["onnx"]["batch_artifacts"]) == ["1", "2", "3"]
        group = entry["onnx"]["batch_artifacts"]["2"]
        assert list(group["precision_artifacts"]) == ["fp32", "fp16"]
        assert group["precision_artifacts"]["fp16"] == {"filename": f"rfdetr-{size}_b2_fp16.onnx"}
    _assert_spec_rules(document)


def test_partial_matrix_declares_only_present_precisions() -> None:
    document = build_sidecar([_artifact(identity_for("small"), 1, "fp32")])

    assert list(document["sizes"]) == ["small"]
    assert document["input"]["dtype"] == {"fp32": "float32"}
    assert all(output["dtype"] == {"fp32": "float32"} for output in document["outputs"])
    _assert_spec_rules(document)


def test_rendered_yaml_quotes_batch_keys_and_starts_with_marker() -> None:
    text = render_sidecar(build_sidecar([_artifact(identity_for("nano"), 1, "fp32")]))

    assert text.startswith("---\n")
    assert "\n        '1':\n" in text or '\n        "1":\n' in text
    assert "role: [object_detector]" in text
    assert "class_id_map: {$ref: ../../shared/class_ids/coco91.yaml}" in text
    parsed = yaml.safe_load(text)
    assert list(parsed["sizes"]["nano"]["onnx"]["batch_artifacts"]) == ["1"]


@pytest.mark.parametrize(
    ("artifact", "message"),
    [
        (_artifact(identity_for("nano"), 1, "fp32", output_shapes=((1, 300, 4), (1, 300, 80))), "labels"),
        (_artifact(identity_for("nano"), 2, "fp32", output_shapes=((1, 300, 4), (1, 300, 91))), "dets"),
        (_artifact(identity_for("nano"), 1, "fp32", input_dtype="float64"), "input dtype"),
    ],
)
def test_build_rejects_off_contract_graphs(artifact: SidecarArtifact, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_sidecar([artifact])


def test_build_rejects_empty_duplicate_and_inconsistent_artifacts() -> None:
    nano = identity_for("nano")
    with pytest.raises(ValueError, match="at least one"):
        build_sidecar([])
    with pytest.raises(ValueError, match="duplicate"):
        build_sidecar([_artifact(nano, 1, "fp32"), _artifact(nano, 1, "fp32")])
    with pytest.raises(ValueError, match="disagree"):
        build_sidecar(
            [_artifact(nano, 1, "fp16"), _artifact(nano, 2, "fp16", input_dtype="float16")]
        )


def test_build_rejects_background_slot_and_mixed_decode_settings() -> None:
    nano = identity_for("nano")
    with_background = RfdetrModelIdentity(
        "nano", "RF-DETR Nano", "rf-detr-nano.pth", 384, "RFDETRNano", decode_background=0
    )
    with pytest.raises(ValueError, match="background"):
        build_sidecar([_artifact(with_background, 1, "fp32")])
    other_threshold = RfdetrModelIdentity(
        "small", "RF-DETR Small", "rf-detr-small.pth", 512, "RFDETRSmall", confidence_threshold_default=0.3
    )
    with pytest.raises(ValueError, match="one decode contract"):
        build_sidecar([_artifact(nano, 1, "fp32"), _artifact(other_threshold, 1, "fp32")])


def test_coco91_class_id_map_matches_spec() -> None:
    class_id_map = coco91_class_id_map()

    assert len(class_id_map) == 91
    assert [slot for slot, value in enumerate(class_id_map) if value == -1] == list(COCO_ID_GAPS)
    assert all(value == slot for slot, value in enumerate(class_id_map) if value != -1)
    assert sum(value >= 0 for value in class_id_map) == 80
    assert class_id_map[1] == 1
    assert class_id_map[90] == 90

    text = render_class_id_map(class_id_map)
    assert text.startswith("---\n")
    assert yaml.safe_load(text) == class_id_map


def test_class_id_map_ref_resolves_to_shared_fragment(tmp_path: Path) -> None:
    resolved = (export_dir(tmp_path) / CLASS_ID_MAP_REF).resolve()

    assert resolved == class_id_map_path(tmp_path).resolve()
    assert resolved == (tmp_path / "detectors" / "shared" / "class_ids" / "coco91.yaml").resolve()


def _write_graph(
    path: Path,
    identity: RfdetrModelIdentity,
    batch: int,
    *,
    legacy_preprocessing: bool = False,
) -> None:
    queries, classes = identity.num_queries, identity.num_class_logits
    nodes = [
        helper.make_node(
            "Constant",
            [],
            ["dets"],
            value=numpy_helper.from_array(np.zeros((batch, queries, 4), dtype=np.float32)),
        ),
        helper.make_node(
            "Constant",
            [],
            ["labels"],
            value=numpy_helper.from_array(np.zeros((batch, queries, classes), dtype=np.float32)),
        ),
    ]
    initializers = []
    if legacy_preprocessing:
        initializers.append(numpy_helper.from_array(np.ones(3, dtype=np.float32), "rfdetr_prep_scale"))
    resolution = identity.resolution
    graph = helper.make_graph(
        nodes,
        "sidecar_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, resolution, resolution])],
        [
            helper.make_tensor_value_info("dets", TensorProto.FLOAT, [batch, queries, 4]),
            helper.make_tensor_value_info("labels", TensorProto.FLOAT, [batch, queries, classes]),
        ],
        initializer=initializers,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), path)


def test_write_family_sidecar_lists_valid_artifacts_on_disk(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    family = export_dir(tmp_path)
    nano, small = identity_for("nano"), identity_for("small")
    _write_graph(family / nano.artifact_filename(1, "fp32"), nano, 1)
    _write_graph(family / nano.artifact_filename(2, "fp32"), nano, 2)
    _write_graph(family / small.artifact_filename(1, "fp16"), small, 1)
    _write_graph(family / small.artifact_filename(2, "fp16"), small, 2, legacy_preprocessing=True)
    _write_graph(family / "rfdetr-nano_b1_source.onnx", nano, 1)
    (family / nano.artifact_filename(3, "fp32")).write_bytes(b"")
    (family / "rfdetr.yaml").write_text("schema_version: v2024.09.1019\nstale: true\n", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="rfdetr_exporter"):
        written = write_family_sidecar(tmp_path)

    assert written == sidecar_path(tmp_path) == family / "rfdetr.yaml"
    document = yaml.safe_load(written.read_text(encoding="utf-8"))
    assert "stale" not in document
    nano_batches = document["sizes"]["nano"]["onnx"]["batch_artifacts"]
    small_batches = document["sizes"]["small"]["onnx"]["batch_artifacts"]
    assert list(nano_batches) == ["1", "2"]
    assert list(small_batches) == ["1"]
    assert nano_batches["2"]["output_shapes"] == [[2, 300, 4], [2, 300, 91]]
    assert small_batches["1"]["precision_artifacts"] == {"fp16": {"filename": "rfdetr-small_b1_fp16.onnx"}}
    assert document["input"]["dtype"] == {"fp32": "float32", "fp16": "float32"}
    assert "rfdetr-small_b2_fp16.onnx" in caplog.text
    assert "rfdetr_prep_scale" in caplog.text
    _assert_spec_rules(document)

    fragment = class_id_map_path(tmp_path)
    assert yaml.safe_load(fragment.read_text(encoding="utf-8")) == coco91_class_id_map()


def test_write_family_sidecar_skips_without_valid_artifacts(tmp_path: Path) -> None:
    assert discover_artifacts(tmp_path) == []
    assert write_family_sidecar(tmp_path) is None
    assert not sidecar_path(tmp_path).exists()
    assert not class_id_map_path(tmp_path).exists()

"""Hermetic tests for fp16 conversion and its graph repairs.

Every case builds its own synthetic ONNX graph, so the suite needs no weights, no COCO data and no
``exports/`` directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from rfdetr_precision import (
    _align_cast_output_types,
    _repair_output_consumers,
    _sort_graph_nodes,
    atomic_save,
    convert_fp16_model,
    export_fp16,
)

BATCH, CHANNELS, HEIGHT, WIDTH = 1, 3, 16, 16


def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _samples(shape: tuple[int, ...], seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, shape).astype(np.float32)


def _graph(*, intermediate_output: bool = False, cast_mismatch: bool = False) -> onnx.ModelProto:
    """Small classifier-shaped graph with options to exercise each repair."""
    nodes = [
        helper.make_node("Conv", ["input", "conv_w"], ["conv"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv"], ["relu"]),
        helper.make_node("GlobalAveragePool", ["relu"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "fc_w"], ["logits"]),
    ]
    if cast_mismatch:
        # A Cast that claims float32 while its declared output is float16.
        nodes.append(helper.make_node("Cast", ["logits"], ["cast_out"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Sigmoid", ["cast_out"], ["dets"]))
        value_info = [helper.make_tensor_value_info("cast_out", TensorProto.FLOAT16, [BATCH, 8])]
    elif intermediate_output:
        nodes.append(helper.make_node("Sigmoid", ["logits"], ["dets"]))
        value_info = []
    else:
        nodes.append(helper.make_node("Mul", ["logits", "half"], ["scaled"]))
        nodes.append(helper.make_node("Sigmoid", ["scaled"], ["dets"]))
        value_info = []
    nodes.append(helper.make_node("Identity", ["dets"], ["labels"]))

    rng = np.random.default_rng(0)
    graph = helper.make_graph(
        nodes,
        "fp16_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [BATCH, CHANNELS, HEIGHT, WIDTH])],
        [
            helper.make_tensor_value_info("dets", TensorProto.FLOAT, [BATCH, 8]),
            helper.make_tensor_value_info("labels", TensorProto.FLOAT, [BATCH, 8]),
        ],
        [
            numpy_helper.from_array((rng.standard_normal((8, CHANNELS, 3, 3)) * 0.1).astype(np.float32), "conv_w"),
            numpy_helper.from_array((rng.standard_normal((8, 8)) * 0.1).astype(np.float32), "fc_w"),
            numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
        ],
        value_info=value_info,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def _save(model: onnx.ModelProto, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


# --------------------------------------------------------------------------- conversion


def test_convert_keeps_float32_io_and_stays_valid() -> None:
    converted = convert_fp16_model(_graph())

    for value_info in (*converted.graph.input, *converted.graph.output):
        assert value_info.type.tensor_type.elem_type == TensorProto.FLOAT
    onnx.checker.check_model(converted, full_check=True)


def test_convert_handles_a_graph_output_consumed_downstream() -> None:
    """``onnxconverter_common`` rewires the consumer onto the retained-float32 output."""
    converted = convert_fp16_model(_graph(intermediate_output=True))
    onnx.checker.check_model(converted, full_check=True)


def test_align_cast_output_types_retargets_a_mismatched_cast() -> None:
    """Guards converter *output*: a Cast whose ``to`` disagrees with its declared dtype.

    This cannot be reached through :func:`convert_fp16_model`, because
    ``convert_float_to_float16`` refuses any input graph that already looks float16
    (``check_fp16_ready``). The repair therefore operates on what the converter emits.
    """
    model = _graph(cast_mismatch=True)
    cast = next(node for node in model.graph.node if node.op_type == "Cast")
    assert next(a for a in cast.attribute if a.name == "to").i == TensorProto.FLOAT

    realigned = _align_cast_output_types(model.graph)

    assert realigned == 1
    assert next(a for a in cast.attribute if a.name == "to").i == TensorProto.FLOAT16


def test_align_cast_output_types_is_a_noop_when_types_agree() -> None:
    assert _align_cast_output_types(_graph().graph) == 0


def test_convert_actually_shrinks_the_weights() -> None:
    """Guards against a no-op conversion that keeps everything float32."""
    model = _graph()
    converted = convert_fp16_model(model)

    def weight_bytes(proto: onnx.ModelProto) -> int:
        return sum(len(initializer.raw_data) for initializer in proto.graph.initializer)

    assert weight_bytes(converted) < weight_bytes(model)


# --------------------------------------------------------------------------- repairs


def test_repair_output_consumers_rewires_only_downstream_consumers() -> None:
    model = _graph(intermediate_output=True)
    # Replicate the converter's shape: an internal fp16 alias cast into a graph output name.
    model.graph.node.append(helper.make_node("Cast", ["_fp16_logits"], ["logits"], to=TensorProto.FLOAT))
    model.graph.node.append(helper.make_node("Identity", ["logits"], ["copy"]))
    model.graph.output.append(helper.make_tensor_value_info("logits", TensorProto.FLOAT, [BATCH, 8]))

    repaired = _repair_output_consumers(model.graph)

    assert repaired == 2, "both the Sigmoid and the Identity read the graph output"
    assert [node for node in model.graph.node if node.op_type == "Identity" and "logits" in node.input] == []
    assert [node for node in model.graph.node if node.op_type == "Sigmoid" and "logits" in node.input] == []
    casts = [node for node in model.graph.node if node.op_type == "Cast"]
    assert casts[0].input[0] == "_fp16_logits", "the inserted Cast must keep reading the fp16 alias"


def test_repair_output_consumers_is_a_noop_without_a_cast() -> None:
    assert _repair_output_consumers(_graph().graph) == 0


def test_sort_graph_nodes_produces_a_topological_order() -> None:
    model = _graph()
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(reversed(nodes))

    _sort_graph_nodes(model.graph)

    produced: set[str] = {initializer.name for initializer in model.graph.initializer}
    produced.update(value_info.name for value_info in model.graph.input)
    for node in model.graph.node:
        for name in node.input:
            if name:
                assert name in produced, f"{node.op_type} reads {name} before it is produced"
        produced.update(node.output)


def test_sort_graph_nodes_preserves_an_already_sorted_graph() -> None:
    model = _graph()
    before = [node.op_type for node in model.graph.node]
    _sort_graph_nodes(model.graph)
    assert [node.op_type for node in model.graph.node] == before


# --------------------------------------------------------------------------- export


def test_export_fp16_writes_a_loadable_artifact(tmp_path: Path) -> None:
    source = _save(_graph(), tmp_path / "raw" / "m.onnx")
    out = export_fp16(source, tmp_path / "out" / "m_fp16.onnx")

    assert out.is_file()
    session = _session(out)
    assert session.get_inputs()[0].type == "tensor(float)"
    assert {output.type for output in session.get_outputs()} == {"tensor(float)"}

    sample = _samples((BATCH, CHANNELS, HEIGHT, WIDTH), 3)
    base = _session(source).run(None, {"input": sample})
    converted = _session(out).run(None, {"input": sample})
    for a, b in zip(base, converted, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-2, atol=1e-2)


def test_export_fp16_leaves_no_temp_file(tmp_path: Path) -> None:
    source = _save(_graph(), tmp_path / "m.onnx")
    out = export_fp16(source, tmp_path / "m_fp16.onnx")
    assert list(out.parent.glob("*.tmp")) == []


def test_export_fp16_creates_missing_parent_directories(tmp_path: Path) -> None:
    source = _save(_graph(), tmp_path / "m.onnx")
    out = export_fp16(source, tmp_path / "deep" / "nested" / "m_fp16.onnx")
    assert out.is_file()


def test_atomic_save_returns_the_written_path(tmp_path: Path) -> None:
    written = atomic_save(_graph(), tmp_path / "sub" / "model.onnx")
    assert written == tmp_path / "sub" / "model.onnx"
    assert onnx.load(str(written)).graph.name == "fp16_probe"


def test_module_exposes_no_int8_surface() -> None:
    """int8 was measured, rejected and removed; it must not creep back silently."""
    import rfdetr_precision as precision

    for name in ("export_int8", "CocoCalibDataReader", "calib_image_paths", "quantize_static"):
        assert not hasattr(precision, name), f"{name} should have been removed"

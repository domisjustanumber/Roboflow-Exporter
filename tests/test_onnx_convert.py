"""Hermetic tests for generic ONNX fp16 conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from onnx_convert import atomic_save, convert_fp16_model, export_fp16

BATCH, CHANNELS, HEIGHT, WIDTH = 1, 3, 16, 16


def _graph(*, intermediate_output: bool = False, identity_input_cast: bool = False) -> onnx.ModelProto:
    conv_input = "casted" if identity_input_cast else "input"
    nodes = []
    if identity_input_cast:
        nodes.append(helper.make_node("Cast", ["input"], ["casted"], to=TensorProto.FLOAT))
    nodes += [
        helper.make_node("Conv", [conv_input, "conv_w"], ["conv"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["conv"], ["relu"]),
        helper.make_node("GlobalAveragePool", ["relu"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "fc_w"], ["logits"]),
    ]
    if intermediate_output:
        nodes.append(helper.make_node("Sigmoid", ["logits"], ["dets"]))
    else:
        nodes.append(helper.make_node("Mul", ["logits", "half"], ["scaled"]))
        nodes.append(helper.make_node("Sigmoid", ["scaled"], ["dets"]))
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
            numpy_helper.from_array(
                (rng.standard_normal((8, CHANNELS, 3, 3)) * 0.1).astype(np.float32), "conv_w"
            ),
            numpy_helper.from_array((rng.standard_normal((8, 8)) * 0.1).astype(np.float32), "fc_w"),
            numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


def _save(model: onnx.ModelProto, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def test_convert_keeps_float32_io_and_is_valid() -> None:
    converted = convert_fp16_model(_graph())
    for value_info in (*converted.graph.input, *converted.graph.output):
        assert value_info.type.tensor_type.elem_type == TensorProto.FLOAT
    onnx.checker.check_model(converted, full_check=True)


def test_convert_handles_intermediate_output() -> None:
    converted = convert_fp16_model(_graph(intermediate_output=True))
    onnx.checker.check_model(converted, full_check=True)


def test_convert_repairs_removed_input_cast_pair() -> None:
    converted = convert_fp16_model(_graph(identity_input_cast=True))
    onnx.checker.check_model(converted, full_check=True)
    conv = next(node for node in converted.graph.node if node.op_type == "Conv")
    producer = next(node for node in converted.graph.node if node.output[0] == conv.input[0])
    assert producer.op_type == "Cast"
    assert next(attribute.i for attribute in producer.attribute if attribute.name == "to") == TensorProto.FLOAT16


def test_convert_shrinks_weights() -> None:
    model = _graph()
    converted = convert_fp16_model(model)
    original_bytes = sum(len(initializer.raw_data) for initializer in model.graph.initializer)
    converted_bytes = sum(len(initializer.raw_data) for initializer in converted.graph.initializer)
    assert converted_bytes < original_bytes


def test_export_fp16_writes_loadable_artifact(tmp_path: Path) -> None:
    source = _save(_graph(), tmp_path / "raw" / "m.onnx")
    out = export_fp16(source, tmp_path / "out" / "m_fp16.onnx")
    assert out.is_file()
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].type == "tensor(float)"
    assert {output.type for output in session.get_outputs()} == {"tensor(float)"}
    assert list(out.parent.glob("*.tmp")) == []


def test_atomic_save_creates_parents_and_returns_path(tmp_path: Path) -> None:
    written = atomic_save(_graph(), tmp_path / "sub" / "model.onnx")
    assert written == tmp_path / "sub" / "model.onnx"
    assert onnx.load(str(written)).graph.name == "fp16_probe"

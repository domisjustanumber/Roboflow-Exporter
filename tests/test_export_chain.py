"""The graph edits of the export chain, on small graphs."""
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from roboflow_exporter.export.chain import convert_fp16, free_the_batch


def constant(name: str, value: np.ndarray) -> onnx.NodeProto:
    return helper.make_node("Constant", [], [name], name=f"/{name}", value=numpy_helper.from_array(value, name))


def model(nodes: list, inputs: list, output: list) -> onnx.ModelProto:
    values = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in inputs]
    graph = helper.make_graph(nodes, "g", values, [helper.make_tensor_value_info("y", TensorProto.FLOAT, output)])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=9)


def reshape(batch: int) -> onnx.ModelProto:
    # The -1 of the upstream target holds 6. The batch is in the first dimension, times 2.
    nodes = [constant("shape", np.array([2 * batch, -1])), helper.make_node("Reshape", ["x", "shape"], ["r"], name="/r"), helper.make_node("Neg", ["r"], ["y"])]
    return model(nodes, [("x", [batch, 3, 4])], [2 * batch, 6])


def test_free_the_batch_makes_the_target_correct_for_each_batch() -> None:
    changed = reshape(3)
    free_the_batch(changed, reshape(2))
    target = numpy_helper.to_array(changed.graph.node[0].attribute[0].t)
    assert target.tolist() == [-1, 6]
    x = np.arange(60, dtype=np.float32).reshape(5, 3, 4)
    np.testing.assert_array_equal(ReferenceEvaluator(changed).run(None, {"x": x})[0], -x.reshape(10, 6))


def test_free_the_batch_refuses_two_batch_dimensions() -> None:
    def twice(batch: int) -> onnx.ModelProto:
        nodes = [constant("shape", np.array([batch, batch])), helper.make_node("Reshape", ["x", "shape"], ["y"], name="/r")]
        return model(nodes, [("x", [batch * batch])], [batch, batch])

    with pytest.raises(ValueError, match="more than one dimension"):
        free_the_batch(twice(3), twice(2))


def test_convert_fp16_keeps_grid_sample_and_the_io_in_float32() -> None:
    nodes = [
        helper.make_node("Cast", ["x"], ["same"], name="/noop", to=TensorProto.FLOAT),
        helper.make_node("Shape", ["x"], ["size"], name="/size"),
        helper.make_node("Cast", ["size"], ["scale"], name="/scale", to=TensorProto.FLOAT),
        helper.make_node("ReduceMax", ["scale"], ["most"], name="/most", keepdims=0),
        helper.make_node("Div", ["same", "most"], ["small"], name="/div"),
        helper.make_node("Neg", ["grid"], ["points"], name="/points"),
        helper.make_node("GridSample", ["small", "points"], ["sampled"], name="/grid", mode="linear", align_corners=0),
        helper.make_node("Neg", ["sampled"], ["y"], name="/last"),
    ]
    source = model(nodes, [("x", [1, 1, 4, 4]), ("grid", [1, 2, 2, 2])], [1, 1, 2, 2])
    feeds = {
        "x": np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4),
        "grid": np.array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5], np.float32).reshape(1, 2, 2, 2),
    }
    expected = ReferenceEvaluator(source).run(None, feeds)[0]
    converted = convert_fp16(source)
    assert "/noop" not in [node.name for node in converted.graph.node]
    assert not converted.graph.value_info
    types = {value.name: value.type.tensor_type.elem_type for value in onnx.shape_inference.infer_shapes(converted, strict_mode=True).graph.value_info}
    by_name = {node.name: node for node in converted.graph.node}
    assert types[by_name["/div"].output[0]] == TensorProto.FLOAT16
    assert types.get(by_name["/grid"].input[0]) == TensorProto.FLOAT
    assert {value.type.tensor_type.elem_type for value in [*converted.graph.input, *converted.graph.output]} == {TensorProto.FLOAT}
    np.testing.assert_allclose(ReferenceEvaluator(converted).run(None, feeds)[0], expected, atol=2e-3)

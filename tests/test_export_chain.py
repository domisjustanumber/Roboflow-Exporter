"""The export chain, on small graphs."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from roboflow_exporter.artifacts import sha256
from roboflow_exporter.export.chain import convert, convert_fp16, free_the_batch
from roboflow_exporter.export.published import BATCHES, export_size
from roboflow_exporter.families import ModelFacts, Size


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
    before = source.SerializeToString(deterministic=True)
    converted = convert_fp16(source)
    assert source.SerializeToString(deterministic=True) == before
    assert "/noop" not in [node.name for node in converted.graph.node]
    assert not converted.graph.value_info
    types = {value.name: value.type.tensor_type.elem_type for value in onnx.shape_inference.infer_shapes(converted, strict_mode=True).graph.value_info}
    by_name = {node.name: node for node in converted.graph.node}
    assert types[by_name["/div"].output[0]] == TensorProto.FLOAT16
    assert types.get(by_name["/grid"].input[0]) == TensorProto.FLOAT
    assert {value.type.tensor_type.elem_type for value in [*converted.graph.input, *converted.graph.output]} == {TensorProto.FLOAT}
    np.testing.assert_allclose(ReferenceEvaluator(converted).run(None, feeds)[0], expected, atol=2e-3)


def test_convert_fp16_keeps_the_type_of_a_cast_with_saturate() -> None:
    # `helper.make_node` writes `saturate` before `to`, and its value 1 is also the number of the type float32.
    nodes = [
        helper.make_node("Cast", ["x"], ["whole"], name="/int", to=TensorProto.INT64, saturate=1),
        helper.make_node("Cast", ["whole"], ["back"], name="/float", to=TensorProto.FLOAT, saturate=1),
        helper.make_node("Neg", ["back"], ["y"], name="/last"),
    ]
    source = model(nodes, [("x", [2])], [2])
    result = ReferenceEvaluator(convert_fp16(source)).run(None, {"x": np.float32([1.7, 2.2])})[0]
    np.testing.assert_array_equal(result, np.float32([-1, -2]))


FACTS = ModelFacts("Tiny", 4, 1, 2, 1, ["cat", None])
VALUES = SimpleNamespace(
    MODEL_ID="tiny", FOLDER="detectors/object_detectors/tiny", UPSTREAM={}, GRAPH_CHANGES=[], CLASSES=["cat", None],
    SIZES={"small": Size("Tiny", 4, "tiny.pth", "https://example.org/tiny.pth", hashlib.sha256(b"weights").hexdigest())},
    published_facts=lambda size: FACTS,
)


def adapter(exports: list, change: float = 0, facts: ModelFacts = FACTS) -> SimpleNamespace:
    """An upstream whose second run adds `change` to a constant of the graph."""

    def raw_export(_model: None, batch: int, _opset: int, folder: Path) -> Path:
        exports.append(batch)
        graph = reshape(batch)
        graph.graph.node.insert(0, constant("bias", np.float32(1 + change * (len(exports) > len(BATCHES)))))
        graph.graph.node[-1].CopyFrom(helper.make_node("Add", ["r", "bias"], ["y"], name="/add"))
        folder.mkdir()
        onnx.save(graph, folder / "model.onnx")
        return folder / "model.onnx"

    return SimpleNamespace(open_checkpoint=lambda path: (None, None), model_facts=lambda model, names: facts, raw_export=raw_export)


@pytest.fixture
def weights(tmp_path: Path) -> Path:
    folder = tmp_path / "weights"
    folder.mkdir()
    (folder / "tiny.pth").write_bytes(b"weights")
    return folder


@pytest.fixture(autouse=True)
def _versions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the export environment has torch."""
    monkeypatch.setattr("roboflow_exporter.export.published.version", lambda name: "0")


def test_convert_writes_the_batch_3_files(tmp_path: Path) -> None:
    exports: list[int] = []
    files = convert(adapter(exports), None, tmp_path, "mine", "nano")
    assert exports == [2, 3]
    assert [(key, path.name) for key, path in files.items()] == [((3, "fp32"), "mine-nano_b3_fp32.onnx"), ((3, "fp16"), "mine-nano_b3_fp16.onnx")]
    assert sorted(tmp_path.iterdir()) == sorted(files.values())


def test_a_published_file_is_the_file_of_the_convert_step(tmp_path: Path, weights: Path) -> None:
    export_size(VALUES, adapter([]), "small", weights, tmp_path)
    (tmp_path / "user").mkdir()
    for path in convert(adapter([]), None, tmp_path / "user", "tiny", "small").values():
        assert sha256(path) == sha256(tmp_path / VALUES.FOLDER / path.name)


def test_export_size_writes_each_file_with_its_lineage(tmp_path: Path, weights: Path) -> None:
    exports: list[int] = []
    root = tmp_path / "root"
    export_size(VALUES, adapter(exports), "small", weights, root)
    folder = root / VALUES.FOLDER
    records = json.loads((folder / "tiny-small.lineage.json").read_text(encoding="utf-8"))
    assert exports == [*BATCHES, *BATCHES]
    assert [(record["batch"], record["precision"]) for record in records] == [(batch, precision) for batch in BATCHES for precision in ("fp32", "fp16")]
    assert sorted(path.name for path in folder.iterdir()) == sorted([*(record["file"] for record in records), "tiny-small.lineage.json"])
    assert [path.name for path in root.iterdir()] == ["detectors"]


@pytest.mark.parametrize(("change", "checkpoint", "facts", "error"), [
    (1, b"weights", FACTS, "two exports of tiny-small_b1_fp32.onnx differ"),
    (0, b"other", FACTS, "does not have the recorded SHA-256"),
    (0, b"weights", FACTS._replace(side=8), "are not the published facts"),
])
def test_export_size_keeps_the_old_files_after_an_error(
    tmp_path: Path, weights: Path, change: float, checkpoint: bytes, facts: ModelFacts, error: str,
) -> None:
    (weights / "tiny.pth").write_bytes(checkpoint)
    folder = tmp_path / VALUES.FOLDER
    folder.mkdir(parents=True)
    (folder / "tiny-small_b1_fp32.onnx").write_bytes(b"old")
    with pytest.raises((RuntimeError, ValueError), match=error):
        export_size(VALUES, adapter([], change, facts=facts), "small", weights, tmp_path)
    assert [path.read_bytes() for path in folder.iterdir()] == [b"old"]

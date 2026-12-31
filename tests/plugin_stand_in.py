"""Start the plugin with a stand-in for the upstream library, which the main environment does not have. argv[1] has what the test gives."""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from roboflow_exporter.export import chain
from roboflow_exporter.families import ModelFacts
from roboflow_exporter.families.rfdetr import class_slots

GIVEN = json.loads(sys.argv[1])
SLOTS = 3


def open_checkpoint(_path: Path) -> tuple[Any, list[str] | None]:
    if "error" in GIVEN:
        raise {"ValueError": ValueError, "RuntimeError": RuntimeError}[GIVEN["error"][0]](GIVEN["error"][1])
    head = SimpleNamespace(bias=SimpleNamespace(shape=(SLOTS,)))
    return SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(class_embed=head))), GIVEN.get("recorded")


def model_facts(_model: Any, names: list[str | None]) -> ModelFacts:
    return ModelFacts("RFDETRNano", 512, 300, SLOTS, 100, class_slots(names, SLOTS))


def outputs(score: float = 0.9) -> dict[str, np.ndarray]:
    """One detection of the first class, and 299 weak rows with an other box each."""
    dets = np.linspace(0.1, 0.4, 1200, dtype=np.float32).reshape(300, 4)
    labels = np.full((300, SLOTS), -9, np.float32)
    labels[7, 1] = np.log(score / (1 - score))
    return {"dets": dets, "labels": labels}


def predict(_model: Any, _image: np.ndarray) -> dict[str, np.ndarray]:
    return {"input": np.zeros((3, 512, 512), np.float32), **outputs(GIVEN.get("score", 0.9))}


def convert(_upstream: Any, _model: Any, folder: Path, model_id: str, size: str) -> dict[tuple[int, str], Path]:
    files = {}
    for precision in ("fp32", "fp16"):
        arrays = {name: np.repeat(array[None], 3, 0) for name, array in outputs(0.1 if precision in GIVEN.get("bad", []) else GIVEN.get("score", 0.9)).items()}
        nodes = [helper.make_node("Constant", [], [name], value=numpy_helper.from_array(array)) for name, array in arrays.items()]
        ends = [helper.make_tensor_value_info(name, TensorProto.FLOAT, array.shape) for name, array in arrays.items()]
        graph = helper.make_graph(nodes, precision, [helper.make_tensor_value_info("input", TensorProto.FLOAT, [3, 3, 512, 512])], ends)
        files[3, precision] = folder / f"{model_id}-{size}_b3_{precision}.onnx"
        onnx.save(helper.make_model(graph, ir_version=10, opset_imports=[helper.make_opsetid("", 20)]), files[3, precision])
    return files


if __name__ == "__main__":
    upstream = ModuleType("roboflow_exporter.families.rfdetr.upstream")
    upstream.open_checkpoint, upstream.model_facts, upstream.record_classes = open_checkpoint, model_facts, lambda *_: None
    upstream.predict = predict
    sys.modules[upstream.__name__] = upstream
    sys.modules["roboflow_exporter.families.rfdetr"].upstream = upstream
    chain.convert = convert

    from roboflow_exporter.plugin import __main__ as plugin

    plugin.weights_from_the_account = lambda _host: (Path("weights.pt"), "Mice of the lab", ["cat", "mouse"])
    plugin.main()

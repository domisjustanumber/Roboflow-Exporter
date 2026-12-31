"""Start the plugin with a stand-in for the upstream library, which the main environment does not have. argv[1] has what the test gives."""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import onnx
from onnx import TensorProto, helper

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


def convert(_upstream: Any, _model: Any, folder: Path, model_id: str, size: str) -> dict[tuple[int, str], Path]:
    files = {}
    for precision in ("fp32", "fp16"):
        outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [3, 300, count]) for name, count in (("dets", 4), ("labels", SLOTS))]
        graph = helper.make_graph([], precision, [helper.make_tensor_value_info("input", TensorProto.FLOAT, [3, 3, 512, 512])], outputs)
        files[3, precision] = folder / f"{model_id}-{size}_b3_{precision}.onnx"
        onnx.save(helper.make_model(graph), files[3, precision])
    return files


if __name__ == "__main__":
    upstream = ModuleType("roboflow_exporter.families.rfdetr.upstream")
    upstream.open_checkpoint, upstream.model_facts, upstream.record_classes = open_checkpoint, model_facts, lambda *_: None
    sys.modules[upstream.__name__] = upstream
    sys.modules["roboflow_exporter.families.rfdetr"].upstream = upstream
    chain.convert = convert

    from roboflow_exporter.plugin import __main__ as plugin

    plugin.weights_from_the_account = lambda _host: (Path("weights.pt"), "Mice of the lab", ["cat", "mouse"])
    plugin.main()

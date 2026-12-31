"""Measure how much the converted files differ from upstream, with the comparison of the plugin, and the largest value in the fp32 graph.

In the export environment. Each model is a checkpoint and the folder of its batch 3 files:

    uv run --project export_env python decisions/scripts/R71A_difference.py <weights>=<folder>/<id>-<size> ... --pictures <file> ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).parents[2]))
from roboflow_exporter.families.rfdetr.upstream import open_checkpoint, predict  # noqa: E402
from roboflow_exporter.plugin import compare  # noqa: E402


def largest_inner_value(path, tensors):
    """Give each float tensor of the graph a ReduceMax of its absolute value, and return the largest."""
    model = onnx.shape_inference.infer_shapes(onnx.load(path))
    names = [value.name for value in model.graph.value_info if value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT]
    for number, name in enumerate(names):
        model.graph.node.append(onnx.helper.make_node("Abs", [name], [f"abs{number}"]))
        model.graph.node.append(onnx.helper.make_node("ReduceMax", [f"abs{number}"], [f"max{number}"], keepdims=0))
        model.graph.output.append(onnx.helper.make_tensor_value_info(f"max{number}", onnx.TensorProto.FLOAT, []))
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    values = np.array(session.run([f"max{number}" for number in range(len(names))], {"input": tensors}))
    return len(names), values.max(), names[values.argmax()]


parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("models", nargs="+")
parser.add_argument("--pictures", nargs="*", type=Path, default=[])
args = parser.parse_args()
for given in args.models:
    weights, files = given.split("=")
    model, _ = open_checkpoint(Path(weights))
    for picture in [None, *args.pictures]:
        wanted = [predict(model, image) for image in compare.views(picture)]
        tensors = np.stack([one["input"] for one in wanted])
        expected = [compare.result(one["dets"], one["labels"]) for one in wanted]
        line = [Path(files).name, picture.stem[:8] if picture else "sample", f"best {max(one[1].max() for one in expected):.2f}"]
        for precision in ("fp32", "fp16"):
            found = compare.run(Path(f"{files}_b3_{precision}.onnx"), tensors)
            line.append(precision)
            for compare.MIN_SCORE in (0.5, 0.3):
                pairs = [one for pair in zip(expected, found, strict=True) for one in compare.of_each_detection(*pair, tensors.shape[-1])]
                line.append(f"{len(pairs)} from {compare.MIN_SCORE}: " + "{:.1e} px {:.1e}".format(*(compare.difference(expected, found, tensors.shape[-1]) or (0, 0))))
        if picture is None:
            line.append("largest of {} inner tensors: {:.0f} in {}".format(*largest_inner_value(f"{files}_b3_fp32.onnx", tensors)))
        print(*line, sep=" | ", flush=True)

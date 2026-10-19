"""Dependency gate: prove fp16 conversion works on the pinned dependencies.

Exercises the real ``rfdetr_precision`` entry point against small synthetic graphs, so it needs no
pretrained weights and no COCO data. Run with
``$env:PYTHONPATH='.'; uv run python scripts/phase0_gate.py``.

Checks:
* ``export_fp16`` produces a checker-valid graph with float32 I/O that runs under ONNX Runtime.
* a graph whose output is *also* consumed downstream (the ``onnxconverter_common`` rewiring bug)
  converts without raising -- this is what ``_repair_output_consumers`` exists for.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from rfdetr_precision import export_fp16

BATCH, CHANNELS, HEIGHT, WIDTH = 1, 3, 32, 32
QUERIES, SLOTS = 8, 91


def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _backbone(nodes: list[onnx.NodeProto], tag: str) -> str:
    """Conv -> Relu -> GAP -> Flatten, returning the flattened feature tensor name."""
    nodes.extend(
        [
            helper.make_node("Conv", ["input", "conv_w"], [f"{tag}_conv"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", [f"{tag}_conv"], [f"{tag}_relu"]),
            helper.make_node("GlobalAveragePool", [f"{tag}_relu"], [f"{tag}_pooled"]),
            helper.make_node("Flatten", [f"{tag}_pooled"], [f"{tag}_flat"], axis=1),
        ]
    )
    return f"{tag}_flat"


def _value_info(name: str, dtype: int, dims: list[int | str]) -> onnx.ValueInfoProto:
    value_info = helper.make_tensor_value_info(name, dtype, None)
    shape = value_info.type.tensor_type.shape
    for dim in dims:
        entry = shape.dim.add()
        if isinstance(dim, str):
            entry.dim_param = dim
        else:
            entry.dim_value = dim
    return value_info


def build_graph(*, intermediate_output: bool = False, cast_mismatch: bool = False) -> onnx.ModelProto:
    """Two-terminal-output graph shaped like an RF-DETR head.

    With ``intermediate_output=True`` the class-logit tensor is declared as a graph output *and*
    consumed by the sigmoid, which is the shape that trips the converter's rewiring bug. With
    ``cast_mismatch=True`` a ``Cast`` targets float32 while its ``value_info`` declares float16.
    """
    nodes: list[onnx.NodeProto] = []
    flat = _backbone(nodes, "bb")
    nodes.append(helper.make_node("MatMul", [flat, "cls_w"], ["logits"]))
    extra_outputs: list[onnx.ValueInfoProto] = []

    if cast_mismatch:
        nodes.append(helper.make_node("Cast", ["logits"], ["label_logits"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Sigmoid", ["label_logits"], ["labels"]))
        extra_outputs.append(_value_info("label_logits", TensorProto.FLOAT16, [BATCH, SLOTS]))
    elif intermediate_output:
        nodes.append(helper.make_node("Sigmoid", ["logits"], ["labels"]))
        extra_outputs.append(_value_info("logits", TensorProto.FLOAT, [BATCH, SLOTS]))
    else:
        nodes.append(helper.make_node("Mul", ["logits", "half"], ["scaled"]))
        nodes.append(helper.make_node("Sigmoid", ["scaled"], ["labels"]))

    nodes.append(helper.make_node("MatMul", [flat, "box_w"], ["boxes"]))
    nodes.append(helper.make_node("Reshape", ["boxes", "box_shape"], ["dets"]))

    rng = np.random.default_rng(0)
    initializers = [
        numpy_helper.from_array((rng.standard_normal((8, CHANNELS, 3, 3)) * 0.1).astype(np.float32), "conv_w"),
        numpy_helper.from_array((rng.standard_normal((8, SLOTS)) * 0.1).astype(np.float32), "cls_w"),
        numpy_helper.from_array((rng.standard_normal((8, QUERIES * 4)) * 0.1).astype(np.float32), "box_w"),
        numpy_helper.from_array(np.array([BATCH, QUERIES, 4], dtype=np.int64), "box_shape"),
        numpy_helper.from_array(np.array([0.5], dtype=np.float32), "half"),
    ]
    outputs = [
        _value_info("dets", TensorProto.FLOAT, [BATCH, QUERIES, 4]),
        _value_info("labels", TensorProto.FLOAT, [BATCH, SLOTS]),
        *extra_outputs,
    ]

    graph = helper.make_graph(
        nodes,
        "dependency_gate",
        [_value_info("input", TensorProto.FLOAT, [BATCH, CHANNELS, HEIGHT, WIDTH])],
        outputs,
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def main() -> None:
    work = Path(tempfile.mkdtemp(prefix="dependency_gate_"))
    sample = np.random.default_rng(7).uniform(0, 255, (BATCH, CHANNELS, HEIGHT, WIDTH)).astype(np.float32)

    cases = (
        ("terminal outputs", {"intermediate_output": False, "cast_mismatch": False}),
        ("mid-graph output", {"intermediate_output": True, "cast_mismatch": False}),
    )
    for label, kwargs in cases:
        raw = work / f"gate_{label.replace(' ', '_')}_fp32.onnx"
        onnx.save(build_graph(**kwargs), raw)
        fp16_path = export_fp16(raw, work / f"{raw.stem}_fp16.onnx")

        session = _session(fp16_path)
        assert session.get_inputs()[0].type == "tensor(float)", session.get_inputs()[0].type
        assert {out.type for out in session.get_outputs()} == {"tensor(float)"}, [
            (out.name, out.type) for out in session.get_outputs()
        ]
        base = _session(raw).run(None, {"input": sample})
        converted = session.run(None, {"input": sample})
        assert all(np.isfinite(array).all() for array in converted), f"{label}: fp16 output not finite"
        deltas = [float(np.max(np.abs(a - b))) for a, b in zip(base, converted, strict=True)]
        print(f"fp16  OK  {label:<17} I/O float32, max|delta| = {max(deltas):.3e}")

    print(f"\ndependency gate PASSED (artifacts in {work})")


if __name__ == "__main__":
    main()

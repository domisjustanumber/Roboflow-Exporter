"""Precision conversion for exported fp32 ONNX graphs.

One operation: ``export_fp16``, a weight/activation-only float16 conversion via
``convert_float_to_float16(keep_io_types=True)`` that keeps the artifact's boundary **float32**, so
the input contract and the decode path are precision-invariant.

The conversion needs three graph repairs before the result is valid:

* ``_repair_output_consumers`` -- the converter names the retained-float32 graph output as the
  replacement for the fp16 consumer, so any node that reads a graph output *and* continues the graph
  ends up with mixed dtypes. Rewire those consumers back onto the fp16 alias.
* ``_align_cast_output_types`` -- retarget ``Cast`` nodes whose target attribute disagrees with the
  declared output dtype.
* ``_sort_graph_nodes`` -- the repairs can leave nodes in non-topological order.

``onnx.checker.check_model(full_check=True)`` is the authoritative gate: shape inference recomputes
every node's dtype and fails loudly if a repair was missed.

INT8 was implemented and then removed. Static QDQ quantization of this transformer detector cost
~0.10 AP (ΔAP50 only −0.044) *and* ~25% more inference time on CPU, and neither alternative
activation types, Percentile calibration, nor excluding head-op output quantization recovered any of
it. See the README section "Why int8 was dropped" for the measurements.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Iterable
from pathlib import Path

import onnx
from onnx import TensorProto

try:  # pragma: no cover - import failure is reported at call time instead
    from onnxconverter_common.float16 import convert_float_to_float16 as _convert_float_to_float16
except ImportError:  # pragma: no cover
    _convert_float_to_float16 = None  # type: ignore[assignment]

_CLAMP_WARNING = re.compile(r"the float32 number .* will be truncated to", re.IGNORECASE)


# --------------------------------------------------------------------------- helpers


def atomic_save(model: onnx.ModelProto, out_path: Path) -> Path:
    """Write ``model`` to ``out_path`` via a sibling temp file so a crash cannot truncate it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    onnx.save(model, str(tmp_path))
    os.replace(tmp_path, out_path)
    return out_path


def _iter_graphs(model: onnx.ModelProto) -> Iterable[onnx.GraphProto]:
    """Yield the top-level graph plus every subgraph attached to a node attribute."""

    def walk(graph: onnx.GraphProto) -> Iterable[onnx.GraphProto]:
        yield graph
        for node in graph.node:
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    yield from walk(attribute.g)
                for sub in attribute.graphs:
                    yield from walk(sub)

    yield from walk(model.graph)


def _declared_elem_types(graph: onnx.GraphProto) -> dict[str, int]:
    types: dict[str, int] = {}
    for value_info in (*graph.input, *graph.value_info, *graph.output):
        if value_info.type.HasField("tensor_type"):
            types[value_info.name] = value_info.type.tensor_type.elem_type
    return types


def _repair_output_consumers(graph: onnx.GraphProto) -> int:
    """Rewire downstream consumers of a retained-float32 output onto its fp16 alias.

    ``convert_float_to_float16(keep_io_types=True)`` renames the producer's output to an internal
    fp16 name and inserts ``Cast(fp16_alias) -> <graph output name>``. If that graph output is
    *also* consumed by a later node, the converter leaves the consumer reading the float32 cast
    result while still declaring its own output as float16, which fails shape inference. Point such
    consumers at the fp16 alias instead; the ``Cast`` nodes themselves are left alone.
    """
    output_names = {value_info.name for value_info in graph.output}
    fp16_alias: dict[str, str] = {}
    for node in graph.node:
        if node.op_type == "Cast" and len(node.input) == 1 and len(node.output) == 1:
            source, target = node.input[0], node.output[0]
            if target in output_names:
                fp16_alias[target] = source
    if not fp16_alias:
        return 0

    repaired = 0
    for node in graph.node:
        if node.op_type == "Cast":
            continue
        for index, name in enumerate(node.input):
            alias = fp16_alias.get(name)
            if alias is not None and alias != name:
                node.input[index] = alias
                repaired += 1
    return repaired


def _align_cast_output_types(graph: onnx.GraphProto) -> int:
    """Retarget ``Cast`` nodes that claim float32 while their declared output is float16."""
    declared = _declared_elem_types(graph)
    realigned = 0
    for node in graph.node:
        if node.op_type != "Cast":
            continue
        to_attribute = next((a for a in node.attribute if a.name == "to"), None)
        if to_attribute is None or to_attribute.i != TensorProto.FLOAT:
            continue
        output_types = {declared[name] for name in node.output if name in declared}
        if output_types == {TensorProto.FLOAT16}:
            to_attribute.i = TensorProto.FLOAT16
            realigned += 1
    return realigned


def _sort_graph_nodes(graph: onnx.GraphProto) -> None:
    """Kahn topological sort; the graph repairs above can disturb node order."""
    available = {initializer.name for initializer in graph.initializer}
    available.update(value_info.name for value_info in graph.input)

    pending = list(graph.node)
    ordered: list[onnx.NodeProto] = []
    while pending:
        ready = [node for node in pending if all(not name or name in available for name in node.input)]
        if not ready:
            ordered.extend(pending)  # cycle or free-standing nodes; keep original order
            break
        for node in ready:
            ordered.append(node)
            available.update(node.output)
        ready_ids = {id(node) for node in ready}
        pending = [node for node in pending if id(node) not in ready_ids]

    del graph.node[:]
    graph.node.extend(ordered)


def _convert_without_clamp_noise(model: onnx.ModelProto) -> onnx.ModelProto:
    """Run the converter while collapsing its per-constant truncation warnings."""
    if _convert_float_to_float16 is None:  # pragma: no cover
        raise RuntimeError("onnxconverter-common is required for fp16 export; run `uv sync`")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        converted = _convert_float_to_float16(model, keep_io_types=True)

    for entry in caught:
        if _CLAMP_WARNING.search(str(entry.message)):
            continue
        warnings.warn_explicit(
            str(entry.message),
            entry.category,
            entry.filename,
            entry.lineno,
        )
    return converted


def _assert_float32_io(model: onnx.ModelProto) -> None:
    """fp16 artifacts must keep a float32 boundary so the input contract is precision-invariant."""
    for role, value_infos in (("input", model.graph.input), ("output", model.graph.output)):
        for value_info in value_infos:
            elem_type = value_info.type.tensor_type.elem_type
            if elem_type != TensorProto.FLOAT:
                raise RuntimeError(
                    f"fp16 conversion changed graph {role} {value_info.name!r} to "
                    f"{TensorProto.DataType.Name(elem_type)}; expected FLOAT"
                )


# --------------------------------------------------------------------------- fp16


def convert_fp16_model(model: onnx.ModelProto) -> onnx.ModelProto:
    """Return a float16 copy of ``model`` with float32 I/O and a checker-valid graph."""
    converted = _convert_without_clamp_noise(model)
    for graph in _iter_graphs(converted):
        _repair_output_consumers(graph)
        _align_cast_output_types(graph)
        _sort_graph_nodes(graph)

    onnx.checker.check_model(converted, full_check=True)
    _assert_float32_io(converted)
    return converted


def export_fp16(fp32_path: str | Path, out_path: str | Path) -> Path:
    """Convert ``fp32_path`` to a float16 artifact at ``out_path`` and return the written path."""
    model = onnx.load(str(fp32_path))
    return atomic_save(convert_fp16_model(model), Path(out_path))

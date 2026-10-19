"""ONNX graph contract inspection without runtime dependencies."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import onnx
from onnx import TensorProto
import numpy as np


def load_model(path: str | Path) -> onnx.ModelProto:
    """Load an ONNX model."""
    return onnx.load(os.fspath(path))


def tensor_inputs(graph: onnx.GraphProto) -> list[onnx.ValueInfoProto]:
    """Return graph inputs that are not initializers (the real runtime inputs)."""
    initializer_names = {initializer.name for initializer in graph.initializer}
    return [value_info for value_info in graph.input if value_info.name not in initializer_names]


def dims(value_info: onnx.ValueInfoProto) -> list[int | str]:
    """Return a value info's dimensions, using symbolic names for dynamic axes."""
    return [dim.dim_param or dim.dim_value for dim in value_info.type.tensor_type.shape.dim]


def dtype_name(value_info: onnx.ValueInfoProto) -> str:
    """Return a canonical dtype name such as ``float32``."""
    elem_type = value_info.type.tensor_type.elem_type
    try:
        return np.dtype(onnx.helper.tensor_dtype_to_np_dtype(elem_type)).name
    except (KeyError, TypeError, ValueError):
        try:
            return TensorProto.DataType.Name(elem_type).lower()
        except ValueError:
            return str(elem_type)


def _single_input(model: onnx.ModelProto, source: str | Path) -> onnx.ValueInfoProto:
    inputs = tensor_inputs(model.graph)
    if len(inputs) != 1:
        raise RuntimeError(f"expected exactly 1 graph input in {source}, found {len(inputs)}")
    return inputs[0]


def graph_batch_size(path: str | Path) -> int:
    """Return the static batch size of a single-input graph.

    Raises:
        RuntimeError: When there is not exactly one input or the leading dimension is symbolic.
    """
    model = load_model(path)
    input_info = _single_input(model, path)
    shape = dims(input_info)
    if not shape:
        raise RuntimeError(f"graph input in {path} has no shape")
    batch = shape[0]
    if not isinstance(batch, int):
        raise RuntimeError(f"graph input in {path} has a non-static batch dimension {batch!r}")
    return batch


def graph_input_size(path: str | Path) -> tuple[int, int]:
    """Return ``(height, width)`` from a rank-4 NCHW input."""
    model = load_model(path)
    shape = dims(_single_input(model, path))
    if len(shape) != 4:
        raise RuntimeError(f"expected a rank-4 NCHW input in {path}, got {shape!r}")
    height, width = shape[2], shape[3]
    if not isinstance(height, int) or not isinstance(width, int):
        raise RuntimeError(f"graph input in {path} has a dynamic spatial shape {shape!r}")
    return height, width


def assert_fixed_batch_model(
    model: onnx.ModelProto,
    batch: int,
    *,
    source: str | Path = "<model>",
) -> None:
    """Assert every graph input and output carries the static leading dimension *batch*."""
    offenders: list[str] = []
    for role, value_infos in (("input", tensor_inputs(model.graph)), ("output", model.graph.output)):
        for value_info in value_infos:
            shape = dims(value_info)
            actual = shape[0] if shape else None
            if actual != batch:
                offenders.append(f"{role} {value_info.name!r} batch dim is {actual!r}")
    if offenders:
        raise RuntimeError(f"{source} is not a static batch-{batch} graph: " + "; ".join(offenders))


def assert_fixed_batch(path: str | Path, batch: int) -> None:
    """Assert the on-disk graph has a static batch on every input and output."""
    assert_fixed_batch_model(load_model(path), batch, source=path)


def read_metadata(path: str | Path) -> dict[str, str]:
    """Return custom metadata properties from a model."""
    return {prop.key: prop.value for prop in load_model(path).metadata_props}


def read_metadata_model(model: onnx.ModelProto) -> dict[str, str]:
    """Return custom metadata properties from an in-memory model."""
    return {prop.key: prop.value for prop in model.metadata_props}


def probe_initializer(path: str | Path, name: str) -> bool:
    """Return whether the graph declares an initializer with *name*."""
    model = load_model(path)
    return any(initializer.name == name for initializer in model.graph.initializer)


def input_signature(path: str | Path) -> dict[str, Any]:
    """Describe the single runtime input for report metadata."""
    model = load_model(path)
    input_info = _single_input(model, path)
    shape = dims(input_info)
    batch = shape[0] if shape and isinstance(shape[0], int) else None
    return {
        "batch_size": batch,
        "shapes": [shape],
        "dtype": dtype_name(input_info),
        "layout": "NCHW" if len(shape) == 4 else "unknown",
        "metadata": read_metadata_model(model),
    }


def output_names(path: str | Path) -> list[str]:
    """Return graph output names in order."""
    return [value_info.name for value_info in load_model(path).graph.output]


def describe_model(path: str | Path) -> dict[str, Any]:
    """Return a compact, JSON-safe description of the graph boundary."""
    model = load_model(path)
    inputs = tensor_inputs(model.graph)
    outputs = list(model.graph.output)
    signature = input_signature(path)
    return {
        "inputs": [
            {"name": value_info.name, "dtype": dtype_name(value_info), "shape": dims(value_info)}
            for value_info in inputs
        ],
        "outputs": [
            {"name": value_info.name, "dtype": dtype_name(value_info), "shape": dims(value_info)}
            for value_info in outputs
        ],
        "input_signature": signature,
        "batch_size": graph_batch_size(path),
        "input_size_hw": graph_input_size(path),
        "metadata": signature["metadata"],
        "opset_imports": [
            {"domain": entry.domain, "version": entry.version} for entry in model.opset_import
        ],
    }


def match_output_roles(
    names: Sequence[str],
    hints: Iterable[str],
) -> dict[str, str]:
    """Match each hint to the unique output name containing it (case-insensitive).

    Raises:
        ValueError: When a hint is ambiguous or missing.
    """
    roles: dict[str, str] = {}
    lowered = {name: name.lower() for name in names}
    for hint in hints:
        matches = [name for name in names if hint.lower() in lowered[name]]
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one output matching {hint!r}, found {matches!r} in {list(names)!r}"
            )
        roles[hint] = matches[0]
    return roles


__all__ = [
    "assert_fixed_batch",
    "assert_fixed_batch_model",
    "describe_model",
    "dims",
    "dtype_name",
    "graph_batch_size",
    "graph_input_size",
    "input_signature",
    "load_model",
    "match_output_roles",
    "output_names",
    "probe_initializer",
    "read_metadata",
    "read_metadata_model",
    "tensor_inputs",
]

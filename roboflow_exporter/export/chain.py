"""The export chain: the raw export, the fp16 file, the hashes and the lineage record of each file.

Run it in the export environment, from the root of the repository:

    uv run --project export_env python -m roboflow_exporter.export.chain rfdetr --sizes nano,small

It exports each file two times and stops when the two files differ. The export root gets the files of a size
only after this check.
"""
from __future__ import annotations

import argparse
import importlib
import json
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import numpy_helper
from onnxconverter_common.float16 import (
    DEFAULT_OP_BLOCK_LIST,
    convert_float_to_float16,
)

from roboflow_exporter.artifacts import PRECISIONS, lineage_name, onnx_name, sha256

FLOAT = onnx.TensorProto.FLOAT
FLOAT32_OPS = ("GridSample",)
"""The CUDA EP has no float16 kernel of these operators. In float16, the node runs on the CPU (ADR-957B)."""
BATCHES = (1, 2, 3, 6)
OPSET = 20
"""The newest opset that the TorchScript exporter of torch 2.14 supports. `rfdetr` uses that exporter."""


def constant_tensors(model: onnx.ModelProto) -> dict[str, onnx.TensorProto]:
    return {node.output[0]: node.attribute[0].t for node in model.graph.node if node.op_type == "Constant"}


def free_the_batch(model: onnx.ModelProto, other: onnx.ModelProto) -> None:
    """Write -1 at the batch dimension of each constant Reshape target. The values do not change.

    `other` is the same export at an other batch. A dimension that differs between the two holds the batch.
    A Reshape finds the size of one -1 dimension from its input, so the target is correct for each batch.
    """
    nodes, twins = model.graph.node, other.graph.node
    if [node.op_type for node in nodes] != [node.op_type for node in twins]:
        raise ValueError("the graphs of the two batches differ")
    targets, twin_targets = constant_tensors(model), constant_tensors(other)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in onnx.shape_inference.infer_shapes(model, data_prop=True).graph.value_info
    }
    uses = Counter(name for node in nodes for name in node.input)
    for node, twin in zip(nodes, twins, strict=True):
        if node.op_type != "Reshape" or node.input[1] not in targets:
            continue
        tensor = targets[node.input[1]]
        batch_dims = np.flatnonzero(numpy_helper.to_array(tensor) != numpy_helper.to_array(twin_targets[twin.input[1]]))
        if not batch_dims.size:
            continue
        if batch_dims.size > 1 or uses[node.input[1]] > 1:
            raise ValueError(f"{node.name}: the batch is in more than one dimension, or an other node uses the target")
        # The inferred shape gives the size of a dimension that was -1 before.
        fixed = np.array(shapes[node.output[0]], dtype=np.int64)
        fixed[batch_dims[0]] = -1
        if (np.delete(fixed, batch_dims[0]) <= 0).any():
            raise ValueError(f"{node.name}: the shape {fixed.tolist()} is not complete")
        tensor.CopyFrom(numpy_helper.from_array(fixed, name=tensor.name))


def keep_only_the_cast_type(model: onnx.ModelProto) -> None:
    """Remove `saturate` of each Cast. It has a meaning only for a float8 type.

    The fp16 converter reads the first attribute of a Cast as `to`. `saturate` can be the first attribute.
    """
    for node in model.graph.node:
        if node.op_type == "Cast" and len(node.attribute) > 1:
            (to,) = (attribute for attribute in node.attribute if attribute.name == "to")
            node.CopyFrom(onnx.helper.make_node("Cast", node.input, node.output, name=node.name, to=to.i))


def drop_noop_casts(model: onnx.ModelProto) -> None:
    """Remove each Cast from float32 to float32. The values do not change."""
    graph = onnx.shape_inference.infer_shapes(model).graph
    types = {value.name: value.type.tensor_type.elem_type for value in [*graph.input, *graph.value_info]}
    outputs = {value.name for value in model.graph.output}
    renamed: dict[str, str] = {}
    for node in list(model.graph.node):
        node.input[:] = [renamed.get(name, name) for name in node.input]
        if node.op_type == "Cast" and node.attribute[0].i == FLOAT == types.get(node.input[0]) and node.output[0] not in outputs:
            renamed[node.output[0]] = node.input[0]
            model.graph.node.remove(node)


def convert_fp16(source: onnx.ModelProto) -> onnx.ModelProto:
    """Return the fp16 form of a float32 model, with float32 inputs and outputs. `source` does not change.

    The converter does not change a Cast that is already in the graph. So the float32 casts that do nothing
    go first, and each other Cast to float32 becomes a Cast to float16. `value_info` goes, because its
    shapes hold the batch size and stop a batch conversion.
    """
    model = onnx.ModelProto()
    model.CopyFrom(source)
    keep_only_the_cast_type(model)
    drop_noop_casts(model)
    casts = {node.name for node in model.graph.node if node.op_type == "Cast" and node.attribute[0].i == FLOAT}
    model = convert_float_to_float16(model, keep_io_types=True, op_block_list=[*DEFAULT_OP_BLOCK_LIST, *FLOAT32_OPS])
    for node in model.graph.node:
        if node.name in casts:
            node.attribute[0].i = onnx.TensorProto.FLOAT16
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    return model


def export_files(values: Any, upstream: Any, model: Any, size: str, folder: Path) -> None:
    """Write the file of each batch and precision of one size in a new folder."""
    raw = {batch: upstream.raw_export(model, batch, OPSET, folder / f"raw-b{batch}") for batch in BATCHES}
    for batch in BATCHES:
        graph = onnx.load(raw[batch])
        free_the_batch(graph, onnx.load(raw[2 if batch != 2 else 3]))
        onnx.checker.check_model(graph, full_check=True)
        onnx.save(graph, folder / onnx_name(values.MODEL_ID, size, batch, "fp32"))
        onnx.save(convert_fp16(graph), folder / onnx_name(values.MODEL_ID, size, batch, "fp16"))


def lineage_record(values: Any, size: str, batch: int, precision: str, path: Path) -> dict[str, Any]:
    graph, facts = onnx.load(path, load_external_data=False), values.SIZES[size]
    return {
        "file": path.name, "family": values.MODEL_ID, "size": size, "precision": precision, "batch": batch,
        "upstream": values.UPSTREAM,
        "checkpoint": {"url": facts.url, "sha256": facts.sha256},
        "export": {"tool": f"torch {version('torch')}", "opset": graph.opset_import[0].version, "ir_version": graph.ir_version},
        "graph_changes": values.GRAPH_CHANGES,
        "fp16": {
            "tool": f"onnxconverter-common {version('onnxconverter-common')}",
            "settings": {"keep_io_types": True, "op_block_list": f"default and {', '.join(FLOAT32_OPS)}"},
            "steps": "drop_noop_casts, casts to float16, value_info removed",
        } if precision == "fp16" else None,
        "sha256": sha256(path), "bytes": path.stat().st_size, "published": None,
    }


def export_size(values: Any, upstream: Any, size: str, weights: Path, root: Path) -> None:
    """Export one size two times. When the two runs agree, put its files and its lineage file in the export root."""
    folder = root / values.FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    model = upstream.load(size, weights)
    # In the export root, so that each move is a rename on one disk.
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        first, second = Path(temporary) / "first", Path(temporary) / "second"
        for run in (first, second):
            run.mkdir()
            export_files(values, upstream, model, size, run)
        records = []
        for batch in BATCHES:
            for precision in PRECISIONS:
                record = lineage_record(values, size, batch, precision, first / onnx_name(values.MODEL_ID, size, batch, precision))
                if record["sha256"] != sha256(second / record["file"]):
                    raise RuntimeError(f"two exports of {record['file']} differ")
                records.append(record)
        for record in records:
            (first / record["file"]).replace(folder / record["file"])
            print(record["file"], record["sha256"][:12], record["bytes"], flush=True)
    # One lineage file for each size, so that two sizes can export at the same time.
    (folder / lineage_name(values.MODEL_ID, size)).write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("--sizes", help="comma list; default: each size of the family")
    parser.add_argument("--weights", type=Path, default=Path("model_cache"))
    parser.add_argument("--root", type=Path, default=Path("exports"))
    args = parser.parse_args()
    values = importlib.import_module(f"roboflow_exporter.families.{args.family}")
    upstream = importlib.import_module(f"roboflow_exporter.families.{args.family}.upstream")
    for size in args.sizes.split(",") if args.sizes else values.SIZES:
        export_size(values, upstream, size, args.weights, args.root)


if __name__ == "__main__":
    main()

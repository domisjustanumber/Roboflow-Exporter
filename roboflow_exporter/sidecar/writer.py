"""Write the sidecar and the class list of a family from its ONNX files.

    uv run python -m roboflow_exporter.sidecar.writer rfdetr
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import tomllib
from pathlib import Path
from typing import Any

import onnx

from roboflow_exporter.artifacts import PRECISIONS, lineage_name, onnx_name, sha256
from roboflow_exporter.sidecar.yaml_file import Quoted, dump

SCHEMA_VERSION = "2.0.0-alpha.2"
SOURCE = "roboflow-exporter"
PROJECT = Path(__file__).parents[2] / "pyproject.toml"


def project_version() -> str:
    return tomllib.loads(PROJECT.read_text(encoding="utf-8"))["project"]["version"]


def output_shapes(path: Path, facts: dict[str, Any], precision: str, side: int) -> list[list[int]]:
    """Return the output shapes of a file. Its graph must agree with the sidecar facts of the family."""
    graph = onnx.load(path, load_external_data=False).graph

    def read(value: Any) -> tuple[str, str, list[int]]:
        kind = value.type.tensor_type
        return value.name, onnx.helper.tensor_dtype_to_np_dtype(kind.elem_type).name, [dim.dim_value for dim in kind.shape.dim]

    batch, spec = facts["batching"]["batch"], facts["input"]
    if [read(value) for value in graph.input] != [(spec["name"], spec["dtype"][precision], [batch, 3, side, side])]:
        raise ValueError(f"{path.name}: the input does not agree with the sidecar")
    outputs = [read(value) for value in graph.output]
    if [(name, dtype) for name, dtype, _ in outputs] != [(spec["name"], spec["dtype"][precision]) for spec in facts["outputs"]]:
        raise ValueError(f"{path.name}: the outputs do not agree with the sidecar")
    return [shape for _, _, shape in outputs]


def size_entry(side: int, artifacts: dict[str, Any], shapes: list[list[int]]) -> dict[str, Any]:
    return {
        "input": {"shape": [-1, 3, side, side], "resize": {"target_size": [side, side]}},
        "onnx": {"precision_artifacts": artifacts, "output_shapes": shapes},
    }


def size_block(values: Any, size: str, folder: Path) -> dict[str, Any]:
    """Return the block of one size. Each file must be the file of its lineage record."""
    side, batch = values.SIZES[size].side, values.SIDECAR["batching"]["batch"]
    records = json.loads((folder / lineage_name(values.MODEL_ID, size)).read_text(encoding="utf-8"))
    lineage = {record["file"]: record["sha256"] for record in records}
    artifacts, shapes = {}, []
    for precision in PRECISIONS:
        name = onnx_name(values.MODEL_ID, size, batch, precision)
        shapes.append(output_shapes(folder / name, values.SIDECAR, precision, side))
        if lineage[name] != sha256(folder / name):
            raise ValueError(f"{name} is not the file of its lineage record")
        artifacts[precision] = {"filename": name, "sha256": Quoted(lineage[name])}
    if shapes[0] != shapes[1]:
        raise ValueError(f"{size}: the output shapes of the precisions differ")
    return size_entry(side, artifacts, shapes[0])


def write_sidecar(family: str, root: Path) -> Path:
    """Write `<model_id>.yaml` and the class list of the family in the export root. Return the sidecar path."""
    values = importlib.import_module(f"roboflow_exporter.families.{family}")
    folder, class_file = root / values.FOLDER, root / values.CLASS_FILE
    sizes = {size: size_block(values, size, folder) for size in values.SIZES}  # each check comes before the first write
    dump(values.CLASSES, class_file)
    facts = {key: value for key, value in values.SIDECAR.items() if key != "decode"}
    path = folder / f"{values.MODEL_ID}.yaml"
    dump({
        "schema_version": Quoted(SCHEMA_VERSION), "source": {"name": SOURCE, "version": project_version()},
        "model_id": values.MODEL_ID, **facts,
        "object": {
            "classes": {"$ref": Path(os.path.relpath(class_file, folder)).as_posix(), "sha256": Quoted(sha256(class_file))},
            "decode": values.SIDECAR["decode"],
        },
        "sizes": sizes,
    }, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("--root", type=Path, default=Path("exports"))
    arguments = parser.parse_args()
    print(write_sidecar(arguments.family, arguments.root))

"""Write the sidecar and the class list of a family from its ONNX files.

    uv run python -m roboflow_exporter.sidecar.writer rfdetr
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import tomllib
from pathlib import Path
from typing import Any

import onnx
import yaml

SCHEMA_VERSION = "2.0.0-alpha.1"
SOURCE = "roboflow-exporter"
PRECISIONS = ("fp32", "fp16")
PROJECT = Path(__file__).parents[2] / "pyproject.toml"


class _Quoted(str):
    """A string that the YAML file holds in double quotes: a hash or a version can load as a number."""


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


_Dumper.add_representer(_Quoted, lambda dumper, data: dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style='"'))


def dump(data: Any, path: Path) -> str:
    """Write a YAML file with LF line ends. Return its SHA-256."""
    text = yaml.dump(data, Dumper=_Dumper, sort_keys=False, explicit_start=True, width=120, allow_unicode=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(text.encode()).hexdigest()


def project_version() -> str:
    return tomllib.loads(PROJECT.read_text(encoding="utf-8"))["project"]["version"]


def read_graph(path: Path, sidecar: dict[str, Any], precision: str, side: int) -> tuple[list[list[int]], str]:
    """Return the output shapes and the SHA-256 of a file. Its graph must agree with the sidecar."""
    graph = onnx.load(path, load_external_data=False).graph

    def facts(value: Any) -> tuple[str, str, list[int]]:
        kind = value.type.tensor_type
        return value.name, onnx.helper.tensor_dtype_to_np_dtype(kind.elem_type).name, [dim.dim_value for dim in kind.shape.dim]

    batch, found = sidecar["batching"]["batch"], sidecar["input"]
    if [facts(value) for value in graph.input] != [(found["name"], found["dtype"][precision], [batch, 3, side, side])]:
        raise ValueError(f"{path.name}: the input does not agree with the sidecar")
    outputs = [facts(value) for value in graph.output]
    if [(name, dtype) for name, dtype, _ in outputs] != [(spec["name"], spec["dtype"][precision]) for spec in sidecar["outputs"]]:
        raise ValueError(f"{path.name}: the outputs do not agree with the sidecar")
    return [shape for _, _, shape in outputs], hashlib.sha256(path.read_bytes()).hexdigest()


def write_sidecar(family: str, root: Path) -> Path:
    """Write `<model_id>.yaml` and the class list of the family in the export root. Return the sidecar path."""
    values = importlib.import_module(f"roboflow_exporter.families.{family}")
    facts, folder = copy.deepcopy(values.SIDECAR), root / values.FOLDER
    decode = facts.pop("decode")
    classes = dump(values.CLASSES, root / values.CLASS_FILE)
    reference = Path(os.path.relpath(root / values.CLASS_FILE, folder)).as_posix()
    sidecar: dict[str, Any] = {
        "schema_version": _Quoted(SCHEMA_VERSION), "source": {"name": SOURCE, "version": project_version()},
        "model_id": values.MODEL_ID, **facts,
        "object": {"classes": {"$ref": reference, "sha256": _Quoted(classes)}, "decode": decode}, "sizes": {},
    }
    batch = sidecar["batching"]["batch"]
    for size, (_, side, *_) in values.SIZES.items():
        lineage = {item["file"]: item["sha256"] for item in json.loads((folder / f"{values.MODEL_ID}-{size}.lineage.json").read_text(encoding="utf-8"))}
        artifacts, shapes = {}, []
        for precision in PRECISIONS:
            name = f"{values.MODEL_ID}-{size}_b{batch}_{precision}.onnx"
            shape, sha256 = read_graph(folder / name, sidecar, precision, side)
            if lineage[name] != sha256:
                raise ValueError(f"{name} is not the file of its lineage record")
            artifacts[precision] = {"filename": name, "sha256": _Quoted(sha256)}
            shapes.append(shape)
        if shapes[0] != shapes[1]:
            raise ValueError(f"{size}: the output shapes of the precisions differ")
        sidecar["sizes"][size] = {
            "input": {"shape": [-1, 3, side, side], "resize": {"target_size": [side, side]}},
            "onnx": {"precision_artifacts": artifacts, "output_shapes": shapes[0]},
        }
    dump(sidecar, folder / f"{values.MODEL_ID}.yaml")
    return folder / f"{values.MODEL_ID}.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("--root", type=Path, default=Path("exports"))
    arguments = parser.parse_args()
    print(write_sidecar(arguments.family, arguments.root))

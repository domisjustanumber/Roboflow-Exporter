"""The sidecar and the pipeline of the model of a user. The rules of these files are in the specs of skellytracker."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from roboflow_exporter.artifacts import PRECISIONS, sha256
from roboflow_exporter.families import ModelFacts
from roboflow_exporter.families.rfdetr import graph_facts
from roboflow_exporter.sidecar.writer import output_shapes, project_version, size_entry

PLUGIN = "roboflow"
SIDECAR_VERSION = "2.0.0-alpha.2"
UNKNOWN = "unknown"


def model_id_for(name: str) -> str:
    words = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40].rstrip("-")
    return words if words[:1].isalpha() else f"model-{words}".rstrip("-")


def size_name(facts: ModelFacts) -> str:
    return facts.upstream_class.removeprefix("RFDETR").lower()


def sidecar(facts: ModelFacts, files: Mapping[tuple[int, str], Path], model_id: str, name: str, license_id: str) -> dict[str, Any]:
    """Return the sidecar of one model. Each file must have the inputs and outputs of the facts."""
    graph = graph_facts(facts.queries, facts.logits, facts.top_k)
    decode, batch = graph.pop("decode"), graph["batching"]["batch"]
    paths = {precision: files[batch, precision] for precision in PRECISIONS}
    shapes = [output_shapes(path, graph, precision, facts.side) for precision, path in paths.items()]
    if any(shape != [[batch, facts.queries, 4], [batch, facts.queries, facts.logits]] for shape in shapes):
        raise ValueError(f"the output shapes {shapes} do not agree with the facts of the model")
    license_block = {"id": license_id}
    if license_id == UNKNOWN:
        license_block["unknown_reason"] = "The user did not know the license of the model."
    return {
        "schema_version": SIDECAR_VERSION, "source": {"name": PLUGIN, "version": project_version()},
        "model_id": model_id, "display_name": name, "role": ["object_detector"],
        "license": {
            "model": license_block, "training_data": UNKNOWN,
            "training_data_unknown_reason": "The user imported this model. The plugin does not know its training images.",
        },
        **graph,
        "object": {"classes": facts.classes, "decode": decode},
        "sizes": {size_name(facts): size_entry(
            facts.side, {precision: {"filename": path.name, "sha256": sha256(path)} for precision, path in paths.items()}, shapes[0],
        )},
    }


def detector_node(pipeline: Mapping[str, Any], models: Iterable[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Return the one node of the pipeline that runs a box detector, or None. RF-DETR can take its place."""
    detectors = {model["key"].split("==")[0] for model in models if list(model["roles"]) == ["object_detector"]}
    nodes = [
        node for node in pipeline["nodes"]
        if node["type"] == "onnx_model" and node["params"]["key"].split("==")[0] in detectors
    ]
    return nodes[0] if len(nodes) == 1 else None


def pipeline_with_the_model(
    pipeline: dict[str, Any], node: dict[str, Any], facts: ModelFacts, model_id: str, name: str, track: str,
) -> dict[str, Any]:
    """Put the model in the place of the detector `node` of an installed pipeline. Each other node stays."""
    node["params"] = {
        "key": f"{model_id}@{PLUGIN}=={project_version()}", "size": size_name(facts), "object_decode": {"keep_classes": [track]},
    }
    node.pop("description", None)
    return pipeline | {
        "pipeline_id": model_id, "name": f"{name} + {pipeline['name']}", "source": {"name": PLUGIN, "version": project_version()},
        "description": f"The pipeline {pipeline['name']}, with the imported detector {name}. It follows the class {track}.",
    }

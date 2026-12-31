"""The sidecar of the model of a user. The rules of the file are in the specs of skellytracker."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from freemocap_plugin_kit import converter

from roboflow_exporter.artifacts import sha256
from roboflow_exporter.families import ModelFacts
from roboflow_exporter.families.rfdetr import graph_facts
from roboflow_exporter.sidecar.writer import output_shapes, size_entry

PLUGIN = "roboflow"
SIDECAR_VERSION = "2.0.0-alpha.2"


def size_name(facts: ModelFacts) -> str:
    return facts.upstream_class.removeprefix("RFDETR").lower()


def sidecar(facts: ModelFacts, files: Mapping[tuple[int, str], Path], model_id: str, name: str, license_id: str) -> dict[str, Any]:
    """Return the sidecar of one model. Each file must have the inputs and outputs of the facts. An fp16 file is not necessary."""
    graph = graph_facts(facts.queries, facts.logits, facts.top_k)
    decode, batch = graph.pop("decode"), graph["batching"]["batch"]
    paths = {precision: path for (_, precision), path in files.items()}
    shapes = [output_shapes(path, graph, precision, facts.side) for precision, path in paths.items()]
    if any(shape != [[batch, facts.queries, 4], [batch, facts.queries, facts.logits]] for shape in shapes):
        raise ValueError(f"the output shapes {shapes} do not agree with the facts of the model")
    return {
        "schema_version": SIDECAR_VERSION, "source": converter.source(PLUGIN),
        "model_id": model_id, "display_name": name, "role": ["object_detector"], "license": converter.license_block(license_id),
        **graph,
        "object": {"classes": facts.classes, "decode": decode},
        "sizes": {size_name(facts): size_entry(
            facts.side, {precision: {"filename": path.name, "sha256": sha256(path)} for precision, path in paths.items()}, shapes[0],
        )},
    }

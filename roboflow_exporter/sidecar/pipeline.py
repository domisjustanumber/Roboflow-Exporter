"""Write the pipeline `rfdetr-rtmw-wholebody`: the built-in pipeline of YOLOX and RTMW, with RF-DETR as the detector.

    uv run python -m roboflow_exporter.sidecar.pipeline

Only the node `person` differs from the built-in, so that a comparison of the two shows only the detector.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from skellytracker.core.pipelines.catalog import PACKAGE_PIPELINE_ROOT

from roboflow_exporter.artifacts import sha256
from roboflow_exporter.families.rfdetr import FOLDER, MODEL_ID
from roboflow_exporter.sidecar.writer import SOURCE
from roboflow_exporter.sidecar.yaml_file import Quoted, dump

BUILT_IN = "yolox-rtmw-wholebody"
PIPELINE_ID = "rfdetr-rtmw-wholebody"
# The pipeline changes without the models, so it has its own version.
VERSION = "0.2.2-alpha.2"
NAME = "RF-DETR+RTMW"
SIZE = "medium"
DESCRIPTION = """\
RF-DETR object detector, then RTMW whole-body keypoints (133 points) for one person.

Experimental. This is the built-in pipeline yolox-rtmw-wholebody with RF-DETR Medium in the place of YOLOX. The
detector finds 80 COCO classes, and the pipeline keeps only the best person. Each other node is the node of the
built-in pipeline. It needs a skellytracker that has the decode of `selection: top_k`.
"""


def write_pipeline(root: Path) -> Path:
    """Write the pipeline file in the export root and return its path."""
    pipeline = yaml.safe_load((PACKAGE_PIPELINE_ROOT / f"{BUILT_IN}.pipeline.yaml").read_text(encoding="utf-8"))
    pipeline["schema_version"] = Quoted(pipeline["schema_version"])
    pipeline["pipeline_id"] = PIPELINE_ID
    pipeline["name"] = NAME
    pipeline["source"] = {"name": SOURCE, "version": VERSION}
    pipeline["description"] = DESCRIPTION
    (person,) = (node for node in pipeline["nodes"] if node["id"] == "person")
    person["params"] = {
        "key": f"{MODEL_ID}@{SOURCE}",
        "sidecar_sha256": Quoted(sha256(root / FOLDER / f"{MODEL_ID}.yaml")),
        "size": SIZE,
        "object_decode": {"keep_classes": ["person"]},
    }
    path = root / "pipelines" / f"{PIPELINE_ID}.pipeline.yaml"
    dump(pipeline, path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("exports"))
    print(write_pipeline(parser.parse_args().root))

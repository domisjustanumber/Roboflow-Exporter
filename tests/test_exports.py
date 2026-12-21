"""The tracked files of `exports/` agree with each other and load in skellytracker. No test needs an ONNX file."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from skellytracker.core.detectors.catalog import (
    DetectorUnavailableError,
    load_detector_sidecar,
)
from skellytracker.core.pipelines import load_pipeline

from roboflow_exporter.families.rfdetr import CLASS_FILE, FOLDER, SIZES
from roboflow_exporter.parity.pairing import pair
from roboflow_exporter.sidecar.pipeline import write_pipeline
from roboflow_exporter.sidecar.writer import project_version

ROOT = Path(__file__).parents[1] / "exports"
SIDECAR = ROOT / FOLDER / "rfdetr.yaml"


def test_the_sidecar_names_the_files_of_the_lineage_records() -> None:
    sidecar = yaml.safe_load(SIDECAR.read_text(encoding="utf-8"))
    assert list(sidecar["sizes"]) == list(SIZES)
    assert sidecar["object"]["classes"]["sha256"] == hashlib.sha256((ROOT / CLASS_FILE).read_bytes()).hexdigest()
    for size, values in sidecar["sizes"].items():
        records = json.loads((ROOT / FOLDER / f"rfdetr-{size}.lineage.json").read_text(encoding="utf-8"))
        hashes = {record["file"]: record["sha256"] for record in records}
        for artifact in values["onnx"]["precision_artifacts"].values():
            assert hashes[artifact["filename"]] == artifact["sha256"]


# Remove the mark when `pyproject.toml` pins a skellytracker that has the decode of `selection: top_k`.
@pytest.mark.xfail(strict=True, raises=DetectorUnavailableError, reason="the pinned skellytracker has no top_k decode")
def test_the_sidecar_and_the_pipeline_load_in_skellytracker() -> None:
    assert load_detector_sidecar(f"rfdetr@roboflow-exporter=={project_version()}", ROOT).model_id == "rfdetr"
    load_pipeline(f"rfdetr-rtmw-wholebody@roboflow-exporter=={project_version()}", user_root=ROOT)


def test_the_pipeline_file_is_the_output_of_the_writer(tmp_path: Path) -> None:
    (tmp_path / FOLDER).mkdir(parents=True)
    shutil.copy(SIDECAR, tmp_path / FOLDER)
    written = write_pipeline(tmp_path)
    assert written.read_bytes() == (ROOT / written.relative_to(tmp_path)).read_bytes()


def test_pair_matches_by_class_and_reports_the_rows_with_no_pair() -> None:
    boxes = np.array([[0, 0, 10, 10], [50, 50, 60, 60.0]])
    expected = (boxes, np.array([0.9, 0.8]), ["person", "dog"])
    found = (boxes[::-1] + 0.5, np.array([0.7, 0.88]), ["cat", "person"])
    box, score, alone = pair(expected, found, np.full(4, 2.0))
    assert (box, round(score, 6), alone) == (1.0, 0.02, [0.8, 0.7])

"""The tracked files of `exports/` agree with each other and load in skellytracker. No test needs an ONNX file."""
import json
import shutil
from pathlib import Path

import onnx
import pytest
import yaml
from onnx import TensorProto, helper
from skellytracker.core.detectors.models.catalog import load_detector_sidecar
from skellytracker.core.pipelines import load_pipeline

from roboflow_exporter.artifacts import PRECISIONS, lineage_name, onnx_name, sha256
from roboflow_exporter.families.rfdetr import CLASS_FILE, FOLDER, LOGITS, QUERIES, SIZES
from roboflow_exporter.sidecar.pipeline import VERSION, write_pipeline
from roboflow_exporter.sidecar.writer import project_version, write_sidecar

ROOT = Path(__file__).parents[1] / "exports"
SIDECAR = ROOT / FOLDER / "rfdetr.yaml"


def test_the_sidecar_names_the_files_of_the_lineage_records() -> None:
    sidecar = yaml.safe_load(SIDECAR.read_text(encoding="utf-8"))
    assert list(sidecar["sizes"]) == list(SIZES)
    assert sidecar["object"]["classes"]["sha256"] == sha256(ROOT / CLASS_FILE)
    for size, values in sidecar["sizes"].items():
        records = json.loads((ROOT / FOLDER / lineage_name("rfdetr", size)).read_text(encoding="utf-8"))
        hashes = {record["file"]: record["sha256"] for record in records}
        for artifact in values["onnx"]["precision_artifacts"].values():
            assert hashes[artifact["filename"]] == artifact["sha256"]


def test_the_sidecar_and_the_pipeline_load_in_skellytracker() -> None:
    assert load_detector_sidecar(f"rfdetr@roboflow-exporter=={project_version()}", ROOT).model_id == "rfdetr"
    load_pipeline(f"rfdetr-rtmw-wholebody@roboflow-exporter=={VERSION}", user_root=ROOT)


def test_the_pipeline_file_is_the_output_of_the_writer(tmp_path: Path) -> None:
    (tmp_path / FOLDER).mkdir(parents=True)
    shutil.copy(SIDECAR, tmp_path / FOLDER)
    written = write_pipeline(tmp_path)
    assert written.read_bytes() == (ROOT / written.relative_to(tmp_path)).read_bytes()


def tiny_files(root: Path, input_type: int = TensorProto.FLOAT) -> dict[str, str]:
    """Write the b3 file of each size and precision, with the correct inputs and outputs and no model. Return the hashes."""
    folder, hashes = root / FOLDER, {}
    folder.mkdir(parents=True)
    for size, facts in SIZES.items():
        for precision in PRECISIONS:
            name = onnx_name("rfdetr", size, 3, precision)
            outputs = [helper.make_tensor_value_info(output, TensorProto.FLOAT, [3, QUERIES, count]) for output, count in (("dets", 4), ("labels", LOGITS))]
            graph = helper.make_graph([], f"{size} {precision}", [helper.make_tensor_value_info("input", input_type, [3, 3, facts.side, facts.side])], outputs)
            onnx.save(helper.make_model(graph), folder / name)
            hashes[name] = sha256(folder / name)
        records = [{"file": name, "sha256": value} for name, value in hashes.items()]
        (folder / lineage_name("rfdetr", size)).write_text(json.dumps(records), encoding="utf-8")
    return hashes


def test_the_sidecar_is_the_output_of_the_writer_but_for_the_hashes(tmp_path: Path) -> None:
    hashes = tiny_files(tmp_path)
    written = write_sidecar("rfdetr", tmp_path).read_text(encoding="utf-8")
    for values in yaml.safe_load(SIDECAR.read_text(encoding="utf-8"))["sizes"].values():
        for artifact in values["onnx"]["precision_artifacts"].values():
            written = written.replace(hashes[artifact["filename"]], artifact["sha256"])
    assert written == SIDECAR.read_text(encoding="utf-8")
    assert (tmp_path / CLASS_FILE).read_bytes() == (ROOT / CLASS_FILE).read_bytes()


def test_the_writer_writes_nothing_when_a_file_is_wrong(tmp_path: Path) -> None:
    tiny_files(tmp_path / "type", TensorProto.FLOAT16)
    with pytest.raises(ValueError, match="the input does not agree with the sidecar"):
        write_sidecar("rfdetr", tmp_path / "type")
    tiny_files(tmp_path / "hash")
    changed = tmp_path / "hash" / FOLDER / onnx_name("rfdetr", "large", 3, "fp16")
    model = onnx.load(changed)
    model.producer_name = "an other export"
    onnx.save(model, changed)
    with pytest.raises(ValueError, match="is not the file of its lineage record"):
        write_sidecar("rfdetr", tmp_path / "hash")
    assert not list(tmp_path.rglob("*.yaml"))

"""The converter plugin: its conversation with the real host of the kit, its sidecar, its pipeline and its zip. No test needs rfdetr."""
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from freemocap_plugin_kit.description import read_description
from freemocap_plugin_kit.pack import pack
from freemocap_plugin_kit.running import run_plugin
from freemocap_plugin_kit.test_host import ScriptedAnswers
from PIL import Image

from roboflow_exporter.artifacts import sha256
from roboflow_exporter.families import ModelFacts
from roboflow_exporter.plugin.compare import LIMITS, difference, result
from roboflow_exporter.plugin.describe import PLUGIN, sidecar

ROOT = Path(__file__).parents[1]
MODELS = [
    {"key": "yolox@lib==2.0.0", "name": "YOLOX", "roles": ["object_detector"], "sizes": ["m"]},
    {"key": "rtmw@lib==2.0.0", "name": "RTMW", "roles": ["keypoint_detector"], "sizes": ["l"]},
]
PIPELINE = {
    "schema_version": "2.0.0-alpha.3", "pipeline_id": "body", "name": "Body", "source": {"name": "lib", "version": "2.0.0"},
    "nodes": [
        {"id": "person", "type": "onnx_model", "inputs": {"image": "frame.image"},
         "params": {"key": "yolox@lib", "size": "m", "sidecar_sha256": "0", "max_instances": 2}},
        {"id": "box", "type": "first_of", "inputs": ["person.boxes"]},
        {"id": "points", "type": "onnx_model", "inputs": {"boxes": "box.value"}, "params": {"key": "rtmw@lib", "size": "l"}},
    ],
    "outputs": {"body": "points.keypoints"},
}
ONLY_THE_MODEL = {"choice": ""}


class Answers(ScriptedAnswers):
    """The scripted user. The pinned skellytracker reads an older sidecar format, so it does not check the files here."""

    def store(self, work_folder: Path, files: dict[str, list[str]]) -> tuple[list[str], list[str]]:
        self.files = {kind: [work_folder / path for path in paths] for kind, paths in files.items()}
        return files["models"], []

    def of(self, kind: str) -> list[Any]:
        return [what for shown, what in self.shown if shown == kind]


@pytest.fixture
def run(tmp_path: Path) -> Any:
    """Launch the plugin with a stand-in for upstream. `given` goes to `plugin_stand_in.py`. Return the outcome and what the user saw."""

    def start(answers: list[dict[str, Any]], source: str = "file", taken: tuple[str, ...] = (), pipeline: bool = True, **given: Any) -> tuple[Any, Answers]:
        weights = tmp_path / "run" / "weights.pt"
        weights.parent.mkdir()
        weights.touch()
        Image.new("RGB", (64, 48)).save(tmp_path / "picture.png")
        answers = [*answers[:-1], {"picture": str(tmp_path / "picture.png")}, *answers[-1:]]  # the name comes last
        first = [{"choice": source}, *([{"file": str(weights)}] if source == "file" else [])]
        pipelines = [{"key": "body@lib", "name": "Body", "description": "", "pipeline": PIPELINE}] if pipeline else []
        user = Answers({"answers": [*first, *answers], "models": MODELS, "pipelines": pipelines, "taken_names": taken})
        with (tmp_path / "log.txt").open("w+b") as log:
            outcome = run_plugin(
                [sys.executable, "-m", "tests.plugin_stand_in", json.dumps(given)], name=PLUGIN, folder=ROOT, work_folder=tmp_path / "work",
                data_folder=tmp_path / "data", answers=user, log=log, freemocap_version="2.1.0-alpha.1",
            )
        assert "Traceback" not in (tmp_path / "log.txt").read_text(encoding="utf-8")
        return outcome, user

    return start


def name(text: str, license_id: str = "MIT") -> dict[str, str]:
    return {"name": text, "license": license_id}


def test_the_model_takes_the_place_of_the_detector_of_a_pipeline(run: Any) -> None:
    outcome, user = run([{"choice": "body@lib"}, {"choice": 0}, name("My mice")], recorded=["mouse", "person"])
    assert (outcome.kind, outcome.message) == ("imported", "")
    (model_file,), (pipeline_file,) = user.files["models"], user.files["pipelines"]
    assert model_file.parts[-3:] == ("roboflow", "my-mice", "my-mice.yaml")
    model = yaml.safe_load(model_file.read_text(encoding="utf-8"))
    assert model["object"]["classes"] == ["mouse", "person", None]
    assert (model["object"]["decode"]["top_k"], model["outputs"][1]["shape"]) == (100, [-1, 300, 3])
    for artifact in model["sizes"]["nano"]["onnx"]["precision_artifacts"].values():
        assert sha256(model_file.parent / artifact["filename"]) == artifact["sha256"]
    written = yaml.safe_load(pipeline_file.read_text(encoding="utf-8"))
    assert model["source"] == written["source"] == {"name": "roboflow", "version": "1.0.0"}
    assert written["nodes"][0]["params"] == {
        "key": "my-mice@roboflow==1.0.0", "size": "nano", "max_instances": 2, "object_decode": {"keep_classes": ["mouse"]},
    }
    assert written["nodes"][1:] == PIPELINE["nodes"][1:]


def test_the_user_names_the_classes_when_the_file_does_not(run: Any) -> None:
    _, user = run([{"names": ["cow", "farmer"]}, ONLY_THE_MODEL, name("Cows", "unknown")])
    model = yaml.safe_load(user.files["models"][0].read_text(encoding="utf-8"))
    assert model["object"]["classes"] == [None, "cow", "farmer"]
    assert set(model["license"]["model"]) == {"id", "unknown_reason"}
    assert user.files["pipelines"] == []


@pytest.mark.parametrize(("recorded", "classes"), [(None, [None, "cow", "farmer"]), (["cow", "cow"], ["cow", "farmer", None])])
def test_the_names_must_be_valid_before_the_conversion(run: Any, recorded: list[str] | None, classes: list[str | None]) -> None:
    _, user = run([{"names": ["", ""]}, {"names": ["cow", "cow"]}, {"names": ["cow", "farmer"]}, ONLY_THE_MODEL, name("Cows")], recorded=recorded)
    errors = [screen["errors"] for screen in user.of("screen") if screen["title"] == "Name the classes"]
    assert errors == [{}, {"names": "No class has a name."}, {"names": "More than one class has the name cow."}]
    assert yaml.safe_load(user.files["models"][0].read_text(encoding="utf-8"))["object"]["classes"] == classes


def test_a_model_of_the_account_suggests_its_names(run: Any) -> None:
    # An empty answer takes the default of each field.
    outcome, user = run([{}, ONLY_THE_MODEL, {"license": "MIT"}], source="account")
    assert outcome.kind == "imported"
    assert user.files["models"][0].stem == "mice-of-the-lab"
    assert yaml.safe_load(user.files["models"][0].read_text(encoding="utf-8"))["object"]["classes"] == [None, "cat", "mouse"]


def test_without_a_pipeline_and_with_a_taken_name(run: Any) -> None:
    _, user = run([name("Old"), name("Con")], recorded=["cow"], taken=("old",), pipeline=False)
    assert "no pipeline" in user.of("notice")[0]
    assert user.files["models"][0].stem == "model-con"


@pytest.mark.parametrize(("error", "text"), [
    (("ValueError", "it is a segmentation model"), "FreeMoCap cannot import this file: it is a segmentation model."),
    (("RuntimeError", "size mismatch for class_embed.weight"), "weights.pt is not a weights file that this plugin knows"),
])
def test_a_wrong_file_ends_with_a_sentence_for_the_user(run: Any, error: tuple[str, str], text: str) -> None:
    outcome, _ = run([], error=error)
    assert outcome.kind == "failed"
    assert text in outcome.message


def test_a_bad_fp16_file_is_left_out(run: Any) -> None:
    outcome, user = run([ONLY_THE_MODEL, name("Mice")], recorded=["mouse", "cat"], bad=["fp16"])
    assert outcome.kind == "imported"
    (artifacts,) = [size["onnx"]["precision_artifacts"] for size in yaml.safe_load(user.files["models"][0].read_text(encoding="utf-8"))["sizes"].values()]
    assert list(artifacts) == ["fp32"]
    assert [path.name for path in user.files["models"][0].parent.glob("*.onnx")] == [artifacts["fp32"]["filename"]]
    assert ["left out" in text for text in user.of("notice")] == [True, False]
    assert "fp16" not in user.of("notice")[1]


def test_a_bad_fp32_file_stops_the_import(run: Any) -> None:
    outcome, _ = run([ONLY_THE_MODEL, name("Mice")], recorded=["mouse", "cat"], bad=["fp32"])
    assert (outcome.kind, "does not find the same things" in outcome.message) == ("failed", True)


@pytest.mark.parametrize(("score", "nothing"), [(0.9, False), (0.3, True)])
def test_the_user_sees_what_the_converted_model_finds(run: Any, score: float, nothing: bool) -> None:
    _, user = run([ONLY_THE_MODEL, name("Mice")], recorded=["mouse", "cat"], score=score)
    assert user.of("picture") == [("found.png", "What the converted model finds")]
    assert any("found nothing in the test picture" in text for text in user.of("notice")) == nothing


def test_the_comparison_finds_each_kind_of_damage() -> None:
    random = np.random.default_rng(0)
    dets, labels = random.uniform(0.2, 0.8, (300, 4)), random.uniform(-9, -4, (300, 3))
    labels[:4, 1] = 2
    good = result(dets, labels)
    order = random.permutation(300)

    def passes(boxes: np.ndarray, logits: np.ndarray, one: tuple = good) -> bool:
        return difference([one], [result(boxes, logits)], 384).within(LIMITS["fp16"])

    def changed(array: np.ndarray, row: int, value: float) -> np.ndarray:
        copy = array.copy()
        copy[row] = value
        return copy

    assert passes(dets[order], labels[order])
    assert not passes(dets, changed(labels, 2, -9))  # a lost detection
    assert not passes(dets, changed(labels, 200, 2))  # a detection that upstream does not have
    assert not passes(changed(dets, 2, np.nan), labels)
    assert not passes(dets, changed(labels, 2, np.nan))
    assert not passes(dets * 0, labels * 0)
    assert not passes(dets + 0.1, labels)
    # With no detection there is nothing to compare, but a damaged output still fails.
    nothing = result(dets, labels - 9)
    assert difference([nothing], [nothing], 384) is None
    assert not passes(dets * np.nan, labels - 9, nothing)
    assert not passes(dets * 0, labels * 0, nothing)


def test_the_sidecar_refuses_a_file_of_an_other_model(run: Any) -> None:
    _, user = run([ONLY_THE_MODEL, name("Mice")], recorded=["mouse"])
    folder = user.files["models"][0].parent
    files = {(3, precision): folder / f"mice-nano_b3_{precision}.onnx" for precision in ("fp32", "fp16")}
    with pytest.raises(ValueError, match="do not agree with the facts"):
        sidecar(ModelFacts("RFDETRNano", 512, 300, 9, 100, ["mouse"]), files, "mice", "Mice", "MIT")


def test_the_zip_holds_each_module_that_its_modules_import(tmp_path: Path) -> None:
    with zipfile.ZipFile(pack(ROOT / "export_env", tmp_path)) as opened:
        names = set(opened.namelist())
        text = "\n".join(opened.read(name).decode("utf-8") for name in names if name.endswith(".py"))
        opened.extractall(tmp_path / "plugin")
    assert read_description(tmp_path / "plugin").name == PLUGIN
    assert not [name for name in names if "published" in name or "parity" in name or "sidecar/pipeline" in name]
    assert len([name for name in names if not name.endswith(".py")]) == 4  # the project, the lock, the licence and one wheel
    for module in set(re.findall(r"^\s*from (roboflow_exporter[\w.]*) import", text, re.MULTILINE)):
        path = module.replace(".", "/")
        assert {f"{path}.py", f"{path}/__init__.py"} & names, module

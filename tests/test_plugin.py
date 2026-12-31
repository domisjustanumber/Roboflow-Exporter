"""The converter plugin: its conversation with a scripted host, its sidecar and its pipeline. No test needs rfdetr."""
import pickle
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import onnx
import pytest
import yaml
from freemocap_plugin_kit import PluginError
from onnx import TensorProto, helper

from roboflow_exporter.artifacts import sha256
from roboflow_exporter.families import MissingClassNamesError, ModelFacts
from roboflow_exporter.families.rfdetr import class_slots
from roboflow_exporter.plugin import __main__ as plugin
from roboflow_exporter.plugin.describe import detector_node, model_id_for, sidecar

FACTS = ModelFacts("RFDETRNano", 512, 300, 3, 100, ["mouse", "person", None])
MODELS = [
    {"key": "yolox@lib", "name": "YOLOX", "roles": ["object_detector"], "sizes": ["m"]},
    {"key": "rtmw@lib==2.0.0", "name": "RTMW", "roles": ["keypoint_detector"], "sizes": ["l"]},
]


def pipeline(detector: str = "yolox@lib") -> dict[str, Any]:
    return {
        "schema_version": "2.0.0-alpha.3", "pipeline_id": "body", "name": "Body", "source": {"name": "lib", "version": "2.0.0"},
        "nodes": [
            {"id": "person", "type": "onnx_model", "inputs": {"image": "frame.image"}, "params": {"key": detector, "size": "m", "sidecar_sha256": "0"}},
            {"id": "box", "type": "first_of", "inputs": ["person.boxes"]},
            {"id": "points", "type": "onnx_model", "inputs": {"boxes": "box.value"}, "params": {"key": "rtmw@lib", "size": "l"}},
        ],
        "outputs": {"body": "points.keypoints"},
    }


def convert(_upstream: Any, _model: Any, folder: Path, model_id: str, size: str) -> dict[tuple[int, str], Path]:
    files = {}
    for precision in ("fp32", "fp16"):
        outputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [3, 300, count]) for name, count in (("dets", 4), ("labels", 3))]
        graph = helper.make_graph([], precision, [helper.make_tensor_value_info("input", TensorProto.FLOAT, [3, 3, 512, 512])], outputs)
        files[3, precision] = folder / f"{model_id}-{size}_b3_{precision}.onnx"
        onnx.save(helper.make_model(graph), files[3, precision])
    return files


class ScriptedHost:
    """FreeMoCap, with the answers of the test."""

    def __init__(self, work_folder: Path, answers: list[dict[str, Any]], pipelines: dict[str, dict[str, Any]], taken: tuple[str, ...] = (), source: str = "file") -> None:
        self.source = source
        self.work_folder, self.answers, self.pipelines, self.taken = work_folder, answers, pipelines, taken
        self.screens: list[Any] = []
        self.notices: list[str] = []
        self.result: dict[str, list[Path]] = {}

    def __enter__(self) -> "ScriptedHost":
        return self

    def __exit__(self, *_error: object) -> None:
        return None

    def ask(self, screen: Any) -> Any:
        self.screens.append(screen)
        answer = self.answers.pop(0)
        return answer if isinstance(screen, dict) else screen.model_validate(answer)

    def choose(self, _title: str, _options: dict[str, str]) -> str:
        return self.source

    def progress(self, _fraction: float | None, _text: str) -> None:
        return None

    def notice(self, text: str) -> None:
        self.notices.append(text)

    def list_models(self) -> list[dict[str, Any]]:
        return MODELS

    def list_pipelines(self) -> list[dict[str, Any]]:
        return [{"key": key, "name": value["name"], "description": ""} for key, value in self.pipelines.items()]

    def get_pipeline(self, key: str) -> dict[str, Any]:
        return self.pipelines[key]

    def claim_name(self, model_id: str) -> bool:
        return model_id not in self.taken

    def done(self, **files: list[Path]) -> None:
        self.result = files


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Run the plugin with an upstream that gives FACTS, or an error of the test."""

    def start(answers: list[dict[str, Any]], recorded: list[str] | None = None, error: Exception | None = None, **host: Any) -> ScriptedHost:
        def open_checkpoint(_path: Path) -> tuple[Any, list[str] | None]:
            if error:
                raise error
            head = SimpleNamespace(bias=SimpleNamespace(shape=(3,)))
            return SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(class_embed=head))), recorded

        def model_facts(_model: Any, names: list[str] | None) -> ModelFacts:
            if not names:
                raise MissingClassNamesError
            return FACTS._replace(classes=class_slots(names, 3))

        upstream = ModuleType("roboflow_exporter.families.rfdetr.upstream")
        upstream.open_checkpoint, upstream.model_facts = open_checkpoint, model_facts
        monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
        monkeypatch.setattr("roboflow_exporter.families.rfdetr.upstream", upstream, raising=False)
        monkeypatch.setattr("roboflow_exporter.export.chain.convert", convert)
        weights = tmp_path / "run" / "weights.pt"
        weights.parent.mkdir()
        weights.touch()
        monkeypatch.setattr(plugin, "weights_from_the_account", lambda _host: (weights, "Mice of the lab", ["cat", "mouse"]))
        file = [{"file": str(weights)}] if host.get("source") != "account" else []
        scripted = ScriptedHost(tmp_path / "work", [*file, *answers], **{"pipelines": {"body@lib": pipeline()}, **host})
        monkeypatch.setattr(plugin, "connect", lambda: scripted)
        plugin.main()
        return scripted

    return start


def test_the_model_takes_the_place_of_the_detector_of_a_pipeline(run: Any) -> None:
    host = run([{"name": "My mice", "license": "MIT", "pipeline": "body@lib", "track": "mouse"}], recorded=["mouse", "person"])
    (model_file,), (pipeline_file,) = host.result["models"], host.result["pipelines"]
    assert model_file.relative_to(host.work_folder).as_posix() == "roboflow/my-mice/my-mice.yaml"
    model = yaml.safe_load(model_file.read_text(encoding="utf-8"))
    assert model["object"]["classes"] == ["mouse", "person", None]
    assert (model["object"]["decode"]["top_k"], model["outputs"][1]["shape"]) == (100, [-1, 300, 3])
    for artifact in model["sizes"]["nano"]["onnx"]["precision_artifacts"].values():
        assert sha256(model_file.parent / artifact["filename"]) == artifact["sha256"]
    written, before = yaml.safe_load(pipeline_file.read_text(encoding="utf-8")), pipeline()
    assert (written["pipeline_id"], written["source"]["name"]) == ("my-mice", "roboflow")
    assert written["nodes"][0]["params"] == {
        "key": f"my-mice@roboflow=={model['source']['version']}", "size": "nano", "object_decode": {"keep_classes": ["mouse"]},
    }
    assert written["nodes"][1:] == before["nodes"][1:]
    assert host.screens[1]["properties"]["track"]["default"] == "person"
    assert host.screens[1]["properties"]["name"]["default"] == "run"


def test_the_user_names_the_classes_when_the_file_does_not(run: Any) -> None:
    host = run([{"names": ["cow", "farmer"]}, {"name": "Cows", "license": "unknown", "pipeline": "none", "track": "cow"}])
    model = yaml.safe_load(host.result["models"][0].read_text(encoding="utf-8"))
    assert model["object"]["classes"] == [None, "cow", "farmer"]
    assert set(model["license"]["model"]) == {"id", "unknown_reason"}
    assert host.result["pipelines"] == []


def test_without_a_pipeline_the_user_gets_a_notice_and_the_model(run: Any) -> None:
    host = run([{"name": "Cows", "license": "MIT"}], recorded=["cow"], pipelines={"other@lib": pipeline("unknown@lib")})
    assert set(host.screens[1]["properties"]) == {"name", "license"}
    assert "no pipeline" in host.notices[0]
    assert len(host.result["models"]) == 1


def test_a_model_of_the_account_gets_the_name_of_its_project(run: Any) -> None:
    host = run([{"names": ["cat", "mouse"]}, {"name": "Mice", "license": "MIT", "pipeline": "none", "track": "mouse"}], source="account")
    names = host.screens[0]["properties"]["names"]
    assert (names["default"], names["minItems"], names["maxItems"]) == (["cat", "mouse"], 2, 2)
    assert host.screens[1]["properties"]["name"]["default"] == "Mice of the lab"
    assert host.result["models"][0].stem == "mice"


def test_a_taken_name_gives_the_screen_again(run: Any) -> None:
    answers = [{"name": name, "license": "MIT", "pipeline": "none", "track": "cow"} for name in ("Old", "New")]
    host = run(answers, recorded=["cow"], taken=("old",))
    assert host.result["models"][0].stem == "new"


@pytest.mark.parametrize(("error", "text"), [
    (ValueError("it is a segmentation model"), "it is a segmentation model"),
    (pickle.UnpicklingError("os.system"), "it holds code that could run"),
])
def test_a_wrong_file_ends_with_a_sentence_for_the_user(run: Any, error: Exception, text: str) -> None:
    with pytest.raises(PluginError, match=text):
        run([], error=error)


def test_a_pipeline_with_two_detectors_is_not_offered() -> None:
    two = pipeline()
    two["nodes"].append(dict(two["nodes"][0], id="second"))
    assert detector_node(pipeline(), MODELS)["id"] == "person"
    assert detector_node(two, MODELS) is None


def test_the_sidecar_refuses_a_file_of_an_other_model(tmp_path: Path) -> None:
    files = convert(None, None, tmp_path, "mice", "nano")
    with pytest.raises(ValueError, match="do not agree with the facts"):
        sidecar(FACTS._replace(logits=9), files, "mice", "Mice", "MIT")


def test_a_model_id_starts_with_a_letter() -> None:
    assert [model_id_for(name) for name in ("My Mice!", "3 cows", "Ü", "a" * 60)] == ["my-mice", "model-3-cows", "model", "a" * 40]

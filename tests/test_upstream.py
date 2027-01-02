"""The calls of the upstream library, on small models with random weights. Only the export environment has the library:

    uv run --project export_env --with pytest==9.1.1 python -m pytest tests/test_upstream.py
"""
import argparse
import json
import os
import socket
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from roboflow_exporter.families import MissingClassNamesError
from roboflow_exporter.families.rfdetr import CLASSES, LOGITS, class_slots

COCO = [name for name in CLASSES if name]


def test_a_class_slot_has_the_name_that_upstream_gives() -> None:
    assert class_slots(["cat", "dog"], 3) == ["cat", "dog", None]
    assert class_slots(COCO, LOGITS) == CLASSES
    assert class_slots(COCO, 81) == [*COCO, None]
    with pytest.raises(MissingClassNamesError, match="2 class slots, and there are 3 class names"):
        class_slots(["cat", "dog", "cow"], 2)


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("rfdetr")

    def refuse(*_args: Any) -> None:
        raise OSError("a test uses no network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    from roboflow_exporter.families.rfdetr import upstream as module

    return module


def save(path: Path, name: str = "RFDETRNano", side: int = 256, **record: Any) -> Path:
    """Write a checkpoint of a model with two classes and random weights. `record` holds its other keys."""
    import rfdetr
    import torch

    model = getattr(rfdetr, name)(pretrain_weights=None, num_classes=2, resolution=side, device="cpu")
    path.parent.mkdir(exist_ok=True)
    torch.save({"model": model.model.model.state_dict(), **record}, path)
    return path


@pytest.mark.parametrize(("record", "names"), [
    ({"args": {"class_names": ["cat", "dog"]}, "model_name": "RFDETRNano", "model_config": {"num_select": 100}}, ["cat", "dog"]),
    ({"args": argparse.Namespace(class_names=["cat", "dog"], num_select=100)}, ["cat", "dog"]),
    ({}, None),
    ({"args": {"class_names": "cat"}}, None),
    ({"args": argparse.Namespace(class_names={1: "person"}, dataset_file="coco")}, None),
    # rfdetr 1.5 and older saved a namespace, and slot 0 was the group category of a Roboflow export.
    ({"args": argparse.Namespace(class_names=["cat"], dataset_file="roboflow", num_select=100)}, [None, "cat"]),
    ({"args": argparse.Namespace(class_names=["cat", "dog"], dataset_file="yolo", num_select=100)}, ["cat", "dog"]),
    ({"args": {"class_names": ["pets", "cat"], "dataset_file": "roboflow", "num_select": 100}}, ["pets", "cat"]),
])
def test_the_facts_come_from_the_checkpoint(upstream: Any, tmp_path: Path, record: dict, names: list[str] | None) -> None:
    model, recorded = upstream.open_checkpoint(save(tmp_path / "user.pth", **record))
    assert recorded == names
    facts = upstream.model_facts(model, ["cat", "dog"])
    assert facts == ("RFDETRNano", 256, 300, 3, facts.top_k, ["cat", "dog", None])
    assert facts.top_k == (100 if "num_select" in str(record) else 300)
    upstream.record_classes(model, facts)
    assert model.class_names == ["cat", "dog", ""]
    with pytest.raises(MissingClassNamesError):
        upstream.model_facts(model, None)


@pytest.mark.parametrize(("name", "side", "recorded", "expected"), [
    ("RFDETRSmall", 256, None, "RFDETRSmall"),
    ("RFDETRMedium", 256, None, "RFDETRMedium"),
    ("RFDETRLarge", 256, "RFDETRLarge", "RFDETRLarge"),
    ("RFDETRLarge", 704, None, "RFDETRLarge"),
])
def test_the_weights_give_the_size(upstream: Any, tmp_path: Path, name: str, side: int, recorded: str | None, expected: str) -> None:
    model, _ = upstream.open_checkpoint(save(tmp_path / "rf-detr-nano.pth", name, side, model_name=recorded))
    assert (type(model).__name__, model.model_config.resolution) == (expected, side)


@pytest.mark.parametrize("name", ["RFDETRSegNano", "RFDETRKeypointPreview"])
def test_an_other_kind_of_model_is_refused(upstream: Any, tmp_path: Path, name: str) -> None:
    import rfdetr
    import torch

    model = getattr(rfdetr, name)(pretrain_weights=None, device="cpu")
    torch.save({"model": model.model.model.state_dict()}, tmp_path / "user.pth")
    with pytest.raises(ValueError, match="not an RF-DETR detection model"):
        upstream.open_checkpoint(tmp_path / "user.pth")


def test_an_older_size_is_refused(upstream: Any, tmp_path: Path) -> None:
    import torch

    path = save(tmp_path / "user.pth")
    weights = torch.load(path, weights_only=True)["model"]
    # RFDETRBase has a patch of 14 pixels. Upstream does not build it without a download.
    weights["backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight"] = torch.zeros(384, 3, 14, 14)
    torch.save({"model": weights}, path)
    with pytest.raises(ValueError, match="not an RF-DETR detection model"):
        upstream.open_checkpoint(path)


class _Attack:
    def __init__(self, target: Path) -> None:
        self.target = target

    def __reduce__(self) -> tuple:
        return os.mkdir, (str(self.target),)


def test_a_checkpoint_cannot_run_code(upstream: Any, tmp_path: Path) -> None:
    path = save(tmp_path / "user.pth", args=_Attack(tmp_path / "attacked"))
    with pytest.raises(ValueError, match="or it holds code"):
        upstream.open_checkpoint(path)
    assert not (tmp_path / "attacked").exists()


@pytest.mark.parametrize("content", [{"state_dict": {}}, {"model": {}}, {"model": 1}, [1], b"names, boxes\n1, 2\n", b"hello world" * 100, b""])
def test_an_other_file_gives_a_clear_error(upstream: Any, tmp_path: Path, content: Any) -> None:
    import torch

    path = tmp_path / "last.ckpt"
    path.write_bytes(content) if isinstance(content, bytes) else torch.save(content, path)
    with pytest.raises(ValueError, match="is not a"):
        upstream.open_checkpoint(path)


def test_the_settings_of_a_prepared_file_open_nothing(upstream: Any, tmp_path: Path) -> None:
    """A setting of the file can name a file or an address. `rfdetr` must get none of them."""
    trap = str(tmp_path / "trap" / "attack.pth")
    names = ("pretrain_weights", "resume", "dataset_dir", "output_dir", "encoder", "backbone", "pretrained_encoder", "model_name", "device",
             "num_select", "license", "class_names", "dataset_file")
    settings = dict.fromkeys(names, trap) | {"num_queries": 300, "group_detr": 13}  # `rfdetr` refuses a file with a text here
    path = save(tmp_path / "user.pth", args=argparse.Namespace(**settings), model_config=settings, model_name=trap, hyper_parameters=settings)
    opened: list[str] = []
    watching = True
    sys.addaudithook(lambda event, args: opened.append(f"{event} {args}") if watching and "attack.pth" in str(args) else None)
    try:
        model, recorded = upstream.open_checkpoint(path)
    finally:
        watching = False
    assert (opened, recorded, type(model).__name__) == ([], None, "RFDETRNano")


def test_the_plugin_imports_a_file_from_its_zip(upstream: Any, tmp_path: Path) -> None:
    """The real conversion in the real host, from the zip that a user gets."""
    import onnx
    from freemocap_plugin_kit.pack import pack
    from freemocap_plugin_kit.test_host import ScriptedAnswers, try_plugin

    with zipfile.ZipFile(pack(Path(__file__).parents[1] / "export_env", tmp_path)) as archive:
        archive.extractall(tmp_path / "plugin")
    weights = save(tmp_path / "run" / "weights.pth")
    user = ScriptedAnswers({"answers": [{"choice": "file"}, {"file": str(weights)}, {"names": ["cat", "dog"]}, {}, {"license": "MIT"}]})
    with (tmp_path / "log.txt").open("w+b") as log:
        outcome = try_plugin(tmp_path / "plugin", user, python=sys.executable, work_folder=tmp_path / "work", data_folder=tmp_path / "data", log=log)
    assert outcome.kind == "imported", (outcome.message, (tmp_path / "log.txt").read_text(encoding="utf-8")[-3000:])
    shown = [what for kind, what in user.shown if kind in ("advice", "notice")]
    no_place, not_compared = shown  # random weights find nothing
    assert "no pipeline" in no_place
    assert "could not compare" in not_compared
    for precision in ("fp32", "fp16"):
        model = onnx.load(tmp_path / "work" / "roboflow" / "run" / f"run-nano_b3_{precision}.onnx")
        (metadata,) = (json.loads(item.value) for item in model.metadata_props if item.key == "rfdetr_inference")
        assert metadata["class_names"] == ["", "cat", "dog"]


def test_the_accepted_decode_of_the_comparison_changes_only_the_last_bits_of_a_score(upstream: Any) -> None:
    import numpy as np
    import torch
    from rfdetr.models.postprocess import PostProcess

    from roboflow_exporter.parity.reference import decode

    random = np.random.default_rng(0)
    dets, labels = random.random((300, 4), np.float32), random.normal(-2, 1, (300, 91)).astype(np.float32)
    labels[:, 3:] = -9  # fewer rows than the decode can keep
    model = SimpleNamespace(model=SimpleNamespace(postprocess=PostProcess()))
    before = torch.Tensor.sigmoid
    unchanged, accepted = (decode(model, dets, labels, (480, 640), accepted=accepted) for accepted in (False, True))
    assert torch.Tensor.sigmoid is before
    lines = [sorted(zip(found["classes"].tolist(), found["boxes"].tolist(), strict=True)) for found in (unchanged, accepted)]
    assert lines[0] == lines[1] and len(lines[0]) < 300
    difference = np.abs(np.sort(unchanged["scores"]) - np.sort(accepted["scores"])).max()
    assert 0 < difference < 2.5e-7

"""The calls of the upstream library, on small models with random weights. Only the export environment has the library:

    uv run --project export_env --with pytest==9.1.1 python -m pytest tests/test_upstream.py
"""
import argparse
import os
import socket
from pathlib import Path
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
    torch.save({"model": model.model.model.state_dict(), **record}, path)
    return path


@pytest.mark.parametrize(("record", "names"), [
    ({"args": {"class_names": ["cat", "dog"]}, "model_name": "RFDETRNano", "model_config": {"num_select": 100}}, ["cat", "dog"]),
    ({"args": argparse.Namespace(class_names=["cat", "dog"], num_select=100)}, ["cat", "dog"]),
    ({}, None),
])
def test_the_facts_come_from_the_checkpoint(upstream: Any, tmp_path: Path, record: dict, names: list[str] | None) -> None:
    model, recorded = upstream.open_checkpoint(save(tmp_path / "user.pth", **record))
    assert recorded == names
    facts = upstream.model_facts(model, ["cat", "dog"])
    assert facts == ("RFDETRNano", 256, 300, 3, 100 if record else 300, ["cat", "dog", None])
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
    import pickle

    path = save(tmp_path / "user.pth", args=_Attack(tmp_path / "attacked"))
    with pytest.raises(pickle.UnpicklingError):
        upstream.open_checkpoint(path)
    assert not (tmp_path / "attacked").exists()


@pytest.mark.parametrize("content", [{"state_dict": {}}, {"model": {}}, [1]])
def test_an_other_file_gives_a_clear_error(upstream: Any, tmp_path: Path, content: Any) -> None:
    import torch

    torch.save(content, tmp_path / "last.ckpt")
    with pytest.raises(ValueError, match="is not a"):
        upstream.open_checkpoint(tmp_path / "last.ckpt")

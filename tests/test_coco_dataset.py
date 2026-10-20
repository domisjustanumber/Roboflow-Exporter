"""Hermetic tests for COCO val2017 discovery and validation."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from pipeline.coco_dataset import (
    DEFAULT_DATA_ROOT,
    ENV_VAR,
    EXPECTED_IMAGE_COUNT,
    CocoDatasetError,
    build_ground_truth,
    ensure_validation_dataset,
    list_image_paths,
    resolve_dataset_root,
)


def _make_split(root: Path, count: int = 3, *, with_annotation: bool = True, with_images: bool = True) -> Path:
    if with_images:
        images_dir = root / "coco" / "images" / "val2017"
        images_dir.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            (images_dir / f"{index:012d}.jpg").write_bytes(b"jpeg")
    if with_annotation:
        annotation_file = root / "coco" / "annotations" / "instances_val2017.json"
        annotation_file.parent.mkdir(parents=True, exist_ok=True)
        annotation_file.write_text(
            json.dumps(
                {
                    "images": [
                        {"id": 1000 + index, "file_name": f"{index:012d}.jpg", "width": 64, "height": 48}
                        for index in range(count)
                    ],
                    "annotations": [],
                    "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
                }
            ),
            encoding="utf-8",
        )
    return root


# --------------------------------------------------------------------------- root resolution


def test_cli_root_wins_over_env_and_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "from_env"))
    assert resolve_dataset_root(tmp_path / "from_cli") == (tmp_path / "from_cli").resolve()


def test_env_root_wins_over_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_VAR, str(tmp_path / "from_env"))
    assert resolve_dataset_root(None) == (tmp_path / "from_env").resolve()


def test_default_root_is_the_shared_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    resolved = resolve_dataset_root(None)
    assert resolved == DEFAULT_DATA_ROOT.resolve()
    assert resolved.name == "coco_val2017"
    assert resolved.parent.name == "coco_data"
    assert resolved.parent.parent.name == "_datasets"


# --------------------------------------------------------------------------- discovery


def test_discovers_a_complete_split(tmp_path: Path) -> None:
    _make_split(tmp_path, count=4)
    dataset = ensure_validation_dataset(tmp_path, require_full_split=False)

    assert dataset.image_count == 4
    assert dataset.root == tmp_path.resolve()
    assert dataset.images_dir.name == "val2017"
    assert dataset.annotation_file.name == "instances_val2017.json"

    described = dataset.as_dict()
    assert described["name"] == "coco_val2017"
    assert described["image_count"] == 4


def test_missing_root_reports_every_problem(tmp_path: Path) -> None:
    with pytest.raises(CocoDatasetError) as excinfo:
        ensure_validation_dataset(tmp_path / "absent")
    message = str(excinfo.value)
    assert "dataset root does not exist" in message
    assert "missing images directory" in message
    assert "missing annotation file" in message
    assert ENV_VAR in message


def test_missing_images_directory(tmp_path: Path) -> None:
    _make_split(tmp_path, with_images=False)
    with pytest.raises(CocoDatasetError, match="missing images directory"):
        ensure_validation_dataset(tmp_path, require_full_split=False)


def test_missing_annotation_file(tmp_path: Path) -> None:
    _make_split(tmp_path, with_annotation=False)
    with pytest.raises(CocoDatasetError, match="missing annotation file"):
        ensure_validation_dataset(tmp_path, require_full_split=False)


def test_empty_images_directory(tmp_path: Path) -> None:
    _make_split(tmp_path, count=0)
    with pytest.raises(CocoDatasetError, match="no JPEG images found"):
        ensure_validation_dataset(tmp_path, require_full_split=False)


def test_partial_split_is_rejected_by_default(tmp_path: Path) -> None:
    _make_split(tmp_path, count=3)
    with pytest.raises(CocoDatasetError, match=f"expected {EXPECTED_IMAGE_COUNT}"):
        ensure_validation_dataset(tmp_path)


def test_partial_split_is_accepted_when_opted_in(tmp_path: Path) -> None:
    _make_split(tmp_path, count=3)
    assert ensure_validation_dataset(tmp_path, require_full_split=False).image_count == 3


# --------------------------------------------------------------------------- image listing


def test_list_image_paths_are_sorted_and_filtered(tmp_path: Path) -> None:
    _make_split(tmp_path, count=3)
    images_dir = tmp_path / "coco" / "images" / "val2017"
    (images_dir / "notes.txt").write_text("skip", encoding="utf-8")
    (images_dir / "nested").mkdir()

    dataset = ensure_validation_dataset(tmp_path, require_full_split=False)
    paths = list_image_paths(dataset)

    assert [path.name for path in paths] == ["000000000000.jpg", "000000000001.jpg", "000000000002.jpg"]


# --------------------------------------------------------------------------- ground truth


def test_build_ground_truth_maps_file_names_to_ids(tmp_path: Path) -> None:
    _make_split(tmp_path, count=3)
    annotation_file = tmp_path / "coco" / "annotations" / "instances_val2017.json"

    image_id_by_name = build_ground_truth(annotation_file)

    assert image_id_by_name["000000000000.jpg"] == 1000
    assert image_id_by_name["000000000002.jpg"] == 1002
    assert len(image_id_by_name) == 3


def test_build_ground_truth_uses_the_annotation_id_not_the_stem(tmp_path: Path) -> None:
    annotation_file = tmp_path / "coco" / "annotations" / "instances_val2017.json"
    annotation_file.parent.mkdir(parents=True, exist_ok=True)
    annotation_file.write_text(
        json.dumps(
            {
                # file name says 000000039769 but the authoritative id is 42
                "images": [{"id": 42, "file_name": "000000039769.jpg", "width": 64, "height": 48}],
                "annotations": [],
                "categories": [{"id": 1, "name": "person", "supercategory": "person"}],
            }
        ),
        encoding="utf-8",
    )

    image_id_by_name = build_ground_truth(annotation_file)
    assert image_id_by_name == {"000000039769.jpg": 42}


def test_build_ground_truth_rejects_invalid_json(tmp_path: Path) -> None:
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text("{not json", encoding="utf-8")
    with pytest.raises(CocoDatasetError, match="cannot read"):
        build_ground_truth(annotation_file)


def test_build_ground_truth_rejects_non_object_payload(tmp_path: Path) -> None:
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text("[]", encoding="utf-8")
    with pytest.raises(CocoDatasetError, match="contains no images"):
        build_ground_truth(annotation_file)


def test_build_ground_truth_rejects_an_empty_image_list(tmp_path: Path) -> None:
    annotation_file = tmp_path / "instances.json"
    annotation_file.write_text(
        json.dumps({"images": [], "annotations": [], "categories": []}), encoding="utf-8"
    )
    with pytest.raises(CocoDatasetError, match="contains no images"):
        build_ground_truth(annotation_file)


def test_exporter_code_does_not_import_faster_coco_eval() -> None:
    sources = [
        source
        for root in ("pipeline", "rf_detr", "onnx_runtime", "onnx_convert", "report_core", "scripts", "tests")
        for source in Path(root).rglob("*.py")
    ]
    sources.append(Path("export_all.py"))
    assert len(sources) >= 20, f"import scan found only {len(sources)} files"
    offenders: list[str] = []
    for source_file in sources:
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                if any(alias.name.split(".")[0] == "faster_coco_eval" for alias in node.names):
                    offenders.append(str(source_file))
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "faster_coco_eval":
                offenders.append(str(source_file))
    assert not offenders, f"faster_coco_eval is imported by {sorted(set(offenders))}"

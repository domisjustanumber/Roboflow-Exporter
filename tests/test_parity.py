"""The comparison with the original: a wrong result must fail it. No test needs an ONNX file or an image of a dataset."""
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from roboflow_exporter.artifacts import sha256
from roboflow_exporter.parity import sigmoid
from roboflow_exporter.parity.compare import (
    Image, array_file, check_export, clear_difference, compare_image, compare_size, final_limit, point_95,
)
from roboflow_exporter.parity.host import image_paths
from roboflow_exporter.parity.manifest import manifest

SIDE, SCALE = 384, np.full(4, 2.0)
BOXES = [[0, 0, 10, 10], [50, 50, 60, 60]]


def rows(boxes: Any = BOXES, scores: Any = (0.9, 0.8), classes: Any = (1, 1)) -> dict[str, np.ndarray]:
    return {"boxes": np.array(boxes, np.float32).reshape(-1, 4), "scores": np.array(scores, np.float32), "classes": np.array(classes, np.int64)}


def test_a_pair_is_two_rows_of_one_class_with_the_largest_overlap() -> None:
    found = rows([[50, 50, 60, 61], [0, 0, 10, 10.5], [0, 0, 10, 10]], [0.79, 0.9, 0.7], [1, 1, 2])
    image = compare_image(rows(), found, SCALE, 0.5)
    assert sorted(image.box) == [1, 2, np.inf]
    assert np.round(sorted(image.score), 6).tolist() == [0, 0.01, np.inf]
    assert image.moved == [np.inf] and image.failed == 1  # the row of class 2 is on one side only


@pytest.mark.parametrize("wrong", ["boxes", "scores"])
def test_a_value_that_is_not_a_number_fails(wrong: str) -> None:
    found = rows()
    found[wrong][0] = np.nan
    image = compare_image(rows(), found, SCALE, 0.5)
    assert np.isinf(image.box).any() and np.isinf(image.score).any() and image.failed


def test_the_score_limit_includes_a_row_that_moved_across_the_threshold() -> None:
    image = compare_image(rows(BOXES, [0.9, 0.502]), rows(BOXES, [0.9, 0.499]), SCALE, 0.5)
    assert final_limit([image]) == {"box": 0, "score": pytest.approx(0.003, abs=1e-6)}
    image = compare_image(rows(BOXES, [0.9, 0.502]), rows(BOXES[:1], [0.9], [1]), SCALE, 0.5)
    assert final_limit([image])["score"] == np.inf  # no row shows how far it moved


def test_the_95_point_is_the_133rd_of_140_values() -> None:
    assert point_95(np.arange(1, 141)) == 133
    assert point_95(np.array([0.0] * 19 + [np.inf])) == 0 and point_95(np.array([0.0] * 18 + [np.inf])) == np.inf


def image(box: float, score: float, count: int = 10) -> Image:
    return Image([box] * count, [score] * count, [], [], 0)


@pytest.mark.parametrize(("precision", "box", "score", "drift", "result"), [
    ("fp32", 0.05, 0.001, None, True),
    ("fp32", 0.051, 0, None, False),
    ("fp32", 0, 0.0011, None, False),
    ("fp16", 1, 0.01, None, True),
    ("fp16", 0, 0.02, 0.01, True),
    ("fp16", 0, 0.021, 0.01, False),
    ("fp16", 0, 0.02, np.inf, False),
    ("fp16", 1.1, 0.02, 0.01, False),  # the drift of the score does not change the limit of the box
])
def test_the_export_limits(precision: str, box: float, score: float, drift: float | None, result: bool) -> None:
    moved = None if drift is None else {"coco": image(0.1, drift), "flat": image(9, 9)}
    assert check_export({"coco": image(box, score)}, precision, moved, False)["pass"] is result


def test_a_drift_that_is_a_clear_difference_is_no_drift_and_a_missing_drift_is_an_error() -> None:
    assert not check_export({"coco": image(0, 0.02)}, "fp16", {"coco": image(0, 0.02)}, True)["pass"]
    with pytest.raises(ValueError, match="--drift"):
        check_export({"coco": image(0, 0.02)}, "fp16", None, False)


def test_the_made_image_does_not_lower_the_95_point() -> None:
    images = {"coco": image(2, 0, 1), "flat": image(0, 0, 99)}
    assert not check_export(images, "fp16", {"coco": image(0, 0)}, False)["pass"]


def test_a_clear_difference() -> None:
    assert clear_difference([image(5, 0.05)])["pass"]  # a box that moves fails only when its overlap is also below 0.9
    assert not clear_difference([image(0, 0.051)])["pass"]
    assert clear_difference([image(0, 0, 9)._replace(failed=1, box=[0.0] * 10)])["pass"]
    assert not clear_difference([image(0, 0, 8)._replace(failed=2, box=[0.0] * 10)])["pass"]
    assert not clear_difference([])["pass"]
    assert compare_image(rows([[0, 0, 10, 10]], [0.9], [1]), rows([[0, 0, 10, 11.5]], [0.9], [1]), SCALE, 0.5).failed == 1


def run(**change: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return the arrays of `host` and of `reference` for one image, with no difference. `change` replaces an array."""
    host, reference = {"coco/image": np.zeros((192, 192, 3), np.uint8)}, {"coco/input": np.zeros((3, SIDE, SIDE), np.float32)}
    for precision in ("fp32", "fp16"):
        host |= {f"{precision}/threads": np.array(1), f"coco/{precision}/input": np.zeros((3, SIDE, SIDE), np.float32)}
        host |= {f"coco/{precision}/package/{name}": array for name, array in rows().items()}
    for name in ("final", "accepted", "fp32", "fp16"):
        reference |= {f"coco/{name}/{array}": values for array, values in rows().items()}
    for name, value in change.items():
        (host if name in host else reference)[name] = value
    return host, reference


class Arrays(dict):
    files = property(list)


@pytest.mark.parametrize(("name", "value", "wrong"), [
    (None, None, set()),
    ("coco/fp32/input", np.full((3, SIDE, SIDE), 1e-3, np.float32), {"input"}),
    ("coco/accepted/scores", np.array([0.9005, 0.8], np.float32), {"accepted"}),  # the limit of the gate moves with it
    ("coco/final/scores", np.array([0.9, 0.4], np.float32), {"accepted", "fp32 clear", "fp16 clear"}),  # an accepted step that adds a detection
    ("coco/fp32/boxes", np.array(BOXES) + 0.03, {"fp32 export"}),
    ("coco/fp32/package/boxes", np.array(BOXES) + 1e-3, {"fp32 gate"}),
    ("coco/fp16/package/scores", np.array([0.9, 0.4]), {"fp16 gate"}),
    ("coco/fp16/classes", np.array([1, 2]), {"fp16 export", "fp16 clear"}),
])
def test_each_check_finds_its_own_fault(name: str | None, value: Any, wrong: set[str]) -> None:
    host, reference = run(**({name: value} if name else {}))
    reference |= {f"coco/{side}/{array}": values for side in ("drift32", "drift16") for array, values in rows().items()}
    report, _ = compare_size(Arrays(host), Arrays(reference), 0.5)
    failed = {part for part in ("input", "accepted") if not report[part]["pass"]}
    failed |= {f"{precision} {part}" for precision in ("fp32", "fp16") for part in ("export", "clear", "gate") if not report[precision][part]["pass"]}
    assert failed == wrong and report["pass"] is not bool(wrong)


def test_the_array_file_has_the_100_best_rows_and_a_tie_goes_by_the_index() -> None:
    labels = np.zeros((300, 91), np.float32)
    labels[250, 7], labels[40, 3], labels[30, 3] = 14, np.nextafter(np.float32(12), np.float32(13)), 12  # one score, two logits
    assert sigmoid(labels)[40, 3] == sigmoid(labels)[30, 3]
    host = {"coco/fp32/labels": labels, "coco/fp32/dets": np.arange(1200, dtype=np.float32).reshape(300, 4)}
    sides = {"coco": {"final": rows(scores=[0.9, 0.4]), "accepted": rows(scores=[0.8, 0.6])}}
    arrays = array_file(host, sides, "fp32", 0.5)
    assert arrays["coco__raw_rows"].tolist() == [250, 30, 40, *range(30), *range(31, 40), *range(41, 99)][:100]
    assert arrays["coco__raw_dets"][0].tolist() == [1000, 1001, 1002, 1003] and arrays["coco__raw_labels"].shape == (100, 91)
    assert (len(arrays["coco__final_scores"]), len(arrays["coco__accepted_scores"])) == (1, 2)
    assert {name: arrays[f"coco__final_{name}"].dtype.name for name in ("boxes", "scores", "classes")} == {"boxes": "float32", "scores": "float32", "classes": "int32"}


def test_image_paths_reads_the_list_of_skellyspecs_and_checks_each_hash(tmp_path: Path) -> None:
    path, listing = tmp_path / "000000000007.jpg", tmp_path / "parity-images.yaml"
    path.write_bytes(b"an image")
    listing.write_text(f"parity_images_format: 1\nimages:\n  - key: grey\n    id: 7\n    sha256: {sha256(path)}\n", encoding="utf-8")
    assert image_paths(listing, tmp_path) == {"grey": path}
    path.write_bytes(b"an other image")
    with pytest.raises(ValueError, match="does not have the SHA-256 of the list"):
        image_paths(listing, tmp_path)


def test_the_manifest_names_each_file_and_refuses_a_size_that_failed(tmp_path: Path) -> None:
    part = {"export": {"final_limit": {"box": 0.01, "score": 0.001}}, "inputs": {"grey": "b" * 64, "flat": "c" * 64}}
    report = {"pass": True, "side": 400, "fp32": part, "fp16": part}
    for precision in ("fp32", "fp16"):
        (tmp_path / f"nano.{precision}.npz").write_bytes(precision.encode())
    images = [{"key": "grey", "id": 7, "sha256": "a" * 64, "case": "a field that the manifest does not have"}]
    data = manifest(tmp_path, {"nano": report}, images, "d" * 40, {"library": "rfdetr", "version": "1"}, "2")
    assert [image["key"] for image in data["images"]] == ["grey", "flat"] and "case" not in data["images"][0]
    assert [file["path"] for file in data["files"]] == ["nano.fp32.npz", "nano.fp16.npz"]
    assert data["files"][0]["sha256"] == sha256(tmp_path / "nano.fp32.npz")
    assert data["files"][0]["raw_limit"] == {"dets": 0.05 / 400, "labels": 0.0001} and data["files"][0]["final_limit"] == {"box": 0.01, "score": 0.001}
    with pytest.raises(ValueError, match="failed for: nano"):
        manifest(tmp_path, {"nano": {**report, "pass": False}}, images, "d" * 40, {"library": "rfdetr", "version": "1"}, "2")

"""The parity check: a wrong result must fail it. No test needs an ONNX file or an image of a dataset."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from skellytracker.core.detectors.catalog import load_detector_sidecar
from skellytracker.core.detectors.generic import GenericObjectDetector
from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor

from roboflow_exporter.artifacts import sha256
from roboflow_exporter.families.rfdetr import CLASSES, LOGITS, QUERIES
from roboflow_exporter.parity.compare import compare_image, summary
from roboflow_exporter.parity.pairing import pair
from roboflow_exporter.parity.reference import image_paths
from roboflow_exporter.sidecar.writer import project_version

BOXES = np.array([[0, 0, 10, 10], [50, 50, 60, 60.0]])


def test_pair_matches_by_class_and_reports_the_rows_with_no_pair() -> None:
    expected = (BOXES, np.array([0.9, 0.8]), ["person", "dog"])
    found = (BOXES[::-1] + 0.5, np.array([0.7, 0.88]), ["cat", "person"])
    box, score, unpaired = pair(expected, found, np.full(4, 2.0))
    assert (box, round(score, 6), unpaired) == (1.0, 0.02, [0.8, 0.7])


@pytest.mark.parametrize("wrong", ["box", "score"])
def test_a_value_that_is_not_a_number_is_not_in_a_limit(wrong: str) -> None:
    boxes, scores = BOXES.copy(), np.array([0.9, 0.8])
    expected = (BOXES, scores.copy(), ["person", "person"])
    assert pair(expected, (boxes, scores, expected[2]), np.ones(4)).within(0, 0, 0.5)
    (boxes[0] if wrong == "box" else scores)[0] = np.nan
    assert not pair(expected, (boxes, scores, expected[2]), np.ones(4)).within(1e9, 0.1, 0.5)


def test_an_unpaired_row_passes_only_near_min_score() -> None:
    nothing = (np.empty((0, 4)), np.empty(0), [])
    for score, result in ((0.5009, True), (0.6, False)):
        assert pair((BOXES[:1], np.array([score]), ["person"]), nothing, np.ones(4)).within(1, 2e-3, 0.5) is result


class Session:
    """A session with one detection of a dog. `moved` is the call that moves its box by 0.384 px of the model input."""

    def __init__(self, moved: int = -1) -> None:
        self.calls, self.moved = 0, moved

    def get_inputs(self) -> list:
        return [SimpleNamespace(name="input", shape=[3, 3, 384, 384])]

    def get_outputs(self) -> list:
        return [SimpleNamespace(name=name) for name in ("dets", "labels")]

    def run(self, names: list[str] | None, _feeds: dict) -> list[np.ndarray]:
        dets, labels = np.zeros((3, QUERIES, 4), np.float32), np.full((3, QUERIES, LOGITS), -9, np.float32)
        dets[:, 7], labels[:, 7, CLASSES.index("dog")] = [0.5 + 1e-3 * (self.calls == self.moved), 0.5, 0.25, 0.5], 2
        self.calls += 1
        return [{"dets": dets, "labels": labels}[name] for name in names or ("dets", "labels")]


@pytest.mark.parametrize(("call", "wrong"), [(-1, None), (0, "export"), (1, "chain")])
def test_compare_image_fails_when_the_file_or_the_host_gives_an_other_box(call: int, wrong: str | None) -> None:
    root = Path(__file__).parents[1] / "exports"
    sidecar = load_detector_sidecar(f"rfdetr@roboflow-exporter=={project_version()}", root)
    preprocessor = BatchPreprocessor(sidecar, "nano", "fp32")
    image = np.random.default_rng(0).integers(0, 256, (240, 320, 3), np.uint8)
    item = {
        "image": image, "input": preprocessor.preprocess([image])[0][0].copy(), "boxes": np.array([[120, 60, 200, 180.0]]),
        "scores": np.array([1 / (1 + np.exp(-2.0))]), "names": np.array(["dog"]),
    }
    row = compare_image(GenericObjectDetector(sidecar, "nano", "fp32", Session(call)), preprocessor, item)
    assert row["pass"] is (wrong is None) and row["rows"] == 1
    assert {part: round(row[part].box, 2) for part in ("export", "chain")} == {part: 0.38 * (part == wrong) for part in ("export", "chain")}
    assert summary([row]).startswith("PASS 1 images, 1 detections;" if wrong is None else "FAIL")
    item["input"] = item["input"] + 1e-2
    assert not compare_image(GenericObjectDetector(sidecar, "nano", "fp32", Session()), preprocessor, item)["pass"]


def test_image_paths_reads_the_list_of_skellyspecs_and_checks_each_hash(tmp_path: Path) -> None:
    path, listing = tmp_path / "000000000007.jpg", tmp_path / "parity-images.yaml"
    path.write_bytes(b"an image")
    listing.write_text(f"parity_images_format: 1\nimages:\n  - key: grey\n    id: 7\n    sha256: {sha256(path)}\n", encoding="utf-8")
    assert image_paths(listing, tmp_path) == {"grey": path}
    path.write_bytes(b"an other image")
    with pytest.raises(ValueError, match="does not have the SHA-256 of the list"):
        image_paths(listing, tmp_path)

"""The comparison of the converted files with the upstream model, on one picture."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import onnxruntime
from freemocap_plugin_kit import PluginError
from PIL import Image, ImageDraw, ImageOps

MIN_SCORE = 0.5
"""The score of a detection. A weaker row is a guess, and also a good file can give it an other box (ADR-R71A)."""


class Difference(NamedTuple):
    box: float
    """The largest difference of a box side, in pixels of the model input."""
    score: float

    def within(self, limit: Difference) -> bool:
        return self.box <= limit.box and self.score <= limit.score  # a NaN is in no limit


LIMITS = {"fp32": Difference(0.5, 0.01), "fp16": Difference(10, 0.4)}
"""Far above the difference of a good file: they must find a damaged file, and never refuse a good one (ADR-R71A)."""


def views(picture: Path | None) -> list[np.ndarray]:
    """Return the picture, its mirror image and the picture upside down. Without a picture, use the photo of a person in matplotlib."""
    if picture is None:
        from matplotlib import cbook

        picture = Path(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False))
    with Image.open(picture) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    image.thumbnail((1280, 1280))
    pixels = np.asarray(image)
    return [pixels, pixels[:, ::-1].copy(), pixels[::-1].copy()]


def result(dets: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the boxes and the scores of the raw outputs of one image."""
    return dets, 1 / (1 + np.exp(-labels.astype(np.float64)))


def of_each_detection(one: tuple[np.ndarray, np.ndarray], other: tuple[np.ndarray, np.ndarray], side: int) -> list[Difference]:
    """Compare each detection of `one` with the nearest row of `other`. The rows have no fixed order."""
    found = []
    for row in np.flatnonzero(one[1].max(axis=1) >= MIN_SCORE):
        box = np.abs(other[0] - one[0][row]).max(axis=1) * side
        score = np.abs(other[1] - one[1][row]).max(axis=1)
        near = np.argmin(box + 100 * score)
        found.append(Difference(float(box[near]), float(score[near])))
    return found


def run(path: Path, tensors: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the result of a file for each image."""
    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3  # a warning for each float16 operator with no CPU kernel
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return [result(*one) for one in zip(*session.run(["dets", "labels"], {"input": tensors}), strict=True)]


def difference(expected: Sequence[tuple], found: Sequence[tuple], side: int) -> Difference | None:
    """Return the largest difference, or None when there is no detection to compare.

    It compares in the two directions: a file must not lose a detection, and must not add one.
    """
    if not all(np.isfinite(array).all() for one in found for array in one):
        return Difference(np.nan, np.nan)
    pairs = [one for images in zip(expected, found, strict=True) for pair in (images, images[::-1]) for one in of_each_detection(*pair, side)]
    return Difference(*np.max(pairs, axis=0).tolist()) if pairs else None


def remove_bad_files(host: Any, files: dict[tuple[int, str], Path], wanted: Sequence[Mapping[str, np.ndarray]], side: int) -> list[tuple]:
    """Compare each file with the results of `upstream.predict`. Remove a bad fp16 file. Return the results of the fp32 file."""
    tensors = np.stack([one["input"] for one in wanted])
    expected = [result(one["dets"], one["labels"]) for one in wanted]
    results, texts = {}, []
    for (batch, precision), path in list(files.items()):
        results[precision] = run(path, tensors)
        found = difference(expected, results[precision], side)
        if found is None:
            continue
        if found.within(LIMITS[precision]):
            texts.append(f"{found.box:.3f} pixels and {found.score:.2%} score in the {precision} file")
        elif precision == "fp32":
            raise PluginError("The converted model does not find the same things as the original model, so nothing was imported. Tell the authors of this plugin.")
        else:
            path.unlink()
            del files[batch, precision]
            host.notice("The small fp16 file does not find the same things as the original model. It was left out. FreeMoCap uses the fp32 file.")
    if texts:
        host.notice(f"The converted model finds the same things as the original model. The largest difference: {', '.join(texts)}.")
    else:
        host.notice("The model found nothing in the test picture, so the plugin could not compare the converted model with the original. "
                    "To compare them, import the model again with a picture that shows what it finds.")
    return results["fp32"]


def draw(image: np.ndarray, found: tuple[np.ndarray, np.ndarray], classes: Sequence[str | None], path: Path) -> None:
    """Write the image with the detections of a file."""
    height, width = image.shape[:2]
    picture = Image.fromarray(image)
    pen = ImageDraw.Draw(picture)
    for (x, y, w, h), scores in zip(*found, strict=True):
        slot = int(scores.argmax())
        if scores[slot] < MIN_SCORE or not classes[slot]:
            continue
        corners = [(x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height]
        pen.rectangle(corners, outline="red", width=3)
        pen.text((corners[0], max(corners[1], 20)), f"{classes[slot]} {scores[slot]:.0%}", anchor="lb", fill="white", font_size=16, stroke_width=2, stroke_fill="black")
    picture.save(path)

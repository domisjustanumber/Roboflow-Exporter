"""Pair the detections of two results."""
from __future__ import annotations

import numpy as np


def pair(expected: tuple, found: tuple, scale: np.ndarray) -> tuple[float, float, list[float]]:
    """Pair the rows of one class by the nearest box. Return the largest box and score difference, and the scores with no pair.

    A result is (boxes, scores, names). `scale` changes source pixels to model-input pixels.
    """
    boxes, scores, names = found
    free, box, score, alone = set(range(len(scores))), 0.0, 0.0, []
    for one, value, name in zip(*expected, strict=True):
        rows = [row for row in free if names[row] == name]
        distances = [float(np.abs((boxes[row] - one) * scale).max()) for row in rows]
        if not rows or min(distances) > 8:  # the nearest box is an other object
            alone.append(float(value))
            continue
        row = rows[int(np.argmin(distances))]
        free.remove(row)
        box, score = max(box, min(distances)), max(score, abs(float(scores[row]) - float(value)))
    return box, score, alone + [float(scores[row]) for row in free]

"""Pair the detections of two results."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

OTHER_OBJECT = 8
"""Two boxes that differ by more than this, in model-input pixels, are two objects."""


class Difference(NamedTuple):
    box: float
    """The largest box difference of a pair, in model-input pixels."""
    score: float
    unpaired: list[float]
    """The scores of the rows with no pair."""

    def within(self, box: float, score: float, min_score: float) -> bool:
        """A row that only one side has passes when its score is within the score limit of `min_score`."""
        return self.box <= box and self.score <= score and all(abs(one - min_score) <= score for one in self.unpaired)


def pair(expected: tuple, found: tuple, scale: np.ndarray) -> Difference:
    """Pair the rows of one class by the nearest box.

    A result is (boxes, scores, names). `scale` changes source pixels to model-input pixels. A box or a score
    that is not a number is never a match: `np.maximum` keeps the NaN, and a NaN is not within a limit.
    """
    boxes, scores, names = found
    free, box, score, unpaired = set(range(len(scores))), 0.0, 0.0, []
    for one, value, name in zip(*expected, strict=True):
        distances = {row: float(np.abs((boxes[row] - one) * scale).max()) for row in free if names[row] == name}
        near = {row: distance for row, distance in distances.items() if distance <= OTHER_OBJECT}
        if not near:
            unpaired.append(float(value))
            continue
        row = min(near, key=near.__getitem__)
        free.remove(row)
        box, score = max(box, near[row]), float(np.maximum(score, abs(float(scores[row]) - float(value))))
    return Difference(box, score, unpaired + [float(scores[row]) for row in free])

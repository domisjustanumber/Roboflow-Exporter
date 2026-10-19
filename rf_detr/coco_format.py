"""Convert raw Python RF-DETR outputs to COCO detection records.

This is intentionally an independent copy of the decode rules in
``onnx_runtime/convert_rf_detr_coco.py``. The two sides cover different runtimes and are kept in
lockstep by review; there is no runtime cross-check.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEFAULT_NUM_SELECT = 300


def _exclude_background_class(
    scores_all: NDArray[np.floating],
    background_class_id: int | None,
) -> tuple[NDArray[np.floating], NDArray[np.int64]]:
    if scores_all.ndim != 2:
        raise ValueError(f"scores_all must have shape (Q, C); got {scores_all.shape}")
    num_classes = scores_all.shape[1]
    class_ids = np.arange(num_classes, dtype=np.int64)
    if background_class_id is None:
        return scores_all, class_ids
    if isinstance(background_class_id, bool) or not isinstance(background_class_id, (int, np.integer)):
        raise TypeError("background_class_id must be an int or None")
    if not -num_classes <= background_class_id < num_classes:
        raise ValueError(
            f"background_class_id must index one of {num_classes} exported class slots; "
            f"got {background_class_id}"
        )
    foreground = class_ids != background_class_id % num_classes
    return scores_all[:, foreground], class_ids[foreground]


def _select_topk_multiclass(
    scores_all: NDArray[np.floating],
    threshold: float,
    num_select: int = DEFAULT_NUM_SELECT,
) -> tuple[NDArray[np.floating], NDArray[np.int64], NDArray[np.int64]]:
    if scores_all.ndim != 2:
        raise ValueError(f"scores_all must have shape (Q, C); got {scores_all.shape}")
    if num_select < 0:
        raise ValueError(f"num_select must be non-negative; got {num_select}")
    num_classes = scores_all.shape[1]
    flat_scores = scores_all.reshape(-1)
    if num_select == 0 or flat_scores.size == 0:
        return (
            flat_scores[:0],
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )
    top_idx = np.lexsort((np.arange(flat_scores.size, dtype=np.int64), -flat_scores))[
        : min(num_select, flat_scores.size)
    ]
    scores = flat_scores[top_idx]
    queries = top_idx // num_classes
    labels = top_idx % num_classes
    keep = scores > threshold
    return scores[keep], labels[keep], queries[keep]


def _sigmoid(logits: NDArray[np.floating]) -> NDArray[np.floating]:
    one = np.asarray(1, dtype=logits.dtype)
    return one / (one + np.exp(-logits.clip(-88, 88)))


def _original_sizes_list(
    original_sizes: Sequence[tuple[int, int]] | tuple[int, int],
) -> list[tuple[int, int]]:
    if (
        len(original_sizes) == 2
        and all(isinstance(value, (int, float)) for value in original_sizes)
    ):
        return [(int(original_sizes[0]), int(original_sizes[1]))]
    return [(int(size[0]), int(size[1])) for size in original_sizes]  # type: ignore[union-attr]


def convert_python_outputs(
    raw_outputs: Mapping[str, NDArray[np.floating]] | Sequence[NDArray[np.floating]],
    *,
    image_ids: Sequence[int],
    original_sizes: Sequence[tuple[int, int]] | tuple[int, int],
    threshold: float = 0.0,
    num_select: int = DEFAULT_NUM_SELECT,
    background_class_id: int | None = None,
) -> list[dict[str, Any]]:
    """Decode raw Python outputs into ``{image_id, category_id, bbox, score}`` records."""
    if isinstance(raw_outputs, Mapping):
        if "dets" not in raw_outputs or "labels" not in raw_outputs:
            raise ValueError(f"raw outputs are {sorted(raw_outputs)}; expected 'dets' and 'labels'")
        boxes = np.asarray(raw_outputs["dets"])
        logits = np.asarray(raw_outputs["labels"])
    else:
        if len(raw_outputs) != 2:
            raise ValueError(f"expected two raw tensors, got {len(raw_outputs)}")
        boxes = np.asarray(raw_outputs[0])
        logits = np.asarray(raw_outputs[1])

    if boxes.ndim != 3 or boxes.shape[-1] != 4:
        raise ValueError(f"dets must have shape (B, Q, 4); got {boxes.shape}")
    if logits.ndim != 3:
        raise ValueError(f"labels must have shape (B, Q, C); got {logits.shape}")
    if boxes.shape[0] != logits.shape[0]:
        raise ValueError(f"batch mismatch: dets {boxes.shape[0]} vs labels {logits.shape[0]}")
    if boxes.shape[1] != logits.shape[1]:
        raise ValueError(f"query mismatch: dets {boxes.shape[1]} vs labels {logits.shape[1]}")

    sizes = _original_sizes_list(original_sizes)
    ids = [int(image_id) for image_id in image_ids]
    if len(ids) != boxes.shape[0]:
        raise ValueError(f"expected {boxes.shape[0]} image ids, got {len(ids)}")
    if len(sizes) != boxes.shape[0]:
        raise ValueError(f"expected {boxes.shape[0]} original sizes, got {len(sizes)}")

    records: list[dict[str, Any]] = []
    for row, (image_id, (width, height)) in enumerate(zip(ids, sizes, strict=True)):
        boxes_cwh = np.asarray(boxes[row], dtype=np.float32)
        logits_row = np.asarray(logits[row], dtype=np.float32)
        scores_all, class_ids = _exclude_background_class(
            _sigmoid(logits_row), background_class_id
        )
        scores, labels, queries = _select_topk_multiclass(scores_all, threshold, num_select)
        if scores.size == 0:
            continue
        cx, cy, bw, bh = boxes_cwh[queries].T
        scale = np.array([width, height, width, height], dtype=np.float32)
        xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        xyxy = np.clip(xyxy * scale, 0.0, scale)
        xywh = np.stack(
            [xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]],
            axis=1,
        )
        for score, label, box in zip(scores, labels, xywh, strict=True):
            records.append(
                {
                    "image_id": image_id,
                    "category_id": int(class_ids[label]),
                    "bbox": [float(value) for value in box],
                    "score": float(score),
                }
            )
    return records


__all__ = ["DEFAULT_NUM_SELECT", "convert_python_outputs"]

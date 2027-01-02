"""Compare each exported file with the original model, and write the array files. This is step 3 of 3, in the main environment:

    uv run python -m roboflow_exporter.parity.compare rfdetr nano --out temp/parity

The limits are those of "The comparison with the original" and "The gate on the reference files" of
`model-sidecars/model-addition-workflow/parity.md` of skellyspecs. Do not make one larger for a file that fails:

- export: an ONNX file against upstream, the two on the input tensor of the package and with its sigmoid.
- clear difference: an ONNX file against the unchanged upstream library on the image.
- gate: the package against upstream. Its limit is the export error, with no margin.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from roboflow_exporter.artifacts import PRECISIONS
from roboflow_exporter.parity import sigmoid

EXPORT_LIMITS = {"box": 0.05, "score": 0.001}
"""fp32: for each value. The box is in pixels of the model input."""
P95_LIMITS = {"box": 1.0, "score": 0.01}
"""fp16: for the 95 % point of the dataset images. Two times the drift of upstream in float16 replaces a limit that a kind is above."""
ACCEPTED_EFFECT = {"box": 0.04, "score": 0.0004}
"""The user accepted this effect of the resize and of the sigmoid (ADR-8X7D)."""
PIXEL_LIMIT = 0.05
"""The limit of an input tensor against the tensor of upstream, on the 0-255 scale."""
IMAGENET_STD = np.array([0.229, 0.224, 0.225])[:, None, None]
MEAN_SCORE, FAILED_SHARE = 0.05, 0.1
RAW_ROWS = 100
ARRAY_FILE_LIMIT = 512 * 1024

Rows = dict[str, np.ndarray]
"""`boxes` (xyxy in source pixels), `scores` and `classes` of one image."""


class Image(NamedTuple):
    """The differences of one image. A detection that only one side keeps is infinite in `box` and `score`."""

    box: list[float]
    score: list[float]
    moved: list[float]
    """For each detection that only one side keeps: the score difference from the same row of the other side, below the threshold."""
    alone: list[float]
    """The score of each of these detections."""
    failed: int
    """The positions that fail the clear-difference check."""


def iou(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    low, high = np.maximum(one[:, None, :2], other[None, :, :2]), np.minimum(one[:, None, 2:], other[None, :, 2:])
    shared = np.prod(np.clip(high - low, 0, None), axis=2)
    area_one, area_other = (np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) for boxes in (one, other))
    union = area_one[:, None] + area_other[None] - shared
    return np.divide(shared, union, out=np.zeros_like(shared), where=union > 0)


def overlaps(one: Rows, other: Rows) -> np.ndarray:
    """Return the IoU of each two rows, 0 for two classes."""
    return iou(one["boxes"].astype(np.float64), other["boxes"].astype(np.float64)) * (one["classes"][:, None] == other["classes"][None])


def compare_image(expected: Rows, found: Rows, scale: np.ndarray, min_score: float) -> Image:
    """Pair the rows of one class one to one, the largest IoU first. `scale` changes source pixels to model-input pixels."""
    sides = [{name: values[side["scores"] > min_score] for name, values in side.items()} for side in (expected, found)]
    table = overlaps(*sides)
    box, score, failed, free = [], [], 0, [set(range(len(side["scores"]))) for side in sides]
    while table.size and table.max() > 0:
        one, other = (int(index) for index in np.unravel_index(table.argmax(), table.shape))
        box.append(float((np.abs(sides[0]["boxes"][one].astype(np.float64) - sides[1]["boxes"][other]) * scale).max()))
        score.append(abs(float(sides[0]["scores"][one]) - float(sides[1]["scores"][other])))
        failed += bool(table[one, other] < 0.9 and box[-1] > 1)
        free[0].remove(one)
        free[1].remove(other)
        table[one], table[:, other] = 0, 0
    moved, alone = [], []
    for side, every in ((0, found), (1, expected)):
        for row in free[side]:
            mine = {name: values[row:row + 1] for name, values in sides[side].items()}
            near = overlaps(mine, every)[0]
            alone.append(float(mine["scores"][0]))
            moved.append(abs(alone[-1] - float(every["scores"][near.argmax()])) if near.size and near.max() > 0.9 else np.inf)
    nothing = [np.inf] * len(alone)
    return Image(box + nothing, score + nothing, moved, alone, failed + len(alone))


def values(images: Sequence[Image], kind: str) -> np.ndarray:
    return np.array([value for image in images for value in getattr(image, kind)])


def point_95(found: np.ndarray) -> float:
    """Return the smallest number that at least 95 % of the values do not exceed."""
    return float(np.sort(found)[-(-95 * len(found) // 100) - 1]) if len(found) else 0.0


def largest(found: np.ndarray) -> float:
    """Return the largest value of the pairs."""
    return float(found[np.isfinite(found)].max(initial=0))


def final_limit(images: Sequence[Image]) -> dict[str, float]:
    """Return the export error. The score includes each row that moved across the threshold."""
    return {"box": largest(values(images, "box")), "score": max(largest(values(images, "score")), float(values(images, "moved").max(initial=0)))}


def clear_difference(images: Sequence[Image]) -> dict[str, Any]:
    scores, positions, failed = values(images, "score"), len(values(images, "box")), sum(image.failed for image in images)
    pairs = scores[np.isfinite(scores)]
    mean, share = (float(pairs.mean()), failed / positions) if len(pairs) else (np.inf, 1.0)
    return {"mean_score": mean, "failed": failed, "positions": positions, "pass": mean <= MEAN_SCORE and share <= FAILED_SHARE}


def check_gate(images: Sequence[Image], limit: dict[str, float], side: int, min_score: float) -> dict[str, Any]:
    """Compare the package with upstream. A box has one float32 step at the model input more. A score has no allowance."""
    allowance = float(np.spacing(np.float32(side)))
    found = {kind: largest(values(images, kind)) for kind in ("box", "score")}
    alone = all(abs(score - min_score) <= limit["score"] for image in images for score in image.alone)
    return {**found, "pass": found["box"] <= limit["box"] + allowance and found["score"] <= limit["score"] and alone}


def check_export(images: dict[str, Image], precision: str, drift: dict[str, Image] | None, clear_drift: bool) -> dict[str, Any]:
    """Compare an ONNX file with upstream. `drift` is upstream in float16 against float32, and `clear_drift` its clear difference."""
    dataset = [image for key, image in images.items() if key != "flat"]
    result: dict[str, Any] = {"final_limit": final_limit(list(images.values())), "detections": len(values(dataset, "box")), "alone": len(values(dataset, "alone"))}
    passes = []
    for kind in ("box", "score"):
        result[kind] = {"p95": point_95(values(dataset, kind)), "largest": result["final_limit"][kind]}
        if precision == "fp32":
            passes.append(result[kind]["largest"] <= EXPORT_LIMITS[kind])
            continue
        limit = P95_LIMITS[kind]
        if result[kind]["p95"] > limit:
            if drift is None:
                raise ValueError(f"the {kind} of {precision} is above its limit: run reference.py with --drift")
            result[kind]["drift_p95"] = moved = point_95(values([image for key, image in drift.items() if key != "flat"], kind))
            limit = 2 * moved if np.isfinite(moved) and not clear_drift else limit
        passes.append(result[kind]["p95"] <= limit)
    return {**result, "pass": all(passes)}


def array_file(host: Any, sides: dict[str, dict[str, Rows]], precision: str, min_score: float) -> dict[str, np.ndarray]:
    """Return the arrays of one size and precision. The raw rows are the rows with the highest class score, a tie by the index."""
    arrays = {}
    for key, rows in sides.items():
        labels = host[f"{key}/{precision}/labels"]
        order = np.argsort(-sigmoid(labels).max(axis=1), kind="stable")[:RAW_ROWS]
        arrays |= {f"{key}__raw_rows": order.astype(np.int32), **{f"{key}__raw_{name}": host[f"{key}/{precision}/{name}"][order] for name in ("dets", "labels")}}
        for side in ("final", "accepted"):
            kept = rows[side]["scores"] > min_score
            arrays |= {f"{key}__{side}_{name}": rows[side][name][kept].astype(dtype) for name, dtype in (("boxes", np.float32), ("scores", np.float32), ("classes", np.int32))}
    return arrays


def compare_size(host: Any, reference: Any, min_score: float) -> tuple[dict[str, Any], dict[str, dict[str, Rows]]]:
    """Return the report of one size, and the detections of each side of each image."""
    keys = [name.removesuffix("/image") for name in host.files if name.endswith("/image")]
    side = host[f"{keys[0]}/fp32/input"].shape[-1]
    scales = {key: np.tile(side / np.array(host[f"{key}/image"].shape[1::-1]), 2) for key in keys}
    names = ("final", "accepted", *PRECISIONS, *(("drift32", "drift16") if f"{keys[0]}/drift16/boxes" in reference.files else ()))
    sides = {key: {name: {array: reference[f"{key}/{name}/{array}"] for array in ("boxes", "scores", "classes")} for name in names} for key in keys}
    for key, precision in ((key, precision) for key in keys for precision in PRECISIONS):
        sides[key][f"package {precision}"] = {array: host[f"{key}/{precision}/package/{array}"] for array in ("boxes", "scores", "classes")}

    def compare(expected: str, found: str) -> dict[str, Image]:
        return {key: compare_image(rows[expected], rows[found], scales[key], min_score) for key, rows in sides.items()}

    def clear(images: dict[str, Image]) -> dict[str, Any]:
        """The dataset images alone, and all images, must each pass."""
        dataset, every = (clear_difference([image for key, image in images.items() if key != left_out]) for left_out in ("flat", None))
        return {**dataset, "pass": dataset["pass"] and every["pass"]}

    pixel = max(float((np.abs(host[f"{key}/{precision}/input"].astype(np.float64) - reference[f"{key}/input"]) * 255 * IMAGENET_STD).max()) for key in keys for precision in PRECISIONS)
    steps = list(compare("final", "accepted").values())
    effect, alone = final_limit(steps), sum(len(image.alone) for image in steps)
    report: dict[str, Any] = {"side": side, "input": {"largest": pixel, "pass": pixel <= PIXEL_LIMIT},
                              "accepted": {**effect, "alone": alone, "pass": not alone and all(effect[kind] <= limit for kind, limit in ACCEPTED_EFFECT.items())}}
    drift = compare("drift32", "drift16") if "drift16" in names else None
    clear_drift = drift is not None and not clear(drift)["pass"]
    for precision in PRECISIONS:
        export = check_export(compare("accepted", precision), precision, drift, clear_drift)
        report[precision] = {
            "threads": int(host[f"{precision}/threads"]), "export": export, "clear": clear(compare("final", precision)),
            "gate": check_gate(list(compare("accepted", f"package {precision}").values()), export["final_limit"], side, min_score),
        }
    report["pass"] = all(part["pass"] for part in (report["input"], report["accepted"], *(report[p][check] for p in PRECISIONS for check in ("export", "clear", "gate"))))
    return report, sides


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("size")
    parser.add_argument("--out", type=Path, required=True, help="the folder of host.py and reference.py")
    args = parser.parse_args()
    min_score = importlib.import_module(f"roboflow_exporter.families.{args.family}").SIDECAR["decode"]["min_score"]
    with np.load(args.out / f"{args.size}.host.npz") as host, np.load(args.out / f"{args.size}.reference.npz") as reference:
        report, sides = compare_size(host, reference, min_score)
        for precision in PRECISIONS:
            path = args.out / "parity" / f"{args.size}.{precision}.npz"
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, **array_file(host, sides, precision, min_score))
            if path.stat().st_size > ARRAY_FILE_LIMIT:
                raise ValueError(f"{path.name} is larger than {ARRAY_FILE_LIMIT} bytes")
            report[precision]["inputs"] = {key: hashlib.sha256(host[f"{key}/{precision}/input"].tobytes()).hexdigest() for key in sides}
    (args.out / f"{args.size}.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(args.size, "PASS" if report["pass"] else "FAIL", json.dumps({name: part for name, part in report.items() if name in ("input", "accepted")}))
    for precision in PRECISIONS:
        print(" ", precision, json.dumps({name: part for name, part in report[precision].items() if name != "inputs"}))
    sys.exit(not report["pass"])


if __name__ == "__main__":
    main()

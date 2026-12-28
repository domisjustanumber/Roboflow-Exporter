"""Compare skellytracker, which runs the sidecar, with the upstream result of `reference.py`.

    uv run python -m roboflow_exporter.parity.compare rfdetr nano --reference temp/parity --out temp/parity

The limits come from the sidecar spec, and the run does not set them:

- input: 0.05 on the 0-255 scale, the float32 limit of `pre.resize.interpolation`, divided by the smallest
  `imagenet` std.
- boxes and scores: `raw_limit` of `parity.md`, in model-input pixels. A row that only one side has passes when
  its score is within the score limit of `min_score`.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.generic import GenericObjectDetector
from skellytracker.core.detectors.generic.object_detector import decode_objects
from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor

from roboflow_exporter.parity.pairing import pair
from roboflow_exporter.sidecar.writer import SOURCE, project_version

INPUT_LIMIT = 0.05 / 57.12
LIMITS = {"fp32": {"box": 0.05, "score": 1e-4}, "fp16": {"box": 1.0, "score": 2e-3}}


def compare_image(detector: GenericObjectDetector, preprocessor: BatchPreprocessor, item: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compare one image. `export` is the ONNX file on the upstream tensor. `chain` is the host on the image."""
    sidecar = detector.sidecar
    batch, geometries = preprocessor.preprocess([item["image"]])
    difference = float(np.abs(batch[0] - item["input"]).max())
    names = [spec.name for spec in sidecar.outputs]
    tensor = np.repeat(item["input"][None], detector.session.get_inputs()[0].shape[0], axis=0).astype(np.float32)
    outputs = dict(zip(names, detector.session.run(names, {sidecar.input.name: tensor}), strict=True))
    height, width = item["image"].shape[:2]
    side_h, side_w = item["input"].shape[1:]
    scale = np.array([side_w / width, side_h / height] * 2)
    expected = (item["boxes"], item["scores"], item["names"].tolist())
    export, chain = (
        pair(expected, (found.boxes, found.scores, [detector.classes[index] for index in found.class_indices]), scale)
        for found in (decode_objects(outputs, sidecar, detector.decode, geometries)[0], detector.detect([item["image"]])[0])
    )
    limits = {**LIMITS[detector.precision], "min_score": detector.decode.min_score}
    return {
        "rows": len(item["scores"]), "input": difference, "export": export, "chain": chain,
        "pass": difference <= INPUT_LIMIT and export.within(**limits) and chain.within(**limits),
    }


def summary(rows: list[dict[str, Any]]) -> str:
    parts = (
        f"{part}: box {np.max([row[part].box for row in rows]):.4f} px, score {np.max([row[part].score for row in rows]):.1e},"
        f" unpaired {sum(len(row[part].unpaired) for row in rows)};"
        for part in ("export", "chain")
    )
    return " ".join([
        "PASS" if all(row["pass"] for row in rows) else "FAIL", f"{len(rows)} images, {sum(row['rows'] for row in rows)} detections;",
        f"input {np.max([row['input'] for row in rows]):.1e};", *parts,
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("size")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("exports"))
    parser.add_argument("--provider", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    model_id = importlib.import_module(f"roboflow_exporter.families.{args.family}").MODEL_ID
    items: dict[str, dict[str, np.ndarray]] = {}
    with np.load(args.reference / f"{args.size}.npz") as reference:
        for name in sorted(reference.files):
            key, array = name.split("/")
            items.setdefault(key, {})[array] = reference[name]
    report = {}
    for precision in LIMITS:
        detector = create_detector(
            f"{model_id}@{SOURCE}=={project_version()}", execution_provider=args.provider,
            size=args.size, precision=precision, user_root=args.root,
        )
        preprocessor = BatchPreprocessor(detector.sidecar, args.size, precision)
        rows = {f"{precision}/{key}": compare_image(detector, preprocessor, item) for key, item in items.items()}
        print(args.size, precision, summary(list(rows.values())))
        report |= rows
    (args.out / f"{args.size}.{args.provider}.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    sys.exit(not all(row["pass"] for row in report.values()))


if __name__ == "__main__":
    main()

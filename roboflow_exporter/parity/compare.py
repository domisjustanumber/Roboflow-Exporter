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

import numpy as np
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.generic.object_detector import decode_objects
from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor

from roboflow_exporter.parity.pairing import pair
from roboflow_exporter.sidecar.writer import SOURCE, project_version

INPUT_LIMIT = 0.05 / 57.12
LIMITS = {"fp32": {"box": 0.05, "score": 1e-4}, "fp16": {"box": 1.0, "score": 2e-3}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("size")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("exports"))
    parser.add_argument("--provider", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    values = importlib.import_module(f"roboflow_exporter.families.{args.family}")
    reference = np.load(args.reference / f"{args.size}.npz")
    keys = sorted({name.split("/")[0] for name in reference.files})
    side, report, passed = values.SIZES[args.size][1], {}, True
    for precision, limit in LIMITS.items():
        detector = create_detector(
            f"{values.MODEL_ID}@{SOURCE}=={project_version()}", execution_provider=args.provider,
            size=args.size, precision=precision, user_root=args.root,
        )
        sidecar, minimum = detector.sidecar, detector.decode.min_score
        preprocessor = BatchPreprocessor(sidecar, args.size, precision)
        for key in keys:
            item = {name: reference[f"{key}/{name}"] for name in ("image", "input", "dets", "labels", "boxes", "scores", "names")}
            batch, geometries = preprocessor.preprocess([item["image"]])
            scale = side / np.array([*item["image"].shape[1::-1]] * 2)
            expected = (item["boxes"], item["scores"], item["names"].tolist())

            def named(found: object) -> tuple:
                return found.boxes, found.scores, [detector.classes[index] for index in found.class_indices]

            # The export error: the ONNX file on the upstream tensor. The chain: the host on the image.
            tensor = np.repeat(item["input"][None], 3, axis=0).astype(np.float32)
            dets, labels = detector.session.run(["dets", "labels"], {"input": tensor})
            export = pair(expected, named(decode_objects({"dets": dets, "labels": labels}, sidecar, detector.decode, geometries)[0]), scale)
            chain = pair(expected, named(detector.detect([item["image"]])[0]), scale)
            difference = float(np.abs(batch[0] - item["input"]).max())
            good = difference <= INPUT_LIMIT and all(
                box <= limit["box"] and score <= limit["score"] and all(abs(one - minimum) <= limit["score"] for one in alone)
                for box, score, alone in (export, chain)
            )
            passed &= good
            report[f"{precision}/{key}"] = {"rows": len(item["scores"]), "input": difference, "export": export, "chain": chain, "pass": good}
        rows = [value for name, value in report.items() if name.startswith(precision)]
        print(
            args.size, precision, "PASS" if all(row["pass"] for row in rows) else "FAIL", f"{len(rows)} images, {sum(row['rows'] for row in rows)} detections;",
            f"input {max(row['input'] for row in rows):.1e};",
            *(f"{part}: box {max(row[part][0] for row in rows):.4f} px, score {max(row[part][1] for row in rows):.1e}, unpaired {sum(len(row[part][2]) for row in rows)};" for part in ("export", "chain")),
        )
    (args.out / f"{args.size}.{args.provider}.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    sys.exit(not passed)


if __name__ == "__main__":
    main()

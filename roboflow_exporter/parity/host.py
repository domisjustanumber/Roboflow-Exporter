"""Run skellytracker on each parity image. This is step 1 of 3. Run it in the main environment:

    uv run python -m roboflow_exporter.parity.host rfdetr nano --images <val2017> --list <parity-images.yaml> --out temp/parity

`--list` is `model-sidecars/model-addition-workflow/parity-images.yaml` of skellyspecs. The result is `<size>.host.npz`: each
image, its input tensor, the raw outputs of each ONNX file on that tensor, and the detections of the package.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import cv2
import numpy as np
import yaml
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.generic.inference import run_batches
from skellytracker.core.detectors.processing.pre.preprocess import BatchPreprocessor

from roboflow_exporter.artifacts import PRECISIONS, sha256
from roboflow_exporter.parity import FLAT, LOW_SCORE
from roboflow_exporter.sidecar.writer import SOURCE, project_version


def image_paths(listing: Path, folder: Path) -> dict[str, Path]:
    """Return the file of each image of the list, by its key. Each file must have the SHA-256 of the list."""
    paths = {}
    for item in yaml.safe_load(listing.read_text(encoding="utf-8"))["images"]:
        paths[item["key"]] = path = folder / f"{item['id']:012d}.jpg"
        if sha256(path) != item["sha256"]:
            raise ValueError(f"{path.name} does not have the SHA-256 of the list")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("size")
    parser.add_argument("--images", type=Path, required=True, help="the folder of COCO val2017")
    parser.add_argument("--list", type=Path, required=True, help="parity-images.yaml of skellyspecs")
    parser.add_argument("--root", type=Path, default=Path("exports"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model_id = importlib.import_module(f"roboflow_exporter.families.{args.family}").MODEL_ID
    images = {key: cv2.imread(str(path)) for key, path in image_paths(args.list, args.images).items()}
    width, height = FLAT["size"]
    images["flat"] = np.full((height, width, 3), FLAT["value"], np.uint8)  # an image with no detection
    arrays = {f"{key}/image": image for key, image in images.items()}
    for precision in PRECISIONS:
        detector = create_detector(
            f"{model_id}@{SOURCE}=={project_version()}", execution_provider="cpu", size=args.size, precision=precision, user_root=args.root,
        )
        tensors = BatchPreprocessor(detector.sidecar, args.size, precision).preprocess(list(images.values()))[0].copy()
        raw = run_batches(detector.session, detector.sidecar, tensors)
        found = detector.detect(list(images.values()), min_score=LOW_SCORE)
        arrays[f"{precision}/threads"] = np.array(detector.session.get_session_options().intra_op_num_threads)
        for row, key in enumerate(images):
            arrays |= {f"{key}/{precision}/input": tensors[row], f"{key}/{precision}/dets": raw["dets"][row], f"{key}/{precision}/labels": raw["labels"][row]}
            arrays |= {
                f"{key}/{precision}/package/{name}": np.asarray(values)
                for name, values in (("boxes", found[row].boxes), ("scores", found[row].scores), ("classes", found[row].class_indices))
            }
        detector.close()
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / f"{args.size}.host.npz", **arrays)
    print(args.size, len(images), "images")


if __name__ == "__main__":
    main()

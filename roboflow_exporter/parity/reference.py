"""Write the upstream result of each parity image: the input tensor, the raw outputs and the final detections.

`--list` is `model-sidecars/model-addition-workflow/parity-images.yaml` of skellyspecs. Run it in the export
environment:

    uv run --project export_env python -m roboflow_exporter.parity.reference rfdetr nano --images <val2017> --list <parity-images.yaml> --out temp/parity
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import yaml

from roboflow_exporter.artifacts import sha256


def image_paths(listing: Path, folder: Path) -> dict[str, Path]:
    """Return the file of each image of the list, by its key. Each file must have the SHA-256 of the list."""
    paths = {}
    for item in yaml.safe_load(listing.read_text(encoding="utf-8"))["images"]:
        paths[item["key"]] = path = folder / f"{item['id']:012d}.jpg"
        if sha256(path) != item["sha256"]:
            raise ValueError(f"{path.name} does not have the SHA-256 of the list")
    return paths


def main() -> None:
    from PIL import Image  # only the export environment has it

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("size")
    parser.add_argument("--images", type=Path, required=True, help="the folder of COCO val2017")
    parser.add_argument("--list", type=Path, required=True, help="parity-images.yaml of skellyspecs")
    parser.add_argument("--weights", type=Path, default=Path("model_cache"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    images = {key: np.asarray(Image.open(path).convert("RGB")) for key, path in image_paths(args.list, args.images).items()}
    images["flat"] = np.full((480, 640, 3), 114, np.uint8)  # an image with no detection
    upstream = importlib.import_module(f"roboflow_exporter.families.{args.family}.upstream")
    model = upstream.load(args.size, args.weights)
    arrays: dict[str, np.ndarray] = {}
    for key, image in images.items():
        arrays[f"{key}/image"] = image[..., ::-1]  # a host frame is BGR
        arrays |= {f"{key}/{name}": array for name, array in upstream.predict(model, image).items()}
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / f"{args.size}.npz", **arrays)
    print(args.size, len(images), "images")


if __name__ == "__main__":
    main()

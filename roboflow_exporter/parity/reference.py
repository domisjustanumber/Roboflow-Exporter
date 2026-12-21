"""Write the upstream result of each parity image: the input tensor, the raw outputs and the final detections.

Run it in the export environment:

    uv run --project export_env python -m roboflow_exporter.parity.reference rfdetr nano --images <val2017> --list <parity-images.yaml> --out temp/parity
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("size")
    parser.add_argument("--images", type=Path, required=True, help="the folder of COCO val2017")
    parser.add_argument("--list", type=Path, required=True, help="parity images as JSON: [{key, id, sha256}]")
    parser.add_argument("--weights", type=Path, default=Path("model_cache"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    upstream = importlib.import_module(f"roboflow_exporter.families.{args.family}.upstream")
    model = upstream.load(args.size, args.weights)
    arrays: dict[str, np.ndarray] = {}
    images = {}
    for item in json.loads(args.list.read_text(encoding="utf-8")):
        path = args.images / f"{item['id']:012d}.jpg"
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"{path.name} does not have the SHA-256 of the list")
        images[item["key"]] = np.asarray(Image.open(path).convert("RGB"))
    images["flat"] = np.full((480, 640, 3), 114, np.uint8)  # an image with no detection
    captured: dict[str, torch.Tensor] = {}

    def keep(_module: torch.nn.Module, inputs: tuple, outputs: dict) -> None:
        tensor = inputs[0]
        captured.update(input=getattr(tensor, "tensors", tensor), dets=outputs["pred_boxes"], labels=outputs["pred_logits"])

    model.model.model.register_forward_hook(keep)
    for key, image in images.items():
        captured.clear()
        found = model.predict(image, threshold=0.5, include_source_image=False)
        arrays[f"{key}/image"] = image[..., ::-1]  # a host frame is BGR
        for name in ("input", "dets", "labels"):
            arrays[f"{key}/{name}"] = captured[name][0].float().cpu().numpy()
        arrays[f"{key}/boxes"], arrays[f"{key}/scores"] = found.xyxy, found.confidence
        arrays[f"{key}/names"] = np.asarray(found.data.get("class_name", []), dtype="U32")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / f"{args.size}.npz", **arrays)
    print(args.size, len(images), "images")


if __name__ == "__main__":
    main()

"""Run the upstream library on the images and the tensors of `host`. This is step 2 of 3. Run it in the export environment:

    uv run --project export_env python -m roboflow_exporter.parity.reference rfdetr nano --out temp/parity

The result is `<size>.reference.npz`. It has these detections of each image:

- `final`: the unchanged upstream library on the image.
- `accepted`: upstream in float32, with the two accepted steps of the package: its input tensor, and its sigmoid.
- `fp32` and `fp16`: the same decode, on the raw outputs of each ONNX file.
- `drift32` and `drift16`, only with `--drift`: unchanged upstream in float32 and in float16, on the input tensor.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch

from roboflow_exporter.artifacts import PRECISIONS
from roboflow_exporter.parity import LOW_SCORE, sigmoid


def decode(model: Any, dets: np.ndarray, labels: np.ndarray, shape: tuple[int, int], accepted: bool = True) -> dict[str, np.ndarray]:
    """Return the detections of the upstream decode. `accepted` changes only its sigmoid."""
    outputs = {"pred_boxes": torch.from_numpy(dets)[None], "pred_logits": torch.from_numpy(labels)[None]}
    with mock.patch.object(torch.Tensor, "sigmoid", (lambda logits: torch.from_numpy(sigmoid(logits.numpy()))) if accepted else torch.Tensor.sigmoid):
        found = model.model.postprocess(outputs, torch.tensor([shape]), score_threshold=LOW_SCORE)[0]
    return {"boxes": found["boxes"].numpy(), "scores": found["scores"].numpy(), "classes": found["labels"].numpy()}


def run(network: torch.nn.Module, tensor: np.ndarray, dtype: torch.dtype = torch.float32) -> tuple[np.ndarray, np.ndarray]:
    """Return the boxes and the logits of one input tensor, in float32."""
    with torch.no_grad():
        raw = network(torch.from_numpy(tensor)[None].to(dtype))
    boxes, logits = (raw["pred_boxes"], raw["pred_logits"]) if isinstance(raw, dict) else raw[:2]  # the predictor gives a tuple
    return boxes[0].float().numpy(), logits[0].float().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("size")
    parser.add_argument("--weights", type=Path, default=Path("model_cache"))
    parser.add_argument("--out", type=Path, required=True, help="the folder of host.py")
    parser.add_argument("--drift", action="store_true", help="also run upstream in float16, with one thread")
    args = parser.parse_args()
    upstream = importlib.import_module(f"roboflow_exporter.families.{args.family}.upstream")
    model = upstream.load(args.size, args.weights)
    network = model.model.model.eval()
    host = np.load(args.out / f"{args.size}.host.npz")
    keys = [name.removesuffix("/image") for name in host.files if name.endswith("/image")]
    arrays: dict[str, np.ndarray] = {}

    def keep(name: str, found: dict[str, np.ndarray]) -> None:
        arrays.update({f"{name}/{array}": values for array, values in found.items()})

    for key in keys:
        image, tensor = host[f"{key}/image"], host[f"{key}/fp32/input"]
        original = upstream.predict(model, np.ascontiguousarray(image[..., ::-1]))
        final = decode(model, original["dets"], original["labels"], image.shape[:2], accepted=False)
        kept = final["scores"] > upstream.SIDECAR["decode"]["min_score"]
        if not all(np.array_equal(final[name][kept], original[name]) for name in ("boxes", "scores")):
            raise ValueError(f"{key}: the decode is not the decode of predict()")
        arrays[f"{key}/input"] = original["input"]
        keep(f"{key}/final", final)
        keep(f"{key}/accepted", decode(model, *run(network, tensor), image.shape[:2]))
        for precision in PRECISIONS:
            keep(f"{key}/{precision}", decode(model, host[f"{key}/{precision}/dets"], host[f"{key}/{precision}/labels"], image.shape[:2]))
    if args.drift:
        torch.set_num_threads(1)
        half = model.inference(compile=False, dtype="float16")._native_model.model.inference_model
        for key in keys:
            tensor, shape = host[f"{key}/fp32/input"], host[f"{key}/image"].shape[:2]
            keep(f"{key}/drift32", decode(model, *run(network, tensor), shape, accepted=False))
            keep(f"{key}/drift16", decode(model, *run(half, tensor, torch.float16), shape, accepted=False))
    np.savez(args.out / f"{args.size}.reference.npz", **arrays)
    print(args.size, len(keys), "images")


if __name__ == "__main__":
    main()

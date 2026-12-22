"""The noise of the upstream model: the change of its detections when only the float type of PyTorch changes.

It runs the upstream model in float64 and in float16 on the input tensors of `parity/reference.py`, and compares
the detections above 0.5 with the float32 result. No ONNX file is in this measurement.

    uv run --project export_env python decisions/scripts/R47F_precision_floor.py nano temp/parity
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parents[2]))
from roboflow_exporter.families.rfdetr.upstream import load  # noqa: E402
from roboflow_exporter.parity.pairing import pair  # noqa: E402

size, folder = sys.argv[1], Path(sys.argv[2])
reference = np.load(folder / f"{size}.npz")
keys = sorted({name.split("/")[0] for name in reference.files})
model = load(size, Path("model_cache")).model.model.eval()


def detections(boxes: np.ndarray, logits: np.ndarray) -> tuple:
    """Return the boxes in relative cxcywh, the scores and the class slots of the pairs above 0.5."""
    scores = 1 / (1 + np.exp(-logits.astype(np.float64)))
    rows, slots = np.nonzero(scores > 0.5)
    return boxes[rows].astype(np.float64), scores[rows, slots], slots.tolist()


def corners(found: tuple) -> tuple:
    box, *rest = found
    return np.concatenate([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1), *rest


for dtype in (torch.float64, torch.float16):
    model.to(dtype)
    results = []
    for key in keys:
        tensor = torch.from_numpy(reference[f"{key}/input"])[None]
        with torch.no_grad():
            found = model(tensor.to(dtype))
        got = detections(found["pred_boxes"][0].double().numpy(), found["pred_logits"][0].double().numpy())
        base = detections(reference[f"{key}/dets"], reference[f"{key}/labels"])
        results.append(pair(corners(base), corners(got), np.full(4, tensor.shape[-1])))
    print(
        size, str(dtype).removeprefix("torch."), f"box {max(box for box, _, _ in results):.4f} px, score {max(score for _, score, _ in results):.1e},",
        f"unpaired {[round(one, 4) for *_, alone in results for one in alone]}", flush=True,
    )
    model.to(torch.float32)
    # The float16 pass rounded the weights, so it is the last one.

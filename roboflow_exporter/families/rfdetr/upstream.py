"""The calls of the upstream library `rfdetr`. Only the export environment imports this module."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import rfdetr
import torch
from rfdetr.models import transformer

from roboflow_exporter.families.rfdetr import SIZES

_upstream_proposals = transformer.gen_encoder_output_proposals


def _proposals_of_one_image(memory: Any, memory_padding_mask: Any = None, spatial_shapes: Any = None, unsigmoid: bool = True) -> Any:
    """Calculate the anchor proposals one time, and expand them to the batch.

    The upstream function calculates the same proposals for each image. The trace folds them into float
    constants with the batch size in their shape, and such a file does not convert to an other batch.
    """
    # The export path of the backbone gives a mask with no padding. Then the mask changes nothing.
    if memory_padding_mask is not None and bool(memory_padding_mask.any()):
        raise ValueError("the export must have no padding")
    valid, proposals = _upstream_proposals(torch.ones_like(memory[:1]), None, spatial_shapes, unsigmoid)
    return memory.masked_fill(~valid.bool(), 0.0), proposals.expand(memory.shape[0], -1, -1)


def load(size: str, weights: Path) -> Any:
    """Return the upstream model of `size`. Each weight of the checkpoint must be in the model, unchanged."""
    name, side, file, _, sha256 = SIZES[size]
    path = weights / file
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{file} does not have the recorded SHA-256")
    model = getattr(rfdetr, name)(pretrain_weights=str(path), device="cpu")
    if model.model_config.resolution != side:
        raise ValueError(f"{size}: the upstream resolution is {model.model_config.resolution}, not {side}")
    # weights_only is False because the file holds the training arguments. The hash check comes first.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)["model"]
    loaded = model.model.model.state_dict()
    # `_kp_active_mask` is a buffer of the keypoint head. A detection model does not use it.
    if set(loaded) - {"_kp_active_mask"} != set(checkpoint):
        raise ValueError(f"{size}: the keys of the checkpoint and of the model differ")
    changed = [key for key, value in checkpoint.items() if not torch.equal(value, loaded[key])]
    if changed:
        raise ValueError(f"{size}: the load changed {changed[:5]}")
    return model


def raw_export(model: Any, batch: int, opset: int, folder: Path, patched: bool = True) -> Path:
    """Write the upstream ONNX export at one static batch and return its path."""
    transformer.gen_encoder_output_proposals = _proposals_of_one_image if patched else _upstream_proposals
    try:
        return Path(model.export(output_dir=str(folder), opset_version=opset, batch_size=batch, verbose=False))
    finally:
        transformer.gen_encoder_output_proposals = _upstream_proposals

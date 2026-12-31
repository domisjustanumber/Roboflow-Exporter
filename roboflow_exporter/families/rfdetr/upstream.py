"""The calls of the upstream library `rfdetr`. Only the export environment imports this module."""
from __future__ import annotations

import argparse
import math
import types
from pathlib import Path
from typing import Any

import numpy as np
import rfdetr
import torch
from rfdetr.models import transformer

from roboflow_exporter.artifacts import published_checkpoint
from roboflow_exporter.families import MissingClassNamesError, ModelFacts
from roboflow_exporter.families.rfdetr import SIDECAR, SIZES, class_slots

PATCH = 16
"""The patch side in pixels of the sizes nano, small, medium and large."""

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


def _upstream_class(weights: dict[str, Any], recorded: str | None) -> tuple[str, int]:
    """Return the upstream class and the input side of the weights. Medium and large differ only in the side."""
    try:
        patch = weights["backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight"].shape[-1]
        cells = math.isqrt(weights["backbone.0.encoder.encoder.embeddings.position_embeddings"].shape[1] - 1)
    except KeyError as error:
        raise ValueError("the checkpoint is not an RF-DETR model") from error
    side = int(patch * cells)
    layers = len({key.split(".")[3] for key in weights if key.startswith("transformer.decoder.layers.")})
    names = {2: ["RFDETRNano"], 3: ["RFDETRSmall"], 4: ["RFDETRMedium", "RFDETRLarge"]}.get(layers, [])
    # A segmentation head and a keypoint head have their own weights. The older sizes have a different patch.
    if patch != PATCH or not names or any(key.startswith(("segmentation_head.", "keypoint")) for key in weights):
        raise ValueError("the checkpoint is not an RF-DETR detection model of the size nano, small, medium or large")
    return recorded if recorded in names else names[-1 if side >= SIZES["large"].side else 0], side


def _class_names(record: dict[str, Any], arguments: Any) -> list[str | None] | None:
    """Return the class names that a checkpoint records, in the order of the slots, or None.

    `rfdetr` 1.5 and older gave slot 0 to the group category of a Roboflow export in the COCO format, and did not record it:
    https://github.com/roboflow/rf-detr/blob/4817470bb00d335302d342df8d6570fffd549bcf/src/rfdetr/detr.py#L308
    Only these versions saved the arguments as a namespace. Version 1.6 and newer record one name for each slot.
    """
    names = record.get("class_names")
    if not isinstance(names, (list, tuple)) or not names or not all(isinstance(name, str) for name in names):
        return None
    shifted = isinstance(arguments, argparse.Namespace) and record.get("dataset_file") == "roboflow"
    return [*([None] if shifted else []), *names]


def open_checkpoint(path: Path) -> tuple[Any, list[str | None] | None]:
    """Return the upstream model of a checkpoint and the class names that the checkpoint records.

    The file can come from a user, so it opens only as data: a pickle that runs code raises an error. Each
    weight of the checkpoint must be in the model, unchanged.
    """
    try:
        with torch.serialization.safe_globals([argparse.Namespace, types.SimpleNamespace]):  # the training arguments
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except OSError:
        raise
    except Exception as error:  # an other file gives almost any error: IndexError for a text file, KeyError for random bytes
        raise ValueError(f"{path.name} is not a weights file, or it holds code that could run on your computer") from error
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise ValueError(f"{path.name} is not a final checkpoint of rfdetr, for example checkpoint_best_total.pth")
    weights, arguments = checkpoint["model"], checkpoint.get("args") or {}
    record = {**(arguments if isinstance(arguments, dict) else getattr(arguments, "__dict__", {})), **(checkpoint.get("model_config") or {})}
    name, side = _upstream_class(weights, checkpoint.get("model_name"))
    # Only these numbers of the record go to upstream. Its other settings can name a file or an address.
    counts = {key: record.get(key) for key in ("num_queries", "num_select", "group_detr")}
    options = {key: count for key, count in counts.items() if type(count) is int and count > 0}
    model = getattr(rfdetr, name)(pretrain_weights=str(path.resolve()), resolution=side, device="cpu", **options)
    loaded = model.model.model.state_dict()
    # `_kp_active_mask` is a buffer of the keypoint head. A detection model does not use it.
    if set(loaded) - {"_kp_active_mask"} != set(weights) - {"_kp_active_mask"}:
        raise ValueError(f"{path.name}: the keys of the checkpoint and of the model differ")
    changed = [key for key, value in weights.items() if not torch.equal(value.to(loaded[key].dtype), loaded[key])]
    if changed:
        raise ValueError(f"{path.name}: the load changed {changed[:5]}")
    return model, _class_names(record, arguments)


def model_facts(model: Any, names: list[str | None] | None) -> ModelFacts:
    """Return the facts of a model. Without names, upstream uses the COCO names, also when they are wrong."""
    if not names:
        raise MissingClassNamesError("The checkpoint does not record its class names.")
    config, logits = model.model_config, model.model.model.class_embed.bias.shape[0]
    return ModelFacts(type(model).__name__, config.resolution, config.num_queries, logits, config.num_select, class_slots(names, logits))


def record_classes(model: Any, facts: ModelFacts) -> None:
    """Put the classes of the facts in the model. The export writes the names of the model into the metadata of the file."""
    model.model.class_names = [name or "" for name in facts.classes]


def load(size: str, weights: Path) -> Any:
    """Return the upstream model of one published size."""
    return open_checkpoint(published_checkpoint(SIZES[size], weights))[0]


def raw_export(model: Any, batch: int, opset: int, folder: Path, patched: bool = True) -> Path:
    """Write the upstream ONNX export at one static batch and return its path.

    `patched=False` gives the unchanged upstream graph, for the comparison of ADR-E6AD.
    """
    transformer.gen_encoder_output_proposals = _proposals_of_one_image if patched else _upstream_proposals
    try:
        return Path(model.export(output_dir=str(folder), opset_version=opset, batch_size=batch, verbose=False))
    finally:
        transformer.gen_encoder_output_proposals = _upstream_proposals


def predict(model: Any, image: np.ndarray) -> dict[str, np.ndarray]:
    """Run the upstream library on one RGB image. Return its input tensor, its raw outputs and its final detections.

    The raw outputs have the names of the ONNX file.
    """
    captured: dict[str, torch.Tensor] = {}

    def keep(_module: torch.nn.Module, inputs: tuple, outputs: dict) -> None:
        tensor = inputs[0]
        captured.update(input=getattr(tensor, "tensors", tensor), dets=outputs["pred_boxes"], labels=outputs["pred_logits"])

    hook = model.model.model.register_forward_hook(keep)
    try:
        found = model.predict(image, threshold=SIDECAR["decode"]["min_score"], include_source_image=False)
    finally:
        hook.remove()
    return {
        **{name: tensor[0].float().cpu().numpy() for name, tensor in captured.items()},
        "boxes": found.xyxy, "scores": found.confidence, "names": np.asarray(found.data.get("class_name", []), dtype="U32"),
    }

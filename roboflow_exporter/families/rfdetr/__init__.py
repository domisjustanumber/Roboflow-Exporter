"""The plain values of the family `rfdetr`. This module does not import the upstream library."""
from __future__ import annotations

from typing import Any

from roboflow_exporter.families import MissingClassNamesError, ModelFacts, Size

MODEL_ID = "rfdetr"
FOLDER = "detectors/object_detectors/rfdetr"
UPSTREAM = {
    "library": "rfdetr",
    "version": "1.13.2",
    "tag": "1.13.2",
    "commit": "0a3c21b362e0655b3b89d5bce66e74a264a317f5",
}
_URL = "https://repo.roboflow.com/rfdetr/"
SIZES = {
    "nano": Size("RFDETRNano", 384, "rf-detr-nano.pth", _URL + "nano_coco/checkpoint_best_regular.pth",
                 "d8d6b9ee57d4d0ed2b1f305163624712a0532cb7bce0c747317984fc5457440d"),
    "small": Size("RFDETRSmall", 512, "rf-detr-small.pth", _URL + "small_coco/checkpoint_best_regular.pth",
                 "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"),
    "medium": Size("RFDETRMedium", 576, "rf-detr-medium.pth", _URL + "medium_coco/checkpoint_best_regular.pth",
                 "749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8"),
    "large": Size("RFDETRLarge", 704, "rf-detr-large-2026.pth", _URL + "rf-detr-large-2026.pth",
                 "0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38"),
}
QUERIES = 300
LOGITS = 91
"""The logit slots are the COCO category ids 0 to 90. Slot 0 and 10 other slots have no class."""
GRAPH_CHANGES = [
    "encoder proposals calculated one time and expanded to the batch (ADR-E6AD)",
    "batch dimension of each constant Reshape target written as -1 (ADR-E6AD)",
]
# The index is the logit slot, a COCO category id. None is a slot with no class.
# https://github.com/roboflow/rf-detr/blob/0a3c21b362e0655b3b89d5bce66e74a264a317f5/src/rfdetr/assets/coco_classes.py
CLASSES: list[str | None] = [
    None, "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", None, "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", None, "backpack", "umbrella", None,
    None, "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", None, "wine glass", "cup", "fork", "knife",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", None, "dining table", None, None,
    "toilet", None, "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", None, "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]
CLASS_FILE = "detectors/shared/classes/coco91.yaml"


def class_slots(names: list[str | None], logits: int) -> list[str | None]:
    """Return the class of each logit slot, from the names in the order of the model.

    The head has one slot more than the classes. A fine-tuned model has no class in the last slot. A model
    with the COCO names and the COCO head uses the COCO category ids. This is the rule of upstream:
    https://github.com/roboflow/rf-detr/blob/0a3c21b362e0655b3b89d5bce66e74a264a317f5/src/rfdetr/utilities/class_names.py
    """
    if logits == LOGITS and names == [name for name in CLASSES if name]:
        return CLASSES
    if len(names) > logits:
        # Upstream can write the COCO names in the file of a fine-tuned model.
        raise MissingClassNamesError(f"The model has {logits} class slots, and there are {len(names)} class names.")
    return [*names, *[None] * (logits - len(names))]


def published_facts(size: str) -> ModelFacts:
    return ModelFacts(SIZES[size].upstream_class, SIZES[size].side, QUERIES, LOGITS, QUERIES, CLASSES)


_FLOAT32 = {"fp32": "float32", "fp16": "float32"}


def graph_facts(queries: int, logits: int, top_k: int) -> dict[str, Any]:
    """Return the sidecar blocks that follow from the library, for the head of one model."""
    return {
        "input": {
            "name": "input", "dtype": _FLOAT32, "color_format": "rgb", "normalization": "imagenet",
            # predict() scales to float32 and then resizes, with antialias=False.
            "resize": {"method": "stretch", "interpolation": "linear", "compute_dtype": "float32"},
        },
        "batching": {"batch": 3, "batch_conversion": {"profile_id": "static-batch-v1"}},
        "outputs": [
            {"name": "dets", "dtype": _FLOAT32, "shape": [-1, queries, 4], "semantic": "boxes"},
            {"name": "labels", "dtype": _FLOAT32, "shape": [-1, queries, logits], "semantic": "class_logits", "class_axis": -1},
        ],
        "decode": {
            "selection": "top_k", "boxes_output": "dets", "class_logits_output": "labels", "score_activation": "sigmoid",
            "top_k": top_k, "box_format": "cxcywh", "box_space": "normalized_01", "min_score": 0.5, "clamp_boxes": True,
        },
    }


_CHECKED = (
    " Checked on 2027-01-01: the checkpoint of each size, the start checkpoints of nano, small and medium, the code, the training"
    " configs, the README, the docs, the model cards, the release notes, the GitHub issues and the paper. No source names the start"
    " checkpoint of large. A public file has the name rf-detr-large-experimental.pth, and it was not read."
)
SIDECAR = {
    "display_name": "RF-DETR",
    "role": ["object_detector"],
    "license": {
        "model": {"id": "Apache-2.0", "url": f"https://github.com/roboflow/rf-detr/blob/{UPSTREAM['commit']}/LICENSE"},
        "training_data": [
            {
                "name": "COCO 2017 (train2017)", "url": "https://cocodataset.org/", "use": "training",
                "license": {"id": "CC-BY-4.0 AND LicenseRef-COCO-Images", "url": "https://cocodataset.org/#termsofuse"},
                "unconfirmed_reason": "Roboflow names COCO for all sizes in its docs, and COCO 2017 in its model cards. The settings in the"
                " checkpoints of nano, small and medium name COCO, with no year. Not confirmed: COCO for large, because its checkpoint has no"
                " settings, and the year 2017 for nano, small, medium and large, because only the model cards give it. No source names the"
                " split train2017 for these files." + _CHECKED,
            },
            {
                "name": "Objects365", "url": "https://www.objects365.org/", "use": "pretraining",
                "license": {"id": "CC-BY-4.0 AND LicenseRef-Objects365-Images", "url": "https://www.objects365.org/download.html"},
                "unconfirmed_reason": "The RF-DETR paper (arXiv 2511.09554v2) names Objects365 for the model family. Not confirmed for nano,"
                " small, medium and large: no source names it for a released file of these sizes. A member of Roboflow calls it an inference from the"
                " paper for nano (roboflow/rf-detr issue 1772). It is also not clear if the model SAM2 made labels for this training. One"
                " sentence of the paper names only the segmentation models, and one names the segmentation and detection heads."
                " SAM2 learned from SA-1B (only for research), SA-V and a dataset that is not public." + _CHECKED,
            },
            {
                "name": "LVD-142M (DINOv2 backbone)", "use": "pretraining",
                "license": {
                    "id": "unknown",
                    "unknown_reason": "The DINOv2 model card (MODEL_CARD.md of facebookresearch/dinov2) names the dataset"
                    " and gives no license for it. Checked on 2026-12-21.",
                },
                "unconfirmed_reason": "The RF-DETR paper says that the backbone of each size started from DINOv2-S. The code and the model card"
                " of DINOv2 name LVD-142M for its public DINOv2-S files. Not confirmed for nano, small, medium and large: no source names the"
                " DINOv2 file that the training started from. Also checked: the configs and the paper of DINOv2." + _CHECKED,
            },
        ],
    },
    **graph_facts(QUERIES, LOGITS, top_k=QUERIES),
}

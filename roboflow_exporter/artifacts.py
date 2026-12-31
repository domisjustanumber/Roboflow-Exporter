"""The precisions, the names and the hash of the exported files, for both environments."""
from __future__ import annotations

import hashlib
from pathlib import Path

from roboflow_exporter.families import Size

PRECISIONS = ("fp32", "fp16")


def onnx_name(model_id: str, size: str, batch: int, precision: str) -> str:
    return f"{model_id}-{size}_b{batch}_{precision}.onnx"


def lineage_name(model_id: str, size: str) -> str:
    return f"{model_id}-{size}.lineage.json"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def published_checkpoint(facts: Size, weights: Path) -> Path:
    """Return the checkpoint of one published size. It must have the recorded SHA-256."""
    path = weights / facts.checkpoint
    if sha256(path) != facts.sha256:
        raise ValueError(f"{path.name} does not have the recorded SHA-256")
    return path

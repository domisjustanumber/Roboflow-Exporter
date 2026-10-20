"""RF-DETR model identities, checkpoint provenance, and report keys."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

FAMILY_MODEL_ID = "rfdetr"
SIZE_ORDER: tuple[str, ...] = ("nano", "small", "medium", "large")
PRECISIONS: tuple[str, ...] = ("fp32", "fp16")
DETECTION_OUTPUTS: tuple[str, ...] = ("dets", "labels")


@dataclass(frozen=True)
class RfdetrModelIdentity:
    """Everything one RF-DETR size needs to agree on across export and scoring."""

    size_key: str
    display_name: str
    weights: str
    resolution: int
    class_name: str
    num_classes: int = 80
    num_class_logits: int = 91
    num_queries: int = 300
    num_select: int = 300
    decode_background: int | None = None
    confidence_threshold_default: float = 0.5

    @property
    def model_id(self) -> str:
        return f"{FAMILY_MODEL_ID}-{self.size_key}"

    @property
    def family_model_id(self) -> str:
        """Compatibility alias used by the legacy sidecar/report helpers."""
        return FAMILY_MODEL_ID

    @property
    def target_hw(self) -> tuple[int, int]:
        return (self.resolution, self.resolution)

    @property
    def model_cls(self) -> type:
        """The rfdetr model class, imported lazily so import-time stays light."""
        import rfdetr

        return getattr(rfdetr, self.class_name)

    def artifact_stem(self, batch: int, precision: str) -> str:
        return f"{self.model_id}_b{batch}_{precision}"

    def artifact_filename(self, batch: int, precision: str) -> str:
        return f"{self.artifact_stem(batch, precision)}.onnx"

    def artifact_path(self, root: str | Path, batch: int, precision: str) -> Path:
        return export_dir(root) / self.artifact_filename(batch, precision)

    @property
    def source_subject(self) -> str:
        """Report subject for the source checkpoint. One per checkpoint, for every batch size."""
        return f"{self.model_id}_source"

    @property
    def size_rank(self) -> int:
        """Position of this size in :data:`SIZE_ORDER`, for chart ordering."""
        return SIZE_ORDER.index(self.size_key)

    def source_input_signature(self, batch: int) -> dict[str, Any]:
        return {
            "batch_size": batch,
            "shapes": [[batch, 3, self.resolution, self.resolution]],
            "dtype": "float32",
            "layout": "NCHW",
            "preprocessing_id": "imagenet_rgb_normalized",
        }


RFDETR_MODELS: tuple[RfdetrModelIdentity, ...] = (
    RfdetrModelIdentity("nano", "RF-DETR Nano", "rf-detr-nano.pth", 384, "RFDETRNano"),
    RfdetrModelIdentity("small", "RF-DETR Small", "rf-detr-small.pth", 512, "RFDETRSmall"),
    RfdetrModelIdentity("medium", "RF-DETR Medium", "rf-detr-medium.pth", 576, "RFDETRMedium"),
    RfdetrModelIdentity("large", "RF-DETR Large", "rf-detr-large-2026.pth", 704, "RFDETRLarge"),
)

RFDETR_BY_SIZE: dict[str, RfdetrModelIdentity] = {
    identity.size_key: identity for identity in RFDETR_MODELS
}


def identity_for(size_key: str) -> RfdetrModelIdentity:
    """Look up an identity by size key."""
    try:
        return RFDETR_BY_SIZE[size_key]
    except KeyError:
        valid = ", ".join(SIZE_ORDER)
        raise KeyError(f"unknown RF-DETR size {size_key!r}; expected one of {valid}") from None


def export_dir(root: str | Path) -> Path:
    """Return the RF-DETR family artifact directory under *root*."""
    return Path(root) / "detectors" / "object_detectors" / FAMILY_MODEL_ID


def source_library_version() -> str:
    """Return the installed rfdetr distribution version."""
    try:
        return version("rfdetr")
    except PackageNotFoundError:
        return "not installed"


def checkpoint_provenance(identity: RfdetrModelIdentity) -> dict[str, str]:
    """Return upstream checkpoint URL and md5, never a local cache path."""
    from rfdetr.assets.model_weights import ModelWeights

    asset = ModelWeights.from_filename(identity.weights)
    if asset is None:
        raise RuntimeError(f"rfdetr has no asset registry entry for {identity.weights!r}")
    return {
        "kind": "checkpoint",
        "filename": identity.weights,
        "url": str(asset.url),
        "md5": str(asset.md5_hash),
    }


def ensure_checkpoint(identity: RfdetrModelIdentity, cache_root: str | Path) -> Path:
    """Download the upstream checkpoint into *cache_root* when absent."""
    target = Path(cache_root) / identity.weights
    if target.is_file() and target.stat().st_size > 0:
        return target
    from rfdetr.assets.model_weights import download_pretrain_weights

    target.parent.mkdir(parents=True, exist_ok=True)
    download_pretrain_weights(str(target))
    if not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError(f"checkpoint download did not produce {target}")
    return target


def onnx_model_id(identity: RfdetrModelIdentity, batch: int, precision: str) -> str:
    """Stable model report id for an exported artifact."""
    return identity.artifact_stem(batch, precision)


def source_model_id(identity: RfdetrModelIdentity) -> str:
    """Stable model report id for a source checkpoint."""
    return identity.source_subject


__all__ = [
    "DETECTION_OUTPUTS",
    "FAMILY_MODEL_ID",
    "PRECISIONS",
    "RFDETR_BY_SIZE",
    "RFDETR_MODELS",
    "SIZE_ORDER",
    "RfdetrModelIdentity",
    "checkpoint_provenance",
    "ensure_checkpoint",
    "export_dir",
    "identity_for",
    "onnx_model_id",
    "source_library_version",
    "source_model_id",
]

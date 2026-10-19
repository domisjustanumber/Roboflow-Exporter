"""RF-DETR adapters for identity, export, raw inference, preprocessing, and report data."""

from __future__ import annotations

from .benchmark_contract import (
    INTERNAL_BENCHMARK_DEVICE,
    INTERNAL_BENCHMARK_PROVIDER,
    INTERNAL_BENCHMARK_TOOL,
    SUPPORTED_RFDETR_VERSION,
    accuracy_device,
    internal_benchmark_device,
    is_cuda_required,
)
from .coco_format import convert_python_outputs
from .export import export_raw_model, export_source_model, publish_fp32
from .identity import (
    DETECTION_OUTPUTS,
    PRECISIONS,
    RFDETR_BY_SIZE,
    RFDETR_MODELS,
    SIZE_ORDER,
    RfdetrModelIdentity,
    checkpoint_provenance,
    ensure_checkpoint,
    export_dir,
    identity_for,
    onnx_model_id,
    source_library_version,
    source_model_id,
)
from .model_report import (
    DEFAULT_TRACKED_PACKAGES,
    build_onnx_model_report,
    build_source_model_report,
    model_report_identity,
    onnx_model_metadata,
    rfdetr_provenance,
    source_model_metadata,
)
from .preprocess import IMAGENET_MEAN, IMAGENET_STD, load_image, preprocess_batch, preprocess_to_nchw
from .python_inference import RawInferenceError, load_source_model, raw_forward

__all__ = [
    "DEFAULT_TRACKED_PACKAGES",
    "DETECTION_OUTPUTS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "INTERNAL_BENCHMARK_DEVICE",
    "INTERNAL_BENCHMARK_PROVIDER",
    "INTERNAL_BENCHMARK_TOOL",
    "PRECISIONS",
    "RFDETR_BY_SIZE",
    "RFDETR_MODELS",
    "SIZE_ORDER",
    "SUPPORTED_RFDETR_VERSION",
    "RawInferenceError",
    "RfdetrModelIdentity",
    "accuracy_device",
    "build_onnx_model_report",
    "build_source_model_report",
    "checkpoint_provenance",
    "convert_python_outputs",
    "ensure_checkpoint",
    "export_dir",
    "export_raw_model",
    "export_source_model",
    "identity_for",
    "internal_benchmark_device",
    "is_cuda_required",
    "load_image",
    "load_source_model",
    "model_report_identity",
    "onnx_model_id",
    "onnx_model_metadata",
    "preprocess_batch",
    "preprocess_to_nchw",
    "publish_fp32",
    "raw_forward",
    "rfdetr_provenance",
    "source_library_version",
    "source_model_id",
    "source_model_metadata",
]

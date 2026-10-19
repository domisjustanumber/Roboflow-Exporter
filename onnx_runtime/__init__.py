"""ONNX Runtime inference, preprocessing, contract inspection, and throughput helpers.

This package owns all ONNX-specific runtime work. It does not import ``rf_detr`` or
``skellybench``; callers pass plain data in and receive plain data back.
"""

from __future__ import annotations

from .contract import (
    assert_fixed_batch,
    assert_fixed_batch_model,
    describe_model,
    graph_batch_size,
    graph_input_size,
    input_signature,
    load_model,
    match_output_roles,
    output_names,
    probe_initializer,
    read_metadata,
    tensor_inputs,
)
from .convert_rf_detr_coco import DEFAULT_NUM_SELECT, convert_rfdetr_coco
from .inference import input_name, run_feeds, run_raw
from .preprocess import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_and_preprocess,
    load_image,
    preprocess_batch,
    preprocess_to_nchw,
)
from .providers import (
    MODES,
    PROVIDERS,
    PROVIDER_KEYS,
    ProviderResolution,
    ProviderSpec,
    provider_options,
    provider_spec,
    register_nvidia_dll_directories,
    resolve_provider,
    sanitize_provider_options,
    unregister_provider,
)
from .session import SessionBundle, create_session
from .throughput import DEFAULT_PROTOCOL, build_record, run_passes, unavailable_record

__all__ = [
    "DEFAULT_NUM_SELECT",
    "DEFAULT_PROTOCOL",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MODES",
    "PROVIDERS",
    "PROVIDER_KEYS",
    "ProviderResolution",
    "ProviderSpec",
    "SessionBundle",
    "assert_fixed_batch",
    "assert_fixed_batch_model",
    "build_record",
    "convert_rfdetr_coco",
    "create_session",
    "describe_model",
    "graph_batch_size",
    "graph_input_size",
    "input_name",
    "input_signature",
    "load_and_preprocess",
    "load_image",
    "load_model",
    "match_output_roles",
    "output_names",
    "preprocess_batch",
    "preprocess_to_nchw",
    "probe_initializer",
    "provider_options",
    "provider_spec",
    "read_metadata",
    "register_nvidia_dll_directories",
    "resolve_provider",
    "run_feeds",
    "run_passes",
    "sanitize_provider_options",
    "run_raw",
    "tensor_inputs",
    "unavailable_record",
    "unregister_provider",
]

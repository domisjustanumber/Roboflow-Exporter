"""Link each execution provider to the physical device it runs on.

This module detects nothing itself. Hardware facts come from ``skellybench.probes`` (through the
run context ``host`` block). Only the torch device UUID check needs torch, so it lives here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from onnx_runtime.providers import provider_spec, sanitize_provider_options
from skellybench import blocks, ep_slug
from skellybench.probes import local

GPU_PROVIDERS = frozenset({"cuda", "tensorrt_rtx"})
TORCH_CUDA = "torch_cuda"
TORCH_LABEL = "PyTorch CUDA"
# One process loads the libraries of every pass, so each report lists only the libraries its
# provider uses.
PROVIDER_LIBRARIES: dict[str, tuple[str, ...]] = {
    "cpu": (),
    "cuda": ("cudart", "cudnn", "cublas"),
    "tensorrt_rtx": ("tensorrt_rtx", "nvinfer", "cudart"),
    "openvino_gpu": ("openvino",),
    TORCH_CUDA: ("cudart", "cudnn", "cublas"),
}


class DeviceMappingError(RuntimeError):
    """A CUDA device index does not match any GPU on the host."""


def torch_gpu_uuid(index: int, *, torch_module: Any | None = None) -> str:
    """Return the ``GPU-...`` UUID of CUDA device *index*, as ``nvidia-smi`` prints it."""
    torch = torch_module
    if torch is None:
        import torch
    raw = str(torch.cuda.get_device_properties(index).uuid)
    return raw if raw.upper().startswith("GPU-") else f"GPU-{raw}"


def mapped_gpu_uuid(host: Mapping[str, Any], index: int, *, uuid_for: Callable[[int], str] = torch_gpu_uuid) -> str:
    """Map a CUDA device index to a ``host.gpus`` UUID. Raise when no GPU matches.

    The mapping never relies on index order: CUDA counts fastest-first and ``nvidia-smi`` counts by
    PCI bus. Torch and ONNX Runtime use the same CUDA numbering in one process.
    """
    uuid = uuid_for(index)
    if blocks.find_gpu(host, uuid) is None:
        known = [gpu.get("uuid") for gpu in host.get("gpus") or []]
        raise DeviceMappingError(f"CUDA device {index} has UUID {uuid}, which matches no host GPU {known}")
    return uuid


def loaded_libraries(provider_key: str) -> dict[str, str | None]:
    """Native libraries of *provider_key* that are loaded into this process.

    Call after the first inference, when the runtime has loaded its libraries.
    """
    patterns = PROVIDER_LIBRARIES.get(provider_key, ())
    return local.loaded_native_libraries(patterns) if patterns else {}


def _plugin_block(provider_key: str, bundle: Any) -> dict[str, Any] | None:
    spec = provider_spec(provider_key)
    if not spec.plugin_package and not getattr(bundle, "library_path", None):
        return None
    block: dict[str, Any] = {}
    if spec.plugin_package:
        from importlib.metadata import PackageNotFoundError, version

        block["package"] = spec.plugin_package
        try:
            block["version"] = version(spec.plugin_package)
        except PackageNotFoundError:
            block["version"] = None
    if getattr(bundle, "library_path", None):
        block["library"] = Path(str(bundle.library_path)).name
    if getattr(bundle, "registration_name", None):
        block["registration_name"] = str(bundle.registration_name)
    return block


def _openvino_gpu_uuid(host: Mapping[str, Any], ort: Any) -> tuple[str | None, str | None]:
    """Return ``(host gpu uuid, device name)`` for the OpenVINO GPU device ORT enumerates."""
    for device in getattr(ort, "get_ep_devices", lambda: [])():
        metadata = dict(getattr(device, "ep_metadata", {}) or {})
        if not str(metadata.get("ov_device", "")).startswith("GPU"):
            continue
        hardware = getattr(device, "device", None)
        device_id = getattr(hardware, "device_id", None)
        description = dict(getattr(hardware, "metadata", {}) or {}).get("Description")
        for gpu in host.get("gpus") or []:
            if gpu.get("vendor") != "intel":
                continue
            if device_id is None or f"DEV_{int(device_id):04X}" in str(gpu.get("uuid") or "").upper():
                return gpu.get("uuid"), description or gpu.get("name")
        return None, description
    intel = [gpu for gpu in host.get("gpus") or [] if gpu.get("vendor") == "intel"]
    return (intel[0].get("uuid"), intel[0].get("name")) if len(intel) == 1 else (None, None)


def ort_execution(
    host: Mapping[str, Any],
    provider_key: str,
    *,
    bundle: Any | None = None,
    device_id: int = 0,
    ort_module: Any | None = None,
    uuid_for: Callable[[int], str] = torch_gpu_uuid,
    libraries: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Return the ``execution`` block for an ONNX Runtime provider.

    Pass *bundle* (a session bundle) when the session started, so options, plugin, and loaded
    libraries are recorded. Without it (an unavailable provider), the block names only the device.
    """
    ort = ort_module
    if ort is None:
        import onnxruntime as ort
    spec = provider_spec(provider_key)
    gpu_uuid = device_name = None
    device_kind = "cpu"
    if provider_key in GPU_PROVIDERS:
        device_kind = "gpu"
        gpu_uuid = mapped_gpu_uuid(host, device_id, uuid_for=uuid_for)
    elif provider_key == "openvino_gpu":
        device_kind = "gpu"
        gpu_uuid, device_name = _openvino_gpu_uuid(host, ort)
    options = sanitize_provider_options(getattr(bundle, "provider_options", {}) or {}) if bundle else {}
    return blocks.build_execution(
        host=host,
        runtime="onnxruntime",
        runtime_version=getattr(ort, "__version__", None),
        provider_key=provider_key,
        provider_slug=ep_slug(provider_key),
        provider_label=spec.label,
        ep_name=str(getattr(bundle, "ep_name", None) or spec.ep_name),
        device_kind=device_kind,
        gpu_uuid=gpu_uuid,
        ep_device_id=device_id if provider_key in GPU_PROVIDERS else None,
        device_name=device_name,
        options=options,
        plugin=_plugin_block(provider_key, bundle) if bundle is not None else None,
        loaded_libraries=libraries if libraries is not None else (loaded_libraries(provider_key) if bundle is not None else None),
    )


def torch_execution(
    host: Mapping[str, Any],
    *,
    device_index: int = 0,
    torch_module: Any | None = None,
    uuid_for: Callable[[int], str] | None = None,
    libraries: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Return the ``execution`` block for a PyTorch CUDA pass on ``cuda:<device_index>``."""
    torch = torch_module
    if torch is None:
        import torch
    gpu_uuid = mapped_gpu_uuid(
        host,
        device_index,
        uuid_for=uuid_for or (lambda index: torch_gpu_uuid(index, torch_module=torch)),
    )
    extra = {"torch_cuda_build": getattr(getattr(torch, "version", None), "cuda", None)}
    return blocks.build_execution(
        host=host,
        runtime="pytorch",
        runtime_version=str(getattr(torch, "__version__", "")) or None,
        provider_key=TORCH_CUDA,
        provider_slug=ep_slug(TORCH_CUDA),
        provider_label=TORCH_LABEL,
        ep_name=f"torch cuda:{device_index}",
        device_kind="gpu",
        gpu_uuid=gpu_uuid,
        ep_device_id=device_index,
        options={},
        loaded_libraries=libraries if libraries is not None else loaded_libraries(TORCH_CUDA),
        extra_drivers=extra,
    )


__all__ = [
    "DeviceMappingError",
    "GPU_PROVIDERS",
    "TORCH_CUDA",
    "loaded_libraries",
    "mapped_gpu_uuid",
    "ort_execution",
    "torch_execution",
    "torch_gpu_uuid",
]

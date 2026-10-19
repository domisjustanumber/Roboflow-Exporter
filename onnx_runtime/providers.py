"""Execution-provider registry and EP plugin registration."""

from __future__ import annotations

import json
import os
import site
import sysconfig
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROVIDER_KEYS: tuple[str, ...] = ("cpu", "openvino_gpu", "cuda", "tensorrt_rtx")
MODES: tuple[str, ...] = ("device", "host")


@dataclass(frozen=True)
class ProviderSpec:
    """How to reach one execution provider."""

    key: str
    ep_name: str
    label: str
    plugin_env: str | None = None
    plugin_package: str | None = None
    plugin_module: str | None = None
    alias_ep_names: tuple[str, ...] = ()


PROVIDERS: dict[str, ProviderSpec] = {
    "cpu": ProviderSpec(key="cpu", ep_name="CPUExecutionProvider", label="CPU"),
    "openvino_gpu": ProviderSpec(
        key="openvino_gpu",
        ep_name="OpenVINOExecutionProvider",
        label="OpenVINO iGPU",
        plugin_package="onnxruntime-ep-openvino",
    ),
    "cuda": ProviderSpec(
        key="cuda",
        ep_name="CUDAExecutionProvider",
        label="CUDA",
        plugin_env="RF_EXPORTER_CUDA_EP_LIB",
        plugin_package="onnxruntime-ep-cuda13",
        plugin_module="onnxruntime_ep_cuda",
    ),
    "tensorrt_rtx": ProviderSpec(
        key="tensorrt_rtx",
        ep_name="NvTensorRTRTXExecutionProvider",
        label="TensorRT RTX",
        plugin_env="RF_EXPORTER_TRT_RTX_EP_LIB",
        plugin_package="onnxruntime-ep-nv-tensorrt-rtx",
        alias_ep_names=("nv_tensorrt_rtx",),
    ),
}

_REGISTRATION_NAMES = {
    "openvino_gpu": "openvino_ep",
    "cuda": "cuda_ep",
    "tensorrt_rtx": "nv_tensorrt_rtx_ep",
}

_NVIDIA_DLL_HANDLES: list[Any] = []
_NVIDIA_DLL_DIRECTORIES: list[str] | None = None


@dataclass(frozen=True)
class ProviderResolution:
    """Whether a provider can run and how it was registered."""

    available: bool
    reason: str
    library_path: str | None = None
    registration_name: str | None = None
    ep_name: str | None = None


def provider_spec(provider: str) -> ProviderSpec:
    """Return the spec for a canonical provider key."""
    try:
        return PROVIDERS[provider]
    except KeyError as exc:
        valid = ", ".join(PROVIDER_KEYS)
        raise ValueError(f"unknown provider {provider!r}; expected one of {valid}") from exc


def _plugin_module(spec: ProviderSpec) -> Any | None:
    module_name = spec.plugin_module or (
        spec.plugin_package.replace("-", "_") if spec.plugin_package else None
    )
    if not module_name:
        return None
    try:
        return __import__(module_name, fromlist=["get_library_path"])
    except ImportError:
        return None


def _plugin_path(spec: ProviderSpec, explicit: Mapping[str, str] | None) -> str | None:
    if explicit and spec.key in explicit:
        return explicit[spec.key]
    if spec.plugin_env:
        value = os.environ.get(spec.plugin_env)
        if value:
            return value
    module = _plugin_module(spec)
    if module is not None:
        try:
            return str(module.get_library_path())
        except (AttributeError, OSError):
            return None
    return None


def _nvidia_dll_directories() -> list[Path]:
    roots: list[Path] = []
    try:
        paths = sysconfig.get_paths()
    except Exception:
        paths = {}
    for key in ("purelib", "platlib"):
        if paths.get(key):
            roots.append(Path(paths[key]) / "nvidia")
    try:
        roots.extend(Path(path) / "nvidia" for path in site.getsitepackages())
    except Exception:
        pass
    directories: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        candidates = list(root.glob("*/bin"))
        for bin_dir in list(candidates):
            candidates.extend(path for path in bin_dir.iterdir() if path.is_dir())
        for candidate in sorted(candidates):
            if candidate.is_dir() and candidate not in directories:
                directories.append(candidate)
    return directories


def register_nvidia_dll_directories() -> list[str]:
    """Make NVIDIA-wheel CUDA runtime DLL directories findable on Windows."""
    global _NVIDIA_DLL_DIRECTORIES
    if _NVIDIA_DLL_DIRECTORIES is not None:
        return list(_NVIDIA_DLL_DIRECTORIES)
    registered: list[str] = []
    if os.name == "nt":
        directories = [str(directory) for directory in _nvidia_dll_directories()]
        if directories:
            current = os.environ.get("PATH", "")
            present = current.split(os.pathsep) if current else []
            missing = [directory for directory in directories if directory not in present]
            if missing:
                os.environ["PATH"] = os.pathsep.join([*missing, *present]) if present else os.pathsep.join(missing)
            add_dll_directory = getattr(os, "add_dll_directory", None)
            if add_dll_directory is not None:
                for directory in directories:
                    try:
                        _NVIDIA_DLL_HANDLES.append(add_dll_directory(directory))
                    except OSError:
                        continue
            registered = directories
    _NVIDIA_DLL_DIRECTORIES = registered
    return list(registered)


def _registration_name(spec: ProviderSpec, module: Any | None) -> str:
    if module is not None and hasattr(module, "get_ep_name"):
        try:
            name = str(module.get_ep_name())
            if name:
                return name
        except Exception:
            pass
    return _REGISTRATION_NAMES[spec.key]


def _register_plugin(ort: Any, spec: ProviderSpec, library_path: str, *, module: Any | None = None) -> str:
    registration_name = _registration_name(spec, module)
    if not Path(library_path).is_file():
        raise FileNotFoundError(f"EP plugin library not found: {library_path}")
    register = getattr(ort, "register_execution_provider_library", None)
    if register is None:
        raise RuntimeError(
            "onnxruntime does not expose register_execution_provider_library; "
            "EP ABI plugins need ONNX Runtime 1.23 or newer"
        )
    try:
        register(registration_name, library_path)
    except Exception as exc:
        if "already" not in str(exc).lower():
            raise
    return registration_name


def _all_devices(ort: Any) -> list[Any]:
    get_devices = getattr(ort, "get_ep_devices", None)
    if get_devices is None:
        return []
    try:
        return list(get_devices())
    except Exception:
        return []


def _ep_devices(ort: Any, ep_names: Iterable[str]) -> list[Any]:
    names = set(ep_names)
    return [device for device in _all_devices(ort) if str(getattr(device, "ep_name", None)) in names]


def _is_openvino_gpu(device: Any) -> bool:
    ov_device = str(getattr(device, "ep_metadata", {}).get("ov_device", ""))
    return ov_device == "GPU" or ov_device.startswith("GPU.")


def _candidate_ep_names(spec: ProviderSpec, module: Any | None) -> tuple[str, ...]:
    names: list[str] = []
    if module is not None and hasattr(module, "get_ep_name"):
        try:
            reported = str(module.get_ep_name())
            if reported:
                names.append(reported)
        except Exception:
            pass
    for name in (spec.ep_name, *spec.alias_ep_names):
        if name not in names:
            names.append(name)
    return tuple(names)


def resolve_provider(
    provider: str,
    *,
    plugin_paths: Mapping[str, str] | None = None,
    ort_module: Any | None = None,
) -> ProviderResolution:
    """Register the provider's plugin when needed and report whether it can run."""
    spec = provider_spec(provider)
    ort = ort_module
    if ort is None:
        import onnxruntime as ort

    module = _plugin_module(spec)
    library_path = _plugin_path(spec, plugin_paths)
    registration_name: str | None = None

    if library_path:
        register_nvidia_dll_directories()
        try:
            registration_name = _register_plugin(ort, spec, library_path, module=module)
        except Exception as exc:
            return ProviderResolution(False, f"{type(exc).__name__}: {exc}")

    candidates = _candidate_ep_names(spec, module)
    available = {str(name) for name in ort.get_available_providers()}
    devices = _ep_devices(ort, candidates)
    device_names = {str(getattr(device, "ep_name", "")) for device in devices}
    ep_name = next(
        (name for name in candidates if name in available or name in device_names),
        candidates[0],
    )

    if spec.key == "openvino_gpu":
        gpu_devices = [device for device in devices if _is_openvino_gpu(device)]
        if not gpu_devices:
            registered = bool(devices) or ep_name in available
            reason = (
                "OpenVINO plugin registered but no GPU device was enumerated"
                if registered
                else "onnxruntime-ep-openvino is not installed or the plugin was not registered"
            )
            return ProviderResolution(False, reason, library_path, registration_name, ep_name)

    if ep_name not in available and ep_name not in device_names:
        if spec.key == "cpu":
            return ProviderResolution(False, "CPUExecutionProvider is not available")
        if not library_path:
            hint = (
                f"set {spec.plugin_env} to the EP ABI plugin DLL"
                if spec.plugin_env
                else f"install {spec.plugin_package}"
            )
            return ProviderResolution(False, f"{ep_name} is not available; {hint}", None, None, ep_name)
        return ProviderResolution(
            False,
            f"{ep_name} was registered from {library_path} but is not available",
            library_path,
            registration_name,
            ep_name,
        )

    return ProviderResolution(True, "available", library_path, registration_name, ep_name)


def unregister_provider(_provider: str, resolution: ProviderResolution) -> None:
    """Unregister a plugin library when one was registered."""
    if not resolution.registration_name:
        return
    try:
        import onnxruntime as ort

        unregister = getattr(ort, "unregister_execution_provider_library", None)
        if unregister is not None:
            unregister(resolution.registration_name)
    except Exception:
        pass


def provider_options(
    provider: str,
    *,
    precision: str = "fp32",
    batch_size: int = 1,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Provider-specific options used by the throughput benchmark."""
    spec = provider_spec(provider)
    root = Path(cache_root) if cache_root is not None else None
    if spec.key == "cuda":
        return {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
            "do_copy_in_default_stream": "1",
        }
    if spec.key == "tensorrt_rtx":
        options: dict[str, Any] = {"enable_cuda_graph": "1"}
        if root is not None:
            cache = root / "tensorrt_rtx"
            cache.mkdir(parents=True, exist_ok=True)
            options["nv_runtime_cache_path"] = str(cache)
        return options
    if spec.key == "openvino_gpu":
        config: dict[str, Any] = {
            "GPU": {
                "INFERENCE_PRECISION_HINT": "f16" if precision == "fp16" else "f32",
                "PERFORMANCE_HINT": "LATENCY" if batch_size == 1 else "THROUGHPUT",
            }
        }
        if root is not None:
            cache = root / "openvino"
            cache.mkdir(parents=True, exist_ok=True)
            config["GPU"]["CACHE_DIR"] = str(cache)
        return {"load_config": json.dumps(config)}
    return {}


def sanitize_provider_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Return provider options without local cache paths."""
    cleaned = dict(options)
    cleaned.pop("nv_runtime_cache_path", None)
    load_config = cleaned.get("load_config")
    if isinstance(load_config, str):
        try:
            config = json.loads(load_config)
        except json.JSONDecodeError:
            cleaned.pop("load_config", None)
        else:
            gpu = config.get("GPU")
            if isinstance(gpu, dict):
                gpu.pop("CACHE_DIR", None)
            cleaned["load_config"] = json.dumps(config, sort_keys=True)
    return cleaned


__all__ = [
    "MODES",
    "PROVIDERS",
    "PROVIDER_KEYS",
    "ProviderResolution",
    "ProviderSpec",
    "provider_options",
    "provider_spec",
    "register_nvidia_dll_directories",
    "resolve_provider",
    "sanitize_provider_options",
    "unregister_provider",
]

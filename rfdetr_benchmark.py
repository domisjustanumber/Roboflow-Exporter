"""Execution-provider benchmarks for the exported ONNX artifacts.

The accuracy pipeline follows the RF-DETR source benchmark device (:mod:`rfdetr_validation`).
This module is the performance counterpart: it measures the same static-batch artifacts on
whichever providers the machine exposes, without touching the validation path.

Providers:

* ``cpu`` -- ``CPUExecutionProvider`` from the installed ``onnxruntime`` wheel.
* ``openvino_gpu`` -- the OpenVINO plugin EP (``onnxruntime-ep-openvino``), Intel iGPU.
* ``cuda`` -- ``CUDAExecutionProvider``, either built into the ORT wheel or loaded as an EP ABI
  plugin via ``register_execution_provider_library``.
* ``tensorrt_rtx`` -- ``NvTensorRTRTXExecutionProvider`` (TensorRT for RTX), EP ABI plugin.

Two timing modes are recorded separately:

* ``host`` -- ``session.run`` with numpy feed/fetch: what a normal Python caller pays.
* ``device`` -- ``io_binding`` with preallocated buffers: graph execution with no per-run
  allocation. GPU providers bind inputs/outputs on the device; CPU/OpenVINO bind host buffers.

The measurement protocol is deliberately adaptive: a fixed image subset is cycled until each timed
pass covers at least ``min_pass_seconds`` (capped by ``max_pass_seconds``), so a fast GPU and a slow
CPU both produce enough samples without hard-coding an image count per provider. Session creation
and the first inference are timed separately and excluded from throughput.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import site
import statistics
import subprocess
import sysconfig
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

BENCHMARK_SCHEMA_VERSION = 1
BENCHMARK_PROTOCOL_VERSION = 1
DEFAULT_INPUT_CONTRACT = "float_rgb_nchw_0_255"

PROVIDER_ORDER: tuple[str, ...] = ("cpu", "openvino_gpu", "cuda", "tensorrt_rtx")

MODES: tuple[str, ...] = ("device", "host")


@dataclass(frozen=True)
class ProviderSpec:
    """How to reach one execution provider."""

    key: str
    ep_name: str
    label: str
    plugin_env: str | None = None
    """Environment variable holding the EP ABI plugin DLL path, when one is needed."""
    plugin_package: str | None = None
    """Python distribution that ships the plugin (for error hints)."""
    plugin_module: str | None = None
    """Import name of the package that exposes ``get_library_path``/``get_ep_name``."""
    alias_ep_names: tuple[str, ...] = ()
    """Other names the same EP may register under (built-in vs plugin ABI)."""


PROVIDERS: dict[str, ProviderSpec] = {
    "cpu": ProviderSpec(
        key="cpu",
        ep_name="CPUExecutionProvider",
        label="CPU",
    ),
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
        # Standalone EP ABI plugin; both distributions expose the same module.
        plugin_package="onnxruntime-ep-cuda13",
        plugin_module="onnxruntime_ep_cuda",
    ),
    "tensorrt_rtx": ProviderSpec(
        key="tensorrt_rtx",
        ep_name="NvTensorRTRTXExecutionProvider",
        label="TensorRT RTX",
        plugin_env="RF_EXPORTER_TRT_RTX_EP_LIB",
        plugin_package="onnxruntime-ep-nv-tensorrt-rtx",
        # The standalone EP ABI plugin registers as ``nv_tensorrt_rtx``; the legacy
        # built-in provider used the CamelCase name above.
        alias_ep_names=("nv_tensorrt_rtx",),
    ),
}

_REGISTRATION_NAMES: dict[str, str] = {
    "openvino_gpu": "openvino_ep",
    "cuda": "cuda_ep",
    "tensorrt_rtx": "nv_tensorrt_rtx_ep",
}


# --------------------------------------------------------------------------- protocol


@dataclass(frozen=True)
class BenchmarkProtocol:
    """Adaptive steady-state measurement settings."""

    images: int = 120
    warmup_passes: int = 1
    passes: int = 5
    min_pass_seconds: float = 1.0
    max_pass_seconds: float = 30.0
    cpu_threads: int = 0
    """``0`` keeps ORT's default thread counts."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": BENCHMARK_PROTOCOL_VERSION,
            "images": self.images,
            "warmup_passes": self.warmup_passes,
            "passes": self.passes,
            "min_pass_seconds": self.min_pass_seconds,
            "max_pass_seconds": self.max_pass_seconds,
            "cpu_threads": self.cpu_threads,
        }

    def id_for(self, *, batch_size: int, resolution: int, contract: str) -> str:
        payload = {
            **self.as_dict(),
            "batch_size": batch_size,
            "resolution": resolution,
            "contract": contract,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- hardware


_HARDWARE_CACHE: dict[str, Any] | None = None


def _run(command: Sequence[str], timeout: float = 5.0) -> str:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _gpu_inventory() -> list[dict[str, str]]:
    """Best-effort GPU names and driver versions (NVIDIA first, then WMI)."""
    nvidia = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]
    )
    if nvidia:
        inventory: list[dict[str, str]] = []
        for line in nvidia.splitlines():
            name, _, driver = line.partition(",")
            inventory.append({"name": name.strip(), "driver": driver.strip(), "vendor": "nvidia"})
        return inventory

    if platform.system() == "Windows":
        output = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    "Get-CimInstance Win32_VideoController | "
                    "ForEach-Object { \"$($_.Name)|$($_.DriverVersion)\" }"
                ),
            ]
        )
        inventory = []
        for line in output.splitlines():
            name, _, driver = line.partition("|")
            if name.strip():
                inventory.append({"name": name.strip(), "driver": driver.strip(), "vendor": ""})
        return inventory
    return []


def detect_hardware() -> dict[str, Any]:
    """Identify the machine so reports from different hosts never collide."""
    global _HARDWARE_CACHE
    if _HARDWARE_CACHE is not None:
        return dict(_HARDWARE_CACHE)

    gpus = _gpu_inventory()
    cpu = platform.processor() or platform.machine()
    identity = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "gpus": gpus,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    hardware = {
        **identity,
        "id": hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12],
    }
    _HARDWARE_CACHE = hardware
    return dict(hardware)


# --------------------------------------------------------------------------- image selection


def select_images(paths: Sequence[Path], count: int) -> list[Path]:
    """Deterministically spread ``count`` selection points across a sorted image list."""
    ordered = list(paths)
    if count < 1:
        raise ValueError("benchmark image count must be >= 1")
    if count >= len(ordered):
        return ordered
    step = len(ordered) / float(count)
    return [ordered[int(index * step)] for index in range(count)]


def load_batches(
    images: Sequence[Any],
    *,
    batch_size: int,
    height: int,
    width: int,
) -> list[np.ndarray]:
    """Preprocess complete batches once, outside every timed region."""
    from rfdetr_onnx_preprocess import preprocess_to_nchw_0_255

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    usable = (len(images) // batch_size) * batch_size
    if usable == 0:
        raise ValueError(
            f"benchmark needs at least {batch_size} image(s) for a static batch of {batch_size}"
        )
    batches: list[np.ndarray] = []
    for start in range(0, usable, batch_size):
        chunk = images[start : start + batch_size]
        arrays = [preprocess_to_nchw_0_255(image, height, width) for image in chunk]
        batches.append(np.concatenate(arrays, axis=0))
    return batches


# --------------------------------------------------------------------------- measurement loop


def run_passes(
    runner: Callable[[int], None],
    *,
    batch_count: int,
    batch_rows: int,
    protocol: BenchmarkProtocol,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Warm up, then time ``protocol.passes`` adaptive passes over the preloaded batch pool."""
    if batch_count < 1:
        raise ValueError("batch_count must be >= 1")
    if batch_rows < 1:
        raise ValueError("batch_rows must be >= 1")

    for _ in range(protocol.warmup_passes):
        for index in range(batch_count):
            runner(index)

    pass_throughputs: list[float] = []
    pass_ms: list[float] = []
    pass_images: list[int] = []
    iteration_ms: list[float] = []

    for _ in range(protocol.passes):
        start = clock()
        images = 0
        cycle = 0
        while True:
            index = cycle % batch_count
            iteration_start = clock()
            runner(index)
            iteration_end = clock()
            iteration_ms.append((iteration_end - iteration_start) * 1000.0)
            images += batch_rows
            cycle += 1

            elapsed = iteration_end - start
            if elapsed >= protocol.max_pass_seconds:
                break
            if elapsed >= protocol.min_pass_seconds and cycle >= batch_count:
                break

        elapsed = clock() - start
        if elapsed <= 0:
            raise RuntimeError("benchmark clock did not advance")
        pass_ms.append(elapsed * 1000.0)
        pass_images.append(images)
        pass_throughputs.append(images / elapsed)

    total_images = sum(pass_images)
    total_ms = sum(pass_ms)
    throughput = 1000.0 * total_images / total_ms if total_ms > 0 else 0.0
    mean = statistics.fmean(pass_throughputs)
    cv = (statistics.pstdev(pass_throughputs) / mean) if len(pass_throughputs) > 1 and mean else 0.0

    return {
        "images_per_second": round(throughput, 3),
        "ms_per_image": round(1000.0 / throughput, 4) if throughput > 0 else None,
        "batch_ms_p50": round(float(np.percentile(iteration_ms, 50)), 4),
        "batch_ms_p95": round(float(np.percentile(iteration_ms, 95)), 4),
        "batch_ms_min": round(min(iteration_ms), 4),
        "batch_ms_max": round(max(iteration_ms), 4),
        "iterations": len(iteration_ms),
        "passes": [
            {
                "elapsed_ms": round(elapsed_ms, 3),
                "images": images,
                "images_per_second": round(pass_throughput, 3),
            }
            for elapsed_ms, images, pass_throughput in zip(pass_ms, pass_images, pass_throughputs)
        ],
        "cv": round(cv, 5),
        "stability": "ok" if cv <= 0.05 else "unstable",
    }


# --------------------------------------------------------------------------- sessions


@dataclass(frozen=True)
class ProviderResolution:
    available: bool
    reason: str
    library_path: str | None = None
    registration_name: str | None = None
    ep_name: str | None = None


@dataclass
class SessionBundle:
    session: Any
    input_name: str
    ep_name: str
    mode: str
    providers: list[str]
    provider_options: dict[str, Any]
    create_ms: float
    first_inference_ms: float
    binding_device: str
    library_path: str | None = None
    registration_name: str | None = None


def _provider_options(
    spec: ProviderSpec,
    *,
    precision: str,
    batch_size: int,
    cache_root: Path | None,
) -> dict[str, Any]:
    if spec.key == "cuda":
        return {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
            "do_copy_in_default_stream": "1",
        }
    if spec.key == "tensorrt_rtx":
        options: dict[str, Any] = {
            # The device is selected explicitly via ``add_provider_for_devices``; passing
            # device_id here only produces an ORT "already exists" warning.
            "enable_cuda_graph": "1",
        }
        if cache_root is not None:
            cache_path = Path(cache_root) / "tensorrt_rtx"
            cache_path.mkdir(parents=True, exist_ok=True)
            options["nv_runtime_cache_path"] = str(cache_path)
        return options
    if spec.key == "openvino_gpu":
        config: dict[str, Any] = {
            "GPU": {
                "INFERENCE_PRECISION_HINT": "f16" if precision == "fp16" else "f32",
                "PERFORMANCE_HINT": "LATENCY" if batch_size == 1 else "THROUGHPUT",
            }
        }
        if cache_root is not None:
            cache_path = Path(cache_root) / "openvino"
            cache_path.mkdir(parents=True, exist_ok=True)
            config["GPU"]["CACHE_DIR"] = str(cache_path)
        return {"load_config": json.dumps(config)}
    return {}


def _plugin_module(spec: ProviderSpec) -> Any | None:
    """Import the module that ships this plugin, when one is installed."""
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


_NVIDIA_DLL_HANDLES: list[Any] = []
_NVIDIA_DLL_DIRECTORIES: list[str] | None = None


def _nvidia_dll_directories() -> list[Path]:
    """``nvidia/<lib>/bin`` directories created by the NVIDIA PyPI runtime wheels."""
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
        for candidate in sorted(root.glob("*/bin")):
            if candidate.is_dir() and candidate not in directories:
                directories.append(candidate)
    return directories


def _register_nvidia_dll_directories() -> list[str]:
    """Make CUDA runtime DLLs from NVIDIA wheels findable by EP plugins (Windows only).

    The standalone CUDA plugin links against ``cublas64_13.dll`` and friends. NVIDIA ships those
    in per-library ``nvidia/<lib>/bin`` directories that are not on ``PATH``. Both mechanisms are
    used because ``os.add_dll_directory`` only helps loads that honour the user-directory search
    flags, while ``PATH`` is always consulted for a plugin's dependencies.
    """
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
    """Prefer the name the plugin package reports; it must match on unregister."""
    if module is not None and hasattr(module, "get_ep_name"):
        try:
            name = str(module.get_ep_name())
            if name:
                return name
        except Exception:
            pass
    return _REGISTRATION_NAMES[spec.key]


def _register_plugin(
    ort: Any,
    spec: ProviderSpec,
    library_path: str,
    *,
    module: Any | None = None,
) -> str:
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
    except Exception as exc:  # already registered is fine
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
    return [
        device
        for device in _all_devices(ort)
        if str(getattr(device, "ep_name", None)) in names
    ]


def _is_openvino_gpu(device: Any) -> bool:
    """OpenVINO names its devices ``GPU`` or ``GPU.0``/``GPU.1`` depending on the build."""
    ov_device = str(getattr(device, "ep_metadata", {}).get("ov_device", ""))
    return ov_device == "GPU" or ov_device.startswith("GPU.")


def _candidate_ep_names(spec: ProviderSpec, module: Any | None) -> tuple[str, ...]:
    """Names this EP may register under: package-reported first, then known aliases."""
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
    spec = PROVIDERS[provider]
    ort = ort_module
    if ort is None:
        import onnxruntime as ort  # local import keeps module import light

    module = _plugin_module(spec)
    library_path = _plugin_path(spec, plugin_paths)
    registration_name: str | None = None

    if library_path:
        _register_nvidia_dll_directories()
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
            return ProviderResolution(
                False, f"{ep_name} is not available; {hint}", None, None, ep_name
            )
        return ProviderResolution(
            False,
            f"{ep_name} was registered from {library_path} but is not available",
            library_path,
            registration_name,
            ep_name,
        )

    return ProviderResolution(True, "available", library_path, registration_name, ep_name)


def unregister_provider(provider: str, resolution: ProviderResolution) -> None:
    if not resolution.registration_name:
        return
    try:
        import onnxruntime as ort

        unregister = getattr(ort, "unregister_execution_provider_library", None)
        if unregister is not None:
            unregister(resolution.registration_name)
    except Exception:
        pass


def _session_options(ort: Any, *, provider: ProviderSpec, cpu_threads: int) -> Any:
    options = ort.SessionOptions()
    if cpu_threads > 0:
        options.intra_op_num_threads = cpu_threads
        options.inter_op_num_threads = cpu_threads
    if provider.key == "openvino_gpu":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    else:
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def open_session(
    artifact: str | Path,
    *,
    provider: str,
    mode: str,
    precision: str,
    batch_size: int,
    resolution: int,
    protocol: BenchmarkProtocol,
    resolution_info: ProviderResolution,
    cache_root: str | Path | None = None,
    ort_module: Any | None = None,
) -> SessionBundle:
    """Create one session plus the first inference (timed separately from throughput)."""
    spec = PROVIDERS[provider]
    ort = ort_module
    if ort is None:
        import onnxruntime as ort

    provider_options = _provider_options(
        spec,
        precision=precision,
        batch_size=batch_size,
        cache_root=Path(cache_root) if cache_root is not None else None,
    )
    options = _session_options(ort, provider=spec, cpu_threads=protocol.cpu_threads)
    ep_name = resolution_info.ep_name or spec.ep_name

    started = time.perf_counter()
    use_device_api = provider in {"openvino_gpu", "tensorrt_rtx"} or (
        provider == "cuda" and resolution_info.library_path is not None
    )
    if use_device_api:
        devices = [
            device
            for device in _ep_devices(ort, (ep_name,))
            if provider != "openvino_gpu" or _is_openvino_gpu(device)
        ]
        if not devices:
            raise RuntimeError(f"no {ep_name} device available")
        options.add_provider_for_devices(devices, provider_options)
        session = ort.InferenceSession(str(artifact), sess_options=options)
        provider_names = list(session.get_providers())
        if ep_name not in provider_names:
            raise RuntimeError(
                f"{ep_name} was requested but the session fell back to {provider_names}"
            )
    elif provider == "cpu":
        session = ort.InferenceSession(str(artifact), sess_options=options, providers=["CPUExecutionProvider"])
        provider_names = list(session.get_providers())
    else:
        session = ort.InferenceSession(
            str(artifact),
            sess_options=options,
            providers=[(ep_name, provider_options), "CPUExecutionProvider"],
        )
        provider_names = list(session.get_providers())
        if ep_name not in provider_names:
            raise RuntimeError(
                f"{ep_name} was requested but the session fell back to {provider_names}"
            )
    create_ms = (time.perf_counter() - started) * 1000.0

    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    dummy = np.zeros(
        [int(dim) if isinstance(dim, int) else batch_size for dim in input_meta.shape],
        dtype=np.float32,
    )
    if dummy.shape[0] != batch_size:
        dummy = np.zeros((batch_size, *dummy.shape[1:]), dtype=np.float32)

    started = time.perf_counter()
    session.run(None, {input_name: dummy})
    first_inference_ms = (time.perf_counter() - started) * 1000.0

    binding_device = "cuda" if provider in {"cuda", "tensorrt_rtx"} else "cpu"
    return SessionBundle(
        session=session,
        input_name=input_name,
        ep_name=ep_name,
        mode=mode,
        providers=provider_names,
        provider_options=provider_options,
        create_ms=create_ms,
        first_inference_ms=first_inference_ms,
        binding_device=binding_device,
        library_path=resolution_info.library_path,
        registration_name=resolution_info.registration_name,
    )


def _host_runner(session: Any, input_name: str, batches: Sequence[np.ndarray]) -> Callable[[int], None]:
    def runner(index: int) -> None:
        session.run(None, {input_name: batches[index % len(batches)]})

    return runner


def _device_runner(
    ort: Any,
    bundle: SessionBundle,
    batches: Sequence[np.ndarray],
) -> Callable[[int], None]:
    """Bind one fixed input/output buffer set; cycles reuse the same device buffers."""
    binding = bundle.session.io_binding()
    device = bundle.binding_device
    input_value = ort.OrtValue.ortvalue_from_numpy(batches[0], device, 0)
    binding.bind_ortvalue_input(bundle.input_name, input_value)

    outputs = list(bundle.session.get_outputs())
    static_shapes = all(
        all(isinstance(dim, int) and dim > 0 for dim in output.shape) for output in outputs
    )
    if static_shapes:
        for output in outputs:
            value = ort.OrtValue.ortvalue_from_shape_and_type(
                list(output.shape), np.float32, device, 0
            )
            binding.bind_ortvalue_output(output.name, value)
    else:
        for output in outputs:
            binding.bind_output(output.name, "cpu")

    def runner(_index: int) -> None:
        bundle.session.run_with_iobinding(binding)
        binding.synchronize_outputs()

    return runner


# --------------------------------------------------------------------------- orchestration


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _record(
    *,
    provider: ProviderSpec,
    mode: str,
    hardware: Mapping[str, Any],
    artifact: Path,
    artifact_sha256: str,
    protocol: BenchmarkProtocol,
    protocol_id: str,
    bundle: SessionBundle,
    timing: Mapping[str, Any],
    precision: str,
    batch_size: int,
    resolution: int,
    contract: str,
) -> dict[str, Any]:
    return {
        "provider": provider.key,
        "provider_label": provider.label,
        "provider_ep_name": bundle.ep_name,
        "mode": mode,
        "hardware_id": hardware["id"],
        "measured_at": _now(),
        "artifact": str(artifact.resolve()),
        "artifact_sha256": artifact_sha256,
        "protocol_id": protocol_id,
        "protocol": {
            **protocol.as_dict(),
            "batch_size": batch_size,
            "resolution": resolution,
            "contract": contract,
        },
        "session": {
            "create_ms": round(bundle.create_ms, 3),
            "first_inference_ms": round(bundle.first_inference_ms, 3),
            "providers": bundle.providers,
            "provider_options": bundle.provider_options,
            "binding_device": bundle.binding_device,
            "ep_plugin": (
                {
                    "library_path": bundle.library_path,
                    "registration_name": bundle.registration_name,
                    "sha256": sha256_file(bundle.library_path) if bundle.library_path else None,
                }
                if bundle.library_path
                else None
            ),
        },
        "timing": dict(timing),
        "inputs": {
            "precision": precision,
            "batch_size": batch_size,
            "resolution": resolution,
            "contract": contract,
        },
        "environment": {
            "onnxruntime": _package_version("onnxruntime"),
            "plugin_package": (
                _package_version("onnxruntime-ep-openvino")
                if provider.key == "openvino_gpu"
                else None
            ),
        },
        "stale": False,
    }


def benchmark_artifact(
    artifact: str | Path,
    *,
    providers: Sequence[str],
    modes: Sequence[str],
    protocol: BenchmarkProtocol,
    precision: str,
    batch_size: int,
    resolution: int,
    images: Sequence[Any],
    contract: str = DEFAULT_INPUT_CONTRACT,
    plugin_paths: Mapping[str, str] | None = None,
    cache_root: str | Path | None = None,
    ort_module: Any | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Run every requested (provider, mode) pair, recording failures as ``unavailable``.

    A provider failure never aborts the run: the reason is stored next to the measurements so a
    later run can add that provider without invalidating existing records.
    """
    artifact_path = Path(artifact)
    artifact_sha256 = sha256_file(artifact_path)
    hardware = detect_hardware()
    protocol_id = protocol.id_for(batch_size=batch_size, resolution=resolution, contract=contract)
    results: dict[str, Any] = {}
    unavailable: list[dict[str, Any]] = []

    batches: list[np.ndarray] | None = None
    if images:
        height = width = resolution
        batches = load_batches(
            images,
            batch_size=batch_size,
            height=height,
            width=width,
        )

    for provider_key in providers:
        spec = PROVIDERS[provider_key]
        resolution_info = resolve_provider(
            provider_key, plugin_paths=plugin_paths, ort_module=ort_module
        )
        if not resolution_info.available:
            unavailable.append(
                {
                    "provider": provider_key,
                    "mode": None,
                    "reason": resolution_info.reason,
                    "at": _now(),
                }
            )
            continue

        if batches is None:
            unavailable.append(
                {
                    "provider": provider_key,
                    "mode": None,
                    "reason": "no benchmark images were provided",
                    "at": _now(),
                }
            )
            unregister_provider(provider_key, resolution_info)
            continue

        bundles: list[SessionBundle] = []
        try:
            for mode in modes:
                try:
                    bundle = open_session(
                        artifact_path,
                        provider=provider_key,
                        mode=mode,
                        precision=precision,
                        batch_size=batch_size,
                        resolution=resolution,
                        protocol=protocol,
                        resolution_info=resolution_info,
                        cache_root=cache_root,
                        ort_module=ort_module,
                    )
                    if mode == "device":
                        import onnxruntime as ort

                        runner = _device_runner(ort if ort_module is None else ort_module, bundle, batches)
                    else:
                        runner = _host_runner(bundle.session, bundle.input_name, batches)
                    bundles.append(bundle)
                    timing = run_passes(
                        runner,
                        batch_count=len(batches),
                        batch_rows=batch_size,
                        protocol=protocol,
                        clock=clock,
                    )
                    runner = None
                    record = _record(
                        provider=spec,
                        mode=mode,
                        hardware=hardware,
                        artifact=artifact_path,
                        artifact_sha256=artifact_sha256,
                        protocol=protocol,
                        protocol_id=protocol_id,
                        bundle=bundle,
                        timing=timing,
                        precision=precision,
                        batch_size=batch_size,
                        resolution=resolution,
                        contract=contract,
                    )
                    results[f"{provider_key}/{mode}/{hardware['id']}"] = record
                except Exception as exc:  # provider/runtime failure is data, not a crash
                    unavailable.append(
                        {
                            "provider": provider_key,
                            "mode": mode,
                            "reason": f"{type(exc).__name__}: {exc}",
                            "at": _now(),
                        }
                    )
        finally:
            # EP plugins may not be unloaded while sessions still reference them.
            for bundle in bundles:
                bundle.session = None
            bundles.clear()
            gc.collect()
            unregister_provider(provider_key, resolution_info)

    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "protocol": {**protocol.as_dict(), "batch_size": batch_size, "resolution": resolution, "contract": contract},
        "protocol_id": protocol_id,
        "hardware": hardware,
        "results": results,
        "unavailable": unavailable,
        "mixed_protocols": False,
        "updated_at": _now(),
    }


def protocol_from_args(args: Any) -> BenchmarkProtocol:
    """Build a protocol from parsed CLI arguments (kept out of ``export_all``)."""
    return BenchmarkProtocol(
        images=args.benchmark_images,
        warmup_passes=args.benchmark_warmup_passes,
        passes=args.benchmark_passes,
        min_pass_seconds=args.benchmark_min_pass_seconds,
        max_pass_seconds=args.benchmark_max_pass_seconds,
        cpu_threads=args.benchmark_cpu_threads,
    )

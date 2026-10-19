"""Hermetic tests for the execution-provider benchmark runner.

Nothing here creates a real ONNX Runtime session: the measurement loop takes an injected clock
and runner, and provider resolution is exercised against a fake ORT module.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

import rfdetr_benchmark
from rfdetr_benchmark import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkProtocol,
    PROVIDERS,
    PROVIDER_ORDER,
    ProviderResolution,
    _is_openvino_gpu,
    _provider_options,
    benchmark_artifact,
    detect_hardware,
    resolve_provider,
    run_passes,
    select_images,
)


class _StepClock:
    """Deterministic clock: every read advances by ``step`` seconds."""

    def __init__(self, step: float = 0.01) -> None:
        self.step = step
        self.value = 0.0

    def __call__(self) -> float:
        self.value += self.step
        return self.value


@pytest.fixture(autouse=True)
def _no_installed_ep_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep resolution independent of whichever EP plugins this machine has installed."""
    monkeypatch.setattr("rfdetr_benchmark._plugin_module", lambda spec: None)


# --------------------------------------------------------------------------- selection


def test_select_images_spreads_samples_across_the_split() -> None:
    paths = [Path(f"{index:04d}.jpg") for index in range(100)]
    selected = select_images(paths, 10)
    assert len(selected) == 10
    assert selected[0] == paths[0]
    assert selected[1] == paths[10]
    assert selected == select_images(paths, 10), "selection must be deterministic"


def test_select_images_returns_everything_when_count_is_larger() -> None:
    paths = [Path("a.jpg"), Path("b.jpg")]
    assert select_images(paths, 120) == paths


def test_select_images_rejects_zero() -> None:
    with pytest.raises(ValueError):
        select_images([Path("a.jpg")], 0)


# --------------------------------------------------------------------------- protocol


def test_protocol_id_tracks_shape_but_not_provider() -> None:
    protocol = BenchmarkProtocol(images=60, passes=3)
    first = protocol.id_for(batch_size=1, resolution=384, contract="c")
    assert first == protocol.id_for(batch_size=1, resolution=384, contract="c")
    assert first != protocol.id_for(batch_size=2, resolution=384, contract="c")
    assert first != protocol.id_for(batch_size=1, resolution=512, contract="c")


# --------------------------------------------------------------------------- measurement loop


def test_run_passes_warms_up_and_cycles_until_min_seconds() -> None:
    calls: list[int] = []
    protocol = BenchmarkProtocol(
        images=4,
        warmup_passes=1,
        passes=2,
        min_pass_seconds=0.05,
        max_pass_seconds=10.0,
    )
    timing = run_passes(
        lambda index: calls.append(index),
        batch_count=2,
        batch_rows=1,
        protocol=protocol,
        clock=_StepClock(0.01),
    )

    assert calls[:2] == [0, 1], "warmup covers the pool"
    assert timing["iterations"] >= 4
    assert timing["images_per_second"] > 0
    assert timing["batch_ms_p50"] > 0
    assert len(timing["passes"]) == 2
    assert timing["stability"] in {"ok", "unstable"}


def test_run_passes_respects_the_max_seconds_cap() -> None:
    protocol = BenchmarkProtocol(
        images=1000,
        warmup_passes=0,
        passes=1,
        min_pass_seconds=100.0,
        max_pass_seconds=0.03,
    )
    timing = run_passes(
        lambda index: None,
        batch_count=1000,
        batch_rows=1,
        protocol=protocol,
        clock=_StepClock(0.01),
    )
    assert timing["iterations"] == 2


def test_run_passes_rejects_an_empty_pool() -> None:
    with pytest.raises(ValueError):
        run_passes(
            lambda index: None,
            batch_count=0,
            batch_rows=1,
            protocol=BenchmarkProtocol(),
        )


# --------------------------------------------------------------------------- provider resolution


class _FakeOrt:
    @staticmethod
    def get_available_providers() -> list[str]:
        return ["CPUExecutionProvider"]


def test_cpu_resolves_when_the_ep_is_available() -> None:
    resolution = resolve_provider("cpu", ort_module=_FakeOrt)
    assert resolution.available is True
    assert resolution.reason == "available"


def test_cuda_without_a_plugin_is_reported_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RF_EXPORTER_CUDA_EP_LIB", raising=False)
    resolution = resolve_provider("cuda", ort_module=_FakeOrt)
    assert resolution.available is False
    assert "CUDAExecutionProvider" in resolution.reason
    assert "RF_EXPORTER_CUDA_EP_LIB" in resolution.reason


def test_missing_plugin_file_is_reported(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("RF_EXPORTER_TRT_RTX_EP_LIB", raising=False)
    resolution = resolve_provider(
        "tensorrt_rtx",
        plugin_paths={"tensorrt_rtx": str(tmp_path / "missing.dll")},
        ort_module=_FakeOrt,
    )
    assert resolution.available is False
    assert "not found" in resolution.reason


def test_plugin_package_name_is_used_for_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """TensorRT RTX 0.4 registers as ``nv_tensorrt_rtx``, not the legacy CamelCase name."""
    library = tmp_path / "plugin.dll"
    library.write_bytes(b"dll")
    registered: list[tuple[str, str]] = []

    class _FakeModule:
        @staticmethod
        def get_ep_name() -> str:
            return "nv_tensorrt_rtx"

        @staticmethod
        def get_library_path() -> str:
            return str(library)

    class _PluginOrt:
        @staticmethod
        def get_available_providers() -> list[str]:
            return ["CPUExecutionProvider", "nv_tensorrt_rtx"]

        @staticmethod
        def register_execution_provider_library(name: str, path: str) -> None:
            registered.append((name, path))

        @staticmethod
        def get_ep_devices() -> list[Any]:
            return [
                type(
                    "Device",
                    (),
                    {"ep_name": "nv_tensorrt_rtx", "ep_metadata": {}},
                )()
            ]

    monkeypatch.delenv("RF_EXPORTER_TRT_RTX_EP_LIB", raising=False)
    monkeypatch.setattr(
        "rfdetr_benchmark._plugin_module",
        lambda spec: _FakeModule if spec.key == "tensorrt_rtx" else None,
    )

    resolution = resolve_provider("tensorrt_rtx", ort_module=_PluginOrt)

    assert resolution.available is True
    assert resolution.ep_name == "nv_tensorrt_rtx"
    assert resolution.registration_name == "nv_tensorrt_rtx"
    assert registered == [("nv_tensorrt_rtx", str(library))]


def test_cuda_plugin_package_works_with_vanilla_onnxruntime(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``onnxruntime-ep-cuda12/13`` expose ``onnxruntime_ep_cuda`` and register CUDAExecutionProvider."""
    library = tmp_path / "onnxruntime_providers_cuda.dll"
    library.write_bytes(b"dll")
    registered: list[tuple[str, str]] = []

    class _FakeCudaModule:
        @staticmethod
        def get_ep_name() -> str:
            return "CUDAExecutionProvider"

        @staticmethod
        def get_library_path() -> str:
            return str(library)

    class _CudaOrt:
        @staticmethod
        def get_available_providers() -> list[str]:
            return ["CPUExecutionProvider", "CUDAExecutionProvider"]

        @staticmethod
        def register_execution_provider_library(name: str, path: str) -> None:
            registered.append((name, path))

        @staticmethod
        def get_ep_devices() -> list[Any]:
            return [
                type(
                    "Device",
                    (),
                    {"ep_name": "CUDAExecutionProvider", "ep_metadata": {}},
                )()
            ]

    monkeypatch.delenv("RF_EXPORTER_CUDA_EP_LIB", raising=False)
    monkeypatch.setattr(
        "rfdetr_benchmark._plugin_module",
        lambda spec: _FakeCudaModule if spec.key == "cuda" else None,
    )

    resolution = resolve_provider("cuda", ort_module=_CudaOrt)

    assert resolution.available is True
    assert resolution.ep_name == "CUDAExecutionProvider"
    assert resolution.registration_name == "CUDAExecutionProvider"
    assert registered == [("CUDAExecutionProvider", str(library))]


def test_openvino_gpu_device_names_include_indexed_gpus() -> None:
    def device(ov_device: str) -> Any:
        return type("Device", (), {"ep_metadata": {"ov_device": ov_device}})()

    assert _is_openvino_gpu(device("GPU")) is True
    assert _is_openvino_gpu(device("GPU.0")) is True
    assert _is_openvino_gpu(device("GPU.1")) is True
    assert _is_openvino_gpu(device("CPU")) is False
    assert _is_openvino_gpu(device("NPU")) is False


# --------------------------------------------------------------------------- provider options


def test_openvino_options_follow_artifact_precision_and_batch(tmp_path: Path) -> None:
    spec = PROVIDERS["openvino_gpu"]
    options = _provider_options(spec, precision="fp16", batch_size=1, cache_root=tmp_path)
    config = json.loads(options["load_config"])
    assert config["GPU"]["INFERENCE_PRECISION_HINT"] == "f16"
    assert config["GPU"]["PERFORMANCE_HINT"] == "LATENCY"
    assert Path(config["GPU"]["CACHE_DIR"]).is_dir()

    options = _provider_options(spec, precision="fp32", batch_size=3, cache_root=tmp_path)
    config = json.loads(options["load_config"])
    assert config["GPU"]["INFERENCE_PRECISION_HINT"] == "f32"
    assert config["GPU"]["PERFORMANCE_HINT"] == "THROUGHPUT"


def test_tensorrt_rtx_options_enable_engine_cache(tmp_path: Path) -> None:
    options = _provider_options(
        PROVIDERS["tensorrt_rtx"], precision="fp32", batch_size=1, cache_root=tmp_path
    )
    assert options["enable_cuda_graph"] == "1"
    assert Path(options["nv_runtime_cache_path"]).is_dir()


def test_cpu_has_no_provider_options() -> None:
    assert _provider_options(PROVIDERS["cpu"], precision="fp32", batch_size=1, cache_root=None) == {}


# --------------------------------------------------------------------------- hardware


def test_hardware_identity_is_stable() -> None:
    first = detect_hardware()
    second = detect_hardware()
    assert first == second
    assert len(first["id"]) == 12


# --------------------------------------------------------------------------- orchestration


def test_unavailable_provider_yields_data_not_a_crash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"onnx")

    monkeypatch.setattr(
        "rfdetr_benchmark.detect_hardware",
        lambda: {"id": "test-hw", "cpu": "x", "gpus": []},
    )
    monkeypatch.setattr(
        "rfdetr_benchmark.resolve_provider",
        lambda provider, **kwargs: ProviderResolution(False, "provider missing"),
    )

    block = benchmark_artifact(
        artifact,
        providers=["cuda"],
        modes=["host"],
        protocol=BenchmarkProtocol(images=1, warmup_passes=0, passes=1),
        precision="fp16",
        batch_size=1,
        resolution=384,
        images=[],
    )

    assert block["schema_version"] == BENCHMARK_SCHEMA_VERSION
    assert block["results"] == {}
    assert block["unavailable"][0]["provider"] == "cuda"
    assert block["unavailable"][0]["reason"] == "provider missing"
    assert block["hardware"]["id"] == "test-hw"


def test_provider_order_is_canonical() -> None:
    assert PROVIDER_ORDER == ("cpu", "openvino_gpu", "cuda", "tensorrt_rtx")
    assert set(PROVIDERS) == set(PROVIDER_ORDER)


# --------------------------------------------------------------------------- CUDA runtime DLLs


def test_nvidia_dll_directories_find_the_wheel_layout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "nvidia" / "cudnn" / "bin"
    bin_dir.mkdir(parents=True)
    (tmp_path / "nvidia" / "cudnn" / "include").mkdir()

    monkeypatch.setattr(
        rfdetr_benchmark.sysconfig,
        "get_paths",
        lambda: {"purelib": str(tmp_path), "platlib": str(tmp_path)},
    )
    monkeypatch.setattr(rfdetr_benchmark.site, "getsitepackages", lambda: [])

    assert rfdetr_benchmark._nvidia_dll_directories() == [bin_dir]


def test_nvidia_dll_directories_are_registered_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "nvidia" / "cublas" / "bin"
    bin_dir.mkdir(parents=True)
    calls: list[str] = []

    monkeypatch.setattr(rfdetr_benchmark, "_NVIDIA_DLL_DIRECTORIES", None)
    monkeypatch.setattr(rfdetr_benchmark, "_NVIDIA_DLL_HANDLES", [])
    monkeypatch.setattr(rfdetr_benchmark, "_nvidia_dll_directories", lambda: [bin_dir])
    monkeypatch.setattr(rfdetr_benchmark.os, "name", "nt")
    monkeypatch.setenv("PATH", r"C:\Windows")
    monkeypatch.setattr(
        rfdetr_benchmark.os,
        "add_dll_directory",
        lambda path: calls.append(path) or object(),
        raising=False,
    )

    assert rfdetr_benchmark._register_nvidia_dll_directories() == [str(bin_dir)]
    assert os.environ["PATH"].split(os.pathsep)[0] == str(bin_dir)
    resolved_path = os.environ["PATH"]

    assert rfdetr_benchmark._register_nvidia_dll_directories() == [str(bin_dir)]
    assert os.environ["PATH"] == resolved_path, "PATH must only be extended once"
    assert calls == [str(bin_dir)], "DLL directories must only be added once"

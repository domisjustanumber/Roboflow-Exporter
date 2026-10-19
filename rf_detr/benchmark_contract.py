"""Source-library internal benchmark device contract.

The accuracy passes must run on the same device as the source library's own benchmark. For
``rfdetr==1.11.2``, ``rfdetr.export.benchmark.main`` hardcodes ``CUDAExecutionProvider`` and
``TimeProfiler(device=f"cuda:{device}")`` with a default device index of 0. This module is the
single source for that mapping.
"""

from __future__ import annotations

from typing import Any

from .identity import source_library_version

SUPPORTED_RFDETR_VERSION = "1.11.2"
INTERNAL_BENCHMARK_TOOL = "rfdetr.export.benchmark.main"
INTERNAL_BENCHMARK_DEVICE = "cuda:0"
INTERNAL_BENCHMARK_PROVIDER = "CUDAExecutionProvider"


def _assert_supported_version() -> str:
    installed = source_library_version()
    if installed != SUPPORTED_RFDETR_VERSION:
        raise RuntimeError(
            f"the internal-benchmark device mapping is pinned to rfdetr {SUPPORTED_RFDETR_VERSION}; "
            f"installed version is {installed}. Review rfdetr.export.benchmark.main's device/provider "
            "selection and update rf_detr/benchmark_contract.py before running accuracy."
        )
    return installed


def internal_benchmark_device() -> dict[str, Any]:
    """Return the device/provider used by the source library's benchmark tool.

    Raises:
        RuntimeError: When the installed rfdetr version has no reviewed mapping.
    """
    _assert_supported_version()
    return {
        "tool": INTERNAL_BENCHMARK_TOOL,
        "device": INTERNAL_BENCHMARK_DEVICE,
        "provider": INTERNAL_BENCHMARK_PROVIDER,
        "selection": "hardcoded",
        "source_library": "rfdetr",
        "source_version": SUPPORTED_RFDETR_VERSION,
    }


def accuracy_device() -> dict[str, Any]:
    """Return the report-ready accuracy device block."""
    internal = internal_benchmark_device()
    return {
        "type": "cuda",
        "index": 0,
        "torch_device": INTERNAL_BENCHMARK_DEVICE,
        "ort_provider": INTERNAL_BENCHMARK_PROVIDER,
        "matches_internal": True,
        "selection": "source_library_internal_benchmark",
        "internal_benchmark": internal,
    }


def is_cuda_required() -> bool:
    """Whether the source benchmark selects CUDA."""
    return accuracy_device()["type"] == "cuda"


__all__ = [
    "INTERNAL_BENCHMARK_DEVICE",
    "INTERNAL_BENCHMARK_PROVIDER",
    "INTERNAL_BENCHMARK_TOOL",
    "SUPPORTED_RFDETR_VERSION",
    "accuracy_device",
    "internal_benchmark_device",
    "is_cuda_required",
]

"""Generic adaptive throughput measurement.

The caller supplies a zero-argument-index runner over preloaded batches. Timing and aggregation
are independent of ONNX Runtime and of any report schema.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

DEFAULT_PROTOCOL: dict[str, Any] = {
    "version": 1,
    "images": 120,
    "warmup_passes": 1,
    "passes": 5,
    "min_pass_seconds": 1.0,
    "max_pass_seconds": 30.0,
    "cpu_threads": 0,
    "timing_scope": "session",
}


def run_passes(
    runner: Callable[[int], None],
    *,
    batch_count: int,
    batch_rows: int,
    protocol: Mapping[str, Any],
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Warm up, then time adaptive passes over a preloaded batch pool."""
    if batch_count < 1:
        raise ValueError("batch_count must be >= 1")
    if batch_rows < 1:
        raise ValueError("batch_rows must be >= 1")
    warmup_passes = int(protocol.get("warmup_passes", 1))
    passes = int(protocol.get("passes", 5))
    min_seconds = float(protocol.get("min_pass_seconds", 1.0))
    max_seconds = float(protocol.get("max_pass_seconds", 30.0))
    if passes < 1:
        raise ValueError("protocol passes must be >= 1")
    if min_seconds < 0 or max_seconds < min_seconds:
        raise ValueError("protocol pass durations are invalid")

    for _ in range(warmup_passes):
        for index in range(batch_count):
            runner(index)

    pass_throughputs: list[float] = []
    pass_ms: list[float] = []
    pass_images: list[int] = []
    iteration_ms: list[float] = []

    for _ in range(passes):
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
            if elapsed >= max_seconds:
                break
            if elapsed >= min_seconds and cycle >= batch_count:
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
        "cv": round(cv, 6),
        "pass_throughputs": [round(value, 3) for value in pass_throughputs],
        "pass_ms": [round(value, 3) for value in pass_ms],
        "pass_images": pass_images,
    }


def build_record(
    timing: Mapping[str, Any],
    *,
    provider: str,
    provider_label: str,
    ep_name: str,
    mode: str,
    scenario: str,
    timing_scope: str,
    hardware_id: str,
    environment_id: str,
    artifact_sha256: str,
    protocol_id: str,
    comparison_key: str | None = None,
    device: Mapping[str, Any] | None = None,
    session: Mapping[str, Any] | None = None,
    provider_options: Mapping[str, Any] | None = None,
    ep_package: Mapping[str, Any] | None = None,
    ep_plugin: Mapping[str, Any] | None = None,
    input_signature_id: str | None = None,
) -> dict[str, Any]:
    """Combine a timing result with provider/session metadata into a report record."""
    record: dict[str, Any] = {
        "record_id": f"{provider}/{mode}/{hardware_id}",
        "status": "measured",
        "provider": provider,
        "provider_label": provider_label,
        "ep_name": ep_name,
        "mode": mode,
        "scenario": scenario,
        "timing_scope": timing_scope,
        "hardware_id": hardware_id,
        "environment_id": environment_id,
        "artifact_sha256": artifact_sha256,
        "protocol_id": protocol_id,
        "timing": dict(timing),
        "stale": False,
    }
    if comparison_key:
        record["comparison_key"] = comparison_key
    if device is not None:
        record["device"] = dict(device)
    if session is not None:
        record["session"] = dict(session)
    if provider_options is not None:
        record["provider_options"] = dict(provider_options)
    if ep_package is not None:
        record["ep_package"] = dict(ep_package)
    if ep_plugin is not None:
        record["ep_plugin"] = dict(ep_plugin)
    if input_signature_id is not None:
        record["input_signature_id"] = input_signature_id
    return record


def unavailable_record(
    *,
    provider: str,
    reason: str,
    mode: str | None = None,
) -> dict[str, Any]:
    """Create an unavailable-provider entry."""
    return {"provider": provider, "mode": mode, "reason": reason}


__all__ = [
    "DEFAULT_PROTOCOL",
    "build_record",
    "run_passes",
    "unavailable_record",
]

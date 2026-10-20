"""Throughput benchmark orchestration on top of onnx_runtime and skellybench."""

from __future__ import annotations

import gc
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from onnx_runtime.preprocess import preprocess_batch
from onnx_runtime.providers import (
    provider_spec,
    resolve_provider,
    sanitize_provider_options,
)
from onnx_runtime.session import SessionBundle, create_session
from onnx_runtime.throughput import build_record, run_passes, unavailable_record
from rf_detr.identity import RfdetrModelIdentity
from skellybench import (
    THROUGHPUT_SCENARIO,
    BenchmarkProtocol,
    benchmark_report_paths,
    build_benchmark_report,
    comparison_key,
    input_signature_id,
    write_benchmark_report,
)

from .metadata import benchmark_model_metadata, ep_report_metadata, model_report_link
from .run_context import finish_run_context, hardware_environment_ids


@dataclass(frozen=True)
class BenchmarkRun:
    """One benchmark report written by the orchestrator."""

    report: dict[str, Any]
    path: Path
    run_id: str


def select_images(paths: Sequence[Path], count: int) -> list[Path]:
    """Deterministically stride-sample *count* images from a sorted path list."""
    ordered = list(paths)
    if count < 1:
        raise ValueError("benchmark image count must be >= 1")
    if count >= len(ordered):
        return ordered
    step = len(ordered) / float(count)
    return [ordered[int(index * step)] for index in range(count)]


def load_benchmark_batches(
    paths: Sequence[Path],
    *,
    batch_size: int,
    height: int,
    width: int,
) -> list[np.ndarray]:
    """Preprocess complete batches once, outside every timed region."""
    usable = (len(paths) // batch_size) * batch_size
    if usable == 0:
        raise ValueError(f"need at least {batch_size} images for one complete batch")
    batches: list[np.ndarray] = []
    for start in range(0, usable, batch_size):
        images = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as handle:
                handle.load()
                images.append(handle.convert("RGB"))
        batches.append(preprocess_batch(images, height, width))
    return batches


def _device_runner(ort: Any, bundle: SessionBundle, batches: Sequence[np.ndarray]) -> Callable[[int], None]:
    outputs = list(bundle.session.get_outputs())
    static_shapes = all(
        all(isinstance(dim, int) and dim > 0 for dim in output.shape) for output in outputs
    )
    bindings: list[Any] = []
    for batch in batches:
        binding = bundle.session.io_binding()
        input_value = ort.OrtValue.ortvalue_from_numpy(batch, bundle.binding_device, 0)
        binding.bind_ortvalue_input(bundle.input_name, input_value)
        if static_shapes:
            for output in outputs:
                value = ort.OrtValue.ortvalue_from_shape_and_type(
                    list(output.shape), np.float32, bundle.binding_device, 0
                )
                binding.bind_ortvalue_output(output.name, value)
        else:
            for output in outputs:
                binding.bind_output(output.name, "cpu")
        bindings.append(binding)

    def runner(index: int) -> None:
        binding = bindings[index % len(bindings)]
        bundle.session.run_with_iobinding(binding)
        binding.synchronize_outputs()

    return runner


def run_benchmark(
    identity: RfdetrModelIdentity,
    *,
    artifact_path: str | Path,
    batch_size: int,
    precision: str,
    image_paths: Sequence[Path],
    run: Mapping[str, Any],
    run_id: str,
    providers: Sequence[str],
    modes: Sequence[str],
    protocol: BenchmarkProtocol,
    output_root: str | Path,
    plugin_paths: Mapping[str, str] | None = None,
    cache_root: str | Path | None = None,
    ort_module: Any | None = None,
) -> BenchmarkRun:
    """Run requested providers/modes and write one throughput report."""
    artifact = Path(artifact_path)
    model = benchmark_model_metadata(
        identity,
        artifact_path=artifact,
        batch_size=batch_size,
        precision=precision,
    )
    model_signature = identity.source_input_signature(batch_size)
    protocol_block = protocol.payload(signature_id=input_signature_id(model_signature))
    hardware_id, environment_id = hardware_environment_ids(dict(run))
    selected = select_images(image_paths, int(protocol.images))
    batches = load_benchmark_batches(
        selected,
        batch_size=batch_size,
        height=identity.resolution,
        width=identity.resolution,
    )
    batch_rows = batch_size
    artifact_sha = str(model["artifact"]["sha256"])
    report_paths = benchmark_report_paths(output_root, artifact, run_id)
    if report_paths[0].exists() or report_paths[1].exists():
        raise FileExistsError(
            f"benchmark report already exists for run_id {run_id!r}: {report_paths[0]}"
        )
    records: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []

    for provider_key in providers:
        spec = provider_spec(provider_key)
        resolution = resolve_provider(
            provider_key, plugin_paths=plugin_paths, ort_module=ort_module
        )
        if not resolution.available:
            unavailable.append(unavailable_record(provider=provider_key, reason=resolution.reason))
            continue
        for mode in modes:
            bundle: SessionBundle | None = None
            runner: Callable[[int], Any] | None = None
            try:
                bundle = create_session(
                    artifact,
                    provider=provider_key,
                    device_id=0,
                    cpu_threads=protocol.cpu_threads,
                    precision=precision,
                    batch_size=batch_size,
                    plugin_paths=plugin_paths,
                    resolution=resolution,
                    cache_root=cache_root,
                    ort_module=ort_module,
                    run_first_inference=True,
                    strict=True,
                )
                if mode == "device":
                    if ort_module is None:
                        import onnxruntime as ort
                    else:
                        ort = ort_module
                    runner = _device_runner(ort, bundle, batches)
                else:
                    runner = lambda index, bundle=bundle: bundle.session.run(
                        None, {bundle.input_name: batches[index % len(batches)]}
                    )
                timing = run_passes(
                    runner,
                    batch_count=len(batches),
                    batch_rows=batch_rows,
                    protocol={
                        "warmup_passes": protocol.warmup_passes,
                        "passes": protocol.passes,
                        "min_pass_seconds": protocol.min_pass_seconds,
                        "max_pass_seconds": protocol.max_pass_seconds,
                    },
                )
                key = comparison_key(
                    artifact_sha256=artifact_sha,
                    hardware_id=hardware_id,
                    environment_id=environment_id,
                    protocol_id=str(protocol_block["protocol_id"]),
                    provider=provider_key,
                    mode=mode,
                )
                ep_package, ep_plugin = ep_report_metadata(provider_key, bundle)
                record = build_record(
                    timing,
                    provider=provider_key,
                    provider_label=spec.label,
                    ep_name=bundle.ep_name,
                    mode=mode,
                    scenario=THROUGHPUT_SCENARIO,
                    timing_scope=protocol.timing_scope,
                    hardware_id=hardware_id,
                    environment_id=environment_id,
                    artifact_sha256=artifact_sha,
                    protocol_id=str(protocol_block["protocol_id"]),
                    comparison_key=key,
                    device={
                        "type": "gpu" if provider_key in {"cuda", "tensorrt_rtx"} else "cpu",
                        "index": 0 if provider_key in {"cuda", "tensorrt_rtx"} else None,
                    },
                    session={
                        "create_ms": round(bundle.create_ms, 3),
                        "first_inference_ms": (
                            round(bundle.first_inference_ms, 3)
                            if bundle.first_inference_ms is not None
                            else None
                        ),
                        "providers": bundle.providers,
                    },
                    provider_options=sanitize_provider_options(bundle.provider_options),
                    ep_package=ep_package,
                    ep_plugin=ep_plugin,
                    input_signature_id=model["input_signature_id"],
                )
                if provider_key in {"cuda", "tensorrt_rtx"} and (run.get("hardware") or {}).get("gpus"):
                    record["device"] = (run["hardware"]["gpus"] or [None])[0]
                records.append(record)
            except Exception as exc:
                unavailable.append(
                    unavailable_record(
                        provider=provider_key,
                        mode=mode,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                )
            finally:
                runner = None
                if bundle is not None:
                    bundle = None
                gc.collect()

    performance = {
        "scenario": THROUGHPUT_SCENARIO,
        "protocol": protocol_block,
        "records": records,
        "unavailable": unavailable,
    }
    model_report_paths = _model_report_link(identity, artifact, batch_size, precision)
    report = build_benchmark_report(
        run=dict(run),
        model=model,
        performance=performance,
        model_report=model_report_paths,
        generated_at=run.get("finished_at") or run.get("started_at"),
    )
    paths = report_paths
    write_benchmark_report(paths, report)
    return BenchmarkRun(report=report, path=paths[0], run_id=run_id)


def _model_report_link(
    identity: RfdetrModelIdentity,
    artifact: Path,
    batch_size: int,
    precision: str,
) -> dict[str, Any]:
    from skellybench import model_report_paths

    from rf_detr.identity import onnx_model_id

    report_id = onnx_model_id(identity, batch_size, precision)
    paths = model_report_paths(artifact)
    return model_report_link(report_id=report_id, filename=paths.json_path.name)


def finished_run(run: Mapping[str, Any]) -> dict[str, Any]:
    """Return a run context with a finish timestamp."""
    return finish_run_context(dict(run))


__all__ = [
    "BenchmarkRun",
    "finished_run",
    "load_benchmark_batches",
    "run_benchmark",
    "select_images",
]

"""Performance benchmarks: one report per artifact and execution provider."""

from __future__ import annotations

import gc
import hashlib
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from onnx_runtime.preprocess import preprocess_batch
from onnx_runtime.providers import resolve_provider
from onnx_runtime.session import SessionBundle, create_session
from onnx_runtime.throughput import run_passes
from rf_detr.model_report import onnx_subject
from skellybench import PerformanceProtocol, build_benchmark_report, write_benchmark_report

from .artifacts import ArtifactInfo
from .devices import ort_execution
from .run_context import RunContext

LOGGER = logging.getLogger("rfdetr_exporter")


@dataclass(frozen=True)
class PerformanceResult:
    """One performance benchmark report written by this run."""

    subject_id: str
    report_id: str
    json_path: Path
    provider: str
    status: str
    reason: str | None = None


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


def performance_dataset(all_paths: Sequence[Path], selected: Sequence[Path], used: int) -> dict[str, Any]:
    names = "\n".join(path.name for path in selected[:used])
    return {
        "name": "coco-val2017",
        "annotation_sha256": None,
        "image_list_sha256": hashlib.sha256(names.encode("utf-8")).hexdigest(),
        "images_available": len(all_paths),
        "images_used": used,
        "selection": f"stride sample of {len(selected)}",
        "limit": None,
    }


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


def _write(
    ctx: RunContext,
    family_dir: Path,
    *,
    subject: Mapping[str, Any],
    execution: Mapping[str, Any],
    status: str,
    provider: str,
    dataset: Mapping[str, Any] | None = None,
    protocol: Mapping[str, Any] | None = None,
    performance: Mapping[str, Any] | None = None,
    reason: str | None = None,
) -> PerformanceResult:
    report = build_benchmark_report(
        benchmark_type="performance",
        status=status,
        execution=execution,
        subject=subject,
        dataset=dataset,
        protocol=protocol,
        performance=performance,
        reason=reason,
        **ctx.blocks,
    )
    path = write_benchmark_report(family_dir, report).json
    return PerformanceResult(str(subject["subject_id"]), report["report_id"], path, provider, status, reason)


def run_benchmark(
    info: ArtifactInfo,
    *,
    ctx: RunContext,
    family_dir: Path,
    image_paths: Sequence[Path],
    providers: Sequence[str],
    modes: Sequence[str],
    protocol: PerformanceProtocol,
    plugin_paths: Mapping[str, str] | None = None,
    cache_root: str | Path | None = None,
    ort_module: Any | None = None,
) -> list[PerformanceResult]:
    """Benchmark one artifact on each provider. Write one report per provider, also when unavailable."""
    identity = info.spec.identity
    batch_size = info.spec.batch_size
    subject = onnx_subject(identity, batch_size=batch_size, precision=info.spec.precision, artifact=info.artifact)
    selected = select_images(image_paths, int(protocol.images))
    batches = load_benchmark_batches(
        selected, batch_size=batch_size, height=identity.resolution, width=identity.resolution
    )
    dataset = performance_dataset(image_paths, selected, len(batches) * batch_size)
    protocol_block = protocol.block(batch_size=batch_size)
    ort = ort_module
    if ort is None:
        import onnxruntime as ort

    results: list[PerformanceResult] = []
    for provider_key in providers:
        resolution = resolve_provider(provider_key, plugin_paths=plugin_paths, ort_module=ort)
        if not resolution.available:
            execution = _bare_execution(ctx, provider_key, ort)
            results.append(_write(ctx, family_dir, subject=subject, execution=execution, status="unavailable",
                                  provider=provider_key, reason=resolution.reason))
            continue
        records: list[dict[str, Any]] = []
        unavailable: list[dict[str, Any]] = []
        execution = None
        for mode in modes:
            bundle: SessionBundle | None = None
            try:
                bundle = create_session(
                    info.path,
                    provider=provider_key,
                    device_id=0,
                    cpu_threads=protocol.cpu_threads,
                    precision=info.spec.precision,
                    batch_size=batch_size,
                    plugin_paths=plugin_paths,
                    resolution=resolution,
                    cache_root=cache_root,
                    ort_module=ort,
                    run_first_inference=True,
                    strict=True,
                )
                if mode == "device":
                    runner = _device_runner(ort, bundle, batches)
                else:
                    runner = lambda index, bundle=bundle: bundle.session.run(
                        None, {bundle.input_name: batches[index % len(batches)]}
                    )
                timing = run_passes(
                    runner,
                    batch_count=len(batches),
                    batch_rows=batch_size,
                    protocol=protocol.as_dict(),
                )
                if execution is None:
                    execution = ort_execution(ctx.host, provider_key, bundle=bundle, device_id=0, ort_module=ort)
                records.append(
                    {
                        "mode": mode,
                        "timing_scope": protocol.timing_scope,
                        "timing": timing,
                        "session": {
                            "create_ms": round(bundle.create_ms, 3),
                            "first_inference_ms": (
                                round(bundle.first_inference_ms, 3) if bundle.first_inference_ms is not None else None
                            ),
                            "providers": list(bundle.providers),
                        },
                    }
                )
            except Exception as exc:
                unavailable.append({"mode": mode, "reason": f"{type(exc).__name__}: {exc}"})
            finally:
                runner = None
                bundle = None
                gc.collect()
        if execution is None:
            execution = _bare_execution(ctx, provider_key, ort)
        if records:
            results.append(_write(
                ctx, family_dir, subject=subject, execution=execution, status="measured", provider=provider_key,
                dataset=dataset, protocol=protocol_block,
                performance={"records": records, "unavailable": unavailable},
            ))
        else:
            reason = "; ".join(f"{item['mode']}: {item['reason']}" for item in unavailable) or "no mode ran"
            results.append(_write(ctx, family_dir, subject=subject, execution=execution, status="error",
                                  provider=provider_key, reason=reason))
    return results


def _bare_execution(ctx: RunContext, provider_key: str, ort: Any) -> dict[str, Any]:
    """An execution block without a session: the device only, when the mapping works."""
    try:
        return ort_execution(ctx.host, provider_key, bundle=None, device_id=0, ort_module=ort, libraries={})
    except Exception:
        from onnx_runtime.providers import provider_spec
        from skellybench import blocks, ep_slug

        spec = provider_spec(provider_key)
        return blocks.build_execution(
            host=ctx.host,
            runtime="onnxruntime",
            runtime_version=getattr(ort, "__version__", None),
            provider_key=provider_key,
            provider_slug=ep_slug(provider_key),
            provider_label=spec.label,
            ep_name=spec.ep_name,
            device_kind="gpu" if provider_key != "cpu" else "cpu",
        )


__all__ = ["PerformanceResult", "load_benchmark_batches", "run_benchmark", "select_images"]

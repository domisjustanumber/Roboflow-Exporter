"""End-to-end export, accuracy, benchmark, and report orchestration."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rf_detr.identity import RfdetrModelIdentity, ensure_checkpoint
from rf_detr.python_inference import load_source_model
from skellybench import BenchmarkProtocol, THROUGHPUT_SCENARIO

from .accuracy import AccuracyRun, run_accuracy
from .artifacts import ArtifactInfo, ArtifactSpec, ensure_artifact
from .benchmark import run_benchmark
from .metadata import snapshot_entry
from .reports import (
    ensure_onnx_model_report,
    ensure_source_model_report,
    write_accuracy_benchmark_report,
    write_run_artifacts,
)
from .run_context import finish_run_context, make_run_context, make_run_id
from .sidecar import write_family_sidecar

LOGGER = logging.getLogger("rfdetr_exporter")


DEFAULT_ACCURACY_DEVICE = "cuda:0"


def _complete_batches(paths: Sequence[Path], batch_size: int) -> int:
    return (len(paths) // batch_size) * batch_size


def _prepare_dataset(args: Any) -> tuple[Any | None, dict[str, int] | None]:
    needs_dataset = args.benchmark_only or args.benchmark_providers or not args.skip_validation
    if not needs_dataset:
        return None, None

    from .coco_dataset import build_ground_truth, ensure_validation_dataset

    dataset = ensure_validation_dataset(args.coco_root)
    image_id_by_name = None
    if not args.skip_validation and not args.benchmark_only:
        image_id_by_name = build_ground_truth(dataset.annotation_file)
    return dataset, image_id_by_name


def _load_source_model(
    identity: RfdetrModelIdentity,
    args: Any,
) -> tuple[Any | None, str | None]:
    from rf_detr.benchmark_contract import accuracy_device

    device = accuracy_device()["torch_device"]
    try:
        weights = ensure_checkpoint(identity, args.cache_root)
        return load_source_model(identity, weights, device=device), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _source_models(
    identities: Sequence[RfdetrModelIdentity],
    batch_sizes: Sequence[int],
    args: Any,
) -> dict[tuple[str, int], Any]:
    source_models: dict[tuple[str, int], Any] = {}
    if args.skip_validation:
        return source_models
    for identity in identities:
        model, error = _load_source_model(identity, args)
        if model is None:
            LOGGER.warning("source model unavailable for %s: %s", identity.model_id, error)
        for batch_size in batch_sizes:
            source_models[(identity.size_key, batch_size)] = model
    return source_models


def _protocol_from_args(args: Any) -> BenchmarkProtocol:
    return BenchmarkProtocol(
        scenario=THROUGHPUT_SCENARIO,
        images=args.benchmark_images,
        warmup_passes=args.benchmark_warmup_passes,
        passes=args.benchmark_passes,
        min_pass_seconds=args.benchmark_min_pass_seconds,
        max_pass_seconds=args.benchmark_max_pass_seconds,
        cpu_threads=args.benchmark_cpu_threads,
        timing_scope="session",
    )


def execute(args: Any, variants: Sequence[Any], *, argv: Sequence[str] | None = None) -> int:
    """Run the export/accuracy/benchmark/report matrix.

    ``variants`` is any sequence whose entries expose ``identity``, ``batch_size``, ``precision``
    and ``stem``; this keeps the CLI's lightweight ``Variant`` type out of this module.
    """
    base_run_id = make_run_id(args)
    accuracy_run_id = f"{base_run_id}-accuracy"
    throughput_run_id = f"{base_run_id}-throughput"
    accuracy_run = make_run_context(args, argv=argv, run_id=accuracy_run_id)
    throughput_run = make_run_context(args, argv=argv, run_id=throughput_run_id)

    dataset, image_id_by_name = _prepare_dataset(args)
    specs = [
        ArtifactSpec(identity=variant.identity, batch_size=variant.batch_size, precision=variant.precision)
        for variant in variants
    ]

    if args.benchmark_only:
        if dataset is None:
            raise RuntimeError("benchmark-only requires the COCO dataset")
        return _run_benchmark_only(
            args,
            specs,
            dataset=dataset,
            run=throughput_run,
        )

    artifacts: dict[tuple[str, int, str], ArtifactInfo] = {}
    from report_core import project_version

    exporter_version = project_version()
    for spec in specs:
        info = ensure_artifact(
            spec,
            exports_root=args.exports_root,
            build_root=args.build_root,
            cache_root=args.cache_root,
            force=args.force,
            exporter_version=exporter_version,
        )
        artifacts[(spec.identity.size_key, spec.batch_size, spec.precision)] = info
        LOGGER.info("artifact: %s", info.path.name)

    sidecar = write_family_sidecar(args.exports_root)
    if sidecar is not None:
        LOGGER.info("sidecar: %s", sidecar.name)

    accuracy_results: dict[tuple[str, int, str], AccuracyRun] = {}
    accuracy_reports: dict[tuple[str, int, str], Any] = {}
    if not args.skip_validation:
        if image_id_by_name is None:
            raise RuntimeError("COCO image-id mapping is required for accuracy")
        source_models = _source_models(
            list(dict.fromkeys(spec.identity for spec in specs)),
            list(dict.fromkeys(spec.batch_size for spec in specs)),
            args,
        )
        for key, info in artifacts.items():
            identity = info.spec.identity
            result = run_accuracy(
                identity,
                info.path,
                source_model=source_models.get((identity.size_key, info.spec.batch_size)),
                batch_size=info.spec.batch_size,
                dataset=dataset,
                image_id_by_name=image_id_by_name,
                prediction_dir=args.exports_root / "predictions" / accuracy_run_id,
                artifact_sha256=info.sha256,
                run=accuracy_run,
                precision=info.spec.precision,
                limit=args.limit,
                plugin_paths=args.benchmark_ep_plugins,
            )
            accuracy_results[key] = result
            if result.performance is not None:
                report = write_accuracy_benchmark_report(
                    identity,
                    artifact_path=info.path,
                    batch_size=info.spec.batch_size,
                    precision=info.spec.precision,
                    performance=result.performance,
                    run=accuracy_run,
                )
                accuracy_reports[key] = report
            LOGGER.info(
                "accuracy %s b%d %s: %s",
                identity.model_id,
                info.spec.batch_size,
                info.spec.precision,
                result.accuracy.get("status"),
            )
        source_models.clear()

    throughput_reports: dict[tuple[str, int, str], Any] = {}
    if args.benchmark_providers:
        if dataset is None:
            raise RuntimeError("benchmarking requires the COCO dataset")
        protocol = _protocol_from_args(args)
        from .coco_dataset import list_image_paths

        paths = list_image_paths(dataset)
        for key, info in artifacts.items():
            report = run_benchmark(
                info.spec.identity,
                artifact_path=info.path,
                batch_size=info.spec.batch_size,
                precision=info.spec.precision,
                image_paths=paths,
                run=throughput_run,
                run_id=throughput_run_id,
                providers=args.benchmark_providers,
                modes=args.benchmark_modes,
                protocol=protocol,
                plugin_paths=args.benchmark_ep_plugins,
                cache_root=args.cache_root,
            )
            throughput_reports[key] = report
            LOGGER.info("benchmark: %s", report.path.name)

    accuracy_run = finish_run_context(accuracy_run)
    throughput_run = finish_run_context(throughput_run)

    # Model reports are generated once, after all data for this invocation is available.
    for key, info in artifacts.items():
        accuracy = accuracy_results[key].accuracy if key in accuracy_results else None
        benchmarks: list[dict[str, Any]] = []
        if key in accuracy_reports:
            benchmarks.append(accuracy_reports[key].snapshot)
        if key in throughput_reports:
            benchmarks.append(
                snapshot_entry(
                    throughput_reports[key].report,
                    report_path=throughput_reports[key].path,
                    run_id=throughput_run_id,
                )
            )
        result = ensure_onnx_model_report(
            info.spec.identity,
            artifact_path=info.path,
            batch_size=info.spec.batch_size,
            precision=info.spec.precision,
            artifact_sha256=info.sha256,
            source_fp32_sha256=info.source_fp32_sha256,
            accuracy=accuracy,
            benchmarks=benchmarks,
            run=accuracy_run if not args.skip_validation else throughput_run,
            force=args.force,
            require_accuracy=not args.skip_validation,
            command=accuracy_run.get("command"),
        )
        LOGGER.info("model report %s: %s", info.path.name, "written" if result.written else "skipped")

    # One source-checkpoint report per size/batch.
    for identity in dict.fromkeys(info.spec.identity for info in artifacts.values()):
        for batch_size in dict.fromkeys(info.spec.batch_size for info in artifacts.values()):
            candidates = [
                accuracy_results.get((identity.size_key, batch_size, precision))
                for precision in ("fp32", "fp16")
            ]
            accuracy_run_result = next(
                (candidate for candidate in candidates if candidate is not None),
                None,
            )
            accuracy = accuracy_run_result.accuracy if accuracy_run_result is not None else None
            result = ensure_source_model_report(
                identity,
                exports_root=args.exports_root,
                batch_size=batch_size,
                accuracy=accuracy,
                run=accuracy_run if not args.skip_validation else throughput_run,
                force=args.force,
                require_accuracy=not args.skip_validation,
                command=accuracy_run.get("command"),
            )
            LOGGER.info(
                "source report %s b%d: %s",
                identity.model_id,
                batch_size,
                "written" if result.written else "skipped",
            )

    if accuracy_reports:
        write_run_artifacts(
            run=accuracy_run,
            report_files=[report.path for report in accuracy_reports.values()],
            output_root=args.exports_root,
        )
    if throughput_reports:
        write_run_artifacts(
            run=throughput_run,
            report_files=[report.path for report in throughput_reports.values()],
            output_root=args.exports_root,
        )
    from skellybench import write_model_overview

    write_model_overview(args.exports_root)
    LOGGER.info("done: %d artifact(s)", len(artifacts))
    return 0


def _run_benchmark_only(
    args: Any,
    specs: Sequence[ArtifactSpec],
    *,
    dataset: Any,
    run: dict[str, Any],
) -> int:
    from .coco_dataset import list_image_paths

    protocol = _protocol_from_args(args)
    paths = list_image_paths(dataset)
    reports = []
    for spec in specs:
        artifact = spec.artifact_path(args.exports_root)
        if not artifact.is_file() or artifact.stat().st_size == 0:
            LOGGER.warning("skip benchmark %s (artifact missing)", artifact.name)
            continue
        report = run_benchmark(
            spec.identity,
            artifact_path=artifact,
            batch_size=spec.batch_size,
            precision=spec.precision,
            image_paths=paths,
            run=run,
            run_id=str(run["run_id"]),
            providers=args.benchmark_providers,
            modes=args.benchmark_modes,
            protocol=protocol,
            plugin_paths=args.benchmark_ep_plugins,
            cache_root=args.cache_root,
        )
        reports.append(report)
        LOGGER.info("benchmark: %s", report.path.name)
    run = finish_run_context(run)
    if reports:
        write_run_artifacts(
            run=run,
            report_files=[report.path for report in reports],
            output_root=args.exports_root,
        )
    LOGGER.info("done: %d benchmark report(s)", len(reports))
    return 0


__all__ = ["execute"]

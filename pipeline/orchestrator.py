"""End-to-end export, accuracy, benchmark, and report orchestration.

Run flow:

1. Expand the matrix: ``fp16`` adds ``fp32`` for the same size and batch. ``--force`` on fp32 adds
   the fp16 child when that child is on disk.
2. Probe the machine once and claim the run id (``runs/<run_id>.html``, exclusive create). From here
   a failure writes a "run failed" summary.
3. Check each source checkpoint against its source model report.
4. Export artifacts: fp32 first, then fp16 from the published fp32 file. Check reused fp16 parents.
5. Accuracy, per size and batch, one pass after another: source, fp32, fp16.
6. Performance, one report per artifact and execution provider.
7. Supersede old model reports of re-exported artifacts, then write new model reports.
8. Write the sidecar, without artifacts whose comparison (or an ancestor's) failed.
9. Render the HTML pages and the run summary. Exit non-zero when a comparison failed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from report_core import sha256_file
from rf_detr.identity import RfdetrModelIdentity, export_dir
from skellybench import PerformanceProtocol, read_model_report
from skellybench.render import claim_run, render_family, write_run_summary

from .accuracy import AccuracyResult, accuracy_images, annotation_sha256, partner_ids, run_onnx_pass, run_source_passes
from .artifacts import ArtifactInfo, ArtifactSpec, CheckpointInfo, ensure_artifact, ensure_checkpoint_info
from .benchmark import run_benchmark
from .reports import (
    blocked_artifacts,
    check_fp16_parent,
    check_source_checkpoint,
    supersede,
    write_onnx_model_report,
    write_source_model_report,
)
from .run_context import RunContext, capture_run_context, project_version
from .sidecar import write_family_sidecar

LOGGER = logging.getLogger("rfdetr_exporter")


def expand_specs(variants: Sequence[Any], *, exports_root: Path, force: bool) -> list[ArtifactSpec]:
    """Return the specs to run, in export order (fp32 before fp16 for each size and batch).

    ``fp16`` implies ``fp32``. With ``force``, a requested fp32 also re-exports an fp16 child that is
    on disk, so no fp16 points to a superseded parent.
    """
    wanted: dict[tuple[str, int], set[str]] = {}
    identities: dict[str, RfdetrModelIdentity] = {}
    for variant in variants:
        identities[variant.identity.size_key] = variant.identity
        precisions = wanted.setdefault((variant.identity.size_key, variant.batch_size), set())
        precisions.add(variant.precision)
        if variant.precision == "fp16":
            precisions.add("fp32")
    specs = []
    for (size_key, batch_size), precisions in wanted.items():
        identity = identities[size_key]
        if force and "fp32" in precisions and identity.artifact_path(exports_root, batch_size, "fp16").is_file():
            precisions.add("fp16")
        for precision in ("fp32", "fp16"):
            if precision in precisions:
                specs.append(ArtifactSpec(identity=identity, batch_size=batch_size, precision=precision))
    return specs


def _protocol_from_args(args: Any) -> PerformanceProtocol:
    return PerformanceProtocol(
        images=args.benchmark_images,
        warmup_passes=args.benchmark_warmup_passes,
        passes=args.benchmark_passes,
        min_pass_seconds=args.benchmark_min_pass_seconds,
        max_pass_seconds=args.benchmark_max_pass_seconds,
        cpu_threads=args.benchmark_cpu_threads,
        timing_scope="session",
    )


@dataclass
class _RunState:
    artifacts: dict[tuple[str, int, str], ArtifactInfo] = field(default_factory=dict)
    checkpoints: dict[str, CheckpointInfo] = field(default_factory=dict)
    source_results: dict[tuple[str, int], AccuracyResult] = field(default_factory=dict)
    onnx_results: dict[tuple[str, int, str], AccuracyResult] = field(default_factory=dict)
    failed_comparisons: list[str] = field(default_factory=list)


def execute(
    args: Any,
    variants: Sequence[Any],
    *,
    capture: Callable[..., RunContext] = capture_run_context,
) -> int:
    """Run the export, accuracy, benchmark, and report flow. Return the exit code."""
    exports_root = Path(args.exports_root)
    if args.benchmark_only:
        specs = [ArtifactSpec(variant.identity, variant.batch_size, variant.precision) for variant in variants]
    else:
        specs = expand_specs(variants, exports_root=exports_root, force=bool(args.force))
    ctx = capture(exports_root)
    claim_run(exports_root, ctx.state(status="in_progress"))
    LOGGER.info("run id: %s", ctx.run_id)
    try:
        exit_code = _benchmark_only(args, specs, ctx) if args.benchmark_only else _run(args, specs, ctx)
    except BaseException as exc:
        write_run_summary(exports_root, ctx.state(status="failed", exit_code=1, error=f"{type(exc).__name__}: {exc}"))
        raise
    write_run_summary(exports_root, ctx.state(status="finished", exit_code=exit_code))
    LOGGER.info("run summary: %s", exports_root / "runs" / f"{ctx.run_id}.html")
    return exit_code


def _prepare_dataset(args: Any, *, accuracy: bool) -> tuple[Any, dict[str, int] | None]:
    from .coco_dataset import build_ground_truth, ensure_validation_dataset

    dataset = ensure_validation_dataset(args.coco_root)
    return dataset, build_ground_truth(dataset.annotation_file) if accuracy else None


def _run(args: Any, specs: Sequence[ArtifactSpec], ctx: RunContext) -> int:
    exports_root = Path(args.exports_root)
    family = export_dir(exports_root)
    state = _RunState()
    run_accuracy = not args.skip_validation
    dataset = image_id_by_name = None
    if run_accuracy or args.benchmark_providers:
        dataset, image_id_by_name = _prepare_dataset(args, accuracy=run_accuracy)

    identities = list(dict.fromkeys(spec.identity for spec in specs))
    for identity in identities:
        checkpoint = ensure_checkpoint_info(identity, args.cache_root)
        state.checkpoints[identity.size_key] = checkpoint
        check_source_checkpoint(ctx, family, checkpoint, force=bool(args.force))

    exporter_version = project_version()
    for spec in specs:
        info = ensure_artifact(
            spec,
            exports_root=exports_root,
            build_root=args.build_root,
            cache_root=args.cache_root,
            force=bool(args.force),
            exporter_version=exporter_version,
        )
        check_fp16_parent(family, info)
        state.artifacts[(spec.identity.size_key, spec.batch_size, spec.precision)] = info
        LOGGER.info("artifact %s: %s", "exported" if info.created else "reused", info.path.name)
        if info.created:
            supersede(ctx, family, [spec.stem])

    if run_accuracy:
        _accuracy(args, ctx, family, state, specs, dataset, image_id_by_name)

    if args.benchmark_providers:
        from .coco_dataset import list_image_paths

        paths = list_image_paths(dataset)
        protocol = _protocol_from_args(args)
        for info in state.artifacts.values():
            for result in run_benchmark(
                info,
                ctx=ctx,
                family_dir=family,
                image_paths=paths,
                providers=args.benchmark_providers,
                modes=args.benchmark_modes,
                protocol=protocol,
                plugin_paths=args.benchmark_ep_plugins,
                cache_root=args.cache_root,
            ):
                LOGGER.info("performance %s %s: %s", result.subject_id, result.provider, result.status)

    _model_reports(args, ctx, family, state)

    blocked = blocked_artifacts(family)
    sidecar = write_family_sidecar(exports_root, blocked=blocked)
    if sidecar is not None:
        LOGGER.info("sidecar: %s", sidecar.name)
    render_family(family)
    LOGGER.info("done: %d artifact(s)", len(state.artifacts))
    if state.failed_comparisons:
        LOGGER.error("accuracy comparison failed: %s", ", ".join(state.failed_comparisons))
        return 1
    return 0


def _accuracy(
    args: Any,
    ctx: RunContext,
    family: Path,
    state: _RunState,
    specs: Sequence[ArtifactSpec],
    dataset: Any,
    image_id_by_name: dict[str, int] | None,
) -> None:
    from rf_detr.python_inference import load_source_model

    if image_id_by_name is None:
        raise RuntimeError("COCO image-id mapping is required for accuracy")
    annotation_file = Path(dataset.annotation_file)
    annotation_sha = annotation_sha256(annotation_file)
    for identity in dict.fromkeys(spec.identity for spec in specs):
        checkpoint = state.checkpoints[identity.size_key]
        batch_sizes = sorted({spec.batch_size for spec in specs if spec.identity == identity})
        images = {
            batch_size: accuracy_images(dataset, batch_size=batch_size, limit=args.limit, annotation_sha256=annotation_sha)
            for batch_size in batch_sizes
        }
        precisions = {
            batch_size: [spec.precision for spec in specs if spec.identity == identity and spec.batch_size == batch_size]
            for batch_size in batch_sizes
        }
        partners = {
            batch_size: partner_ids(identity, batch_size, ctx.run_id, precisions[batch_size])
            for batch_size in batch_sizes
        }
        sources = run_source_passes(
            identity,
            ctx=ctx,
            family_dir=family,
            checkpoint=checkpoint,
            batch_sizes=batch_sizes,
            images_by_batch=images,
            image_id_by_name=image_id_by_name,
            annotation_file=annotation_file,
            load_model=lambda device, identity=identity, checkpoint=checkpoint: load_source_model(
                identity, checkpoint.path, device=device
            ),
            partners=partners,
        )
        for batch_size, result in sources.items():
            state.source_results[(identity.size_key, batch_size)] = result
            LOGGER.info("accuracy %s b%d: %s", identity.source_subject, batch_size, result.status)
        for batch_size in batch_sizes:
            for precision in precisions[batch_size]:
                info = state.artifacts[(identity.size_key, batch_size, precision)]
                result = run_onnx_pass(
                    info,
                    ctx=ctx,
                    family_dir=family,
                    images=images[batch_size],
                    image_id_by_name=image_id_by_name,
                    annotation_file=annotation_file,
                    partner_report_id=partners[batch_size][info.spec.stem],
                    plugin_paths=args.benchmark_ep_plugins,
                )
                state.onnx_results[(identity.size_key, batch_size, precision)] = result
                LOGGER.info("accuracy %s: %s", info.spec.stem, result.status)


def _model_reports(args: Any, ctx: RunContext, family: Path, state: _RunState) -> None:
    created = [info for info in state.artifacts.values() if info.created]
    for info in state.artifacts.values():
        if not info.created and read_model_report(family, info.spec.stem) is None:
            ctx.warn(
                f"{info.path.name} has no model report and was not exported in this run; "
                "its creation record cannot be recreated, so re-export it with --force"
            )
    if args.skip_validation:
        for info in created:
            ctx.warn(f"model report not written for {info.spec.stem}: accuracy not run (--skip-validation)")
        return
    if args.limit is not None:
        for info in created:
            ctx.warn(f"model report not written for {info.spec.stem}: --limit")
        return

    for size_key, checkpoint in state.checkpoints.items():
        results = sorted(
            ((batch, result) for (size, batch), result in state.source_results.items() if size == size_key),
            key=lambda item: (item[1].status != "measured", item[0]),
        )
        if results:
            write_source_model_report(ctx, family, checkpoint=checkpoint, result=results[0][1])

    for info in created:
        key = (info.spec.identity.size_key, info.spec.batch_size)
        self_result = state.onnx_results.get((*key, info.spec.precision))
        parent_result = (
            state.source_results.get(key)
            if info.spec.precision == "fp32"
            else state.onnx_results.get((*key, "fp32"))
        )
        report = write_onnx_model_report(
            ctx,
            family,
            info=info,
            checkpoint=state.checkpoints[info.spec.identity.size_key],
            self_result=self_result,
            parent_result=parent_result,
        )
        if report is not None:
            LOGGER.info("model report: %s (%s)", info.spec.stem, report["accuracy"]["comparison"]["status"])
            if report["accuracy"]["comparison"]["status"] == "fail":
                state.failed_comparisons.append(info.spec.stem)


def _benchmark_only(args: Any, specs: Sequence[ArtifactSpec], ctx: RunContext) -> int:
    """Benchmark existing artifacts. This does not validate the input contract or write model reports."""
    from .coco_dataset import list_image_paths

    exports_root = Path(args.exports_root)
    family = export_dir(exports_root)
    dataset, _ = _prepare_dataset(args, accuracy=False)
    paths = list_image_paths(dataset)
    protocol = _protocol_from_args(args)
    count = 0
    for spec in specs:
        artifact = spec.artifact_path(exports_root)
        if not artifact.is_file() or artifact.stat().st_size == 0:
            ctx.warn(f"skip benchmark {artifact.name}: artifact missing")
            continue
        info = ArtifactInfo(spec, artifact, sha256_file(artifact), artifact.stat().st_size, False, "")
        for result in run_benchmark(
            info,
            ctx=ctx,
            family_dir=family,
            image_paths=paths,
            providers=args.benchmark_providers,
            modes=args.benchmark_modes,
            protocol=protocol,
            plugin_paths=args.benchmark_ep_plugins,
            cache_root=args.cache_root,
        ):
            count += 1
            LOGGER.info("performance %s %s: %s", result.subject_id, result.provider, result.status)
    render_family(family)
    LOGGER.info("done: %d benchmark report(s)", count)
    return 0


__all__ = ["execute", "expand_specs"]

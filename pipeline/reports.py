"""Model-report and report-lifecycle orchestration."""

from __future__ import annotations

import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skellybench import (
    ModelReportIdentity,
    ModelReportPaths,
    ModelReportWriteResult,
    ensure_model_report,
    model_report_paths,
    rewrite_model_report_html,
    write_model_overview,
)
from report_core import read_json, sha256_file
from rf_detr.identity import (
    RfdetrModelIdentity,
    checkpoint_provenance,
    export_dir,
    onnx_model_id,
    source_model_id,
)
from rf_detr.model_report import build_onnx_model_report, build_source_model_report
from skellybench import (
    benchmark_report_paths,
    build_benchmark_report,
    rewrite_benchmark_report_html,
    rewrite_summary_html,
    write_benchmark_report,
    write_index,
    write_run_summary,
)

from .metadata import benchmark_model_metadata, model_report_link, snapshot_entry


def _run_environment(run: Mapping[str, Any]) -> dict[str, Any] | None:
    hardware = run.get("hardware")
    libraries = run.get("libraries")
    if not isinstance(hardware, Mapping) or not isinstance(libraries, Mapping):
        return None
    return {"hardware": dict(hardware), "libraries": dict(libraries)}


@dataclass(frozen=True)
class AccuracyBenchmarkReport:
    report: dict[str, Any]
    path: Path
    snapshot: dict[str, Any]


def write_accuracy_benchmark_report(
    identity: RfdetrModelIdentity,
    *,
    artifact_path: str | Path,
    batch_size: int,
    precision: str,
    performance: Mapping[str, Any],
    run: Mapping[str, Any],
) -> AccuracyBenchmarkReport:
    """Write the accuracy run's end-to-end performance snapshot beside the artifact."""
    artifact = Path(artifact_path)
    run_id = str(run["run_id"])
    model = benchmark_model_metadata(
        identity,
        artifact_path=artifact,
        batch_size=batch_size,
        precision=precision,
    )
    model_paths = model_report_paths(artifact)
    link = model_report_link(
        report_id=onnx_model_id(identity, batch_size, precision),
        filename=model_paths.json_path.name,
    )
    report = build_benchmark_report(
        run=dict(run),
        model=model,
        performance=dict(performance),
        model_report=link,
        generated_at=run.get("finished_at") or run.get("started_at"),
    )
    paths = benchmark_report_paths(artifact.parent, artifact, run_id)
    if paths[0].exists() or paths[1].exists():
        raise FileExistsError(
            f"benchmark report already exists for run_id {run_id!r}: {paths[0]}"
        )
    write_benchmark_report(paths, report)
    return AccuracyBenchmarkReport(
        report=report,
        path=paths[0],
        snapshot=snapshot_entry(report, report_path=paths[0], run_id=run_id),
    )


def ensure_onnx_model_report(
    identity: RfdetrModelIdentity,
    *,
    artifact_path: str | Path,
    batch_size: int,
    precision: str,
    artifact_sha256: str,
    source_fp32_sha256: str | None,
    accuracy: Mapping[str, Any] | None,
    benchmarks: Sequence[Mapping[str, Any]],
    run: Mapping[str, Any],
    force: bool = False,
    require_accuracy: bool = False,
    command: Mapping[str, Any] | None = None,
) -> ModelReportWriteResult:
    """Generate the model report once, unless a complete one already exists."""
    paths = model_report_paths(artifact_path)
    actual_sha = sha256_file(artifact_path) if Path(artifact_path).is_file() else artifact_sha256
    identity_block = ModelReportIdentity(
        report_id=onnx_model_id(identity, batch_size, precision),
        model_id=identity.model_id,
        runtime="onnx",
        precision=precision,
        batch_size=batch_size,
        artifact_sha256=actual_sha,
        source_fp32_sha256=source_fp32_sha256,
    )

    def factory() -> dict[str, Any]:
        return build_onnx_model_report(
            identity,
            batch_size=batch_size,
            precision=precision,
            artifact_path=artifact_path,
            accuracy=accuracy,
            performance={"benchmarks": list(benchmarks)},
            source_fp32_sha256=source_fp32_sha256,
            command=command or run.get("command"),
            config={"scenario": "accuracy_full_dataset" if accuracy else "none"},
            environment=_run_environment(run),
            generated_at=run.get("finished_at") or run.get("started_at"),
        )

    return ensure_model_report(
        paths,
        factory,
        force=force,
        identity=identity_block,
        require_accuracy=require_accuracy,
    )


def ensure_source_model_report(
    identity: RfdetrModelIdentity,
    *,
    exports_root: str | Path,
    batch_size: int,
    accuracy: Mapping[str, Any] | None,
    run: Mapping[str, Any],
    force: bool = False,
    require_accuracy: bool = False,
    command: Mapping[str, Any] | None = None,
) -> ModelReportWriteResult:
    """Generate the per-size/batch source-checkpoint model report."""
    base = export_dir(exports_root) / identity.source_report_base(batch_size)
    paths = model_report_paths(base)
    identity_block = ModelReportIdentity(
        report_id=source_model_id(identity, batch_size),
        model_id=identity.model_id,
        runtime="rfdetr",
        precision="fp32",
        batch_size=batch_size,
        source_md5=checkpoint_provenance(identity)["md5"],
    )

    def factory() -> dict[str, Any]:
        return build_source_model_report(
            identity,
            batch_size=batch_size,
            accuracy=accuracy,
            command=command or run.get("command"),
            config={"scenario": "accuracy_full_dataset" if accuracy else "none"},
            environment=_run_environment(run),
            generated_at=run.get("finished_at") or run.get("started_at"),
        )

    return ensure_model_report(
        paths,
        factory,
        force=force,
        identity=identity_block,
        require_accuracy=require_accuracy,
    )


def _shared_report_dir(report_files: Sequence[Path]) -> Path | None:
    """Return the common parent of the benchmark reports, if they share one."""
    parents = {path.parent for path in report_files}
    return parents.pop() if len(parents) == 1 else None


def write_run_artifacts(
    *,
    run: Mapping[str, Any],
    report_files: Sequence[str | Path],
    output_root: str | Path,
    generated_at: Any = None,
) -> tuple[Path, Path]:
    """Write the run summary beside the reports and the index at ``output_root``."""
    report_paths = [Path(path) for path in report_files]
    summary_dir = _shared_report_dir(report_paths) or Path(output_root)
    summary_json, summary_html = write_run_summary(
        summary_dir,
        run=run,
        report_files=report_paths,
        generated_at=generated_at,
    )
    index_json, index_html = write_index(output_root, generated_at=generated_at)
    return summary_json, index_json


def restore_benchmark_reports(exports_root: str | Path) -> int:
    """Recreate missing benchmark JSON/HTML files from model-report snapshots."""
    root = Path(exports_root)
    if not root.is_dir():
        return 0
    restored = 0
    for report_path in sorted(root.rglob("*.model.report.json")):
        payload = read_json(report_path)
        if not isinstance(payload, dict):
            continue
        scoring = payload.get("scoring") or {}
        performance = scoring.get("performance") or {}
        for entry in performance.get("benchmarks") or []:
            if not isinstance(entry, dict):
                continue
            snapshot = entry.get("snapshot")
            if not isinstance(snapshot, dict):
                continue
            run = snapshot.get("run") or {}
            run_id = str(entry.get("run_id") or run.get("run_id") or "")
            model = snapshot.get("model") or {}
            artifact_name = str((model.get("artifact") or {}).get("filename") or "")
            if not run_id or not artifact_name:
                continue
            filename = entry.get("filename")
            if isinstance(filename, str) and filename:
                json_path = report_path.parent / Path(filename).name
                if json_path.suffix != ".json":
                    json_path = json_path.with_suffix(".json")
                paths = (json_path, json_path.with_suffix(".html"))
            else:
                paths = benchmark_report_paths(report_path.parent, artifact_name, run_id)
            if paths[0].exists():
                continue
            try:
                write_benchmark_report(paths, snapshot)
            except Exception:
                continue
            restored += 1
    return restored


def rebuild_reports(exports_root: str | Path) -> dict[str, int]:
    """Re-render every report HTML and rebuild indexes without remeasuring."""
    root = Path(exports_root)
    counts = {
        "model_reports": rewrite_model_report_html(root),
        "benchmark_reports_restored": restore_benchmark_reports(root),
        "benchmark_reports": rewrite_benchmark_report_html(root),
        "summaries": rewrite_summary_html(root),
    }
    write_model_overview(root)
    write_index(root)
    return counts


def model_report_path_for(artifact_path: str | Path) -> ModelReportPaths:
    """Expose the model report path for callers."""
    return model_report_paths(artifact_path)


def copy_report_between_roots(source: str | Path, destination: str | Path) -> Path:
    """Copy a report file atomically enough for migration helpers."""
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination_path)
    return destination_path


__all__ = [
    "AccuracyBenchmarkReport",
    "copy_report_between_roots",
    "ensure_onnx_model_report",
    "ensure_source_model_report",
    "model_report_path_for",
    "rebuild_reports",
    "restore_benchmark_reports",
    "write_accuracy_benchmark_report",
    "write_run_artifacts",
]

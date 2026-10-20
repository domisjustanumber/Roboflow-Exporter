"""Non-destructive migration of legacy ``*.onnx.report.json`` files.

Old reports were produced by the CPU PyTorch/ONNX validation pipeline and used an in-graph
preprocessing contract. They cannot be represented as apples-to-apples CUDA accuracy without
rerunning the comparison, so migration preserves the old data under a ``legacy`` field and marks the
new accuracy section ``unavailable`` with an explicit reason. Throughput records are converted into
the new benchmark-report format when possible.

Usage::

    python scripts/migrate_reports.py exports --check
    python scripts/migrate_reports.py exports
    python scripts/migrate_reports.py exports --prune-legacy
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skellybench import (
    ModelReportIdentity,
    build_model_report,
    check_model_report,
    model_report_paths,
    write_model_report,
)
from report_core import describe_file
from rf_detr.identity import checkpoint_provenance, identity_for, source_model_id
from rf_detr.model_report import DEFAULT_TRACKED_PACKAGES, build_source_model_report, rfdetr_provenance
from skellybench import (
    THROUGHPUT_SCENARIO,
    BenchmarkProtocol,
    benchmark_report_paths,
    build_benchmark_report,
    comparison_key,
    detect_libraries,
    input_signature_id,
    write_benchmark_report,
)

_NEW_SUFFIXES = (
    ".model.report.json",
    ".benchmark-",
    "benchmark-summary-",
    "benchmark-overview-",
    "model-report-overview-",
)
_PATH_KEYS = frozenset(
    {
        "path",
        "local_path",
        "library_path",
        "checkpoint_path",
        "onnx_path",
        "sidecar_path",
        "report_json_path",
        "report_html_path",
        "root",
        "images_dir",
        "annotation_file",
        "executable",
        "cache_dir",
        "nv_runtime_cache_path",
        "load_config",
    }
)


def _is_legacy(path: Path, payload: Mapping[str, Any]) -> bool:
    if any(marker in path.name for marker in _NEW_SUFFIXES):
        return False
    return bool(payload.get("artifact") and payload.get("performance"))


def _strip_local_paths(value: Any) -> Any:
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for key, child in value.items():
            if key in _PATH_KEYS:
                continue
            if key == "artifact" and isinstance(child, str):
                continue
            cleaned[key] = _strip_local_paths(child)
        return cleaned
    if isinstance(value, list):
        return [_strip_local_paths(item) for item in value]
    return value


def _standard_environment(value: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Convert legacy environment fields to the current hardware/library structure."""
    legacy = value or {}
    detected_libraries = detect_libraries(DEFAULT_TRACKED_PACKAGES)
    packages = legacy.get("packages")
    versions = dict(detected_libraries["packages"])
    if isinstance(packages, Mapping):
        versions.update(
            {
                re.sub(r"[-_.]+", "-", str(name)).lower(): str(version)
                for name, version in packages.items()
            }
        )
    machine_arch = str(legacy.get("machine") or "unknown")
    return {
        "hardware": {
            "id": "legacy-hardware",
            "hardware_id": "legacy-hardware",
            "label": "legacy report",
            "os": {
                "family": "unknown",
                "name": str(legacy.get("platform") or "unknown"),
                "version": "unknown",
                "arch": machine_arch,
            },
            "cpu": {"model": "unknown", "arch": machine_arch},
            "gpus": [],
        },
        "libraries": {
            "python": {
                "implementation": str(
                    legacy.get("python_implementation")
                    or detected_libraries["python"]["implementation"]
                ),
                "version": str(legacy.get("python") or detected_libraries["python"]["version"]),
            },
            "packages": versions,
        },
    }


def _identity_from_artifact(artifact: Mapping[str, Any]) -> Any:
    size_key = artifact.get("size_key")
    if not size_key:
        model_id = str(artifact.get("model_id") or "")
        match = re.match(r"rfdetr-(nano|small|medium|large)$", model_id)
        if match:
            size_key = match.group(1)
    if not size_key:
        raise ValueError("legacy report has no recognizable size_key/model_id")
    return identity_for(str(size_key))


def _report_model(
    identity: Any,
    artifact: Mapping[str, Any],
    artifact_path: Path,
    *,
    batch_size: int,
    precision: str,
) -> dict[str, Any]:
    if artifact_path.is_file():
        description = describe_file(artifact_path)
        artifact_block = {
            "filename": description["filename"],
            "sha256": description["sha256"],
            "size_bytes": description["size_bytes"],
            "filesize_human": description["filesize_human"],
        }
    else:
        artifact_block = {
            "filename": Path(str(artifact.get("onnx_path") or artifact_path.name)).name,
        }
        if artifact.get("artifact_sha256"):
            artifact_block["sha256"] = artifact["artifact_sha256"]
    source_sha = artifact.get("source_fp32_sha256")
    if source_sha:
        artifact_block["source_fp32_sha256"] = source_sha
    return {
        "model_id": identity.model_id,
        "runtime": "onnx",
        "precision": precision,
        "batch_size": batch_size,
        "input_signature": identity.source_input_signature(batch_size),
        "artifact": artifact_block,
        "metadata": {
            "resolution": identity.resolution,
            "legacy_input_contract": artifact.get("input_contract"),
        },
    }


def _legacy_protocol(record: Mapping[str, Any], identity: Any, batch_size: int) -> dict[str, Any]:
    old = record.get("protocol") if isinstance(record.get("protocol"), Mapping) else {}
    protocol = BenchmarkProtocol(
        images=int(old.get("images", 120)),
        warmup_passes=int(old.get("warmup_passes", 1)),
        passes=int(old.get("passes", 5)),
        min_pass_seconds=float(old.get("min_pass_seconds", 1.0)),
        max_pass_seconds=float(old.get("max_pass_seconds", 30.0)),
        cpu_threads=int(old.get("cpu_threads", 0)),
        timing_scope=str(old.get("timing_scope", "session")),
    )
    return protocol.payload(signature_id=None)


def _legacy_timing(timing: Mapping[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in timing.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            cleaned[key] = float(value)
        elif isinstance(value, list) and all(
            isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
        ):
            cleaned[key] = [float(item) for item in value]
    return cleaned


def _legacy_benchmark_report(
    identity: Any,
    artifact: Mapping[str, Any],
    artifact_path: Path,
    *,
    batch_size: int,
    precision: str,
    legacy: Mapping[str, Any],
    report_path: Path,
) -> dict[str, Any] | None:
    benchmark = (legacy.get("performance") or {}).get("benchmark") or {}
    results = list((benchmark.get("results") or {}).values())
    unavailable = list(benchmark.get("unavailable") or [])
    if not results and not unavailable:
        return None

    artifact_sha = str(artifact.get("artifact_sha256") or "")
    hardware_id = str((results[0].get("hardware_id") if results else "") or "legacy-hardware")
    run_id = f"migrated-{identity.artifact_stem(batch_size, precision)}"
    environment = _standard_environment(_strip_local_paths(legacy.get("environment") or {}))
    environment["hardware"]["id"] = hardware_id
    environment["hardware"]["hardware_id"] = hardware_id
    run = {
        "run_id": run_id,
        "started_at": legacy.get("generated_at") or datetime.now(UTC).isoformat(),
        "command": {"display": "migrated legacy report"},
        "runner": {"user": "legacy-migration", "label": "legacy"},
        "hardware": environment["hardware"],
        "libraries": environment["libraries"],
    }
    model = {
        "id": identity.model_id,
        "display_name": identity.display_name,
        "task": "object-detection",
        "format": "onnx",
        "precision": precision,
        "artifact": {
            "filename": artifact_path.name,
            "sha256": artifact_sha or "0" * 64,
            "bytes": int(artifact.get("filesize_bytes") or 0),
        },
        "input_signature": identity.source_input_signature(batch_size),
        "input_signature_id": "sha256:" + input_signature_id(identity.source_input_signature(batch_size)),
        "metadata": {"migrated": True},
    }
    records = []
    for index, old in enumerate(results):
        provider = str(old.get("provider") or "cpu")
        mode = str(old.get("mode") or "host")
        protocol = _legacy_protocol(old, identity, batch_size)
        record_hardware = str(old.get("hardware_id") or hardware_id)
        environment_id = str(old.get("environment_id") or "sha256:" + "0" * 64)
        key = old.get("comparison_key") or comparison_key(
            artifact_sha256=artifact_sha or "0" * 64,
            hardware_id=record_hardware,
            environment_id=environment_id,
            protocol_id=str(protocol["protocol_id"]),
            provider=provider,
            mode=mode,
        )
        record = {
            "record_id": f"{provider}/{mode}/{record_hardware}",
            "status": "measured",
            "provider": provider,
            "mode": mode,
            "hardware_id": record_hardware,
            "environment_id": environment_id,
            "artifact_sha256": artifact_sha or "0" * 64,
            "protocol_id": str(old.get("protocol_id") or protocol["protocol_id"]),
            "timing": _legacy_timing(old.get("timing") or {}),
            "session": _strip_local_paths(old.get("session") or {}),
            "comparison_key": key,
            "stale": False,
        }
        if not record["timing"].get("images_per_second") or not record["timing"].get("ms_per_image"):
            continue
        records.append(record)
    performance = {
        "scenario": THROUGHPUT_SCENARIO,
        "protocol": _legacy_protocol(results[0] if results else {}, identity, batch_size),
        "records": records,
        "unavailable": [
            {"provider": str(item.get("provider")), "reason": str(item.get("reason"))}
            for item in unavailable
            if isinstance(item, Mapping)
        ],
    }
    if not records and not performance["unavailable"]:
        return None
    return build_benchmark_report(
        run=run,
        model=model,
        performance=performance,
        report_id=f"{artifact_path.name}.benchmark-{run_id}",
        generated_at=run["started_at"],
        model_report={
            "report_id": identity.artifact_stem(batch_size, precision),
            "filename": model_report_paths(artifact_path).json_path.name,
        },
    )


def _exports_root_for(report_file: Path) -> Path:
    """Find the exports root for a report in the RF-DETR family directory."""
    parent = report_file.parent
    if (
        parent.name == "rfdetr"
        and parent.parent.name == "object_detectors"
        and parent.parent.parent.name == "detectors"
    ):
        return parent.parent.parent.parent
    return parent


def migrate_legacy_report(
    report_file: Path,
    *,
    force: bool = False,
    exports_root: str | Path | None = None,
) -> tuple[bool, bool, list[Path]]:
    """Migrate one legacy report; return ``(written, skipped, new_paths)``."""
    payload = json.loads(report_file.read_text(encoding="utf-8"))
    if not _is_legacy(report_file, payload):
        return False, True, []
    artifact = payload.get("artifact") or {}
    identity = _identity_from_artifact(artifact)
    batch_size = int(artifact.get("batch_size") or 1)
    precision = str(artifact.get("precision") or "fp32")
    artifact_path = report_file.with_name(Path(str(artifact.get("onnx_path") or "")).name)
    if not artifact_path.name:
        artifact_path = report_file.with_name(identity.artifact_filename(batch_size, precision))
    model = _report_model(
        identity,
        artifact,
        artifact_path,
        batch_size=batch_size,
        precision=precision,
    )
    legacy = _strip_local_paths(payload)
    accuracy = {
        "scenario": "accuracy_full_dataset",
        "status": "unavailable",
        "reason": (
            "legacy CPU validation migrated; rerun the apples-to-apples CUDA accuracy pass to "
            "produce comparable metrics"
        ),
        "device": {
            "type": "cpu",
            "torch_device": "cpu",
            "ort_provider": "CPUExecutionProvider",
            "matches_internal": False,
            "selection": "legacy_migration",
            "internal_benchmark": {
                "tool": "legacy",
                "device": "cpu",
                "provider": "CPUExecutionProvider",
                "selection": "legacy",
            },
        },
        "scoring": "unavailable",
        "passes": [],
    }
    benchmarks: list[dict[str, Any]] = []
    new_paths: list[Path] = []

    benchmark_report = _legacy_benchmark_report(
        identity,
        artifact,
        artifact_path,
        batch_size=batch_size,
        precision=precision,
        legacy=legacy,
        report_path=report_file,
    )
    if benchmark_report:
        run_id = str((benchmark_report.get("run") or {}).get("run_id"))
        paths = benchmark_report_paths(report_file.parent, artifact_path, run_id)
        write_benchmark_report(paths, benchmark_report)
        new_paths.extend(paths)
        description = describe_file(paths[0])
        benchmarks.append(
            {
                "run_id": run_id,
                "scenario": THROUGHPUT_SCENARIO,
                "report_id": benchmark_report["report_id"],
                "filename": description["filename"],
                "sha256": description["sha256"],
                "snapshot": benchmark_report,
            }
        )

    paths = model_report_paths(artifact_path)
    report_payload = build_model_report(
        report_id=identity.artifact_stem(batch_size, precision),
        model=model,
        provenance=rfdetr_provenance(identity, origin="onnx_model"),
        accuracy=accuracy,
        performance={"benchmarks": benchmarks},
        environment=_standard_environment(legacy.get("environment")),
        generated_at=legacy.get("generated_at") or datetime.now(UTC).isoformat(),
    )
    report_payload["legacy"] = legacy
    result = write_model_report(paths, report_payload, force=force)
    new_paths.extend([paths.json_path, paths.html_path])

    source_root = Path(exports_root) if exports_root is not None else _exports_root_for(report_file)
    source_paths = model_report_paths(
        source_root / "models" / identity.source_report_base(batch_size)
    )
    source_payload = build_source_model_report(
        identity,
        batch_size=batch_size,
        accuracy=accuracy,
        command={"display": "migrated legacy report"},
        config={"scenario": "none"},
        environment=_standard_environment(legacy.get("environment")),
        generated_at=legacy.get("generated_at") or datetime.now(UTC).isoformat(),
    )
    source_identity = ModelReportIdentity(
        report_id=source_model_id(identity, batch_size),
        model_id=identity.model_id,
        runtime="rfdetr",
        precision="fp32",
        batch_size=batch_size,
        source_md5=checkpoint_provenance(identity)["md5"],
    )
    source_result = write_model_report(
        source_paths,
        source_payload,
        force=force,
        identity=source_identity,
    )
    new_paths.extend([source_paths.json_path, source_paths.html_path])
    return result.written or source_result.written, result.skipped and source_result.skipped, new_paths


def _legacy_files(root: Path) -> list[Path]:
    found = []
    for path in sorted(root.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if _is_legacy(path, payload):
            found.append(path)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports_root", type=Path)
    parser.add_argument("--check", action="store_true", help="report what would be migrated")
    parser.add_argument("--force", action="store_true", help="rewrite existing new-format reports")
    parser.add_argument("--prune-legacy", action="store_true", help="delete legacy files after successful migration")
    args = parser.parse_args(argv)

    root = args.exports_root.expanduser().resolve()
    legacy = _legacy_files(root)
    if args.check:
        print(f"{len(legacy)} legacy report(s) found")
        for path in legacy:
            print(path)
        return 0

    written = skipped = 0
    for report_file in legacy:
        try:
            did_write, did_skip, new_paths = migrate_legacy_report(
                report_file, force=args.force, exports_root=root
            )
        except Exception as exc:
            print(f"error: {report_file}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        written += int(did_write)
        skipped += int(did_skip)
        if args.prune_legacy:
            model_json = next(
                (path for path in new_paths if path.name.endswith(".model.report.json")
                 and not path.name.endswith("_source.model.report.json")),
                None,
            )
            source_json = next(
                (path for path in new_paths if path.name.endswith("_source.model.report.json")),
                None,
            )
            if (
                model_json is not None
                and source_json is not None
                and check_model_report(model_report_paths(model_json)).complete
                and check_model_report(model_report_paths(source_json)).complete
            ):
                report_file.unlink(missing_ok=True)
                report_file.with_suffix(".html").unlink(missing_ok=True)
    print(f"migrated: {written} written, {skipped} already complete")

    # Rebuild the indexes after migration.
    from skellybench import write_model_overview
    from skellybench import write_index

    write_model_overview(root)
    write_index(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

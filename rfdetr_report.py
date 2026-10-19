"""Per-artifact reports and the aggregate export overview.

Layout, mirroring the Ultralytics-Exporter conventions:

* ``<artifact>.onnx.report.json`` / ``<artifact>.onnx.report.html`` next to each artifact.
* ``<exports_root>/report-overview-<UTC stamp>.json`` / ``.html`` for the whole run.

Two details from the reference implementation are deliberately *not* copied:

* The overview is rebuilt by **rescanning** ``exports_root`` rather than accumulated from the rows
  produced in this process, so a resumed run or a ``--sizes nano`` run still reports every artifact
  on disk. The reference returns early when its row list is empty, which silently truncates.
* The timestamp uses ``%Y%m%dT%H%M%SZ``. ``datetime.isoformat()`` embeds ``:``, which Windows
  rejects in filenames.

The module intentionally knows nothing about ONNX Runtime or PyTorch: callers hand it plain
dictionaries of metrics, which keeps it trivially testable.
"""

from __future__ import annotations

import copy
import html
import json
import os
import platform
import sys
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

REPORT_JSON_SUFFIX = ".report.json"
REPORT_HTML_SUFFIX = ".report.html"
REPORT_SCHEMA_VERSION = 1

BENCHMARK_SECTION = "benchmark"
"""Key for execution-provider benchmark records inside ``performance``."""

BENCHMARK_SCHEMA_VERSION = 1

BENCHMARK_MODES: tuple[str, ...] = ("device", "host")
"""``device`` binds buffers with io_binding; ``host`` uses ``session.run`` feed/fetch."""

OVERVIEW_STEM = "report-overview"
_OVERVIEW_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"

TRACKED_PACKAGES: tuple[str, ...] = (
    "rfdetr",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-ep-cuda12",
    "onnxruntime-ep-cuda13",
    "onnxruntime-ep-openvino",
    "onnxruntime-ep-nv-tensorrt-rtx",
    "onnxruntime-ep-nv-tensorrt-rtx-cu12",
    "onnxruntime-ep-nv-tensorrt-rtx-cu13",
    "onnxconverter-common",
    "numpy",
    "pillow",
    "pyyaml",
    "faster-coco-eval",
    "torch",
    "torchvision",
    "supervision",
)

PYTORCH_BACKEND = "pytorch"
"""Key for the PyTorch baseline section of ``performance``, and its overview row label."""

CONVERTED_SECTION = "converted"
"""Key for the ONNX artifact section of ``performance`` (reference-parity naming)."""

ONNX_BACKEND = "onnx"
"""Overview row label for the converted artifact."""

_PERFORMANCE_SECTIONS: tuple[tuple[str, str, str], ...] = (
    (PYTORCH_BACKEND, PYTORCH_BACKEND, "PyTorch baseline"),
    (CONVERTED_SECTION, ONNX_BACKEND, "ONNX artifact"),
)
"""``(performance_key, row_backend_label, display_label)``."""


# --------------------------------------------------------------------------- small helpers


def format_filesize(size_bytes: int | None) -> str:
    """Human-readable byte count (``1.4 MB``)."""
    if size_bytes is None:
        return "n/a"
    value = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024.0 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"


def project_version(pyproject_path: str | Path | None = None) -> str:
    """Read the exporter's own version from ``pyproject.toml``.

    The project has no ``[build-system]`` and is never installed, so ``importlib.metadata`` cannot
    report it.
    """
    path = Path(pyproject_path) if pyproject_path is not None else Path(__file__).resolve().parent / "pyproject.toml"
    with open(path, "rb") as handle:
        return str(tomllib.load(handle)["project"]["version"])


def collect_environment() -> dict[str, Any]:
    """Capture interpreter and dependency versions for reproducibility."""
    packages: dict[str, str] = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": sys.executable,
        "packages": packages,
    }


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


# --------------------------------------------------------------------------- report paths


def report_json_path(artifact_path: str | Path) -> Path:
    path = Path(artifact_path)
    return path.with_name(path.name + REPORT_JSON_SUFFIX)


def report_html_path(artifact_path: str | Path) -> Path:
    path = Path(artifact_path)
    return path.with_name(path.name + REPORT_HTML_SUFFIX)


def overview_stem(generated_at: datetime | None = None) -> str:
    stamp = generated_at or datetime.now(UTC)
    return f"{OVERVIEW_STEM}-{stamp.strftime(_OVERVIEW_TIMESTAMP_FORMAT)}"


def overview_paths(
    exports_root: str | Path,
    generated_at: datetime | None = None,
) -> tuple[Path, Path]:
    """Return ``(json_path, html_path)`` for the overview written under ``exports_root``."""
    root = Path(exports_root)
    stem = overview_stem(generated_at)
    return root / f"{stem}.json", root / f"{stem}.html"


# --------------------------------------------------------------------------- payload


def build_report_payload(
    *,
    artifact: dict[str, Any],
    performance: dict[str, Any],
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Assemble the JSON report payload.

    ``artifact`` and ``performance`` are dictionaries supplied by the export pipeline; the report
    layer only adds schema/versioning envelope fields.
    """
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": (generated_at or datetime.now(UTC)).isoformat(),
        "artifact": artifact,
        "performance": performance,
        "environment": collect_environment(),
    }


# --------------------------------------------------------------------------- completeness gate


def read_report(artifact_path: str | Path) -> dict[str, Any] | None:
    """Parse an artifact's report JSON, returning ``None`` when absent or unparseable."""
    path = report_json_path(artifact_path)
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None


def reports_complete(
    artifact_path: str | Path,
    *,
    require_validation: bool,
    expected_exporter_version: str | None = None,
    expected_rfdetr_version: str | None = None,
    expected_source_sha256: str | None = None,
    require_benchmark: Iterable[str] | None = None,
) -> bool:
    """Decide whether a variant can be skipped on resume.

    The gate is both **mode-aware** and **provenance-aware**:

    * mode-aware -- a report produced with ``--skip-validation`` has no metrics, so it must not
      satisfy a later validated run (that would silently produce an export with no numbers).
    * provenance-aware -- a changed exporter/rfdetr version, or a different source fp32 graph for a
      derived fp16 artifact, means *stale*, not *complete*.

    Args:
        artifact_path: the ``.onnx`` file.
        require_validation: whether the caller demands real metrics.
        expected_exporter_version: current exporter version, if provenance is enforced.
        expected_rfdetr_version: current ``rfdetr`` version, if provenance is enforced.
        expected_source_sha256: sha256 of the source fp32 graph for fp16/int8 artifacts.
        require_benchmark: ``"provider/mode"`` entries that must have a non-stale record.
    """
    path = Path(artifact_path)
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if not report_html_path(path).is_file():
        return False

    payload = read_report(path)
    if payload is None:
        return False

    artifact = payload.get("artifact") or {}
    recorded_path = artifact.get("onnx_path")
    if recorded_path and Path(recorded_path).resolve() != path.resolve():
        return False

    if expected_exporter_version and artifact.get("exporter_version") != expected_exporter_version:
        return False
    if expected_rfdetr_version and artifact.get("rfdetr_version") != expected_rfdetr_version:
        return False
    if expected_source_sha256:
        recorded_sha = artifact.get("source_fp32_sha256")
        if recorded_sha != expected_source_sha256:
            return False

    performance = payload.get("performance") or {}
    if require_validation:
        converted = performance.get("converted") or {}
        if not converted.get("metrics"):
            return False

    if require_benchmark:
        benchmark = performance.get(BENCHMARK_SECTION) or {}
        for requirement in require_benchmark:
            provider, _, mode = str(requirement).partition("/")
            if not any(
                (record.get("provider") == provider or (not provider and record.get("mode") == mode))
                and (not mode or record.get("mode") == mode)
                and not record.get("stale")
                and (record.get("timing") or {}).get("images_per_second") is not None
                for record in (benchmark.get("results") or {}).values()
            ):
                return False

    return True


# --------------------------------------------------------------------------- writers


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)
    return path


def write_report(artifact_path: str | Path, payload: dict[str, Any]) -> tuple[Path, Path]:
    """Write the JSON and HTML reports for an artifact, returning both paths."""
    artifact = Path(artifact_path)
    json_path = _atomic_write_text(
        report_json_path(artifact),
        json.dumps(payload, indent=2, sort_keys=False) + "\n",
    )
    html_path = _atomic_write_text(report_html_path(artifact), render_report_html(payload))
    return json_path, html_path


def write_report_html(artifact_path: str | Path, payload: dict[str, Any]) -> Path:
    """Re-render only the HTML side of a report (``--render-reports``)."""
    artifact = Path(artifact_path)
    return _atomic_write_text(report_html_path(artifact), render_report_html(payload))


def rewrite_report_html(exports_root: str | Path) -> int:
    """Re-render every report's HTML from its JSON, returning how many were written."""
    root = Path(exports_root)
    written = 0
    for report_file in _iter_reports(root) if root.is_dir() else []:
        try:
            with open(report_file, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (json.JSONDecodeError, OSError):
            continue
        artifact_path = (payload.get("artifact") or {}).get("onnx_path")
        if not artifact_path:
            continue
        write_report_html(artifact_path, payload)
        written += 1
    return written


# --------------------------------------------------------------------------- additive merge


def _is_measurement(section: Any) -> bool:
    """True when a validation section holds numbers rather than a skip marker."""
    if not isinstance(section, Mapping) or not section or section.get("skipped"):
        return False
    return any(section.get(key) for key in ("metrics", "deltas"))


def _merge_benchmark(
    existing: Mapping[str, Any] | None,
    incoming: Mapping[str, Any] | None,
    *,
    current_artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Upsert benchmark records by provider/mode/hardware, preserving other runs' data."""
    incoming = copy.deepcopy(dict(incoming or {}))
    if existing is None:
        merged: dict[str, Any] = incoming
    else:
        merged = copy.deepcopy(dict(existing))
        results = dict(merged.get("results") or {})
        results.update(incoming.get("results") or {})
        merged["results"] = results

        unavailable: dict[str, Any] = {
            str(item.get("provider")): item for item in merged.get("unavailable") or []
        }
        for item in incoming.get("unavailable") or []:
            unavailable[str(item.get("provider"))] = item
        # A provider that just produced a record is no longer unavailable, even if an earlier
        # run could not start it (for example before the plugin's runtime DLLs were installed).
        measured = {
            str(record.get("provider") or str(key).split("/")[0])
            for key, record in (incoming.get("results") or {}).items()
        }
        for provider in measured:
            unavailable.pop(provider, None)
        merged["unavailable"] = sorted(
            unavailable.values(), key=lambda item: str(item.get("provider"))
        )

        if incoming.get("protocol") and not merged.get("protocol"):
            merged["protocol"] = incoming["protocol"]
        if incoming.get("hardware"):
            merged["hardware"] = incoming["hardware"]
        merged["updated_at"] = incoming.get("updated_at") or iso_now()

    merged["schema_version"] = BENCHMARK_SCHEMA_VERSION
    results = merged.get("results") or {}

    if current_artifact_sha256:
        for record in results.values():
            recorded_sha = record.get("artifact_sha256")
            record["stale"] = bool(recorded_sha and recorded_sha != current_artifact_sha256)

    protocol_ids = {
        str(record.get("protocol_id"))
        for record in results.values()
        if record.get("protocol_id")
    }
    merged["mixed_protocols"] = len(protocol_ids) > 1
    return merged


def _merge_environment(
    existing: Mapping[str, Any] | None,
    incoming: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Union environment metadata; fresh values win per package, unknown packages survive."""
    merged: dict[str, Any] = copy.deepcopy(dict(existing or {}))
    for key, value in (incoming or {}).items():
        if key == "packages":
            packages = dict(merged.get("packages") or {})
            packages.update(dict(value or {}))
            merged["packages"] = packages
        else:
            merged[key] = value
    return merged


def merge_report_payload(
    existing: Mapping[str, Any] | None,
    incoming: Mapping[str, Any],
    *,
    run_entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge a fresh report into the report already on disk.

    Only sections that this run actually measured are replaced. A candidate that carries a
    ``{"skipped": true}`` validation placeholder never erases metrics from an earlier run, which
    is what makes ``export_all --skip-validation --benchmark-providers ...`` additive.
    """
    if not existing:
        merged = copy.deepcopy(dict(incoming))
    else:
        merged = copy.deepcopy(dict(existing))
        merged["schema_version"] = incoming.get("schema_version", merged.get("schema_version", REPORT_SCHEMA_VERSION))
        merged["generated_at"] = incoming.get("generated_at", merged.get("generated_at"))
        merged["artifact"] = {
            **(existing.get("artifact") or {}),
            **(incoming.get("artifact") or {}),
        }

        performance = merged.setdefault("performance", {})
        incoming_performance = incoming.get("performance") or {}

        if incoming_performance.get("dataset") is not None:
            performance["dataset"] = incoming_performance["dataset"]

        measured_validation = _is_measurement(
            incoming_performance.get(CONVERTED_SECTION)
        ) or _is_measurement(incoming_performance.get(PYTORCH_BACKEND))
        if "validation_subset" in incoming_performance:
            performance["validation_subset"] = incoming_performance["validation_subset"]
        elif measured_validation:
            # A full sweep carries no subset marker: drop the truncation note left by an
            # earlier ``--limit`` run instead of describing the new metrics incorrectly.
            performance.pop("validation_subset", None)

        for key in (PYTORCH_BACKEND, CONVERTED_SECTION, "comparison"):
            if _is_measurement(incoming_performance.get(key)):
                performance[key] = incoming_performance[key]
            elif key in incoming_performance and key not in performance:
                performance[key] = incoming_performance[key]

        if _is_measurement(performance.get(PYTORCH_BACKEND)) or _is_measurement(
            performance.get(CONVERTED_SECTION)
        ):
            performance.pop("validation_skipped", None)
        elif incoming_performance.get("validation_skipped"):
            performance["validation_skipped"] = True

        if BENCHMARK_SECTION in incoming_performance:
            performance[BENCHMARK_SECTION] = _merge_benchmark(
                performance.get(BENCHMARK_SECTION),
                incoming_performance[BENCHMARK_SECTION],
                current_artifact_sha256=(incoming.get("artifact") or {}).get("artifact_sha256"),
            )

        merged["environment"] = _merge_environment(
            existing.get("environment"), incoming.get("environment")
        )

    if run_entry:
        history = list(merged.get("run_history") or [])
        history.append(dict(run_entry))
        merged["run_history"] = history[-20:]
    return merged


def benchmark_record(
    benchmark: Mapping[str, Any] | None,
    *,
    provider: str,
    mode: str,
    hardware_id: str | None = None,
) -> dict[str, Any] | None:
    """Return a non-stale benchmark record, or ``None`` when it has not been measured."""
    for record in ((benchmark or {}).get("results") or {}).values():
        if record.get("provider") != provider or record.get("mode") != mode:
            continue
        if record.get("stale"):
            continue
        if hardware_id is not None and record.get("hardware_id") not in (None, hardware_id):
            continue
        return record
    return None


def _benchmark_summary(benchmark: Mapping[str, Any] | None) -> dict[str, Any]:
    benchmark = benchmark or {}
    results = [record for record in (benchmark.get("results") or {}).values() if not record.get("stale")]
    host = [
        record
        for record in results
        if record.get("mode") == "host"
        and (record.get("timing") or {}).get("images_per_second") is not None
    ]
    cpu = [record for record in host if record.get("provider") == "cpu"]
    best = max(host, key=lambda record: record["timing"]["images_per_second"]) if host else None
    return {
        "record_count": len(results),
        "cpu_images_per_second": (
            round(float(cpu[0]["timing"]["images_per_second"]), 3) if cpu else None
        ),
        "best_provider": best.get("provider") if best else None,
        "best_mode": best.get("mode") if best else None,
        "best_images_per_second": (
            round(float(best["timing"]["images_per_second"]), 3) if best else None
        ),
        "mixed_protocols": bool(benchmark.get("mixed_protocols")),
    }



def _metric_rows(payload: dict[str, Any]) -> list[tuple[str, str]]:
    performance = payload.get("performance") or {}
    artifact = payload.get("artifact") or {}
    rows: list[tuple[str, str]] = [
        ("Model", str(artifact.get("model_id", "?"))),
        ("Precision", str(artifact.get("precision", "?"))),
        ("Batch size", str(artifact.get("batch_size", "?"))),
        ("Input contract", str(artifact.get("input_contract", "?"))),
        ("File size", str(artifact.get("filesize_human", "n/a"))),
    ]
    dataset = (performance.get("dataset") or {})
    if dataset:
        rows.append(("Dataset", f"{dataset.get('name', '?')} ({dataset.get('image_count', '?')} images)"))

    for section_key, _row_label, label in _PERFORMANCE_SECTIONS:
        section = performance.get(section_key) or {}
        if not section:
            continue
        if section.get("skipped"):
            rows.append((label, "skipped"))
            continue
        metrics = section.get("metrics") or {}
        for key in ("ap", "ap50", "ap75", "ar100"):
            if key in metrics:
                rows.append((f"{label} {key.upper()}", f"{metrics[key]:.4f}"))
        if "fps" in section:
            rows.append((f"{label} FPS", f"{section['fps']:.2f}"))
    return rows


def render_report_html(payload: dict[str, Any]) -> str:
    """Render a self-contained HTML report (no external assets)."""
    artifact = payload.get("artifact") or {}
    title = html.escape(f"{artifact.get('model_id', 'rfdetr')} {artifact.get('precision', '')} b{artifact.get('batch_size', '?')}")
    rows = "".join(
        f"<tr><th scope=\"row\">{html.escape(name)}</th><td>{html.escape(value)}</td></tr>"
        for name, value in _metric_rows(payload)
    )
    benchmark_table = _render_benchmark_table(payload)
    environment = payload.get("environment") or {}
    packages = "".join(
        f"<tr><th scope=\"row\">{html.escape(name)}</th><td>{html.escape(str(value))}</td></tr>"
        for name, value in (environment.get("packages") or {}).items()
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 14px/1.5 ui-sans-serif, system-ui, sans-serif; margin: 2rem auto; max-width: 60rem; padding: 0 1rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0 2rem; }}
  th, td {{ border-bottom: 1px solid rgba(128,128,128,.35); padding: .4rem .6rem; text-align: left; vertical-align: top; }}
  th[scope=row] {{ width: 16rem; font-weight: 600; }}
  caption {{ text-align: left; font-weight: 600; padding-bottom: .4rem; }}
  .stale {{ opacity: .55; }}
  .warn {{ color: #b45309; }}
</style>
</head>
<body>
<h1>{title}</h1>
<p>Generated {html.escape(str(payload.get("generated_at", "")))}</p>
<table><caption>Artifact and metrics</caption><tbody>{rows}</tbody></table>
{benchmark_table}
<table><caption>Environment</caption><tbody>{packages}</tbody></table>
</body>
</html>
"""


def _render_benchmark_table(payload: dict[str, Any]) -> str:
    benchmark = (payload.get("performance") or {}).get(BENCHMARK_SECTION) or {}
    records = list((benchmark.get("results") or {}).values())
    unavailable = list(benchmark.get("unavailable") or [])
    if not records and not unavailable:
        return ""

    records.sort(key=lambda record: (str(record.get("provider") or ""), str(record.get("mode") or "")))
    body: list[str] = []
    for record in records:
        timing = record.get("timing") or {}
        session = record.get("session") or {}
        stale = bool(record.get("stale"))
        cells = (
            record.get("provider"),
            record.get("mode"),
            _format_number(timing.get("images_per_second"), 2),
            _format_number(timing.get("ms_per_image"), 2),
            _format_number(timing.get("batch_ms_p50"), 2),
            _format_number(timing.get("batch_ms_p95"), 2),
            _format_number(session.get("create_ms"), 1),
            _format_number(session.get("first_inference_ms"), 1),
            _format_percent(timing.get("cv")),
            record.get("hardware_id"),
            "stale" if stale else "ok",
        )
        row_class = ' class="stale"' if stale else ""
        body.append(
            f"<tr{row_class}>"
            + "".join(f"<td>{html.escape(_display(cell))}</td>" for cell in cells)
            + "</tr>"
        )

    warning = ""
    if benchmark.get("mixed_protocols"):
        warning = (
            '<p class="warn">Warning: these records were measured with different protocols; '
            "compare only rows sharing the same protocol.</p>"
        )

    unavailable_rows = "".join(
        "<tr><td>"
        + html.escape(str(item.get("provider")))
        + '</td><td colspan="10">'
        + html.escape(str(item.get("reason")))
        + "</td></tr>"
        for item in unavailable
    )
    if unavailable_rows:
        unavailable_rows = (
            "<table><caption>Unavailable providers</caption><tbody>"
            f"{unavailable_rows}</tbody></table>"
        )

    return f"""<table><caption>Execution provider benchmark</caption>
<thead><tr><th scope="col">Provider</th><th scope="col">Mode</th><th scope="col">Images/s</th>
<th scope="col">ms/image</th><th scope="col">p50 batch ms</th><th scope="col">p95 batch ms</th>
<th scope="col">Session ms</th><th scope="col">First run ms</th><th scope="col">CV</th>
<th scope="col">Hardware</th><th scope="col">Status</th></tr></thead>
<tbody>{''.join(body)}</tbody></table>
{warning}
{unavailable_rows}
"""


def _format_number(value: Any, digits: int) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _format_percent(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 100.0:.1f}%"
    except (TypeError, ValueError):
        return str(value)


def _display(value: Any) -> str:
    return "n/a" if value is None else str(value)



# --------------------------------------------------------------------------- overview


def _iter_reports(exports_root: Path) -> list[Path]:
    return sorted(exports_root.rglob(f"*{REPORT_JSON_SUFFIX}"))


def _row_from_report(payload: dict[str, Any], section_key: str, backend_label: str) -> dict[str, Any] | None:
    performance = payload.get("performance") or {}
    artifact = payload.get("artifact") or {}
    section = performance.get(section_key)
    if not section:
        return None

    return {
        "model_id": artifact.get("model_id"),
        "size_key": artifact.get("size_key"),
        "batch_size": artifact.get("batch_size"),
        "precision": artifact.get("precision"),
        "backend": backend_label,
        "metrics": section.get("metrics") or {},
        "fps": section.get("fps"),
        "skipped": bool(section.get("skipped")),
        "filesize_human": artifact.get("filesize_human"),
        "onnx_path": artifact.get("onnx_path"),
        "report_json_path": artifact.get("report_json_path"),
        "benchmark": _benchmark_summary(performance.get(BENCHMARK_SECTION)),
    }


def build_overview(
    exports_root: str | Path,
    *,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Build the overview payload by rescanning every artifact report under ``exports_root``.

    One row per (artifact, backend) -- a PyTorch baseline row and an ONNX row when validation ran --
    de-duplicated by artifact path so repeated runs cannot double count.
    """
    root = Path(exports_root)
    seen: dict[str, dict[str, Any]] = {}
    for report_file in _iter_reports(root) if root.is_dir() else []:
        try:
            with open(report_file, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (json.JSONDecodeError, OSError):
            continue
        artifact = payload.get("artifact") or {}
        onnx_path = artifact.get("onnx_path")
        if not onnx_path:
            continue
        key = str(Path(onnx_path).resolve())
        if key in seen:
            continue
        seen[key] = payload

    rows: list[dict[str, Any]] = []
    for payload in seen.values():
        for section_key, row_label, _display in _PERFORMANCE_SECTIONS:
            row = _row_from_report(payload, section_key, row_label)
            if row is not None:
                rows.append(row)

    rows.sort(key=lambda row: (
        str(row.get("size_key") or ""),
        row.get("batch_size") or 0,
        str(row.get("precision") or ""),
        str(row.get("backend") or ""),
    ))

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": (generated_at or datetime.now(UTC)).isoformat(),
        "artifact_count": len(seen),
        "row_count": len(rows),
        "rows": rows,
    }


def render_overview_html(payload: dict[str, Any]) -> str:
    """Render the overview as a sortable HTML table (inline script, no external assets)."""
    columns = (
        ("size_key", "Size"),
        ("batch_size", "Batch"),
        ("precision", "Precision"),
        ("backend", "Backend"),
        ("ap", "AP"),
        ("ap50", "AP50"),
        ("ap75", "AP75"),
        ("ar100", "AR100"),
        ("fps", "FPS"),
        ("cpu_images_per_second", "CPU img/s"),
        ("best_images_per_second", "Best EP img/s"),
        ("filesize_human", "Size on disk"),
    )

    header = "".join(
        f'<th scope="col" data-sort="{key}">{html.escape(label)}</th>' for key, label in columns
    )
    body_rows: list[str] = []
    for row in payload.get("rows") or []:
        metrics = row.get("metrics") or {}
        benchmark = row.get("benchmark") or {}
        cpu_img_s = benchmark.get("cpu_images_per_second")
        best_img_s = benchmark.get("best_images_per_second")
        best_provider = benchmark.get("best_provider")
        cells = [
            html.escape(str(row.get("size_key") or "")),
            html.escape(str(row.get("batch_size") or "")),
            html.escape(str(row.get("precision") or "")),
            html.escape(str(row.get("backend") or "")),
            f"{metrics['ap']:.4f}" if "ap" in metrics else ("skipped" if row.get("skipped") else ""),
            f"{metrics['ap50']:.4f}" if "ap50" in metrics else "",
            f"{metrics['ap75']:.4f}" if "ap75" in metrics else "",
            f"{metrics['ar100']:.4f}" if "ar100" in metrics else "",
            f"{row['fps']:.2f}" if row.get("fps") is not None else "",
            f"{cpu_img_s:.1f}" if cpu_img_s is not None else "",
            (
                f"{best_img_s:.1f} ({html.escape(str(best_provider))})"
                if best_img_s is not None and best_provider
                else (f"{best_img_s:.1f}" if best_img_s is not None else "")
            ),
            html.escape(str(row.get("filesize_human") or "")),
        ]
        body_rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")

    script = """
document.querySelectorAll('th[data-sort]').forEach((th, index) => {
  let ascending = true;
  th.style.cursor = 'pointer';
  th.addEventListener('click', () => {
    const table = th.closest('table');
    const rows = Array.from(table.tBodies[0].rows);
    const numeric = key => key === 'batch_size' || key === 'ap' || key === 'ap50'
      || key === 'ap75' || key === 'ar100' || key === 'fps'
      || key === 'cpu_images_per_second' || key === 'best_images_per_second';
    rows.sort((a, b) => {
      const left = a.cells[index].textContent.trim();
      const right = b.cells[index].textContent.trim();
      const order = numeric(th.dataset.sort)
        ? (parseFloat(left) || 0) - (parseFloat(right) || 0)
        : left.localeCompare(right);
      return ascending ? order : -order;
    });
    ascending = !ascending;
    rows.forEach(row => table.tBodies[0].appendChild(row));
  });
});
"""

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RF-DETR export overview</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font: 14px/1.5 ui-sans-serif, system-ui, sans-serif; margin: 2rem auto; max-width: 72rem; padding: 0 1rem; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 1rem; }}
  th, td {{ border-bottom: 1px solid rgba(128,128,128,.35); padding: .35rem .55rem; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{ position: sticky; top: 0; background: Canvas; }}
  tbody tr:hover {{ background: color-mix(in srgb, CanvasText 6%, Canvas); }}
</style>
</head>
<body>
<h1>RF-DETR export overview</h1>
<p>{payload.get('artifact_count', 0)} artifacts &middot; {payload.get('row_count', 0)} rows &middot; generated {html.escape(str(payload.get('generated_at', '')))}</p>
<table>
<thead><tr>{header}</tr></thead>
<tbody>{''.join(body_rows)}</tbody>
</table>
<script>{script}</script>
</body>
</html>
"""


def write_overview(
    exports_root: str | Path,
    *,
    generated_at: datetime | None = None,
) -> tuple[Path, Path]:
    """Rebuild the overview from disk and write both files."""
    payload = build_overview(exports_root, generated_at=generated_at)
    json_path, html_path = overview_paths(exports_root, generated_at)
    _atomic_write_text(json_path, json.dumps(payload, indent=2) + "\n")
    _atomic_write_text(html_path, render_overview_html(payload))
    return json_path, html_path


# --------------------------------------------------------------------------- timing


@dataclass(frozen=True)
class TimingSplit:
    """Milliseconds spent across a validation sweep."""

    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float

    @property
    def total_ms(self) -> float:
        return self.preprocess_ms + self.inference_ms + self.postprocess_ms

    def as_dict(self) -> dict[str, float]:
        return {
            "preprocess_ms": round(self.preprocess_ms, 3),
            "inference_ms": round(self.inference_ms, 3),
            "postprocess_ms": round(self.postprocess_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


def images_per_second(num_images: int, total_ms: float) -> float:
    """Throughput in **images** per second.

    ``rfdetr.export._benchmark`` reports ``1000 / mean_ms``, i.e. per-*batch*; that is not
    comparable across batch sizes, so it is not reused here.
    """
    if total_ms <= 0:
        return 0.0
    return 1000.0 * num_images / total_ms


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso_now() -> str:
    return _iso_now()

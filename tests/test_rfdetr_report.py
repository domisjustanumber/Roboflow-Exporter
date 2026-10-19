"""Hermetic tests for report paths, the resume gate and the overview rebuild."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from rfdetr_report import (
    REPORT_JSON_SUFFIX,
    build_overview,
    build_report_payload,
    collect_environment,
    format_filesize,
    images_per_second,
    overview_paths,
    overview_stem,
    project_version,
    read_report,
    render_overview_html,
    render_report_html,
    report_html_path,
    report_json_path,
    reports_complete,
    write_overview,
    write_report,
)

STAMP = datetime(2026, 10, 17, 12, 34, 56, tzinfo=UTC)


def _metrics(ap: float) -> dict[str, float]:
    return {"ap": ap, "ap50": ap + 0.1, "ap75": ap - 0.05, "ar100": ap + 0.2}


def _payload(
    artifact_path: Path,
    *,
    size_key: str = "nano",
    precision: str = "fp32",
    ap: float = 0.5,
    skipped: bool = False,
    exporter_version: str = "0.1.0",
    rfdetr_version: str = "1.11.2",
    source_sha: str | None = None,
    backend_rows: bool = True,
) -> dict[str, Any]:
    performance: dict[str, Any] = {"dataset": {"name": "coco_val2017", "image_count": 5000}}
    if skipped:
        performance["pytorch"] = {"skipped": True}
        performance["converted"] = {"skipped": True}
    else:
        if backend_rows:
            performance["pytorch"] = {"metrics": _metrics(ap), "fps": 10.0}
        performance["converted"] = {"metrics": _metrics(ap), "fps": 20.0}

    return build_report_payload(
        artifact={
            "model_id": f"rfdetr-{size_key}",
            "size_key": size_key,
            "batch_size": 1,
            "precision": precision,
            "onnx_path": str(artifact_path.resolve()),
            "filesize_human": "1.0 MB",
            "exporter_version": exporter_version,
            "rfdetr_version": rfdetr_version,
            "source_fp32_sha256": source_sha,
            "input_contract": "float_rgb_nchw_0_255",
        },
        performance=performance,
        generated_at=STAMP,
    )


def _artifact(tmp_path: Path, name: str = "rfdetr-nano_b1_fp32.onnx") -> Path:
    path = tmp_path / "detectors" / "object_detectors" / "rfdetr" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"onnx")
    return path


# --------------------------------------------------------------------------- paths


def test_report_paths_are_siblings_named_after_the_artifact() -> None:
    artifact = Path("exports/rfdetr-nano_b1_fp32.onnx")
    assert report_json_path(artifact).name == "rfdetr-nano_b1_fp32.onnx" + REPORT_JSON_SUFFIX
    assert report_html_path(artifact).name == "rfdetr-nano_b1_fp32.onnx.report.html"


def test_overview_stem_is_windows_safe() -> None:
    """``datetime.isoformat()`` embeds ':' which Windows rejects in filenames."""
    stem = overview_stem(STAMP)
    assert stem == "report-overview-20261017T123456Z"
    assert set(stem) <= set("report-overview0123456789TZ")


def test_overview_paths_live_in_the_resolved_root(tmp_path: Path) -> None:
    json_path, html_path = overview_paths(tmp_path, STAMP)
    assert json_path == tmp_path / "report-overview-20261017T123456Z.json"
    assert html_path == tmp_path / "report-overview-20261017T123456Z.html"
    assert not json_path.exists()


# --------------------------------------------------------------------------- small helpers


@pytest.mark.parametrize(
    ("size", "expected"),
    [(None, "n/a"), (0, "0 B"), (512, "512 B"), (1024, "1.0 KB"), (1536, "1.5 KB"), (5 * 1024**2, "5.0 MB")],
)
def test_format_filesize(size: int | None, expected: str) -> None:
    assert format_filesize(size) == expected


def test_project_version_reads_pyproject(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "x"\nversion = "9.9.9"\n', encoding="utf-8")
    assert project_version(pyproject) == "9.9.9"


def test_project_version_defaults_to_this_repository() -> None:
    assert project_version() == "0.1.0"


def test_collect_environment_reports_versions() -> None:
    environment = collect_environment()
    assert environment["python"]
    assert environment["platform"]
    assert environment["packages"]["rfdetr"] != "not installed"
    assert "pytest" not in environment["packages"], "only the pinned runtime set is tracked"
    assert "onnxruntime-ep-openvino" in environment["packages"]


def test_images_per_second_is_per_image_not_per_batch() -> None:
    assert images_per_second(100, 2000.0) == pytest.approx(50.0)
    assert images_per_second(10, 0.0) == 0.0


# --------------------------------------------------------------------------- resume gate


def test_gate_rejects_missing_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "missing.onnx"
    assert reports_complete(artifact, require_validation=False) is False


def test_gate_rejects_empty_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "empty.onnx"
    artifact.write_bytes(b"")
    assert reports_complete(artifact, require_validation=False) is False


def test_gate_rejects_missing_html(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    write_report(artifact, _payload(artifact))
    report_html_path(artifact).unlink()
    assert reports_complete(artifact, require_validation=False) is False


def test_gate_rejects_unparseable_json(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    write_report(artifact, _payload(artifact))
    report_json_path(artifact).write_text("{not json", encoding="utf-8")
    assert reports_complete(artifact, require_validation=False) is False


def test_gate_rejects_report_for_a_different_artifact_path(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    other = _artifact(tmp_path, "rfdetr-nano_b1_fp16.onnx")
    write_report(artifact, _payload(other))
    assert reports_complete(artifact, require_validation=False) is False


def test_gate_is_mode_aware(tmp_path: Path) -> None:
    """A ``--skip-validation`` report must not satisfy a later validated run."""
    artifact = _artifact(tmp_path)
    write_report(artifact, _payload(artifact, skipped=True))

    assert reports_complete(artifact, require_validation=False) is True
    assert reports_complete(artifact, require_validation=True) is False


def test_gate_accepts_validated_report_in_both_modes(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    write_report(artifact, _payload(artifact, ap=0.6))
    assert reports_complete(artifact, require_validation=True) is True
    assert reports_complete(artifact, require_validation=False) is True


def test_gate_is_provenance_aware_for_versions(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    write_report(artifact, _payload(artifact))

    assert reports_complete(artifact, require_validation=False, expected_exporter_version="0.1.0") is True
    assert reports_complete(artifact, require_validation=False, expected_exporter_version="0.2.0") is False
    assert reports_complete(artifact, require_validation=False, expected_rfdetr_version="1.11.2") is True
    assert reports_complete(artifact, require_validation=False, expected_rfdetr_version="1.12.0") is False


def test_gate_is_provenance_aware_for_the_source_graph(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, "rfdetr-nano_b1_fp16.onnx")
    write_report(artifact, _payload(artifact, precision="fp16", source_sha="abc123"))

    assert reports_complete(artifact, require_validation=False, expected_source_sha256="abc123") is True
    assert reports_complete(artifact, require_validation=False, expected_source_sha256="def456") is False


def test_read_report_returns_none_when_absent(tmp_path: Path) -> None:
    assert read_report(tmp_path / "nothing.onnx") is None


# --------------------------------------------------------------------------- writers


def test_write_report_writes_both_files(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    json_path, html_path = write_report(artifact, _payload(artifact, ap=0.42))

    assert json_path.is_file() and html_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["performance"]["converted"]["metrics"]["ap"] == pytest.approx(0.42)
    assert "RF-DETR" not in html_path.read_text(encoding="utf-8")  # title is model id, not display name
    assert "AP" in html_path.read_text(encoding="utf-8")


def test_render_report_html_escapes_values() -> None:
    payload = build_report_payload(
        artifact={"model_id": "<script>alert(1)</script>", "precision": "fp32", "batch_size": 1},
        performance={"converted": {"metrics": _metrics(0.5), "fps": 1.0}},
        generated_at=STAMP,
    )
    rendered = render_report_html(payload)
    assert "<script>alert(1)</script>" not in rendered
    assert "&lt;script&gt;" in rendered


# --------------------------------------------------------------------------- overview


def _write_report_for(tmp_path: Path, name: str, **kwargs: Any) -> Path:
    artifact = _artifact(tmp_path, name)
    size_key = name.split("-")[1].split("_")[0]
    write_report(artifact, _payload(artifact, size_key=size_key, **kwargs))
    return artifact


def test_overview_has_two_rows_per_validated_artifact(tmp_path: Path) -> None:
    _write_report_for(tmp_path, "rfdetr-nano_b1_fp32.onnx")
    _write_report_for(tmp_path, "rfdetr-nano_b1_fp16.onnx", precision="fp16", source_sha="abc")

    overview = build_overview(tmp_path, generated_at=STAMP)
    assert overview["artifact_count"] == 2
    assert overview["row_count"] == 4
    assert {row["backend"] for row in overview["rows"]} == {"pytorch", "onnx"}


def test_overview_always_has_two_rows_per_artifact(tmp_path: Path) -> None:
    """Both backends stay visible even when validation was skipped, so a run never looks validated."""
    _write_report_for(tmp_path, "rfdetr-nano_b1_fp32.onnx", skipped=True)

    overview = build_overview(tmp_path, generated_at=STAMP)
    assert overview["row_count"] == 2
    assert {row["backend"] for row in overview["rows"]} == {"pytorch", "onnx"}
    assert all(row["skipped"] is True for row in overview["rows"])
    assert all(row["metrics"] == {} for row in overview["rows"])


def test_overview_rescans_every_artifact_not_just_the_current_run(tmp_path: Path) -> None:
    for name in ("rfdetr-nano_b1_fp32.onnx", "rfdetr-small_b2_fp32.onnx", "rfdetr-large_b3_fp32.onnx"):
        _write_report_for(tmp_path, name)

    overview = build_overview(tmp_path, generated_at=STAMP)
    assert overview["artifact_count"] == 3
    assert {row["size_key"] for row in overview["rows"]} == {"nano", "small", "large"}


def test_overview_deduplicates_repeated_reports(tmp_path: Path) -> None:
    artifact = _write_report_for(tmp_path, "rfdetr-nano_b1_fp32.onnx")
    # A second report file for the same artifact (e.g. a copy) must not double count.
    duplicate = artifact.with_name("copy.onnx.report.json")
    duplicate.write_text(report_json_path(artifact).read_text(encoding="utf-8"), encoding="utf-8")

    overview = build_overview(tmp_path, generated_at=STAMP)
    assert overview["artifact_count"] == 1
    assert overview["row_count"] == 2


def test_overview_ignores_broken_reports(tmp_path: Path) -> None:
    _write_report_for(tmp_path, "rfdetr-nano_b1_fp32.onnx")
    broken = _artifact(tmp_path, "rfdetr-nano_b1_fp16.onnx").with_name("broken.onnx.report.json")
    broken.write_text("{{{", encoding="utf-8")

    overview = build_overview(tmp_path, generated_at=STAMP)
    assert overview["artifact_count"] == 1


def test_write_overview_writes_both_files(tmp_path: Path) -> None:
    _write_report_for(tmp_path, "rfdetr-nano_b1_fp32.onnx")
    json_path, html_path = write_overview(tmp_path, generated_at=STAMP)

    assert json_path.name == "report-overview-20261017T123456Z.json"
    assert html_path.is_file()
    assert json.loads(json_path.read_text(encoding="utf-8"))["row_count"] == 2


def test_overview_html_is_sortable_and_self_contained(tmp_path: Path) -> None:
    _write_report_for(tmp_path, "rfdetr-nano_b1_fp32.onnx")
    payload = build_overview(tmp_path, generated_at=STAMP)
    rendered = render_overview_html(payload)

    assert 'data-sort="ap"' in rendered
    assert "addEventListener" in rendered
    assert "http://" not in rendered and "https://" not in rendered
    assert "0.5000" in rendered


def test_overview_on_missing_root_is_empty(tmp_path: Path) -> None:
    overview = build_overview(tmp_path / "nope", generated_at=STAMP)
    assert overview["rows"] == []
    assert overview["artifact_count"] == 0

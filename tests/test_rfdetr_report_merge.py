"""Hermetic tests for additive report merging (validation + execution-provider benchmarks)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rfdetr_report import (
    BENCHMARK_SECTION,
    BENCHMARK_SCHEMA_VERSION,
    build_overview,
    build_report_payload,
    merge_report_payload,
    render_report_html,
    reports_complete,
    write_report,
)

STAMP = datetime(2026, 10, 18, 12, 0, 0, tzinfo=UTC)


def _metrics(ap: float) -> dict[str, float]:
    return {"ap": ap, "ap50": ap + 0.1, "ap75": ap - 0.05, "ar100": ap + 0.2}


def _record(
    provider: str,
    *,
    mode: str = "host",
    hardware_id: str = "hw1",
    artifact_sha: str = "sha1",
    protocol_id: str = "proto1",
    images_per_second: float = 10.0,
) -> dict[str, Any]:
    return {
        "provider": provider,
        "mode": mode,
        "hardware_id": hardware_id,
        "artifact_sha256": artifact_sha,
        "protocol_id": protocol_id,
        "measured_at": "2026-10-18T00:00:00+00:00",
        "session": {"create_ms": 1.0, "first_inference_ms": 2.0, "providers": []},
        "timing": {"images_per_second": images_per_second, "ms_per_image": 100.0},
        "stale": False,
    }


def _benchmark(
    *records: dict[str, Any],
    protocol_id: str = "proto1",
    hardware_id: str = "hw1",
) -> dict[str, Any]:
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "protocol": {"images": 120},
        "protocol_id": protocol_id,
        "hardware": {"id": hardware_id},
        "results": {
            f"{record['provider']}/{record['mode']}/{record['hardware_id']}": dict(record)
            for record in records
        },
        "unavailable": [],
        "mixed_protocols": False,
        "updated_at": "2026-10-18T00:00:00+00:00",
    }


def _payload(
    artifact_path: Path,
    performance: dict[str, Any],
    *,
    artifact_sha: str = "sha1",
) -> dict[str, Any]:
    return build_report_payload(
        artifact={
            "model_id": "rfdetr-nano",
            "size_key": "nano",
            "batch_size": 1,
            "precision": "fp32",
            "onnx_path": str(artifact_path.resolve()),
            "artifact_sha256": artifact_sha,
            "filesize_human": "1.0 MB",
            "exporter_version": "0.1.0",
        },
        performance=performance,
        generated_at=STAMP,
    )


def _validated(ap: float = 0.5) -> dict[str, Any]:
    return {
        "dataset": {"name": "coco_val2017", "image_count": 5000},
        "pytorch": {"metrics": _metrics(ap), "fps": 10.0},
        "converted": {"metrics": _metrics(ap), "fps": 20.0},
        "comparison": {"deltas": {"delta_ap": 0.0}},
    }


def _artifact(tmp_path: Path) -> Path:
    path = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    path.write_bytes(b"onnx")
    return path


# --------------------------------------------------------------------------- validation preservation


def test_benchmark_merge_preserves_existing_validation(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, _validated(ap=0.61))
    incoming = _payload(
        artifact,
        {"dataset": {"name": "coco_val2017", "image_count": 5000}, BENCHMARK_SECTION: _benchmark(_record("cpu"))},
    )

    merged = merge_report_payload(existing, incoming)

    assert merged["performance"]["converted"]["metrics"]["ap"] == 0.61
    assert merged["performance"]["pytorch"]["metrics"]["ap"] == 0.61
    assert merged["performance"]["comparison"]["deltas"]["delta_ap"] == 0.0
    assert merged["performance"][BENCHMARK_SECTION]["results"]["cpu/host/hw1"]["timing"][
        "images_per_second"
    ] == 10.0


def test_full_sweep_clears_a_truncation_note_from_an_earlier_run(tmp_path: Path) -> None:
    """Re-validating without --limit must not keep describing the metrics as truncated."""
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, _validated(ap=0.61))
    existing["performance"]["validation_subset"] = {"limit": 20, "note": "truncated"}

    incoming = _payload(artifact, _validated(ap=0.62))
    assert "validation_subset" not in incoming["performance"]

    merged = merge_report_payload(existing, incoming)

    assert "validation_subset" not in merged["performance"]
    assert merged["performance"]["converted"]["metrics"]["ap"] == 0.62


def test_skip_validation_candidate_never_erases_metrics(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, _validated(ap=0.61))
    incoming = _payload(
        artifact,
        {
            "pytorch": {"skipped": True},
            "converted": {"skipped": True},
            "validation_skipped": True,
            BENCHMARK_SECTION: _benchmark(_record("cuda")),
        },
    )

    merged = merge_report_payload(existing, incoming)

    assert merged["performance"]["converted"]["metrics"]["ap"] == 0.61
    assert "validation_skipped" not in merged["performance"]
    assert "cuda/host/hw1" in merged["performance"][BENCHMARK_SECTION]["results"]


def test_skip_markers_are_written_when_no_validation_exists(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, {})
    incoming = _payload(
        artifact,
        {
            "pytorch": {"skipped": True, "reason": "validation skipped via --skip-validation"},
            "converted": {"skipped": True, "reason": "validation skipped via --skip-validation"},
            "validation_skipped": True,
            BENCHMARK_SECTION: _benchmark(_record("cpu")),
        },
    )

    merged = merge_report_payload(existing, incoming)
    assert merged["performance"]["pytorch"]["skipped"] is True
    assert merged["performance"]["validation_skipped"] is True


# --------------------------------------------------------------------------- benchmark upsert


def test_benchmark_merge_upserts_records_and_preserves_other_providers(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, {BENCHMARK_SECTION: _benchmark(_record("cpu", images_per_second=11.0))})
    incoming = _payload(
        artifact,
        {BENCHMARK_SECTION: _benchmark(_record("cuda", images_per_second=900.0))},
    )

    merged = merge_report_payload(existing, incoming)
    results = merged["performance"][BENCHMARK_SECTION]["results"]
    assert set(results) == {"cpu/host/hw1", "cuda/host/hw1"}

    remeasured = _payload(
        artifact,
        {BENCHMARK_SECTION: _benchmark(_record("cpu", images_per_second=12.0))},
    )
    merged = merge_report_payload(merged, remeasured)
    assert merged["performance"][BENCHMARK_SECTION]["results"]["cpu/host/hw1"]["timing"][
        "images_per_second"
    ] == 12.0


def test_benchmark_merge_marks_records_stale_after_artifact_change(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, {BENCHMARK_SECTION: _benchmark(_record("cpu", artifact_sha="old"))})
    incoming = _payload(
        artifact,
        {BENCHMARK_SECTION: _benchmark(_record("cuda", artifact_sha="new"))},
        artifact_sha="new",
    )

    merged = merge_report_payload(existing, incoming)
    results = merged["performance"][BENCHMARK_SECTION]["results"]
    assert results["cpu/host/hw1"]["stale"] is True
    assert results["cuda/host/hw1"]["stale"] is False


def test_benchmark_merge_flags_mixed_protocols(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, {BENCHMARK_SECTION: _benchmark(_record("cpu", protocol_id="p1"))})
    incoming = _payload(
        artifact,
        {BENCHMARK_SECTION: _benchmark(_record("cuda", protocol_id="p2"), protocol_id="p2")},
    )
    merged = merge_report_payload(existing, incoming)
    assert merged["performance"][BENCHMARK_SECTION]["mixed_protocols"] is True


def test_benchmark_merge_unions_unavailable_entries(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    first = _benchmark()
    first["unavailable"] = [{"provider": "cuda", "mode": None, "reason": "missing"}]
    second = _benchmark()
    second["unavailable"] = [{"provider": "tensorrt_rtx", "mode": None, "reason": "missing"}]

    merged = merge_report_payload(
        _payload(artifact, {BENCHMARK_SECTION: first}),
        _payload(artifact, {BENCHMARK_SECTION: second}),
    )
    providers = {
        item["provider"] for item in merged["performance"][BENCHMARK_SECTION]["unavailable"]
    }
    assert providers == {"cuda", "tensorrt_rtx"}


def test_benchmark_merge_clears_unavailable_once_a_record_exists(tmp_path: Path) -> None:
    """A provider that finally starts must not stay listed as unavailable."""
    artifact = _artifact(tmp_path)
    first = _benchmark()
    first["unavailable"] = [{"provider": "cuda", "mode": None, "reason": "cublas missing"}]

    merged = merge_report_payload(
        _payload(artifact, {BENCHMARK_SECTION: first}),
        _payload(artifact, {BENCHMARK_SECTION: _benchmark(_record("cuda"))}),
    )

    benchmark = merged["performance"][BENCHMARK_SECTION]
    assert benchmark["unavailable"] == []
    assert "cuda/host/hw1" in benchmark["results"]


# --------------------------------------------------------------------------- envelope merge


def test_unknown_keys_and_environment_packages_survive(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, _validated())
    existing["custom_future_key"] = {"keep": True}
    existing["environment"]["packages"]["custom-plugin"] = "9.9"

    merged = merge_report_payload(existing, _payload(artifact, {BENCHMARK_SECTION: _benchmark()}))
    assert merged["custom_future_key"] == {"keep": True}
    assert merged["environment"]["packages"]["custom-plugin"] == "9.9"
    assert merged["artifact"]["exporter_version"] == "0.1.0"


def test_merge_is_idempotent_without_a_run_entry(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    existing = _payload(artifact, _validated())
    incoming = _payload(artifact, {BENCHMARK_SECTION: _benchmark(_record("cpu"))})

    once = merge_report_payload(existing, incoming)
    twice = merge_report_payload(once, incoming)
    assert once["performance"] == twice["performance"]
    assert once["environment"]["packages"] == twice["environment"]["packages"]


def test_run_history_is_capped(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    payload = _payload(artifact, _validated())
    for index in range(30):
        payload = merge_report_payload(payload, _payload(artifact, {}), run_entry={"at": str(index)})
    assert len(payload["run_history"]) == 20
    assert payload["run_history"][-1]["at"] == "29"


# --------------------------------------------------------------------------- gates and rendering


def test_require_benchmark_gate_checks_records_and_staleness(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    payload = _payload(artifact, {**_validated(), BENCHMARK_SECTION: _benchmark(_record("cpu"))})
    write_report(artifact, payload)

    assert reports_complete(
        artifact, require_validation=True, require_benchmark=["cpu/host"]
    ) is True
    assert reports_complete(
        artifact, require_validation=True, require_benchmark=["cuda/host"]
    ) is False

    stale = _payload(
        artifact,
        {**_validated(), BENCHMARK_SECTION: _benchmark(_record("cpu", artifact_sha="other"))},
    )
    write_report(artifact, stale)
    assert reports_complete(
        artifact, require_validation=True, require_benchmark=["cpu/host"]
    ) is True

    merged = merge_report_payload(
        stale,
        _payload(artifact, {BENCHMARK_SECTION: _benchmark(_record("cuda"))}, artifact_sha="new"),
    )
    write_report(artifact, merged)
    assert reports_complete(
        artifact, require_validation=True, require_benchmark=["cpu/host"]
    ) is False


def test_report_html_includes_benchmark_table(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    payload = _payload(artifact, {BENCHMARK_SECTION: _benchmark(_record("cuda", images_per_second=512.5))})
    rendered = render_report_html(payload)

    assert "Execution provider benchmark" in rendered
    assert "cuda" in rendered
    assert "512.50" in rendered
    assert '<tr class="stale">' not in rendered


def test_overview_includes_benchmark_summary(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path)
    payload = _payload(
        artifact,
        {
            **_validated(),
            BENCHMARK_SECTION: _benchmark(
                _record("cpu", images_per_second=12.0),
                _record("cuda", images_per_second=600.0),
            ),
        },
    )
    write_report(artifact, payload)

    overview = build_overview(tmp_path, generated_at=STAMP)
    row = overview["rows"][0]
    assert row["benchmark"]["cpu_images_per_second"] == 12.0
    assert row["benchmark"]["best_provider"] == "cuda"
    assert row["benchmark"]["best_images_per_second"] == 600.0
    assert json.dumps(overview), "overview must remain JSON-serialisable"

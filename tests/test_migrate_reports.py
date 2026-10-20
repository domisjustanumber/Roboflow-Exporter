"""Hermetic tests for the legacy report migration script."""

from __future__ import annotations

import json
from pathlib import Path

from skellybench import check_model_report, model_report_paths
from report_core import sha256_file
from scripts.migrate_reports import main, migrate_legacy_report


def _legacy_report(tmp_path: Path) -> tuple[Path, Path]:
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    artifact_sha = sha256_file(artifact)
    report = tmp_path / f"{artifact.name}.report.json"
    payload = {
        "schema_version": 1,
        "generated_at": "2026-10-18T12:00:00+00:00",
        "artifact": {
            "model_id": "rfdetr-nano",
            "size_key": "nano",
            "precision": "fp32",
            "batch_size": 1,
            "resolution": 384,
            "onnx_path": str(artifact),
            "artifact_sha256": artifact_sha,
            "filesize_bytes": artifact.stat().st_size,
            "filesize_human": "4 B",
            "input_contract": "float_rgb_nchw_0_255",
            "exporter_version": "0.1.0",
            "rfdetr_version": "1.11.2",
            "source_fp32_sha256": None,
        },
        "performance": {
            "dataset": {"name": "coco_val2017", "image_count": 5000},
            "pytorch": {"metrics": {"ap": 0.5}, "fps": 10.0},
            "converted": {"metrics": {"ap": 0.499}, "fps": 20.0},
            "comparison": {"deltas": {"delta_ap": -0.001}},
            "benchmark": {
                "protocol": {
                    "version": 1,
                    "images": 1,
                    "warmup_passes": 1,
                    "passes": 1,
                    "min_pass_seconds": 0.0,
                    "max_pass_seconds": 1.0,
                    "cpu_threads": 0,
                },
                "results": {
                    "cpu/host/hw": {
                        "provider": "cpu",
                        "mode": "host",
                        "hardware_id": "hw",
                        "artifact": "C:/legacy/artifact.onnx",
                        "artifact_sha256": artifact_sha,
                        "protocol_id": "legacy-protocol",
                        "timing": {
                            "images_per_second": 10.0,
                            "ms_per_image": 100.0,
                            "passes": [{"images_per_second": 10.0}],
                        },
                        "session": {
                            "create_ms": 1.0,
                            "first_inference_ms": 2.0,
                            "ep_plugin": {"library_path": "C:/plugins/cuda.dll"},
                        },
                        "environment_id": "sha256:" + "e" * 64,
                    }
                },
                "unavailable": [],
            },
        },
        "environment": {"python": "3.14.0", "platform": "test", "packages": {}},
    }
    report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report.with_suffix(".html").write_text("<html>legacy</html>", encoding="utf-8")
    return report, artifact


def test_migrate_legacy_report_writes_new_formats(tmp_path: Path) -> None:
    report, artifact = _legacy_report(tmp_path)

    written, skipped, new_paths = migrate_legacy_report(report)

    assert written and not skipped
    assert new_paths
    model_paths = model_report_paths(artifact)
    assert check_model_report(model_paths).complete
    payload = json.loads(model_paths.json_path.read_text(encoding="utf-8"))
    assert payload["scoring"]["accuracy"]["status"] == "unavailable"
    assert "legacy CPU validation" in payload["scoring"]["accuracy"]["reason"]
    assert payload["legacy"]["performance"]["pytorch"]["metrics"]["ap"] == 0.5
    assert payload["scoring"]["performance"]["benchmarks"]
    assert "library_path" not in json.dumps(payload)
    assert "C:/legacy" not in json.dumps(payload)
    assert "C:/plugins" not in json.dumps(payload)
    source_paths = model_report_paths(tmp_path / "rfdetr-nano_b1_source")
    assert check_model_report(source_paths).complete
    benchmark_path = next(path for path in new_paths if ".benchmark-" in path.name)
    assert benchmark_path.name.endswith(".benchmark-rfdetr-nano_b1_fp32.json")
    benchmark_payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    assert benchmark_payload["run"]["run_id"] == "rfdetr-nano_b1_fp32"


def test_migration_is_idempotent(tmp_path: Path) -> None:
    report, _artifact = _legacy_report(tmp_path)
    migrate_legacy_report(report)
    written, skipped, _paths = migrate_legacy_report(report)
    assert not written
    assert skipped


def test_check_and_prune_legacy(tmp_path: Path) -> None:
    report, artifact = _legacy_report(tmp_path)
    assert main([str(tmp_path), "--check"]) == 0
    assert report.is_file()

    assert main([str(tmp_path), "--prune-legacy"]) == 0
    assert not report.is_file()
    assert not report.with_suffix(".html").is_file()
    assert check_model_report(model_report_paths(artifact)).complete

"""Hermetic tests for the shared report_core helpers."""

from __future__ import annotations

import ast
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from report_core import (
    atomic_write_json,
    atomic_write_text,
    collect_environment,
    describe_file,
    format_filesize,
    format_number,
    format_percent,
    project_version,
    read_json,
    sha256_bytes,
    sha256_file,
    sha256_text,
    utc_stamp,
)

STAMP = datetime(2026, 10, 19, 12, 34, 56, tzinfo=UTC)


def test_atomic_text_write_round_trips_and_creates_parents(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "report.txt"
    assert atomic_write_text(target, "hello\n") == target
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert not list(target.parent.glob("*.tmp"))


def test_atomic_json_write_round_trips(tmp_path: Path) -> None:
    target = tmp_path / "report.json"
    payload = {"schema_version": 1, "values": [1, 2, 3]}
    atomic_write_json(target, payload)
    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert read_json(target) == payload


def test_read_json_returns_none_for_missing_or_invalid(tmp_path: Path) -> None:
    assert read_json(tmp_path / "missing.json") is None
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    assert read_json(invalid) is None


def test_hashes_are_stable() -> None:
    assert sha256_bytes(b"abc") == sha256_text("abc")
    assert sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_describe_file_reports_name_size_and_hash(tmp_path: Path) -> None:
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    description = describe_file(artifact)
    assert description == {
        "filename": "rfdetr-nano_b1_fp32.onnx",
        "size_bytes": 4,
        "filesize_human": "4 B",
        "sha256": sha256_file(artifact),
    }
    assert "path" not in description


def test_format_helpers() -> None:
    assert format_filesize(None) == "n/a"
    assert format_filesize(0) == "0 B"
    assert format_filesize(1536) == "1.5 KB"
    assert format_number(1.2345, 2) == "1.23"
    assert format_number(None) == "n/a"
    assert format_percent(0.1234) == "12.3%"


def test_utc_stamp_is_windows_safe() -> None:
    assert utc_stamp(STAMP) == "20261019T123456Z"
    assert ":" not in utc_stamp(STAMP)


def test_collect_environment_records_installed_and_missing_packages() -> None:
    environment = collect_environment(("pytest", "definitely-not-a-real-package-xyz"))
    assert environment["python"]
    assert environment["platform"]
    assert environment["packages"]["pytest"] != "not installed"
    assert environment["packages"]["definitely-not-a-real-package-xyz"] == "not installed"


def test_project_version_reads_given_pyproject(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "x"\nversion = "9.9.9"\n', encoding="utf-8")
    assert project_version(pyproject) == "9.9.9"


def test_project_version_defaults_to_repository() -> None:
    assert project_version() == "0.1.0"


@pytest.mark.parametrize(
    ("size", "expected"),
    [(None, "n/a"), (0, "0 B"), (512, "512 B"), (1024, "1.0 KB"), (5 * 1024**2, "5.0 MB")],
)
def test_format_filesize_parametrized(size: int | None, expected: str) -> None:
    assert format_filesize(size) == expected


def test_report_core_does_not_import_model_or_benchmark_frameworks() -> None:
    banned = {"rf_detr", "onnx_runtime", "torch", "onnxruntime", "numpy", "skellybench"}
    sources = sorted(Path("report_core").glob("*.py"))
    assert len(sources) >= 5, f"import scan found only {len(sources)} files"
    imported: set[str] = set()
    for source_file in sources:
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
    assert not (imported & banned), f"forbidden imports: {sorted(imported & banned)}"

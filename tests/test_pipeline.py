"""Hermetic tests for pipeline accuracy, model-report lifecycle, and rebuilds."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

import pipeline.accuracy as accuracy_module
import pipeline.run_context as run_context_module
from skellybench import (
    ModelReportIdentity,
    build_model_report,
    check_model_report,
    model_report_paths,
    write_model_report,
)
from pipeline.accuracy import run_accuracy
from pipeline.metadata import snapshot_entry
from pipeline.reports import (
    ensure_onnx_model_report,
    ensure_source_model_report,
    rebuild_reports,
    write_accuracy_benchmark_report,
    write_run_artifacts,
)
from pipeline.run_context import make_run_context
from report_core import sha256_file
from rf_detr.identity import identity_for
from skellybench import (
    ACCURACY_SCENARIO,
    THROUGHPUT_SCENARIO,
    BenchmarkProtocol,
    benchmark_report_paths,
    build_benchmark_report,
    validate_performance,
    write_benchmark_report,
)
from onnx_runtime.throughput import build_record

SHA = "a" * 64


def _hardware() -> dict[str, Any]:
    return {
        "id": "sha256:" + "1" * 64,
        "hardware_id": "sha256:" + "2" * 64,
        "os": {"family": "windows", "name": "Windows", "version": "test", "arch": "AMD64"},
        "cpu": {"model": "Test CPU", "arch": "AMD64"},
        "gpus": [],
    }


def _libraries() -> dict[str, Any]:
    return {
        "python": {"implementation": "CPython", "version": "3.14.0"},
        "packages": {"onnxruntime": "1.31.0"},
    }


def _environment() -> dict[str, Any]:
    return {"hardware": _hardware(), "libraries": _libraries()}


def _dataset(tmp_path: Path) -> tuple[SimpleNamespace, dict[str, int], Path]:
    images = tmp_path / "images"
    images.mkdir()
    image = images / "000000000001.jpg"
    Image.new("RGB", (100, 100), color=(128, 64, 32)).save(image)
    annotation = tmp_path / "instances.json"
    annotation.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": image.name, "width": 100, "height": 100}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [10, 10, 20, 20],
                        "area": 400,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 1, "name": "thing"}],
            }
        ),
        encoding="utf-8",
    )
    dataset = SimpleNamespace(images_dir=images, annotation_file=annotation)
    return dataset, {image.name: 1}, annotation


def _fake_source_model() -> Any:
    class Inner:
        def __call__(self, _tensor: Any) -> tuple[np.ndarray, np.ndarray]:
            return (
                np.array([[[0.2, 0.2, 0.2, 0.2]]], dtype=np.float32),
                np.array([[[-9.0, 9.0, -9.0]]], dtype=np.float32),
            )

    class Wrapper:
        model = Inner()

    class Model:
        model = Wrapper()

    return Model()


def _fake_session_bundle() -> Any:
    return SimpleNamespace(
        session=object(),
        create_ms=1.0,
        first_inference_ms=None,
        providers=["CPUExecutionProvider"],
        provider_options={},
    )


def test_accuracy_run_scores_python_and_onnx_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, image_ids, _annotation = _dataset(tmp_path)
    monkeypatch.setattr(
        accuracy_module,
        "accuracy_device",
        lambda: {
            "type": "cpu",
            "index": 0,
            "torch_device": "cpu",
            "ort_provider": "CPUExecutionProvider",
            "matches_internal": True,
            "selection": "test",
            "internal_benchmark": {
                "tool": "test",
                "device": "cpu",
                "provider": "CPUExecutionProvider",
                "selection": "test",
            },
        },
    )
    monkeypatch.setattr(accuracy_module, "create_session", lambda *_a, **_k: _fake_session_bundle())
    monkeypatch.setattr(
        accuracy_module,
        "run_raw",
        lambda *_a, **_k: {
            "dets": np.array([[[0.2, 0.2, 0.2, 0.2]]], dtype=np.float32),
            "labels": np.array([[[-9.0, 9.0, -9.0]]], dtype=np.float32),
        },
    )
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    run = {
        "run_id": "run-1-accuracy",
        "hardware": _hardware(),
        "libraries": _libraries(),
    }
    result = run_accuracy(
        identity_for("nano"),
        artifact,
        source_model=_fake_source_model(),
        batch_size=1,
        dataset=dataset,
        image_id_by_name=image_ids,
        prediction_dir=tmp_path / "predictions",
        artifact_sha256=SHA,
        run=run,
        precision="fp32",
    )
    assert result.accuracy["status"] == "measured", result.accuracy["reason"]
    assert result.accuracy["scoring"] == "recomputed"
    assert result.accuracy["comparisons"][0]["status"] == "ok"
    assert result.accuracy["comparisons"][0]["deltas"]["delta_ap"] == pytest.approx(0.0)
    assert all(pass_entry["status"] == "measured" for pass_entry in result.accuracy["passes"])
    assert result.images_evaluated == 1
    assert len(result.prediction_files) == 2
    assert result.performance is not None
    validate_performance(result.performance)


def test_accuracy_run_marks_cuda_session_failure_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, image_ids, _annotation = _dataset(tmp_path)
    monkeypatch.setattr(
        accuracy_module,
        "accuracy_device",
        lambda: {
            "type": "cuda",
            "index": 0,
            "torch_device": "cuda:0",
            "ort_provider": "CUDAExecutionProvider",
            "matches_internal": True,
            "selection": "test",
            "internal_benchmark": {
                "tool": "test",
                "device": "cuda:0",
                "provider": "CUDAExecutionProvider",
                "selection": "test",
            },
        },
    )
    monkeypatch.setattr(
        accuracy_module,
        "create_session",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("CUDA unavailable")),
    )
    result = run_accuracy(
        identity_for("nano"),
        tmp_path / "missing.onnx",
        source_model=object(),
        batch_size=1,
        dataset=dataset,
        image_id_by_name=image_ids,
        prediction_dir=tmp_path / "predictions",
        artifact_sha256=SHA,
        run={"run_id": "r", "hardware": {}, "libraries": {}},
    )
    assert result.accuracy["status"] == "unavailable"
    assert "CUDA unavailable" in result.accuracy["reason"]
    assert result.performance is None


def test_scoring_failure_fallback_has_report_safe_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, image_ids, _annotation = _dataset(tmp_path)
    monkeypatch.setattr(
        accuracy_module,
        "accuracy_device",
        lambda: {
            "type": "cpu",
            "index": 0,
            "torch_device": "cpu",
            "ort_provider": "CPUExecutionProvider",
            "matches_internal": True,
            "selection": "test",
            "internal_benchmark": {
                "tool": "test",
                "device": "cpu",
                "provider": "CPUExecutionProvider",
                "selection": "test",
            },
        },
    )
    monkeypatch.setattr(accuracy_module, "create_session", lambda *_a, **_k: _fake_session_bundle())
    monkeypatch.setattr(
        accuracy_module,
        "run_raw",
        lambda *_a, **_k: {
            "dets": np.array([[[0.2, 0.2, 0.2, 0.2]]], dtype=np.float32),
            "labels": np.array([[[-9.0, 9.0, -9.0]]], dtype=np.float32),
        },
    )
    monkeypatch.setattr(
        accuracy_module,
        "score_accuracy",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("scoring failed")),
    )
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    result = run_accuracy(
        identity_for("nano"),
        artifact,
        source_model=_fake_source_model(),
        batch_size=1,
        dataset=dataset,
        image_id_by_name=image_ids,
        prediction_dir=tmp_path / "predictions",
        artifact_sha256=SHA,
        run={"run_id": "r", "hardware": {}, "libraries": {}},
    )
    assert result.accuracy["status"] == "unavailable"
    assert all("path" not in pass_entry["predictions"] for pass_entry in result.accuracy["passes"])


def test_make_run_context_strips_absolute_paths() -> None:
    ctx = make_run_context(
        SimpleNamespace(benchmark_run_id=None),
        argv=["export_all.py", "--exports-root", "C:/Users/Dom/exports"],
    )
    assert "C:/Users" not in " ".join(ctx["command"]["argv"])
    assert ctx["command"]["display"] == "export_all.py --exports-root exports"
    assert "hardware" in ctx
    assert "libraries" in ctx
    assert ctx["libraries"]["python"]["version"]


def test_make_run_context_uses_actual_cpu_and_cuda_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_context_module, "detect_hardware", _hardware)
    monkeypatch.setattr(run_context_module, "detect_libraries", _libraries)
    monkeypatch.setattr(run_context_module, "_cpu_model_name", lambda: "Intel Core CPU")
    monkeypatch.setattr(
        run_context_module,
        "_cuda_library_versions",
        lambda: {"torch_cuda_build": "13.0", "cudnn_runtime_version": "9.24.0"},
    )

    ctx = make_run_context(SimpleNamespace(benchmark_run_id=None), argv=[])

    assert ctx["hardware"]["cpu"]["model"] == "Intel Core CPU"
    assert ctx["hardware"]["hardware_id"] != _hardware()["hardware_id"]
    assert ctx["libraries"]["cuda"] == {
        "torch_cuda_build": "13.0",
        "cudnn_runtime_version": "9.24.0",
    }


def test_cpu_model_name_reads_windows_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    class RegistryKey:
        def __enter__(self) -> RegistryKey:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    registry = ModuleType("winreg")
    registry.HKEY_LOCAL_MACHINE = object()
    registry.OpenKey = lambda *_args: RegistryKey()
    registry.QueryValueEx = lambda *_args: ("Intel(R) Core(TM) i7-14700K", 0)
    monkeypatch.setattr(run_context_module.platform, "system", lambda: "Windows")
    monkeypatch.setitem(sys.modules, "winreg", registry)

    assert run_context_module._cpu_model_name() == "Intel(R) Core(TM) i7-14700K"


def test_cuda_library_versions_use_torch_runtime_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = ModuleType("torch")
    fake_torch.version = SimpleNamespace(cuda="13.0")
    fake_torch.backends = SimpleNamespace(
        cudnn=SimpleNamespace(
            version=lambda: 92400,
            _cudnn=SimpleNamespace(getRuntimeVersion=lambda: (9, 24, 0)),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert run_context_module._cuda_library_versions() == {
        "torch_cuda_build": "13.0",
        "cudnn_runtime_version": "9.24.0",
    }


def test_ep_report_metadata_uses_only_library_basename() -> None:
    from pipeline.metadata import ep_report_metadata

    bundle = SimpleNamespace(
        registration_name="nv_tensorrt_rtx_ep", library_path="C:/plugins/trt.dll"
    )
    package, plugin = ep_report_metadata("tensorrt_rtx", bundle)
    assert package == {"name": "onnxruntime-ep-nv-tensorrt-rtx"}
    assert plugin == {"registration_name": "nv_tensorrt_rtx_ep", "library": "trt.dll"}


def test_ep_report_metadata_has_no_package_for_builtin_cuda() -> None:
    from pipeline.metadata import ep_report_metadata

    package, plugin = ep_report_metadata("cuda", SimpleNamespace())
    assert package is None
    assert plugin is None


def test_model_report_generation_skips_then_forces(tmp_path: Path) -> None:
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    identity = identity_for("nano")
    run = {
        "run_id": "r",
        "command": {},
        "started_at": "2026-10-19T12:00:00+00:00",
        **_environment(),
    }
    first = ensure_onnx_model_report(
        identity,
        artifact_path=artifact,
        batch_size=1,
        precision="fp32",
        artifact_sha256=SHA,
        source_fp32_sha256=None,
        accuracy=None,
        benchmarks=[],
        run=run,
        force=False,
        require_accuracy=False,
    )
    assert first.written
    report = json.loads(model_report_paths(artifact).json_path.read_text(encoding="utf-8"))
    assert report["environment"] == _environment()
    second = ensure_onnx_model_report(
        identity,
        artifact_path=artifact,
        batch_size=1,
        precision="fp32",
        artifact_sha256=SHA,
        source_fp32_sha256=None,
        accuracy=None,
        benchmarks=[],
        run=run,
        force=False,
        require_accuracy=False,
    )
    assert second.skipped
    third = ensure_onnx_model_report(
        identity,
        artifact_path=artifact,
        batch_size=1,
        precision="fp32",
        artifact_sha256=SHA,
        source_fp32_sha256=None,
        accuracy=None,
        benchmarks=[],
        run=run,
        force=True,
        require_accuracy=False,
    )
    assert third.written


def test_source_model_report_uses_run_environment(tmp_path: Path) -> None:
    result = ensure_source_model_report(
        identity_for("nano"),
        exports_root=tmp_path,
        batch_size=1,
        accuracy=None,
        run={
            "run_id": "source",
            "command": {},
            "started_at": "2026-10-19T12:00:00+00:00",
            **_environment(),
        },
    )

    assert result.written
    path = model_report_paths(
        tmp_path / "detectors" / "object_detectors" / "rfdetr" / "rfdetr-nano_b1_source"
    ).json_path
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["environment"] == _environment()


def _accuracy_performance() -> dict[str, Any]:
    protocol = BenchmarkProtocol(
        scenario=ACCURACY_SCENARIO,
        images=1,
        warmup_passes=0,
        passes=1,
        min_pass_seconds=0.0,
        max_pass_seconds=0.0,
        timing_scope="end_to_end",
    )
    protocol_block = protocol.payload(signature_id="b" * 64)
    record = build_record(
        {"images_per_second": 10.0, "ms_per_image": 100.0},
        provider="cpu",
        provider_label="CPU",
        ep_name="CPUExecutionProvider",
        mode="host",
        scenario=ACCURACY_SCENARIO,
        timing_scope="end_to_end",
        hardware_id="h",
        environment_id="e",
        artifact_sha256=SHA,
        protocol_id=str(protocol_block["protocol_id"]),
    )
    return {
        "scenario": ACCURACY_SCENARIO,
        "protocol": protocol_block,
        "records": [record],
        "unavailable": [],
    }


def test_accuracy_benchmark_report_is_written_beside_artifact(tmp_path: Path) -> None:
    report_dir = tmp_path / "exports" / "detectors" / "object_detectors" / "rfdetr"
    report_dir.mkdir(parents=True)
    artifact = report_dir / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    run = {
        "run_id": "run-1-accuracy",
        "started_at": "2026-10-19T12:00:00+00:00",
        "finished_at": "2026-10-19T12:00:01+00:00",
        "command": {},
        "runner": {"user": "Dom", "label": "Dom"},
        "hardware": _hardware(),
        "libraries": _libraries(),
    }
    result = write_accuracy_benchmark_report(
        identity_for("nano"),
        artifact_path=artifact,
        batch_size=1,
        precision="fp32",
        performance=_accuracy_performance(),
        run=run,
    )

    assert result.path.parent == report_dir
    assert result.path.name == "rfdetr-nano_b1_fp32.onnx.benchmark-run-1-accuracy.json"
    assert result.path.is_file()
    assert result.path.with_suffix(".html").is_file()
    assert not (tmp_path / result.path.name).exists()


def test_run_summary_is_written_beside_benchmark_reports(tmp_path: Path) -> None:
    report_dir = tmp_path / "exports" / "detectors" / "object_detectors" / "rfdetr"
    report_dir.mkdir(parents=True)
    artifact = report_dir / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    report = _benchmark_payload(artifact)
    report_paths = benchmark_report_paths(report_dir, artifact, "run-1")
    write_benchmark_report(report_paths, report)
    run = {
        "run_id": "run-1",
        "started_at": "2026-10-19T12:00:00+00:00",
        "finished_at": "2026-10-19T12:00:01+00:00",
        "command": {},
        "runner": {"user": "Dom", "label": "Dom"},
        "hardware": _hardware(),
        "libraries": _libraries(),
    }

    summary_json, index_json = write_run_artifacts(
        run=run,
        report_files=[report_paths[0]],
        output_root=tmp_path / "exports",
    )

    assert summary_json.parent == report_dir
    assert summary_json.name == "benchmark-summary-run-1.json"
    assert summary_json.with_suffix(".html").is_file()
    assert index_json.parent == tmp_path / "exports"
    assert index_json.name.startswith("benchmark-overview-")
    assert not (tmp_path / "exports" / summary_json.name).exists()


def test_rebuild_reports_rewrites_model_and_benchmark_html(tmp_path: Path) -> None:
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    paths = model_report_paths(artifact)
    payload = build_model_report(
        report_id="rfdetr-nano_b1_fp32",
        model={
            "model_id": "rfdetr-nano",
            "runtime": "onnx",
            "precision": "fp32",
            "batch_size": 1,
            "input_signature": {"shape": [1, 3, 384, 384]},
            "artifact": {"filename": artifact.name, "sha256": SHA},
        },
        provenance={"origin": "onnx_model"},
        environment=_environment(),
        generated_at="2026-10-19T12:00:00+00:00",
    )
    write_model_report(paths, payload)
    paths.html_path.unlink()

    report = build_benchmark_report(
        run={
            "run_id": "run-1",
            "hardware": _hardware(),
            "libraries": _libraries(),
            "runner": {"user": "Dom"},
        },
        model={
            "id": "rfdetr-nano",
            "task": "object-detection",
            "format": "onnx",
            "precision": "fp32",
            "artifact": {"filename": artifact.name, "sha256": SHA},
            "input_signature": {"batch_size": 1, "shapes": [[1, 3, 384, 384]]},
            "input_signature_id": "sha256:" + "b" * 64,
        },
        performance={
            "scenario": THROUGHPUT_SCENARIO,
            "protocol": BenchmarkProtocol().payload(signature_id="b" * 64),
            "records": [
                build_record(
                    {"images_per_second": 10.0, "ms_per_image": 100.0},
                    provider="cpu",
                    provider_label="CPU",
                    ep_name="CPUExecutionProvider",
                    mode="host",
                    scenario=THROUGHPUT_SCENARIO,
                    timing_scope="session",
                    hardware_id="h",
                    environment_id="e",
                    artifact_sha256=SHA,
                    protocol_id="p",
                )
            ],
            "unavailable": [],
        },
        generated_at="2026-10-19T12:00:00+00:00",
    )
    bench_paths = benchmark_report_paths(tmp_path, artifact, "run-1")
    write_benchmark_report(bench_paths, report)
    bench_paths[1].unlink()

    counts = rebuild_reports(tmp_path)
    assert counts["model_reports"] == 1
    assert counts["benchmark_reports"] == 1
    assert paths.html_path.is_file()
    assert bench_paths[1].is_file()


def test_model_report_identity_gate_detects_artifact_change() -> None:
    identity = ModelReportIdentity(
        report_id="rfdetr-nano_b1_fp32",
        artifact_sha256=SHA,
    )
    assert identity.artifact_sha256 == SHA


def test_rebuild_reports_restores_missing_benchmark_from_snapshot(tmp_path: Path) -> None:
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    benchmark = _benchmark_payload(artifact)
    bench_paths = benchmark_report_paths(tmp_path, artifact, "run-1")
    write_benchmark_report(bench_paths, benchmark)
    entry = snapshot_entry(benchmark, report_path=bench_paths[0], run_id="run-1")
    bench_paths[0].unlink()
    bench_paths[1].unlink()

    paths = model_report_paths(artifact)
    payload = build_model_report(
        report_id="rfdetr-nano_b1_fp32",
        model={
            "model_id": "rfdetr-nano",
            "runtime": "onnx",
            "precision": "fp32",
            "batch_size": 1,
            "input_signature": {"shape": [1, 3, 384, 384]},
            "artifact": {"filename": artifact.name, "sha256": SHA},
        },
        provenance={"origin": "onnx_model"},
        environment=_environment(),
        performance={"benchmarks": [entry]},
        generated_at="2026-10-19T12:00:00+00:00",
    )
    write_model_report(paths, payload)

    counts = rebuild_reports(tmp_path)
    assert counts["benchmark_reports_restored"] == 1
    assert bench_paths[0].is_file()
    assert bench_paths[1].is_file()


def _benchmark_payload(artifact: Path) -> dict[str, Any]:
    return build_benchmark_report(
        run={
            "run_id": "run-1",
            "hardware": _hardware(),
            "libraries": _libraries(),
            "runner": {"user": "Dom"},
        },
        model={
            "id": "rfdetr-nano",
            "task": "object-detection",
            "format": "onnx",
            "precision": "fp32",
            "artifact": {"filename": artifact.name, "sha256": SHA},
            "input_signature": {"batch_size": 1, "shapes": [[1, 3, 384, 384]]},
            "input_signature_id": "sha256:" + "b" * 64,
        },
        performance={
            "scenario": THROUGHPUT_SCENARIO,
            "protocol": BenchmarkProtocol().payload(signature_id="b" * 64),
            "records": [
                build_record(
                    {"images_per_second": 10.0, "ms_per_image": 100.0},
                    provider="cpu",
                    provider_label="CPU",
                    ep_name="CPUExecutionProvider",
                    mode="host",
                    scenario=THROUGHPUT_SCENARIO,
                    timing_scope="session",
                    hardware_id="h",
                    environment_id="e",
                    artifact_sha256=SHA,
                    protocol_id="p",
                )
            ],
            "unavailable": [],
        },
        generated_at="2026-10-19T12:00:00+00:00",
    )


def test_benchmark_runs_do_not_modify_model_reports(tmp_path: Path) -> None:
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    paths = model_report_paths(artifact)
    payload = build_model_report(
        report_id="rfdetr-nano_b1_fp32",
        model={
            "model_id": "rfdetr-nano",
            "runtime": "onnx",
            "precision": "fp32",
            "batch_size": 1,
            "input_signature": {"shape": [1, 3, 384, 384]},
            "artifact": {"filename": artifact.name, "sha256": SHA},
        },
        provenance={"origin": "onnx_model"},
        environment=_environment(),
        generated_at="2026-10-19T12:00:00+00:00",
    )
    write_model_report(paths, payload)
    before = sha256_file(paths.json_path)
    before_html = sha256_file(paths.html_path)

    first = benchmark_report_paths(tmp_path, artifact, "run-a")
    second = benchmark_report_paths(tmp_path, artifact, "run-b")
    assert first != second
    write_benchmark_report(first, _benchmark_payload(artifact))
    write_benchmark_report(second, _benchmark_payload(artifact))

    assert sha256_file(paths.json_path) == before
    assert sha256_file(paths.html_path) == before_html

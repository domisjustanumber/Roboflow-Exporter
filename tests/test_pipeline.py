"""End-to-end pipeline tests with fake models, sessions, and probes.

No network, model weights, GPU, or COCO data: the dataset is four generated images with a matching
annotation file, and every model and session is a fake.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import onnx
import pytest
import yaml
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

import onnx_runtime.convert_rf_detr_coco as onnx_decoder_module
import pipeline.accuracy as accuracy_module
import pipeline.artifacts as artifacts_module
import pipeline.benchmark as benchmark_module
import pipeline.coco_dataset as coco_dataset_module
import pipeline.orchestrator as orchestrator_module
import rf_detr.python_inference as python_inference_module
from export_all import build_matrix, main, parse_args
from pipeline import LineageError, execute, expand_specs
from pipeline import devices
from pipeline.reports import blocked_artifacts
from pipeline.run_context import RunContext, capture_run_context
from rf_detr.identity import RfdetrModelIdentity, export_dir, identity_for
from skellybench import blocks, read_json, validate_benchmark_report, validate_model_report
from skellybench.render import read_run_state

GPU_UUID = "GPU-23465ec5-1fad-462f-0ca0-f27b67213a4b"
NANO = identity_for("nano")


# --------------------------------------------------------------------------- fakes


def _local_probe(hostname: str = "Gerald") -> dict[str, Any]:
    return {
        "hostname": hostname,
        "os": {"name": "Windows", "version": "10", "distribution": "Windows-11", "arch": "AMD64"},
        "cpu": {"name": "Intel(R) Core(TM) i7-14700K", "physical_cores": 20, "logical_cores": 28},
        "memory_total_mb": 65244,
        "gpus": [{"uuid": GPU_UUID, "vendor": "nvidia", "pci_bus_id": "00000000:01:00.0",
                  "name": "NVIDIA GeForce RTX 3070", "driver": "610.88", "vram_mb": 8192}],
        "virtualization": {"is_wsl": False, "is_vm": False, "hypervisor": None},
        "python": {"implementation": "CPython", "version": "3.14.2", "build": "main"},
        "packages": {"rfdetr": "1.11.2", "onnxruntime-gpu": "1.31.0"},
        "package_sources": {},
        "git": {"commit": "b34e351", "dirty": False, "diff_sha256": None},
        "lock_file_sha256": "c" * 64,
        "command": "uv run python export_all.py --sizes nano",
        "cuda_device_order": None,
    }


def _capture(seconds: list[int]) -> Callable[..., RunContext]:
    """Each call is one second later, so consecutive runs get distinct run ids."""

    def capture(exports_root: Path) -> RunContext:
        from datetime import UTC, datetime, timedelta

        seconds[0] += 1
        return capture_run_context(
            exports_root,
            collect_local=lambda **_kwargs: _local_probe(),
            collect_docker=lambda: None,
            now=datetime(2026, 10, 20, 15, 0, 0, tzinfo=UTC) + timedelta(seconds=seconds[0]),
        )

    return capture


def _write_graph(path: Path, identity: RfdetrModelIdentity, batch: int, *, doc: str = "") -> None:
    queries, classes = identity.num_queries, identity.num_class_logits
    nodes = [
        helper.make_node("Constant", [], ["dets"],
                         value=numpy_helper.from_array(np.zeros((batch, queries, 4), dtype=np.float32))),
        helper.make_node("Constant", [], ["labels"],
                         value=numpy_helper.from_array(np.zeros((batch, queries, classes), dtype=np.float32))),
    ]
    resolution = identity.resolution
    graph = helper.make_graph(
        nodes,
        "probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, resolution, resolution])],
        [helper.make_tensor_value_info("dets", TensorProto.FLOAT, [batch, queries, 4]),
         helper.make_tensor_value_info("labels", TensorProto.FLOAT, [batch, queries, classes])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.doc_string = doc
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


def _records(image_ids: list[int], sizes: list[tuple[int, int]], *, shift: float) -> list[dict[str, Any]]:
    records = []
    for image_id in image_ids:
        records.append({"image_id": image_id, "category_id": 1, "bbox": [10.0 + shift, 10.0, 20.0, 20.0], "score": 0.9})
        records.append({"image_id": image_id, "category_id": 1, "bbox": [70.0, 70.0, 5.0, 5.0], "score": 0.1})
    return records


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A fake machine, dataset, checkpoint, exporter, model, and ONNX runtime."""
    images = tmp_path / "coco" / "images"
    images.mkdir(parents=True)
    names = []
    for index in range(1, 5):
        name = f"{index:012d}.jpg"
        Image.new("RGB", (100, 100), color=(index * 40, 64, 32)).save(images / name)
        names.append(name)
    annotation = tmp_path / "coco" / "instances.json"
    annotation.write_text(json.dumps({
        "images": [{"id": index, "file_name": name, "width": 100, "height": 100} for index, name in enumerate(names, 1)],
        "annotations": [{"id": index, "image_id": index, "category_id": 1, "bbox": [10, 10, 20, 20],
                         "area": 400, "iscrowd": 0} for index in range(1, 5)],
        "categories": [{"id": 1, "name": "person"}],
    }), encoding="utf-8")
    dataset = SimpleNamespace(images_dir=images, annotation_file=annotation)
    image_ids = {name: index for index, name in enumerate(names, 1)}
    monkeypatch.setattr(orchestrator_module, "_prepare_dataset",
                        lambda _args, accuracy: (dataset, image_ids if accuracy else None))
    monkeypatch.setattr(coco_dataset_module, "list_image_paths", lambda _dataset: sorted(images.iterdir()))

    checkpoint = tmp_path / "cache" / NANO.weights
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint-v1")
    monkeypatch.setattr(artifacts_module, "ensure_checkpoint", lambda _identity, _cache: checkpoint)
    artifacts_module._checkpoint_cache.clear()

    exports: list[str] = []

    def export_source_model(identity, _weights, *, output_dir, output_name, batch_size, **_kwargs):
        exports.append(output_name)
        path = Path(output_dir) / f"{output_name}.onnx"
        _write_graph(path, identity, batch_size, doc=f"raw-{len(exports)}")
        return path

    def export_fp16(fp32_path, out_path):
        model = onnx.load(str(fp32_path))
        model.doc_string += "-fp16"
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(out_path))
        return Path(out_path), {"output_consumers": 0, "input_consumers": 0, "cast_output_types": 0}

    monkeypatch.setattr(artifacts_module, "export_source_model", export_source_model)
    monkeypatch.setattr(artifacts_module, "export_fp16_with_record", export_fp16)

    settings = SimpleNamespace(fp16_shift=0.0, events=[])
    monkeypatch.setattr(python_inference_module, "load_source_model",
                        lambda identity, path, device: settings.events.append(("load", "source")) or "source-model")
    monkeypatch.setattr(accuracy_module, "raw_forward", lambda model, batch, device: model)
    monkeypatch.setattr(accuracy_module, "convert_python_outputs",
                        lambda raw, image_ids, original_sizes, **_kwargs: _records(image_ids, original_sizes, shift=0.0))

    def create_session(path, *, precision, **_kwargs):
        settings.events.append(("load", precision))
        return SimpleNamespace(session=precision, create_ms=1.0, first_inference_ms=None, providers=["CUDAExecutionProvider"],
                               provider_options={}, ep_name="CUDAExecutionProvider")

    monkeypatch.setattr(accuracy_module, "create_session", create_session)
    monkeypatch.setattr(accuracy_module, "run_raw", lambda session, batch: session)
    monkeypatch.setattr(
        onnx_decoder_module,
        "convert_rfdetr_coco",
        lambda raw, image_ids, original_sizes, **_kwargs: _records(
            image_ids, original_sizes, shift=settings.fp16_shift if raw == "fp16" else 0.0),
    )
    monkeypatch.setattr(accuracy_module, "_free_gpu", lambda: settings.events.append(("free", None)))

    def torch_execution(host, *, device_index=0):
        return devices.torch_execution(host, device_index=device_index, torch_module=SimpleNamespace(
            __version__="2.14.1", version=SimpleNamespace(cuda="13.0")), uuid_for=lambda _index: GPU_UUID,
            libraries={"cudnn64_9.dll": "9.24.0"})

    def ort_execution(host, provider_key, *, bundle=None, device_id=0, ort_module=None, libraries=None):
        return devices.ort_execution(host, provider_key, bundle=bundle, device_id=device_id,
                                     ort_module=SimpleNamespace(__version__="1.31.0", get_ep_devices=lambda: []),
                                     uuid_for=lambda _index: GPU_UUID, libraries={})

    monkeypatch.setattr(accuracy_module, "torch_execution", torch_execution)
    monkeypatch.setattr(accuracy_module, "ort_execution", ort_execution)
    monkeypatch.setattr(benchmark_module, "ort_execution", ort_execution)

    def resolve_provider(provider, **_kwargs):
        if provider == "cpu":
            return SimpleNamespace(available=True, reason="available", library_path=None, registration_name=None)
        return SimpleNamespace(available=False, reason="onnxruntime-ep-openvino is not installed")

    def benchmark_session(path, *, provider, **_kwargs):
        return SimpleNamespace(session=SimpleNamespace(run=lambda *_args: None), input_name="input", create_ms=2.0,
                               first_inference_ms=1.0, providers=["CPUExecutionProvider"], provider_options={},
                               ep_name="CPUExecutionProvider", binding_device="cpu")

    monkeypatch.setattr(benchmark_module, "resolve_provider", resolve_provider)
    monkeypatch.setattr(benchmark_module, "create_session", benchmark_session)

    root = tmp_path / "exports"
    seconds = [0]

    def run(*flags: str, expect: int = 0) -> tuple[int, RunContext | None]:
        args = parse_args([
            "--sizes", "nano", "--exports-root", str(root), "--build-root", str(tmp_path / "build"),
            "--cache-root", str(tmp_path / "cache"), "--benchmark-modes", "host", "--benchmark-passes", "1",
            "--benchmark-min-pass-seconds", "0", "--benchmark-images", "2", "--benchmark-warmup-passes", "0", *flags,
        ])
        matrix = build_matrix(args.size_keys, args.batch_sizes, args.precisions)
        code = execute(args, matrix, capture=_capture(seconds))
        assert code == expect
        return code

    return SimpleNamespace(root=root, family=export_dir(root), run=run, settings=settings, checkpoint=checkpoint,
                           exports=exports, seconds=seconds)


def _run_summaries(root: Path) -> list[Path]:
    return sorted((root / "runs").glob("*.html"))


# --------------------------------------------------------------------------- full flow


def test_full_run_writes_reports_per_ep_and_pairs_lineage(world: SimpleNamespace) -> None:
    world.run("--fp16", "--benchmark-providers", "cpu,openvino_gpu")
    family = world.family
    run_id = "20261020T150001Z-gerald"

    for subject in ("rfdetr-nano_source", "rfdetr-nano_b1_fp32", "rfdetr-nano_b1_fp16"):
        report = read_json(family / f"{subject}.model.json")
        validate_model_report(report)
        assert report["created_run_id"] == run_id
        assert (family / f"{subject}.model.html").is_file()

    fp16 = read_json(family / "rfdetr-nano_b1_fp16.model.json")
    assert fp16["creation"]["parent"]["report_id"] == "rfdetr-nano_b1_fp32"
    assert fp16["creation"]["steps"][0]["step"] == "fp16_convert"
    assert fp16["accuracy"]["comparison"]["status"] == "ok"
    fp32 = read_json(family / "rfdetr-nano_b1_fp32.model.json")
    assert [step["step"] for step in fp32["creation"]["steps"]] == ["download", "export", "publish_fp32"]
    assert fp32["creation"]["parent"]["report_id"] == "rfdetr-nano_source"
    assert fp32["creation"]["run"]["command"] == "uv run python export_all.py --sizes nano"
    assert fp32["accuracy"]["parent"]["snapshot"]["execution"]["label"] == "PyTorch CUDA (RTX 3070)"
    assert fp32["accuracy"]["self"]["snapshot"]["execution"]["label"] == "CUDA (RTX 3070)"

    names = {path.name for path in (family / "benchmarks" / "rfdetr-nano_b1_fp16").iterdir()}
    assert f"rfdetr-nano_b1_fp16.performance.cpu.{run_id}.json" in names
    assert f"rfdetr-nano_b1_fp16.performance.openvino-gpu.{run_id}.json" in names
    assert f"rfdetr-nano_b1_fp16.accuracy.cuda.{run_id}.predictions.json" in names
    unavailable = read_json(family / "benchmarks" / "rfdetr-nano_b1_fp16" / f"rfdetr-nano_b1_fp16.performance.openvino-gpu.{run_id}.json")
    validate_benchmark_report(unavailable)
    assert unavailable["status"] == "unavailable"
    assert (family / "benchmarks" / "rfdetr-nano_source" / f"rfdetr-nano_source.accuracy.torch-cuda.b1.{run_id}.json").is_file()

    sidecar = yaml.safe_load((family / "rfdetr.yaml").read_text(encoding="utf-8"))
    assert "rfdetr-nano_b1_fp16.onnx" in json.dumps(sidecar)

    (summary,) = _run_summaries(world.root)
    assert summary.stem == run_id
    assert read_run_state(summary)["status"] == "finished"
    assert "rfdetr-nano_b1_fp16" in summary.read_text(encoding="utf-8")
    assert not (world.root / "predictions").exists()


def test_accuracy_passes_run_one_after_another(world: SimpleNamespace) -> None:
    world.run("--fp16")
    events = world.settings.events
    assert events == [("load", "source"), ("free", None), ("load", "fp32"), ("free", None), ("load", "fp16"), ("free", None)]


def test_failed_comparison_blocks_sidecar_and_exits_nonzero(world: SimpleNamespace) -> None:
    world.settings.fp16_shift = 25.0
    world.run("--fp16", expect=1)
    fp16 = read_json(world.family / "rfdetr-nano_b1_fp16.model.json")
    assert fp16["accuracy"]["comparison"]["status"] == "fail"
    assert "rfdetr-nano_b1_fp16.onnx" in blocked_artifacts(world.family)
    sidecar = (world.family / "rfdetr.yaml").read_text(encoding="utf-8")
    assert "rfdetr-nano_b1_fp32.onnx" in sidecar and "rfdetr-nano_b1_fp16.onnx" not in sidecar
    html = _run_summaries(world.root)[0].read_text(encoding="utf-8")
    assert "Accuracy comparison failures" in html


def test_limit_and_skip_validation_write_no_model_reports(world: SimpleNamespace) -> None:
    world.run("--fp32", "--limit", "2")
    assert not list(world.family.glob("*.model.json"))
    assert list((world.family / "benchmarks" / "rfdetr-nano_b1_fp32").glob("*.accuracy.cuda.*.json"))
    warnings = read_run_state(_run_summaries(world.root)[0])["warnings"]
    assert any("--limit" in warning for warning in warnings)

    world.run("--fp32", "--skip-validation", "--force")
    warnings = read_run_state(_run_summaries(world.root)[-1])["warnings"]
    assert any("--skip-validation" in warning for warning in warnings)
    assert not list(world.family.glob("*.model.json"))


def test_reused_artifact_without_model_report_warns(world: SimpleNamespace) -> None:
    world.run("--fp32", "--skip-validation")
    world.run("--fp32")
    warnings = read_run_state(_run_summaries(world.root)[-1])["warnings"]
    assert any("re-export it with --force" in warning for warning in warnings)
    assert read_json(world.family / "rfdetr-nano_source.model.json") is not None


def test_force_on_fp32_reexports_and_supersedes_fp16_child(world: SimpleNamespace) -> None:
    world.run("--fp16")
    world.run("--fp32", "--force")
    superseded = world.family / "superseded" / "20261020T150001Z-gerald"
    assert (superseded / "rfdetr-nano_b1_fp32.model.json").is_file()
    assert (superseded / "rfdetr-nano_b1_fp16.model.json").is_file()
    current = read_json(world.family / "rfdetr-nano_b1_fp16.model.json")
    assert current["created_run_id"] == "20261020T150002Z-gerald"
    assert "superseded" in (superseded / "rfdetr-nano_b1_fp32.model.html").read_text(encoding="utf-8")


def test_fp16_is_converted_from_published_fp32_without_build_raw(world: SimpleNamespace, tmp_path: Path) -> None:
    world.run("--fp32", "--skip-validation")
    shutil.rmtree(tmp_path / "build")
    world.run("--fp16", "--skip-validation")
    assert len(world.exports) == 1
    assert (world.family / "rfdetr-nano_b1_fp16.onnx").is_file()


def test_reused_fp16_with_a_different_parent_stops_the_run(world: SimpleNamespace) -> None:
    world.run("--fp16")
    fp32 = world.family / "rfdetr-nano_b1_fp32.onnx"
    model = onnx.load(str(fp32))
    model.doc_string = "replaced by hand"
    onnx.save(model, str(fp32))
    with pytest.raises(LineageError, match="different fp32"):
        world.run("--fp16")
    assert read_run_state(_run_summaries(world.root)[-1])["status"] == "failed"


def test_changed_checkpoint_stops_then_force_supersedes_lineage(world: SimpleNamespace) -> None:
    world.run("--fp16")
    world.checkpoint.write_bytes(b"checkpoint-v2")
    artifacts_module._checkpoint_cache.clear()
    with pytest.raises(LineageError, match="checkpoint differs"):
        world.run("--fp32")
    world.run("--fp16", "--force")
    superseded = {path.name for path in (world.family / "superseded").rglob("*.model.json")}
    assert {"rfdetr-nano_source.model.json", "rfdetr-nano_b1_fp32.model.json", "rfdetr-nano_b1_fp16.model.json"} <= superseded
    source = read_json(world.family / "rfdetr-nano_source.model.json")
    assert source["creation"]["source"]["sha256"] == artifacts_module.sha256_file(world.checkpoint)


def test_render_reports_rebuilds_html_and_claims_no_run(world: SimpleNamespace, tmp_path: Path) -> None:
    world.run("--fp16", "--benchmark-providers", "cpu")
    for page in world.family.rglob("*.html"):
        page.unlink()
    code = main(["--render-reports", "--exports-root", str(world.root)])
    assert code == 0
    assert (world.family / "rfdetr-nano_b1_fp16.model.html").is_file()
    assert len(_run_summaries(world.root)) == 1
    assert not list(world.root.rglob("*.tmp"))


def test_dry_run_claims_no_run(tmp_path: Path) -> None:
    assert main(["--sizes", "nano", "--fp16", "--dry-run", "--exports-root", str(tmp_path / "e")]) == 0
    assert not (tmp_path / "e").exists()


def test_reports_hold_no_absolute_local_paths(world: SimpleNamespace) -> None:
    world.run("--fp16", "--benchmark-providers", "cpu")
    for path in world.family.rglob("*.json"):
        if path.name.endswith(".predictions.json"):
            continue
        text = path.read_text(encoding="utf-8")
        assert str(world.root) not in text and str(world.root).replace("\\", "/") not in text


def test_benchmark_only_writes_performance_reports_only(world: SimpleNamespace) -> None:
    world.run("--fp32", "--skip-validation")
    world.run("--fp32", "--benchmark-only", "--benchmark-providers", "cpu")
    assert not list(world.family.glob("*.model.json"))
    assert len(list((world.family / "benchmarks" / "rfdetr-nano_b1_fp32").glob("*.performance.cpu.*.json"))) == 1


# --------------------------------------------------------------------------- units


def test_expand_specs_adds_fp32_parent_and_force_cascade(tmp_path: Path) -> None:
    fp16_only = build_matrix(["nano"], [1], ["fp16"])
    assert [spec.precision for spec in expand_specs(fp16_only, exports_root=tmp_path, force=False)] == ["fp32", "fp16"]
    fp32_only = build_matrix(["nano"], [1], ["fp32"])
    assert [spec.precision for spec in expand_specs(fp32_only, exports_root=tmp_path, force=True)] == ["fp32"]
    _write_graph(NANO.artifact_path(tmp_path, 1, "fp16"), NANO, 1)
    assert [spec.precision for spec in expand_specs(fp32_only, exports_root=tmp_path, force=True)] == ["fp32", "fp16"]
    assert [spec.precision for spec in expand_specs(fp32_only, exports_root=tmp_path, force=False)] == ["fp32"]


def test_gpu_mapping_uses_uuid_not_index_order() -> None:
    host = blocks.build_host({**_local_probe(), "gpus": [
        {"uuid": "GPU-aaa", "vendor": "nvidia", "name": "NVIDIA GeForce RTX 3070", "driver": "1"},
        {"uuid": "GPU-bbb", "vendor": "nvidia", "name": "NVIDIA GeForce RTX 4090", "driver": "1"},
    ]}, None)
    # CUDA orders fastest first, so CUDA device 0 is the second nvidia-smi GPU.
    assert devices.mapped_gpu_uuid(host, 0, uuid_for=lambda _index: "GPU-bbb") == "GPU-bbb"
    with pytest.raises(devices.DeviceMappingError):
        devices.mapped_gpu_uuid(host, 0, uuid_for=lambda _index: "GPU-zzz")


def test_torch_uuid_gets_the_nvidia_smi_prefix() -> None:
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda _index: SimpleNamespace(uuid="abc-123")))
    assert devices.torch_gpu_uuid(0, torch_module=torch) == "GPU-abc-123"


def test_run_does_not_set_cuda_device_order(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    world.run("--fp32", "--skip-validation")
    import os

    assert "CUDA_DEVICE_ORDER" not in os.environ


def test_container_without_host_hostname_warns(tmp_path: Path) -> None:
    context = capture_run_context(
        tmp_path,
        collect_local=lambda **_kwargs: _local_probe("3f2a9c1b"),
        collect_docker=lambda: {"runtime": "docker", "host_hostname": None, "limits": {}},
    )
    assert context.run_id.endswith("-3f2a9c1b")
    assert any("SKELLYBENCH_HOST_HOSTNAME" in warning for warning in context.warnings)
    named = capture_run_context(
        tmp_path,
        collect_local=lambda **_kwargs: _local_probe("3f2a9c1b"),
        collect_docker=lambda: {"runtime": "docker", "host_hostname": "gerald", "limits": {}},
    )
    assert named.run_id.endswith("-gerald") and named.host["virtualization"]["is_container"] is True


def test_failure_after_claim_writes_failed_summary(world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args, **_kwargs):
        raise RuntimeError("export exploded")

    monkeypatch.setattr(orchestrator_module, "ensure_artifact", boom)
    with pytest.raises(RuntimeError, match="export exploded"):
        world.run("--fp32")
    state = read_run_state(_run_summaries(world.root)[0])
    assert state["status"] == "failed" and "export exploded" in state["error"]


def test_each_provider_lists_only_its_own_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, ...]] = []

    def fake(patterns):
        seen.append(tuple(patterns))
        return {"lib": "1"}

    monkeypatch.setattr(devices.local, "loaded_native_libraries", fake)
    assert devices.loaded_libraries("cpu") == {}
    assert devices.loaded_libraries("openvino_gpu") == {"lib": "1"}
    assert seen == [("openvino",)]

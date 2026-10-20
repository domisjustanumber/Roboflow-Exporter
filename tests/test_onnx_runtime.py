"""Hermetic tests for onnx_runtime contract, preprocessing, conversion, and throughput."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from onnx_runtime import (
    ProviderResolution,
    assert_fixed_batch,
    build_record,
    convert_rfdetr_coco,
    create_session,
    describe_model,
    graph_batch_size,
    graph_input_size,
    input_signature,
    match_output_roles,
    output_names,
    preprocess_batch,
    preprocess_to_nchw,
    provider_options,
    provider_spec,
    resolve_provider,
    run_passes,
    run_raw,
    unavailable_record,
)


def _graph() -> onnx.ModelProto:
    nodes = [
        helper.make_node(
            "Constant",
            [],
            ["dets"],
            value=numpy_helper.from_array(np.zeros((1, 4, 4), dtype=np.float32)),
        ),
        helper.make_node(
            "Constant",
            [],
            ["labels"],
            value=numpy_helper.from_array(np.zeros((1, 4, 6), dtype=np.float32)),
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "contract_probe",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 16, 16])],
        [
            helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, 4, 4]),
            helper.make_tensor_value_info("labels", TensorProto.FLOAT, [1, 4, 6]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model.metadata_props.add(key="rfdetr_input_contract", value="pre_normalized")
    onnx.checker.check_model(model)
    return model


def _write(tmp_path: Path, name: str = "model.onnx") -> Path:
    path = tmp_path / name
    onnx.save(_graph(), str(path))
    return path


class _FakeInput:
    name = "input"
    shape = [1, 3, 16, 16]


class _FakeOutput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    def __init__(self, providers: list[str] | None = None) -> None:
        self._providers = providers or ["CPUExecutionProvider"]

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput()]

    def get_outputs(self) -> list[_FakeOutput]:
        return [_FakeOutput("dets"), _FakeOutput("labels")]

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def run(self, _outputs: object, _feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [np.zeros((1, 4, 4), dtype=np.float32), np.zeros((1, 4, 6), dtype=np.float32)]


class _FakeOrt:
    class GraphOptimizationLevel:
        ORT_DISABLE_ALL = 0
        ORT_ENABLE_ALL = 1

    class SessionOptions:
        pass

    def __init__(self, providers: list[str] | None = None) -> None:
        self._providers = providers

    def get_available_providers(self) -> list[str]:
        return ["CPUExecutionProvider", "CUDAExecutionProvider"]

    def get_ep_devices(self) -> list[object]:
        return []

    def InferenceSession(self, *_args: object, providers: object = None, **_kwargs: object) -> _FakeSession:
        if providers is None:
            return _FakeSession(self._providers)
        if isinstance(providers, list) and providers and isinstance(providers[0], tuple):
            return _FakeSession(self._providers or ["CPUExecutionProvider"])
        return _FakeSession([str(providers[0])] if isinstance(providers, list) else ["CPUExecutionProvider"])


# --------------------------------------------------------------------------- contract


def test_contract_reads_static_shape_and_metadata(tmp_path: Path) -> None:
    path = _write(tmp_path)
    assert graph_batch_size(path) == 1
    assert graph_input_size(path) == (16, 16)
    assert output_names(path) == ["dets", "labels"]
    signature = input_signature(path)
    assert signature["batch_size"] == 1
    assert signature["dtype"] == "float32"
    assert signature["layout"] == "NCHW"
    assert signature["metadata"]["rfdetr_input_contract"] == "pre_normalized"
    description = describe_model(path)
    assert description["batch_size"] == 1
    assert [entry["name"] for entry in description["outputs"]] == ["dets", "labels"]


def test_contract_rejects_wrong_static_batch(tmp_path: Path) -> None:
    path = _write(tmp_path)
    assert_fixed_batch(path, 1)
    with pytest.raises(RuntimeError, match="not a static batch-2 graph"):
        assert_fixed_batch(path, 2)


def test_match_output_roles() -> None:
    assert match_output_roles(["dets", "labels"], ("dets", "labels")) == {
        "dets": "dets",
        "labels": "labels",
    }
    with pytest.raises(ValueError, match="exactly one"):
        match_output_roles(["dets", "dets_extra"], ("dets",))


# --------------------------------------------------------------------------- preprocessing


def test_preprocess_produces_normalized_nchw() -> None:
    image = Image.new("RGB", (64, 96), color=(128, 64, 32))
    batch = preprocess_to_nchw(image, 32, 32)
    assert batch.shape == (1, 3, 32, 32)
    assert batch.dtype == np.float32
    np.testing.assert_allclose(
        [float(batch[0, channel].mean()) for channel in range(3)],
        [
            (128 / 255.0 - 0.485) / 0.229,
            (64 / 255.0 - 0.456) / 0.224,
            (32 / 255.0 - 0.406) / 0.225,
        ],
        rtol=2e-3,
        atol=2e-3,
    )


def test_preprocess_batch_stacks() -> None:
    images = [Image.new("RGB", (24, 24), color=(index, 0, 0)) for index in range(3)]
    batch = preprocess_batch(images, 16, 16)
    assert batch.shape == (3, 3, 16, 16)
    assert batch.dtype == np.float32


# --------------------------------------------------------------------------- converter


def _raw_outputs(
    *,
    boxes: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if boxes is None:
        boxes = np.array([[[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]]], dtype=np.float32)
    if labels is None:
        labels = np.array([[[0.0, 9.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float32)
    return boxes, labels


def test_convert_matches_names_and_scales_boxes() -> None:
    boxes, labels = _raw_outputs()
    records = convert_rfdetr_coco(
        {"dets": boxes, "labels": labels},
        image_ids=[7],
        original_sizes=[(100, 100)],
        threshold=0.5,
    )
    assert len(records) == 1
    record = records[0]
    assert record["image_id"] == 7
    assert record["category_id"] == 1
    assert record["bbox"] == [0.0, 0.0, 100.0, 100.0]
    assert record["score"] == pytest.approx(float(1.0 / (1.0 + np.exp(-9.0))))


def test_convert_accepts_positional_outputs_with_shape_fallback() -> None:
    boxes, labels = _raw_outputs()
    records = convert_rfdetr_coco(
        [boxes, labels],
        output_names=["a", "b"],
        image_ids=[7],
        original_sizes=(100, 100),
        threshold=0.5,
    )
    assert len(records) == 1
    assert records[0]["category_id"] == 1


def test_convert_excludes_background_slot() -> None:
    boxes, labels = _raw_outputs()
    labels = np.array([[[9.0, 0.0, 0.0], [0.0, 0.0, 9.0]]], dtype=np.float32)
    records = convert_rfdetr_coco(
        {"dets": boxes, "labels": labels},
        image_ids=[7],
        original_sizes=[(100, 100)],
        threshold=0.5,
        background_class_id=0,
    )
    assert len(records) == 1
    assert records[0]["category_id"] == 2


def test_convert_rejects_batch_mismatch() -> None:
    boxes, labels = _raw_outputs()
    with pytest.raises(ValueError, match="image ids"):
        convert_rfdetr_coco(
            {"dets": boxes, "labels": labels},
            image_ids=[1, 2],
            original_sizes=[(100, 100)],
        )


# --------------------------------------------------------------------------- inference / sessions


def test_run_raw_returns_named_outputs() -> None:
    outputs = run_raw(_FakeSession(), np.zeros((1, 3, 16, 16), dtype=np.float32))
    assert set(outputs) == {"dets", "labels"}
    assert outputs["dets"].shape == (1, 4, 4)


def test_provider_spec_and_options() -> None:
    assert provider_spec("cpu").ep_name == "CPUExecutionProvider"
    with pytest.raises(ValueError, match="unknown provider"):
        provider_spec("not-a-provider")
    assert provider_options("cpu") == {}
    assert provider_options("cuda")["cudnn_conv_algo_search"] == "HEURISTIC"


def test_cuda_provider_is_built_in_and_needs_no_plugin() -> None:
    spec = provider_spec("cuda")
    assert spec.plugin_env is None
    assert spec.plugin_package is None
    assert spec.plugin_module is None

    fake = _FakeOrt(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    resolution = resolve_provider("cuda", ort_module=fake)
    assert resolution.available
    assert resolution.library_path is None
    assert resolution.registration_name is None


def test_create_session_cpu_with_fake_runtime(tmp_path: Path) -> None:
    fake = _FakeOrt()
    resolution = resolve_provider("cpu", ort_module=fake)
    assert resolution.available
    bundle = create_session(
        _write(tmp_path),
        provider="cpu",
        resolution=resolution,
        ort_module=fake,
        run_first_inference=False,
    )
    assert bundle.providers == ["CPUExecutionProvider"]
    assert bundle.input_name == "input"
    assert bundle.first_inference_ms is None


def test_create_cuda_session_uses_string_device_id(tmp_path: Path) -> None:
    fake = _FakeOrt(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    resolution = ProviderResolution(True, "available", None, None, "CUDAExecutionProvider")
    bundle = create_session(
        _write(tmp_path),
        provider="cuda",
        device_id=2,
        resolution=resolution,
        ort_module=fake,
        run_first_inference=False,
    )
    assert bundle.providers[0] == "CUDAExecutionProvider"
    assert bundle.provider_options["device_id"] == "2"


def test_create_session_strict_rejects_provider_fallback(tmp_path: Path) -> None:
    fake = _FakeOrt()
    resolution = ProviderResolution(True, "available", None, None, "CUDAExecutionProvider")
    with pytest.raises(RuntimeError, match="fell back"):
        create_session(
            _write(tmp_path),
            provider="cuda",
            resolution=resolution,
            ort_module=fake,
            run_first_inference=False,
            strict=True,
        )


# --------------------------------------------------------------------------- throughput


def test_run_passes_is_adaptive_and_reports_images_per_second() -> None:
    ticks = iter([index * 0.001 for index in range(100)])
    timing = run_passes(
        lambda _index: None,
        batch_count=2,
        batch_rows=4,
        protocol={
            "warmup_passes": 0,
            "passes": 2,
            "min_pass_seconds": 0.0,
            "max_pass_seconds": 100.0,
        },
        clock=lambda: next(ticks),
    )
    assert timing["images_per_second"] > 0
    assert timing["ms_per_image"] is not None
    assert len(timing["pass_throughputs"]) == 2
    assert timing["iterations"] == 4


def test_build_record_and_unavailable_record() -> None:
    timing = {
        "images_per_second": 100.0,
        "ms_per_image": 10.0,
        "batch_ms_p50": 10.0,
        "batch_ms_p95": 11.0,
        "cv": 0.01,
    }
    record = build_record(
        timing,
        provider="cuda",
        provider_label="CUDA",
        ep_name="CUDAExecutionProvider",
        mode="host",
        scenario="throughput_adaptive",
        timing_scope="session",
        hardware_id="hw",
        environment_id="env",
        artifact_sha256="a" * 64,
        protocol_id="proto",
        comparison_key="sha256:" + "b" * 64,
    )
    assert record["record_id"] == "cuda/host/hw"
    assert record["timing"]["images_per_second"] == 100.0
    assert record["comparison_key"].startswith("sha256:")
    assert unavailable_record(provider="cuda", reason="missing") == {
        "provider": "cuda",
        "mode": None,
        "reason": "missing",
    }


# --------------------------------------------------------------------------- boundaries


def test_onnx_packages_do_not_import_rfdetr_or_skellybench() -> None:
    banned = {"rf_detr", "skellybench"}
    for root in (Path("onnx_runtime"), Path("onnx_convert")):
        for source_file in root.glob("*.py"):
            tree = ast.parse(source_file.read_text(encoding="utf-8"))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            assert not (imported & banned), f"{source_file}: forbidden imports {sorted(imported & banned)}"


def test_onnxruntime_is_not_imported_at_module_scope() -> None:
    tree = ast.parse(Path("onnx_runtime/providers.py").read_text(encoding="utf-8"))
    top_level: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
    assert "onnxruntime" not in top_level

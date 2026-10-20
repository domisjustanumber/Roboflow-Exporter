"""Hermetic tests for the RF-DETR adapter package."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from skellybench import validate_model_report
from rf_detr import (
    INTERNAL_BENCHMARK_DEVICE,
    INTERNAL_BENCHMARK_PROVIDER,
    INTERNAL_BENCHMARK_TOOL,
    RawInferenceError,
    accuracy_device,
    build_onnx_model_report,
    build_source_model_report,
    checkpoint_provenance,
    convert_python_outputs,
    export_raw_model,
    identity_for,
    internal_benchmark_device,
    is_cuda_required,
    model_report_identity,
    onnx_model_id,
    preprocess_to_nchw,
    publish_fp32,
    raw_forward,
    source_model_id,
)
from rf_detr.preprocess import preprocess_to_nchw as python_preprocess_to_nchw
from onnx_runtime.preprocess import preprocess_to_nchw as onnx_preprocess_to_nchw

SHA = "a" * 64


def _environment() -> dict[str, object]:
    return {
        "hardware": {
            "id": "sha256:" + "1" * 64,
            "hardware_id": "sha256:" + "2" * 64,
            "os": {"family": "test", "name": "test", "version": "test", "arch": "test"},
            "cpu": {"model": "test", "arch": "test"},
            "gpus": [],
        },
        "libraries": {
            "python": {"implementation": "CPython", "version": "3.14.0"},
            "packages": {},
        },
    }


def test_identity_and_checkpoint_provenance() -> None:
    nano = identity_for("nano")
    assert nano.resolution == 384
    assert nano.model_id == "rfdetr-nano"
    assert nano.artifact_filename(1, "fp32") == "rfdetr-nano_b1_fp32.onnx"
    provenance = checkpoint_provenance(nano)
    assert provenance["kind"] == "checkpoint"
    assert provenance["url"].startswith("https://")
    assert len(provenance["md5"]) == 32
    assert "path" not in provenance
    assert onnx_model_id(nano, 1, "fp16") == "rfdetr-nano_b1_fp16"
    assert source_model_id(nano, 1) == "rfdetr-nano_b1_source"


def test_identity_rejects_unknown_size() -> None:
    with pytest.raises(KeyError, match="unknown RF-DETR size"):
        identity_for("huge")


def test_internal_benchmark_contract_is_cuda_zero() -> None:
    internal = internal_benchmark_device()
    assert internal["tool"] == INTERNAL_BENCHMARK_TOOL
    assert internal["device"] == INTERNAL_BENCHMARK_DEVICE == "cuda:0"
    assert internal["provider"] == INTERNAL_BENCHMARK_PROVIDER == "CUDAExecutionProvider"
    device = accuracy_device()
    assert device["type"] == "cuda"
    assert device["index"] == 0
    assert device["torch_device"] == "cuda:0"
    assert device["ort_provider"] == "CUDAExecutionProvider"
    assert device["matches_internal"] is True
    assert is_cuda_required()


def test_benchmark_contract_fails_closed_for_unknown_rfdetr_version(monkeypatch: pytest.MonkeyPatch) -> None:
    import rf_detr.benchmark_contract as contract

    monkeypatch.setattr(contract, "source_library_version", lambda: "1.12.0")
    with pytest.raises(RuntimeError, match="pinned to rfdetr"):
        contract.internal_benchmark_device()


def test_export_raw_model_calls_model_export_and_returns_path(tmp_path: Path) -> None:
    class FakeModel:
        def __init__(self) -> None:
            self.kwargs: dict[str, object] = {}

        def export(self, **kwargs: object) -> str:
            self.kwargs = kwargs
            path = Path(str(kwargs["output_dir"])) / f"{kwargs['output_name']}.onnx"
            path.write_bytes(b"raw-onnx")
            return str(path)

    model = FakeModel()
    written = export_raw_model(
        model,
        output_dir=tmp_path,
        output_name="rfdetr-nano_b1_fp32",
        target_hw=(384, 384),
        batch_size=1,
        notes={"device": "cpu"},
    )
    assert written.is_file()
    assert model.kwargs["batch_size"] == 1
    assert model.kwargs["dynamic_batch"] is False
    assert model.kwargs["shape"] == (384, 384)


def test_export_raw_model_rejects_dotted_output_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not contain dots"):
        export_raw_model(
            object(),
            output_dir=tmp_path,
            output_name="bad.name",
            target_hw=(384, 384),
            batch_size=1,
        )


def test_publish_fp32_is_byte_identical(tmp_path: Path) -> None:
    source = tmp_path / "raw.onnx"
    source.write_bytes(b"fp32-bytes")
    published = publish_fp32(source, tmp_path / "exports" / "published.onnx")
    assert published.read_bytes() == source.read_bytes()


def test_preprocess_matches_onnx_runtime_copy() -> None:
    image = Image.new("RGB", (64, 96), color=(128, 64, 32))
    left = python_preprocess_to_nchw(image, 32, 32)
    right = onnx_preprocess_to_nchw(image, 32, 32)
    np.testing.assert_allclose(left, right, rtol=0.0, atol=0.0)


def test_preprocess_normalizes_imagenet_channels() -> None:
    image = Image.new("RGB", (32, 32), color=(128, 64, 32))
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


def _fake_raw_model(*, dets_shape=(1, 2, 4), labels_shape=(1, 2, 6)):
    class Inner:
        def __call__(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.zeros(dets_shape, dtype=torch.float32),
                torch.zeros(labels_shape, dtype=torch.float32),
            )

    class Wrapper:
        model = Inner()

    class RFDETR:
        model = Wrapper()

    return RFDETR()


def test_raw_forward_returns_dets_and_labels() -> None:
    outputs = raw_forward(
        _fake_raw_model(),
        np.zeros((1, 3, 8, 8), dtype=np.float32),
        device="cpu",
    )
    assert set(outputs) == {"dets", "labels"}
    assert outputs["dets"].shape == (1, 2, 4)
    assert outputs["labels"].shape == (1, 2, 6)


def test_raw_forward_accepts_rfdetr_mapping_names() -> None:
    class Inner:
        def __call__(self, _tensor: torch.Tensor) -> dict[str, object]:
            return {
                "pred_boxes": torch.zeros((1, 2, 4), dtype=torch.float32),
                "pred_logits": torch.zeros((1, 2, 6), dtype=torch.float32),
                "aux_outputs": [],
            }

    class Wrapper:
        model = Inner()

    class RFDETR:
        model = Wrapper()

    outputs = raw_forward(
        RFDETR(),
        np.zeros((1, 3, 8, 8), dtype=np.float32),
        device="cpu",
    )
    assert set(outputs) == {"dets", "labels"}
    assert outputs["dets"].shape == (1, 2, 4)
    assert outputs["labels"].shape == (1, 2, 6)


def test_raw_forward_rejects_predict_only_model() -> None:
    class PredictOnly:
        def predict(self) -> None:
            raise AssertionError("predict() must not be called")

    with pytest.raises(RawInferenceError, match="raw forward"):
        raw_forward(PredictOnly(), np.zeros((1, 3, 8, 8), dtype=np.float32))


def test_raw_forward_rejects_bad_output_shape() -> None:
    with pytest.raises(RawInferenceError, match="dets must have shape"):
        raw_forward(
            _fake_raw_model(dets_shape=(1, 2, 3)),
            np.zeros((1, 3, 8, 8), dtype=np.float32),
        )


def _convert_outputs(*, background: int | None = None) -> list[dict[str, object]]:
    boxes = np.array([[[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]]], dtype=np.float32)
    labels = np.array([[[0.0, 9.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float32)
    return convert_python_outputs(
        {"dets": boxes, "labels": labels},
        image_ids=[7],
        original_sizes=[(100, 100)],
        threshold=0.5,
        background_class_id=background,
    )


def test_python_converter_scales_boxes() -> None:
    records = _convert_outputs()
    assert len(records) == 1
    assert records[0]["image_id"] == 7
    assert records[0]["category_id"] == 1
    assert records[0]["bbox"] == [0.0, 0.0, 100.0, 100.0]
    assert 0.99 < float(records[0]["score"]) < 1.0


def test_python_converter_accepts_positional_outputs() -> None:
    boxes = np.array([[[0.5, 0.5, 1.0, 1.0]]], dtype=np.float32)
    labels = np.array([[[0.0, 9.0, 0.0]]], dtype=np.float32)
    records = convert_python_outputs(
        [boxes, labels],
        image_ids=[7],
        original_sizes=(100, 100),
        threshold=0.5,
    )
    assert len(records) == 1


def test_python_converter_excludes_background() -> None:
    boxes = np.array([[[0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]]], dtype=np.float32)
    labels = np.array([[[9.0, 0.0, 0.0], [0.0, 0.0, 9.0]]], dtype=np.float32)
    records = convert_python_outputs(
        {"dets": boxes, "labels": labels},
        image_ids=[7],
        original_sizes=[(100, 100)],
        threshold=0.5,
        background_class_id=0,
    )
    assert records[0]["category_id"] == 2


def test_build_onnx_model_report_uses_upstream_provenance(tmp_path: Path) -> None:
    artifact = tmp_path / "rfdetr-nano_b1_fp32.onnx"
    artifact.write_bytes(b"onnx")
    report = build_onnx_model_report(
        identity_for("nano"),
        batch_size=1,
        precision="fp32",
        artifact_path=artifact,
        environment=_environment(),
        generated_at="2026-10-19T12:00:00+00:00",
    )
    validate_model_report(report)
    assert report["report_id"] == "rfdetr-nano_b1_fp32"
    assert report["provenance"]["source"]["url"].startswith("https://")
    assert report["provenance"]["source"]["md5"]
    assert "path" not in report["provenance"]["source"]
    assert report["model"]["runtime"] == "onnx"
    assert report["model"]["artifact"]["sha256"]


def test_build_source_model_report_has_no_local_checkpoint_path(tmp_path: Path) -> None:
    report = build_source_model_report(
        identity_for("nano"),
        batch_size=1,
        environment=_environment(),
        generated_at="2026-10-19T12:00:00+00:00",
    )
    validate_model_report(report)
    assert report["report_id"] == "rfdetr-nano_b1_source"
    assert report["model"]["runtime"] == "rfdetr"
    assert "path" not in report["provenance"]["source"]


def test_model_report_identity() -> None:
    identity = model_report_identity(
        identity_for("nano"),
        batch_size=1,
        precision="fp16",
        artifact_sha256=SHA,
        source_fp32_sha256="b" * 64,
    )
    assert identity.report_id == "rfdetr-nano_b1_fp16"
    assert identity.runtime == "onnx"
    assert identity.artifact_sha256 == SHA


def test_agents_md_requires_decoder_lockstep() -> None:
    text = Path("AGENTS.md").read_text(encoding="utf-8")
    assert "onnx_runtime/convert_rf_detr_coco.py" in text
    assert "rf_detr/coco_format.py" in text
    assert "same change" in text


def test_rf_detr_does_not_import_onnx_runtime_or_onnxruntime() -> None:
    banned = {"onnx_runtime", "onnxruntime"}
    for source_file in Path("rf_detr").glob("*.py"):
        tree = ast.parse(source_file.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not (imported & banned), f"{source_file}: forbidden imports {sorted(imported & banned)}"

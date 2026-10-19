"""Hermetic tests for RF-DETR identity, artifact discovery, graph inspection and the sidecar."""

from __future__ import annotations

import sys
import types
from datetime import UTC, datetime
from pathlib import Path

import onnx
import pytest
import yaml
from onnx import TensorProto, helper

from rfdetr_sidecar import (
    DETECTION_OUTPUTS,
    PRECISIONS,
    RGB_MEAN,
    RGB_STD,
    RFDETR_BY_SIZE,
    RFDETR_MODELS,
    SCHEMA_VERSION,
    SIDECAR_FILENAME,
    SIZE_ORDER,
    build_family_sidecar,
    ensure_weights,
    export_dir,
    find_family_artifacts,
    identity_for,
    inspect_onnx_graph,
    parse_artifact_name,
    write_family_sidecar,
)

STAMP = datetime(2026, 10, 17, 12, 0, 0, tzinfo=UTC)


def _value_info(name: str, dtype: int, dims: list[int | str]) -> onnx.ValueInfoProto:
    """Build a value info with mixed concrete and symbolic dimensions."""
    value_info = helper.make_tensor_value_info(name, dtype, None)
    shape = value_info.type.tensor_type.shape
    for dim in dims:
        entry = shape.dim.add()
        if isinstance(dim, str):
            entry.dim_param = dim
        else:
            entry.dim_value = dim
    return value_info


def _model(
    *,
    batch: int | str = 1,
    outputs: tuple[str, ...] = DETECTION_OUTPUTS,
    input_dtype: int = TensorProto.FLOAT,
    output_dtype: int = TensorProto.FLOAT,
    rank: int = 4,
    extra_input: bool = False,
) -> onnx.ModelProto:
    input_shape: list[int | str] = [batch] + ([3, 32, 32] if rank == 4 else [32] * (rank - 1))
    nodes = [helper.make_node("Identity", ["input"], [outputs[0]])]
    for name in outputs[1:]:
        nodes.append(helper.make_node("Identity", ["input"], [name]))

    inputs = [_value_info("input", input_dtype, input_shape)]
    if extra_input:
        inputs.append(_value_info("other", TensorProto.FLOAT, [1]))
        nodes.append(helper.make_node("Identity", ["other"], ["other_out"]))

    model = helper.make_model(
        helper.make_graph(
            nodes,
            "synthetic",
            inputs,
            [_value_info(name, output_dtype, input_shape) for name in outputs],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 10
    return model


def _write(path: Path, model: onnx.ModelProto) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


# --------------------------------------------------------------------------- identity


def test_registry_covers_every_size_in_order() -> None:
    assert tuple(identity.size_key for identity in RFDETR_MODELS) == SIZE_ORDER
    assert set(RFDETR_BY_SIZE) == set(SIZE_ORDER)


@pytest.mark.parametrize("size_key", SIZE_ORDER)
def test_identity_ids_and_filenames(size_key: str) -> None:
    identity = identity_for(size_key)
    assert identity.family_model_id == "rfdetr"
    assert identity.model_id == f"rfdetr-{size_key}"
    assert identity.artifact_filename(2, "fp16") == f"rfdetr-{size_key}_b2_fp16.onnx"
    assert identity.artifact_stem(3, "fp16") == f"rfdetr-{size_key}_b3_fp16"


@pytest.mark.parametrize(
    ("size_key", "resolution"),
    [("nano", 384), ("small", 512), ("medium", 576), ("large", 704)],
)
def test_resolutions_match_the_pretrained_checkpoints(size_key: str, resolution: int) -> None:
    assert identity_for(size_key).resolution == resolution
    assert identity_for(size_key).target_hw == (resolution, resolution)


def test_identity_records_the_decode_policy() -> None:
    for identity in RFDETR_MODELS:
        assert identity.decode_background is None, "PostProcess parity requires background_class_id=None"
        assert identity.num_classes == 80
        assert identity.num_class_logits == 91
        assert identity.confidence_threshold_default == 0.5


def test_unknown_size_raises() -> None:
    with pytest.raises(KeyError, match="unknown RF-DETR size"):
        identity_for("gigantic")


# --------------------------------------------------------------------------- paths


def test_export_dir_uses_the_role_branches_and_never_hardcodes_exports(tmp_path: Path) -> None:
    directory = export_dir(tmp_path / "anything")
    assert directory == tmp_path / "anything" / "detectors" / "object_detectors" / "rfdetr"


def test_artifact_path_lives_in_the_family_dir(tmp_path: Path) -> None:
    identity = identity_for("nano")
    path = identity.artifact_path(tmp_path, 2, "fp32")
    assert path.parent == export_dir(tmp_path)
    assert path.name == "rfdetr-nano_b2_fp32.onnx"


# --------------------------------------------------------------------------- artifact names


@pytest.mark.parametrize("precision", PRECISIONS)
def test_parse_artifact_name_accepts_every_precision(precision: str) -> None:
    assert parse_artifact_name(f"rfdetr-large_b3_{precision}.onnx") == ("large", 3, precision)


@pytest.mark.parametrize(
    "name",
    [
        "rfdetr-nano_b1_fp32.onnx.report.json",
        "rfdetr-nano_b1_fp32.onnx.report.html",
        "rfdetr-nano_b1_fp32.onnx.tmp",
        "rfdetr-nano_b1_bf16.onnx",
        "rfdetr-nano_b0_fp32.onnx",
        "rfdetr-huge_b1_fp32.onnx",
        "rfdetr-nano.onnx",
        "other-nano_b1_fp32.onnx",
    ],
)
def test_parse_artifact_name_rejects_non_artifacts(name: str) -> None:
    assert parse_artifact_name(name) is None


def test_find_family_artifacts_builds_the_nested_mapping(tmp_path: Path) -> None:
    directory = export_dir(tmp_path)
    for name in (
        "rfdetr-nano_b1_fp32.onnx",
        "rfdetr-nano_b1_fp16.onnx",
        "rfdetr-nano_b2_fp32.onnx",
        "rfdetr-nano_b2_fp32.onnx.report.json",
        "rfdetr.yaml",
        "unrelated.txt",
    ):
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text("x")

    found = find_family_artifacts(tmp_path)
    assert set(found) == {"nano"}
    assert set(found["nano"]) == {1, 2}
    assert set(found["nano"][1]) == {"fp32", "fp16"}
    assert found["nano"][2]["fp32"].name == "rfdetr-nano_b2_fp32.onnx"


def test_find_family_artifacts_returns_empty_for_missing_dir(tmp_path: Path) -> None:
    assert find_family_artifacts(tmp_path / "nope") == {}


# --------------------------------------------------------------------------- graph inspection


def test_inspect_onnx_graph_summarises_boundaries(tmp_path: Path) -> None:
    path = _write(tmp_path / "ok.onnx", _model(batch=2))
    summary = inspect_onnx_graph(path)

    assert summary.batch_size == 2
    assert summary.input.name == "input"
    assert summary.input.dtype == "float32"
    assert summary.input.shape == (2, 3, 32, 32)
    assert tuple(tensor.name for tensor in summary.outputs) == DETECTION_OUTPUTS
    assert summary.output("labels").dtype == "float32"
    assert summary.file_size_bytes > 0


def test_inspect_onnx_graph_rejects_wrong_output_names(tmp_path: Path) -> None:
    path = _write(tmp_path / "seg.onnx", _model(outputs=("dets", "labels", "masks")))
    with pytest.raises(ValueError, match="outputs are"):
        inspect_onnx_graph(path)


def test_inspect_onnx_graph_rejects_symbolic_batch(tmp_path: Path) -> None:
    path = _write(tmp_path / "dyn.onnx", _model(batch="N"))
    with pytest.raises(ValueError, match="not a positive integer"):
        inspect_onnx_graph(path)


def test_inspect_onnx_graph_rejects_non_float32_output(tmp_path: Path) -> None:
    path = _write(tmp_path / "half.onnx", _model(output_dtype=TensorProto.FLOAT16))
    with pytest.raises(ValueError, match="expected float32"):
        inspect_onnx_graph(path)


def test_inspect_onnx_graph_rejects_rank_mismatch(tmp_path: Path) -> None:
    path = _write(tmp_path / "rank.onnx", _model(rank=3))
    with pytest.raises(ValueError, match="expected 4"):
        inspect_onnx_graph(path)


def test_inspect_onnx_graph_rejects_multiple_inputs(tmp_path: Path) -> None:
    path = _write(tmp_path / "multi.onnx", _model(extra_input=True))
    with pytest.raises(ValueError, match="exactly 1 graph input"):
        inspect_onnx_graph(path)


# --------------------------------------------------------------------------- sidecar payload


def test_sidecar_describes_shapes_per_batch_artifact(tmp_path: Path) -> None:
    directory = export_dir(tmp_path)
    for batch in (1, 2):
        for precision in ("fp32", "fp16"):
            _write(directory / f"rfdetr-nano_b{batch}_{precision}.onnx", _model(batch=batch))

    payload = build_family_sidecar(tmp_path, generated_at=STAMP, exporter_version="0.1.0")
    nano = payload["sizes"]["nano"]
    artifacts = nano["onnx"]["batch_artifacts"]

    assert list(artifacts) == ["1", "2"], "batch keys are strings and sorted numerically"
    assert artifacts["2"]["input"]["shape"] == [2, 3, 32, 32]
    assert artifacts["1"]["outputs"]["dets"]["shape"] == [1, 3, 32, 32]
    assert artifacts["2"]["precision_artifacts"]["fp16"]["filename"] == "rfdetr-nano_b2_fp16.onnx"
    assert "input" not in nano, "shapes must not be hoisted to the size level"


def test_sidecar_publishes_the_class_layout(tmp_path: Path) -> None:
    _write(export_dir(tmp_path) / "rfdetr-nano_b1_fp32.onnx", _model(batch=1))
    payload = build_family_sidecar(tmp_path, generated_at=STAMP)

    labels = payload["outputs"]["labels"]
    assert labels["num_classes"] == 80
    assert labels["logit_slots"] == 91
    assert labels["class_id_space"] == "coco_category_id"
    assert labels["class_id_range"] == [1, 90]
    assert labels["slot_0"] == "unused"
    assert payload["decode"]["background"] == "none"
    assert payload["decode"]["confidence_threshold_default"] == 0.5
    assert payload["batching"] == {"batch_axis": 0, "static": True}
    assert payload["input"]["normalization"]["location"] == "in_graph"
    assert payload["input"]["input_range"] == [0, 255]
    assert payload["input"]["resize"]["antialias"] is False


def test_sidecar_normalization_matches_the_preprocess_module() -> None:
    from rfdetr_onnx_preprocess import IMAGENET_MEAN, IMAGENET_STD

    assert tuple(round(float(v), 6) for v in IMAGENET_MEAN.flatten()) == RGB_MEAN
    assert tuple(round(float(v), 6) for v in IMAGENET_STD.flatten()) == RGB_STD


def test_sidecar_uses_the_shared_schema_version(tmp_path: Path) -> None:
    _write(export_dir(tmp_path) / "rfdetr-nano_b1_fp32.onnx", _model(batch=1))
    payload = build_family_sidecar(tmp_path, generated_at=STAMP)
    assert payload["schema_version"] == SCHEMA_VERSION == "v2024.09.1019"


def test_sidecar_describes_every_size_on_disk(tmp_path: Path) -> None:
    directory = export_dir(tmp_path)
    _write(directory / "rfdetr-nano_b1_fp32.onnx", _model(batch=1))
    _write(directory / "rfdetr-large_b1_fp32.onnx", _model(batch=1))

    payload = build_family_sidecar(tmp_path, generated_at=STAMP)
    assert list(payload["sizes"]) == ["nano", "large"]


def test_sidecar_without_artifacts_warns(tmp_path: Path) -> None:
    payload = build_family_sidecar(tmp_path, generated_at=STAMP)
    assert payload["sizes"] == {}
    assert payload["warning"] == "no rfdetr artifacts found"


def test_write_family_sidecar_roundtrips_into_the_family_dir(tmp_path: Path) -> None:
    _write(export_dir(tmp_path) / "rfdetr-nano_b1_fp32.onnx", _model(batch=1))

    path = write_family_sidecar(tmp_path, generated_at=STAMP, exporter_version="0.1.0")
    assert path == export_dir(tmp_path) / SIDECAR_FILENAME

    with open(path, encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    assert loaded["schema_version"] == SCHEMA_VERSION
    assert loaded["exporter_version"] == "0.1.0"
    assert loaded["generated_at"] == STAMP.isoformat()
    assert loaded["sizes"]["nano"]["onnx"]["batch_artifacts"]["1"]["input"]["shape"] == [1, 3, 32, 32]


def test_write_family_sidecar_rescans_rather_than_trusting_the_current_run(tmp_path: Path) -> None:
    """A narrow run must not shrink the sidecar to the artifacts it happened to touch."""
    directory = export_dir(tmp_path)
    _write(directory / "rfdetr-nano_b1_fp32.onnx", _model(batch=1))
    _write(directory / "rfdetr-small_b2_fp32.onnx", _model(batch=2))

    path = write_family_sidecar(tmp_path, generated_at=STAMP)
    with open(path, encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    assert set(loaded["sizes"]) == {"nano", "small"}
    assert set(loaded["sizes"]["small"]["onnx"]["batch_artifacts"]) == {"2"}


def test_sidecar_is_independent_of_exporter_version_argument(tmp_path: Path) -> None:
    _write(export_dir(tmp_path) / "rfdetr-nano_b1_fp32.onnx", _model(batch=1))
    without = build_family_sidecar(tmp_path, generated_at=STAMP)
    assert "exporter_version" not in without


# --------------------------------------------------------------------------- weights


def test_ensure_weights_returns_existing_file_without_network(tmp_path: Path) -> None:
    identity = identity_for("nano")
    target = tmp_path / identity.weights
    target.write_bytes(b"placeholder")

    assert ensure_weights(identity, tmp_path) == target.resolve()


def test_ensure_weights_raises_when_download_yields_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``download_pretrain_weights`` returns silently for unknown basenames."""
    stub = types.ModuleType("rfdetr.assets.model_weights")
    stub.download_pretrain_weights = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rfdetr.assets.model_weights", stub)

    with pytest.raises(FileNotFoundError, match="could not obtain pretrained weights"):
        ensure_weights(identity_for("nano"), tmp_path)


def test_ensure_weights_creates_the_cache_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    identity = identity_for("small")

    def fake_download(path: str) -> None:
        Path(path).write_bytes(b"downloaded")

    stub = types.ModuleType("rfdetr.assets.model_weights")
    stub.download_pretrain_weights = fake_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rfdetr.assets.model_weights", stub)

    cache_root = tmp_path / "nested" / "cache"
    path = ensure_weights(identity, cache_root)
    assert path.is_file()
    assert path.read_bytes() == b"downloaded"

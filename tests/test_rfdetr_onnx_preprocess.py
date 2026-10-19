"""Hermetic tests for Tier-1 in-graph preprocessing.

Every case builds its own synthetic ONNX graph, so the suite needs no pretrained weights, no
COCO data and no ``exports/`` directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper

import rfdetr_onnx_preprocess as prep
from rfdetr_onnx_preprocess import (
    METADATA_BATCH_KEY,
    METADATA_CONTRACT_KEY,
    METADATA_EXPORTER_VERSION_KEY,
    RFDetrInputContract,
    apply_in_graph_preprocess,
    assert_fixed_batch,
    cpu_normalize_rgb_nchw_0_255,
    graph_batch_size,
    infer_rfdetr_input_contract,
    probe_preprocess_onnx,
)

BATCH = 2
HEIGHT = 32
WIDTH = 32


def _synthetic_raw_model(batch: int = BATCH, height: int = HEIGHT, width: int = WIDTH) -> onnx.ModelProto:
    """Raw export stand-in: two terminal outputs that both consume the graph input."""
    nodes = [
        helper.make_node("Identity", ["input"], ["dets"]),
        helper.make_node("Identity", ["input"], ["labels"]),
    ]
    graph = helper.make_graph(
        nodes,
        "synthetic_rfdetr",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, height, width])],
        [
            helper.make_tensor_value_info("dets", TensorProto.FLOAT, [batch, 3, height, width]),
            helper.make_tensor_value_info("labels", TensorProto.FLOAT, [batch, 3, height, width]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    return model


def _write(path: Path, model: onnx.ModelProto) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def _session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _raw_input(seed: int = 0, batch: int = BATCH, height: int = HEIGHT, width: int = WIDTH) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 255.0, (batch, 3, height, width)).astype(np.float32)


@pytest.fixture
def prepared(tmp_path: Path) -> tuple[Path, Path]:
    raw = _write(tmp_path / "raw" / "synthetic.onnx", _synthetic_raw_model())
    out = apply_in_graph_preprocess(
        raw,
        tmp_path / "synthetic_tier1.onnx",
        contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
        target_hw=(HEIGHT, WIDTH),
        batch_size=BATCH,
        exporter_version="0.1.0",
    )
    return raw, out


# --------------------------------------------------------------------------- numeric parity


def test_tier1_matches_host_normalization(prepared: tuple[Path, Path]) -> None:
    _, tier1 = prepared
    x = _raw_input(seed=11)

    expected = cpu_normalize_rgb_nchw_0_255(x)
    actual = _session(tier1).run(None, {"input": x})

    assert len(actual) == 2
    for array in actual:
        np.testing.assert_allclose(array, expected, rtol=1e-4, atol=1e-4)


def test_tier1_outputs_differ_from_raw_graph(prepared: tuple[Path, Path]) -> None:
    """Guards against a no-op prepend: the raw graph must *not* already normalize."""
    raw, tier1 = prepared
    x = _raw_input(seed=12)

    raw_batch = _session(raw).run(None, {"input": cpu_normalize_rgb_nchw_0_255(x)})[0]
    tier1_batch = _session(tier1).run(None, {"input": x})[0]
    np.testing.assert_allclose(raw_batch, tier1_batch, rtol=1e-4, atol=1e-4)

    unnormalized = _session(tier1).run(None, {"input": cpu_normalize_rgb_nchw_0_255(x)})[0]
    assert not np.allclose(unnormalized, tier1_batch, rtol=1e-4, atol=1e-4)


# --------------------------------------------------------------------------- batch invariants


def test_batch_dimension_stays_static(prepared: tuple[Path, Path]) -> None:
    _, tier1 = prepared
    model = onnx.load(str(tier1))

    for value_info in (*model.graph.input, *model.graph.output):
        dims = value_info.type.tensor_type.shape.dim
        assert dims[0].dim_param == "", f"{value_info.name} was symbolized"
        assert dims[0].dim_value == BATCH

    assert graph_batch_size(tier1) == BATCH
    assert_fixed_batch(tier1, BATCH)


def test_graph_batch_size_rejects_symbolic_batch(tmp_path: Path) -> None:
    model = _synthetic_raw_model()
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
    path = _write(tmp_path / "symbolic.onnx", model)

    with pytest.raises(RuntimeError, match="non-static batch"):
        graph_batch_size(path)


def test_apply_rejects_symbolic_batch(tmp_path: Path) -> None:
    model = _synthetic_raw_model()
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "N"
    raw = _write(tmp_path / "symbolic.onnx", model)

    with pytest.raises(ValueError, match="static batch is required"):
        apply_in_graph_preprocess(raw, tmp_path / "out.onnx")


def test_assert_fixed_batch_detects_mismatch(prepared: tuple[Path, Path]) -> None:
    _, tier1 = prepared
    with pytest.raises(RuntimeError, match="not a static batch-3 graph"):
        assert_fixed_batch(tier1, 3)


def test_apply_rejects_batch_mismatch(tmp_path: Path) -> None:
    raw = _write(tmp_path / "raw.onnx", _synthetic_raw_model(batch=2))
    with pytest.raises(ValueError, match="graph batch 2 != expected batch 4"):
        apply_in_graph_preprocess(raw, tmp_path / "out.onnx", batch_size=4)


def test_apply_rejects_resolution_mismatch(tmp_path: Path) -> None:
    raw = _write(tmp_path / "raw.onnx", _synthetic_raw_model(height=384, width=384))
    with pytest.raises(ValueError, match="graph H=384 != target H=512"):
        apply_in_graph_preprocess(raw, tmp_path / "out.onnx", target_hw=(512, 512))


# --------------------------------------------------------------------------- metadata


def test_metadata_is_stamped(prepared: tuple[Path, Path]) -> None:
    _, tier1 = prepared
    metadata = prep.read_metadata(tier1)

    assert metadata[METADATA_CONTRACT_KEY] == RFDetrInputContract.FLOAT_RGB_NCHW_0_255.value
    assert metadata[METADATA_BATCH_KEY] == str(BATCH)
    assert metadata[METADATA_EXPORTER_VERSION_KEY] == "0.1.0"
    assert probe_preprocess_onnx(tier1)


def test_infer_contract_reads_metadata(prepared: tuple[Path, Path]) -> None:
    _, tier1 = prepared
    contract = infer_rfdetr_input_contract(_session(tier1), path=tier1)
    assert contract is RFDetrInputContract.FLOAT_RGB_NCHW_0_255


def test_infer_contract_raises_without_metadata(tmp_path: Path) -> None:
    raw = _write(tmp_path / "raw.onnx", _synthetic_raw_model())
    assert not probe_preprocess_onnx(raw)

    with pytest.raises(RuntimeError, match="no 'rfdetr_input_contract' metadata"):
        infer_rfdetr_input_contract(_session(raw), path=raw)


def test_infer_contract_rejects_unknown_value(tmp_path: Path) -> None:
    model = _synthetic_raw_model()
    model.metadata_props.add(key=METADATA_CONTRACT_KEY, value="definitely_not_a_contract")
    path = _write(tmp_path / "bogus.onnx", model)

    with pytest.raises(ValueError, match="unknown contract"):
        infer_rfdetr_input_contract(_session(path), path=path)


# --------------------------------------------------------------------------- contract guards


def test_apply_rejects_double_preprocessing(prepared: tuple[Path, Path], tmp_path: Path) -> None:
    _, tier1 = prepared
    with pytest.raises(ValueError, match="already carries"):
        apply_in_graph_preprocess(tier1, tmp_path / "again.onnx")


def test_apply_rejects_pre_normalized_contract(tmp_path: Path) -> None:
    raw = _write(tmp_path / "raw.onnx", _synthetic_raw_model())
    with pytest.raises(ValueError, match="needs no in-graph preprocessing"):
        apply_in_graph_preprocess(raw, tmp_path / "out.onnx", contract=RFDetrInputContract.PRE_NORMALIZED)


def test_removed_cache_api_is_gone() -> None:
    for name in (
        "ensure_rfdetr_preprocess_onnx",
        "ensure_dynamic_batch_onnx",
        "symbolize_batch_dim",
        "has_dynamic_batch_onnx",
    ):
        with pytest.raises(AttributeError, match="was removed"):
            getattr(prep, name)


# --------------------------------------------------------------------------- host preprocessing


def test_preprocess_to_nchw_0_255_identity_size() -> None:
    from PIL import Image

    pixels = np.arange(HEIGHT * WIDTH * 3, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
    image = Image.fromarray(pixels, mode="RGB")

    batch = prep.preprocess_to_nchw_0_255(image, HEIGHT, WIDTH)

    assert batch.shape == (1, 3, HEIGHT, WIDTH)
    assert batch.dtype == np.float32
    expected = pixels.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
    np.testing.assert_allclose(batch, expected, atol=1e-4)


def test_preprocess_to_nchw_0_255_resizes() -> None:
    from PIL import Image

    image = Image.fromarray(np.zeros((64, 96, 3), dtype=np.uint8), mode="RGB")
    batch = prep.preprocess_to_nchw_0_255(image, 32, 32)
    assert batch.shape == (1, 3, 32, 32)


def test_batched_preprocess_stacks() -> None:
    from PIL import Image

    images = [Image.new("RGB", (WIDTH, HEIGHT), color=(index, 0, 0)) for index in range(3)]
    batch = prep.batched_preprocess_to_nchw_0_255(images, HEIGHT, WIDTH)
    assert batch.shape == (3, 3, HEIGHT, WIDTH)
    assert batch.dtype == np.float32


def test_batched_preprocess_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty batch"):
        prep.batched_preprocess_to_nchw_0_255([], HEIGHT, WIDTH)

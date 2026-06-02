"""Prepend ImageNet normalization to RF-DETR ONNX graphs (Tier 1)."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

METADATA_CONTRACT_KEY = "rfdetr_input_contract"
PREP_SCALE_NAME = "rfdetr_prep_scale"
PREP_BIAS_NAME = "rfdetr_prep_bias"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class RFDetrInputContract(str, Enum):
    PRE_NORMALIZED = "pre_normalized"
    FLOAT_RGB_NCHW_0_255 = "float_rgb_nchw_0_255"
    UINT8_RGB_NCHW = "uint8_rgb_nchw"


_CONTRACT_SUFFIX = {
    RFDetrInputContract.FLOAT_RGB_NCHW_0_255: "preprocess_fp32",
    RFDetrInputContract.UINT8_RGB_NCHW: "preprocess_uint8",
}


def _fused_scale_bias() -> tuple[np.ndarray, np.ndarray]:
    """y = x * scale + bias for x in [0, 255] RGB NCHW (ImageNet norm)."""
    scale = (1.0 / (255.0 * IMAGENET_STD)).astype(np.float32)
    bias = (-IMAGENET_MEAN / IMAGENET_STD).astype(np.float32)
    return scale, bias


def _cache_path(src_path: Path, contract: RFDetrInputContract) -> Path:
    suffix = _CONTRACT_SUFFIX[contract]
    return src_path.with_name(f"{src_path.stem}.{suffix}{src_path.suffix}")


def _needs_rewrite(cache: Path, src: Path) -> bool:
    if not cache.is_file():
        return True
    return cache.stat().st_mtime < src.stat().st_mtime


def probe_preprocess_onnx(path: str | Path) -> bool:
    model = onnx.load(os.fspath(path))
    names = {init.name for init in model.graph.initializer}
    return PREP_SCALE_NAME in names and PREP_BIAS_NAME in names


def infer_rfdetr_input_contract(session) -> RFDetrInputContract:
    meta = session.get_modelmeta()
    props = getattr(meta, "custom_metadata_map", None) or {}
    raw = props.get(METADATA_CONTRACT_KEY)
    if raw:
        return RFDetrInputContract(raw)

    inp = session.get_inputs()[0]
    elem = inp.type
    if "uint8" in elem or "uint8" in elem.lower():
        return RFDetrInputContract.UINT8_RGB_NCHW

    model_path = getattr(meta, "model_path", None) or getattr(session, "_model_path", None)
    if model_path and probe_preprocess_onnx(model_path):
        return RFDetrInputContract.FLOAT_RGB_NCHW_0_255

    return RFDetrInputContract.PRE_NORMALIZED


BATCH_DIM_PARAM = "batch"


def _symbolize_tensor_batch_dim(tensor_type) -> None:
    """Make the leading dimension a symbolic batch (N)."""
    if not tensor_type.HasField("shape"):
        return
    shape = tensor_type.shape
    if not shape.dim:
        return
    batch = shape.dim[0]
    if batch.dim_param == BATCH_DIM_PARAM:
        return
    batch.ClearField("dim_value")
    batch.dim_param = BATCH_DIM_PARAM


def symbolize_batch_dim(model: onnx.ModelProto) -> None:
    """Symbolize batch on all graph inputs and outputs."""
    for inp in model.graph.input:
        if inp.type.HasField("tensor_type"):
            _symbolize_tensor_batch_dim(inp.type.tensor_type)
    for out in model.graph.output:
        if out.type.HasField("tensor_type"):
            _symbolize_tensor_batch_dim(out.type.tensor_type)


def has_dynamic_batch_onnx(path: str | Path) -> bool:
    """True when the graph was exported with a symbolic batch dimension."""
    model = onnx.load(os.fspath(path))
    if not model.graph.input:
        return False
    d0 = model.graph.input[0].type.tensor_type.shape.dim[0]
    return bool(d0.dim_param)


def ensure_dynamic_batch_onnx(src_path: str | Path) -> Path:
    """Symbolize batch on inputs/outputs (for legacy fixed-batch exports only).

    N>1 inference still requires ``dynamic_batch=True`` at PyTorch export time;
    post-hoc relabeling alone cannot fix graphs traced with batch_size=1.
    """
    src = Path(src_path).resolve()
    model = onnx.load(os.fspath(src))
    if has_dynamic_batch_onnx(src):
        return src
    symbolize_batch_dim(model)
    onnx.checker.check_model(model)
    onnx.save(model, os.fspath(src))
    return src


def _set_metadata(model: onnx.ModelProto, contract: RFDetrInputContract) -> None:
    for prop in model.metadata_props:
        if prop.key == METADATA_CONTRACT_KEY:
            prop.value = contract.value
            return
    entry = model.metadata_props.add()
    entry.key = METADATA_CONTRACT_KEY
    entry.value = contract.value


def _prepend_preprocess_graph(
    model: onnx.ModelProto,
    *,
    contract: RFDetrInputContract,
) -> None:
    graph = model.graph
    if len(graph.input) != 1:
        raise ValueError(f"expected 1 graph input, got {len(graph.input)}")

    old_input = graph.input[0]
    old_name = old_input.name
    prep_out = f"{old_name}_normalized"

    scale, bias = _fused_scale_bias()
    initializers = [
        numpy_helper.from_array(scale, name=PREP_SCALE_NAME),
        numpy_helper.from_array(bias, name=PREP_BIAS_NAME),
    ]
    for init in initializers:
        graph.initializer.append(init)

    if contract == RFDetrInputContract.UINT8_RGB_NCHW:
        cast_out = f"{old_name}_f32"
        new_nodes = [
            helper.make_node("Cast", [old_name], [cast_out], to=TensorProto.FLOAT),
            helper.make_node("Mul", [cast_out, PREP_SCALE_NAME], [f"{prep_out}_mul"]),
            helper.make_node("Add", [f"{prep_out}_mul", PREP_BIAS_NAME], [prep_out]),
        ]
        outer_elem = TensorProto.UINT8
    else:
        new_nodes = [
            helper.make_node("Mul", [old_name, PREP_SCALE_NAME], [f"{prep_out}_mul"]),
            helper.make_node("Add", [f"{prep_out}_mul", PREP_BIAS_NAME], [prep_out]),
        ]
        outer_elem = TensorProto.FLOAT

    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp == old_name:
                node.input[i] = prep_out

    existing = list(graph.node)
    del graph.node[:]
    for node in new_nodes:
        graph.node.append(node)
    graph.node.extend(existing)

    dims = old_input.type.tensor_type.shape.dim
    new_input = helper.make_tensor_value_info(
        old_name,
        outer_elem,
        [d.dim_param or d.dim_value for d in dims],
    )
    graph.input.remove(old_input)
    graph.input.insert(0, new_input)

    symbolize_batch_dim(model)
    _set_metadata(model, contract)


def ensure_rfdetr_preprocess_onnx(
    src_path: str | Path,
    *,
    contract: RFDetrInputContract = RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
    target_hw: tuple[int, int] | None = None,
) -> Path:
    """Return cached ONNX with in-graph Tier-1 normalization prepended."""
    src = Path(src_path).resolve()
    if contract == RFDetrInputContract.PRE_NORMALIZED:
        return src
    if contract not in _CONTRACT_SUFFIX:
        raise ValueError(f"contract {contract!r} cannot be prepended")

    cache = _cache_path(src, contract)
    if not _needs_rewrite(cache, src):
        return cache

    model = onnx.load(os.fspath(src))
    inp = model.graph.input[0]
    shape = [d.dim_param or d.dim_value for d in inp.type.tensor_type.shape.dim]
    if len(shape) != 4:
        raise ValueError(f"unexpected input rank: {shape}")
    _, _c, h, w = shape[0], shape[1], shape[2], shape[3]
    if target_hw is not None:
        th, tw = target_hw
        if isinstance(h, int) and h != th:
            raise ValueError(f"model H={h} != target_hw H={th}")
        if isinstance(w, int) and w != tw:
            raise ValueError(f"model W={w} != target_hw W={tw}")

    _prepend_preprocess_graph(model, contract=contract)
    symbolize_batch_dim(model)
    onnx.checker.check_model(model)
    cache.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, os.fspath(cache))
    return cache


def cpu_normalize_rgb_nchw_0_255(x: np.ndarray) -> np.ndarray:
    """Reference CPU path: float RGB NCHW in [0, 255] -> ImageNet-normalized."""
    scale, bias = _fused_scale_bias()
    return x.astype(np.float32) * scale + bias

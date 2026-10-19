"""Tier-1 in-graph preprocessing for exported RF-DETR ONNX graphs.

The exported graph takes ImageNet-normalized float32 RGB NCHW. Rather than replicating the
``to_tensor -> resize -> normalize`` pipeline in every consumer, this module prepends the
normalization math to the graph so the artifact accepts **float32 RGB NCHW in ``[0, 255]```.

Two equivalent formulations exist; folding them into one ``Mul`` + ``Add`` pair, with
``scale = 1 / (255 * std)`` and ``bias = -mean / std``, keeps the graph to two extra nodes:

.. math::

    y = \\frac{x / 255 - \\mu}{\\sigma} = x \\cdot \\frac{1}{255\\sigma} - \\frac{\\mu}{\\sigma}

The contract is recorded in ONNX model metadata under :data:`METADATA_CONTRACT_KEY` so a consumer
never has to guess what the artifact expects.

Batch handling is explicitly *not* performed here. Artifacts are static-batch by design, and
``_prepend_preprocess_graph`` in the previous implementation symbolized the batch dimension
unconditionally, which silently destroyed every fixed batch a caller asked for. Graphs are now
asserted to be static and the batch size is recorded in metadata instead.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from rfdetr_precision import atomic_save

if TYPE_CHECKING:  # pragma: no cover - typing only
    from onnxruntime import InferenceSession
    from PIL.Image import Image as PILImage

METADATA_CONTRACT_KEY = "rfdetr_input_contract"
METADATA_BATCH_KEY = "rfdetr_batch_size"
METADATA_EXPORTER_VERSION_KEY = "rfdetr_exporter_version"

PREP_SCALE_NAME = "rfdetr_prep_scale"
PREP_BIAS_NAME = "rfdetr_prep_bias"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class RFDetrInputContract(str, Enum):
    """What an RF-DETR ONNX artifact expects at its input boundary."""

    PRE_NORMALIZED = "pre_normalized"
    """ImageNet-normalized float32 RGB NCHW (a raw ``model.export()`` graph)."""

    FLOAT_RGB_NCHW_0_255 = "float_rgb_nchw_0_255"
    """Float32 RGB NCHW in ``[0, 255]``; normalization is inside the graph (Tier 1)."""

    UINT8_RGB_NCHW = "uint8_rgb_nchw"
    """Recognised for interpreting foreign artifacts only; this exporter never emits it."""


def _fused_scale_bias() -> tuple[np.ndarray, np.ndarray]:
    """Return ``(scale, bias)`` such that ``y = x * scale + bias`` for ``x`` in ``[0, 255]``."""
    scale = (1.0 / (255.0 * IMAGENET_STD)).astype(np.float32)
    bias = (-IMAGENET_MEAN / IMAGENET_STD).astype(np.float32)
    return scale, bias


def _tensor_inputs(graph: onnx.GraphProto) -> list[onnx.ValueInfoProto]:
    """Graph inputs that are not initializers (i.e. the real runtime inputs)."""
    initializer_names = {initializer.name for initializer in graph.initializer}
    return [value_info for value_info in graph.input if value_info.name not in initializer_names]


def _dims(value_info: onnx.ValueInfoProto) -> list[int | str]:
    return [dim.dim_param or dim.dim_value for dim in value_info.type.tensor_type.shape.dim]


def graph_batch_size(path: str | Path) -> int:
    """Return the static batch size of a single-input ONNX graph.

    Raises:
        RuntimeError: when the graph has multiple inputs or a symbolic batch dimension.
    """
    model = onnx.load(os.fspath(path))
    inputs = _tensor_inputs(model.graph)
    if len(inputs) != 1:
        raise RuntimeError(f"expected exactly 1 graph input in {path}, found {len(inputs)}")
    dims = _dims(inputs[0])
    if not dims:
        raise RuntimeError(f"graph input in {path} has no shape")
    batch = dims[0]
    if not isinstance(batch, int):
        raise RuntimeError(f"graph input in {path} has a non-static batch dimension {batch!r}")
    return batch


def assert_fixed_batch(path: str | Path, batch: int) -> None:
    """Assert every graph input and output carries the static leading dimension ``batch``."""
    model = onnx.load(os.fspath(path))
    offenders: list[str] = []
    for role, value_infos in (("input", _tensor_inputs(model.graph)), ("output", model.graph.output)):
        for value_info in value_infos:
            dims = _dims(value_info)
            actual = dims[0] if dims else None
            if actual != batch:
                offenders.append(f"{role} {value_info.name!r} batch dim is {actual!r}")
    if offenders:
        raise RuntimeError(
            f"{path} is not a static batch-{batch} graph: " + "; ".join(offenders)
        )


def probe_preprocess_onnx(path: str | Path) -> bool:
    """True when the graph carries the prep ``Mul``/``Add`` initializers."""
    model = onnx.load(os.fspath(path))
    names = {initializer.name for initializer in model.graph.initializer}
    return PREP_SCALE_NAME in names and PREP_BIAS_NAME in names


def read_metadata(path: str | Path) -> dict[str, str]:
    """Return the ONNX model's custom metadata map."""
    return {prop.key: prop.value for prop in onnx.load(os.fspath(path)).metadata_props}


def infer_rfdetr_input_contract(
    session: InferenceSession,
    *,
    path: str | Path,
) -> RFDetrInputContract:
    """Read the input contract a session's artifact declares.

    ``path`` is required and the contract property must be present. The previous implementation
    fell back to resolving the model file from ``session.get_modelmeta().model_path`` /
    ``session._model_path``; ONNX Runtime exposes neither, so that branch was unreachable and a
    metadata-less graph was silently misclassified as :attr:`~RFDetrInputContract.PRE_NORMALIZED`.

    Raises:
        RuntimeError: when the artifact carries no ``rfdetr_input_contract`` metadata.
        ValueError: when the metadata holds an unknown contract value.
    """
    metadata = getattr(session.get_modelmeta(), "custom_metadata_map", None) or {}
    raw = metadata.get(METADATA_CONTRACT_KEY)
    if not raw:
        hint = "prep initializers present" if probe_preprocess_onnx(path) else "no prep initializers"
        raise RuntimeError(
            f"{path} declares no {METADATA_CONTRACT_KEY!r} metadata ({hint}); "
            "refusing to guess its input contract"
        )
    try:
        return RFDetrInputContract(raw)
    except ValueError as exc:
        valid = ", ".join(contract.value for contract in RFDetrInputContract)
        raise ValueError(f"{path} declares unknown contract {raw!r}; expected one of {valid}") from exc


def _set_metadata(model: onnx.ModelProto, entries: dict[str, str]) -> None:
    existing = {prop.key: prop for prop in model.metadata_props}
    for key, value in entries.items():
        if key in existing:
            existing[key].value = value
        else:
            model.metadata_props.add(key=key, value=value)


def _prepend_normalization(
    model: onnx.ModelProto,
    *,
    contract: RFDetrInputContract,
) -> None:
    """Insert ``Mul``+``Add`` (optionally preceded by a ``Cast``) at the graph input."""
    graph = model.graph
    inputs = _tensor_inputs(graph)
    if len(inputs) != 1:
        raise ValueError(f"expected 1 graph input, got {len(inputs)}")
    if graph.initializer and PREP_SCALE_NAME in {init.name for init in graph.initializer}:
        raise ValueError(f"graph already carries a {PREP_SCALE_NAME!r} initializer")

    old_input = inputs[0]
    input_name = old_input.name
    normalized = f"{input_name}_normalized"
    scaled = f"{input_name}_scaled"

    scale, bias = _fused_scale_bias()
    graph.initializer.append(numpy_helper.from_array(scale, name=PREP_SCALE_NAME))
    graph.initializer.append(numpy_helper.from_array(bias, name=PREP_BIAS_NAME))

    if contract is RFDetrInputContract.UINT8_RGB_NCHW:
        cast_name = f"{input_name}_float"
        new_nodes = [
            helper.make_node("Cast", [input_name], [cast_name], to=TensorProto.FLOAT),
            helper.make_node("Mul", [cast_name, PREP_SCALE_NAME], [scaled]),
            helper.make_node("Add", [scaled, PREP_BIAS_NAME], [normalized]),
        ]
        outer_elem_type = TensorProto.UINT8
    elif contract is RFDetrInputContract.FLOAT_RGB_NCHW_0_255:
        new_nodes = [
            helper.make_node("Mul", [input_name, PREP_SCALE_NAME], [scaled]),
            helper.make_node("Add", [scaled, PREP_BIAS_NAME], [normalized]),
        ]
        outer_elem_type = TensorProto.FLOAT
    else:
        raise ValueError(f"contract {contract!r} has no in-graph preprocessing")

    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == input_name:
                node.input[index] = normalized

    existing = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.node.extend(existing)

    rebuilt = helper.make_tensor_value_info(
        input_name,
        outer_elem_type,
        _dims(old_input),
    )
    index = list(graph.input).index(old_input)
    graph.input.remove(old_input)
    graph.input.insert(index, rebuilt)


def apply_in_graph_preprocess(
    src_path: str | Path,
    out_path: str | Path,
    *,
    contract: RFDetrInputContract = RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
    target_hw: tuple[int, int] | None = None,
    batch_size: int | None = None,
    exporter_version: str | None = None,
) -> Path:
    """Write ``src_path`` to ``out_path`` with in-graph normalization prepended.

    Args:
        src_path: raw ``model.export()`` fp32 graph (expects normalized input).
        out_path: destination artifact. Written atomically; parents are created.
        contract: input contract the *output* artifact will expose.
        target_hw: ``(height, width)`` the graph was exported at; validated against the graph.
        batch_size: expected static batch; validated against the graph when given.
        exporter_version: recorded in metadata as build provenance.

    Returns:
        ``out_path``.

    Raises:
        ValueError: on rank/resolution/batch mismatch or a graph that already has prep nodes.
    """
    if contract is RFDetrInputContract.PRE_NORMALIZED:
        raise ValueError("PRE_NORMALIZED needs no in-graph preprocessing; copy the artifact instead")

    model = onnx.load(os.fspath(src_path))
    inputs = _tensor_inputs(model.graph)
    if not inputs:
        raise ValueError(f"{src_path} has no graph inputs")
    dims = _dims(inputs[0])
    if len(dims) != 4:
        raise ValueError(f"unexpected input rank for {src_path}: {dims}")

    height, width = dims[2], dims[3]
    if target_hw is not None:
        target_height, target_width = target_hw
        if isinstance(height, int) and height != target_height:
            raise ValueError(f"graph H={height} != target H={target_height}")
        if isinstance(width, int) and width != target_width:
            raise ValueError(f"graph W={width} != target W={target_width}")

    graph_batch = dims[0]
    if batch_size is not None:
        if not isinstance(graph_batch, int):
            raise ValueError(f"graph has a symbolic batch dimension {graph_batch!r}; a static batch is required")
        if graph_batch != batch_size:
            raise ValueError(f"graph batch {graph_batch} != expected batch {batch_size}")
    if not isinstance(graph_batch, int):
        raise ValueError(f"graph has a symbolic batch dimension {graph_batch!r}; a static batch is required")

    _prepend_normalization(model, contract=contract)

    metadata = {METADATA_CONTRACT_KEY: contract.value, METADATA_BATCH_KEY: str(graph_batch)}
    if exporter_version:
        metadata[METADATA_EXPORTER_VERSION_KEY] = exporter_version
    _set_metadata(model, metadata)

    onnx.checker.check_model(model)
    assert_fixed_batch_from_model(model, graph_batch, source=src_path)

    written = atomic_save(model, Path(out_path))
    assert_fixed_batch(written, graph_batch)
    return written


def assert_fixed_batch_from_model(
    model: onnx.ModelProto,
    batch: int,
    *,
    source: str | Path = "<model>",
) -> None:
    """In-memory twin of :func:`assert_fixed_batch`."""
    offenders: list[str] = []
    for role, value_infos in (("input", _tensor_inputs(model.graph)), ("output", model.graph.output)):
        for value_info in value_infos:
            dims = _dims(value_info)
            actual = dims[0] if dims else None
            if actual != batch:
                offenders.append(f"{role} {value_info.name!r} batch dim is {actual!r}")
    if offenders:
        raise RuntimeError(f"{source} is not a static batch-{batch} graph: " + "; ".join(offenders))


def cpu_normalize_rgb_nchw_0_255(x: np.ndarray) -> np.ndarray:
    """Reference host implementation: float RGB NCHW in ``[0, 255]`` -> ImageNet-normalized."""
    scale, bias = _fused_scale_bias()
    return (x.astype(np.float32) * scale + bias).astype(np.float32)


def preprocess_to_nchw_0_255(image: PILImage, height: int, width: int) -> np.ndarray:
    """Host equivalent of the Tier-1 contract: ``to_tensor -> resize -> x255``.

    Mirrors ``rfdetr.util.misc.preprocess_to_nchw``'s resize semantics exactly (bilinear,
    ``antialias=False``) but stops before normalization, because normalization lives in the graph.

    Args:
        image: a fully loaded ``PIL.Image`` in RGB.
        height: target height the graph was exported at.
        width: target width the graph was exported at.

    Returns:
        ``(1, 3, height, width)`` float32 array with values in ``[0, 255]``.
    """
    import numpy as _np
    from torchvision.transforms import functional as transforms

    tensor = transforms.to_tensor(image)  # (3, H, W) float32 in [0, 1]
    tensor = transforms.resize(tensor, [height, width], antialias=False)
    array = tensor.mul(255.0).clamp(0.0, 255.0).numpy().astype(_np.float32, copy=False)
    return array[_np.newaxis, ...]


def batched_preprocess_to_nchw_0_255(
    images: Iterable[PILImage],
    height: int,
    width: int,
) -> np.ndarray:
    """Stack several preprocessed images into one ``(N, 3, H, W)`` float32 batch."""
    stacked = [preprocess_to_nchw_0_255(image, height, width) for image in images]
    if not stacked:
        raise ValueError("cannot build an empty batch")
    return np.concatenate(stacked, axis=0)


def __getattr__(name: str) -> object:  # pragma: no cover
    """Fail loudly for the removed cache/symbolization API instead of an opaque AttributeError."""
    removed = {
        "ensure_rfdetr_preprocess_onnx",
        "ensure_dynamic_batch_onnx",
        "symbolize_batch_dim",
        "has_dynamic_batch_onnx",
    }
    if name in removed:
        raise AttributeError(
            f"{name!r} was removed: artifacts are static-batch by design and preprocessing is now "
            "written to an explicit destination via apply_in_graph_preprocess()"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

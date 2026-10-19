"""Raw Python RF-DETR inference.

The accuracy comparison needs the same raw tensors the ONNX graph exposes, so this module calls
the inner model directly (``RFDETR.model.model(batch_tensor)``). It never falls back to the public
``predict()`` decoder; a missing or mismatched raw output is an error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np


class RawInferenceError(RuntimeError):
    """Raised when raw Python outputs are unavailable or contract-incompatible."""


def load_source_model(
    identity: Any,
    weights_path: str | Path,
    *,
    device: str = "cpu",
) -> Any:
    """Construct an RF-DETR model on the requested device and place its weights there."""
    model = identity.model_cls(pretrain_weights=str(weights_path), device=device)
    context = getattr(model, "model", None)
    if context is not None:
        inner = getattr(context, "model", None)
        if hasattr(inner, "eval"):
            inner.eval()
        if getattr(context, "device", None) is not None:
            # rfdetr defers the module move until predict()/evaluate(). Raw forward bypasses that
            # decorator, so perform the same locked move before returning the model.
            from rfdetr.detr import _move_model_context_to_device

            _move_model_context_to_device(context)
    return model


def _inner_model(model: Any) -> Any:
    wrapper = getattr(model, "model", None)
    inner = getattr(wrapper, "model", None)
    if inner is not None:
        return inner
    if callable(model) and not hasattr(model, "predict"):
        return model
    raise RawInferenceError(
        "model has no callable raw forward at .model.model; refusing to fall back to predict()"
    )


def _tensor_batch(batch: Any, device: str) -> Any:
    import torch

    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    array = np.asarray(batch, dtype=np.float32)
    return torch.from_numpy(array).to(device)


def _to_numpy(value: Any) -> np.ndarray:
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _raw_mapping(outputs: Any) -> dict[str, np.ndarray]:
    if isinstance(outputs, Mapping):
        mapped = {str(key): _to_numpy(value) for key, value in outputs.items()}
    elif isinstance(outputs, Sequence) and not isinstance(outputs, (str, bytes)):
        if len(outputs) != 2:
            raise RawInferenceError(
                f"raw forward returned {len(outputs)} tensors; expected dets and labels"
            )
        mapped = {"dets": _to_numpy(outputs[0]), "labels": _to_numpy(outputs[1])}
    else:
        raise RawInferenceError(
            f"raw forward returned unsupported type {type(outputs).__name__}; expected a mapping or pair"
        )

    if "dets" not in mapped or "labels" not in mapped:
        dets_key = next((key for key in ("dets", "pred_boxes", "boxes") if key in mapped), None)
        labels_key = next(
            (key for key in ("labels", "pred_logits", "logits") if key in mapped), None
        )
        if dets_key is None or labels_key is None:
            raise RawInferenceError(
                f"raw outputs are {sorted(mapped)}; expected dets/labels or "
                "pred_boxes/pred_logits"
            )
        mapped = {"dets": mapped[dets_key], "labels": mapped[labels_key]}
    dets = mapped["dets"]
    labels = mapped["labels"]
    if dets.ndim != 3 or dets.shape[-1] != 4:
        raise RawInferenceError(f"dets must have shape (B, Q, 4); got {dets.shape}")
    if labels.ndim != 3:
        raise RawInferenceError(f"labels must have shape (B, Q, C); got {labels.shape}")
    if dets.shape[0] != labels.shape[0]:
        raise RawInferenceError(f"batch mismatch: dets {dets.shape[0]} vs labels {labels.shape[0]}")
    if dets.shape[1] != labels.shape[1]:
        raise RawInferenceError(f"query mismatch: dets {dets.shape[1]} vs labels {labels.shape[1]}")
    return {
        "dets": np.asarray(dets, dtype=np.float32),
        "labels": np.asarray(labels, dtype=np.float32),
    }


def raw_forward(
    model: Any,
    batch: Any,
    *,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Run the inner RF-DETR model and return ``dets``/``labels`` arrays.

    Args:
        model: An ``RFDETR`` instance or an object with a callable ``.model.model``.
        batch: NCHW float32 array/tensor for the selected device.
        device: Torch device string; the batch is moved there before forward.

    Raises:
        RawInferenceError: When the raw forward is unavailable or output shapes are wrong.
    """
    import torch

    inner = _inner_model(model)
    input_tensor = _tensor_batch(batch, device)
    try:
        with torch.no_grad():
            outputs = inner(input_tensor)
    except RawInferenceError:
        raise
    except Exception as exc:
        raise RawInferenceError(f"raw forward failed: {exc}") from exc
    return _raw_mapping(outputs)


__all__ = ["RawInferenceError", "load_source_model", "raw_forward"]

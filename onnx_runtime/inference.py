"""Raw ONNX Runtime inference helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray


def output_names(session: Any) -> list[str]:
    """Return session output names in order."""
    return [str(output.name) for output in session.get_outputs()]


def input_name(session: Any) -> str:
    """Return the first session input name."""
    inputs = session.get_inputs()
    if not inputs:
        raise RuntimeError("ONNX session has no inputs")
    return str(inputs[0].name)


def run_raw(
    session: Any,
    array: NDArray[np.float32],
    *,
    name: str | None = None,
) -> dict[str, NDArray[Any]]:
    """Run one batch and return outputs keyed by their graph names."""
    feed_name = name or input_name(session)
    raw = session.run(None, {feed_name: array})
    names = output_names(session)
    if len(names) != len(raw):
        names = [f"output_{index}" for index in range(len(raw))]
    return {output_name: np.asarray(value) for output_name, value in zip(names, raw, strict=True)}


def run_feeds(session: Any, feeds: Mapping[str, NDArray[Any]]) -> dict[str, NDArray[Any]]:
    """Run with arbitrary named feeds and return named outputs."""
    raw = session.run(None, dict(feeds))
    names = output_names(session)
    if len(names) != len(raw):
        names = [f"output_{index}" for index in range(len(raw))]
    return {output_name: np.asarray(value) for output_name, value in zip(names, raw, strict=True)}


__all__ = ["input_name", "output_names", "run_feeds", "run_raw"]

"""Interpreter, platform, and dependency capture for reproducibility."""

from __future__ import annotations

import platform
import sys
import tomllib
from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

DEFAULT_TRACKED_PACKAGES: tuple[str, ...] = (
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "numpy",
    "torch",
    "torchvision",
    "faster-coco-eval",
)
"""Packages relevant to generic model reports; callers may pass a larger set."""


def package_version(name: str) -> str:
    """Return an installed distribution version, or ``"not installed"``."""
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def collect_environment(
    packages: Iterable[str] = DEFAULT_TRACKED_PACKAGES,
) -> dict[str, Any]:
    """Capture interpreter and dependency versions.

    Args:
        packages: Distribution names to record. Unknown packages are recorded as
            ``"not installed"`` rather than omitted, so a missing dependency is visible in the
            report.
    """
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "executable": Path(sys.executable).name,
        "packages": {name: package_version(name) for name in packages},
    }


def project_version(pyproject_path: str | Path | None = None) -> str:
    """Read the exporter's own version from ``pyproject.toml``.

    The project is not installed as a distribution, so ``importlib.metadata`` cannot report it.
    """
    path = (
        Path(pyproject_path)
        if pyproject_path is not None
        else Path(__file__).resolve().parent.parent / "pyproject.toml"
    )
    with open(path, "rb") as handle:
        return str(tomllib.load(handle)["project"]["version"])

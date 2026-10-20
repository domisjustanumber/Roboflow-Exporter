"""Run context and IDs shared by accuracy and benchmark reports."""

from __future__ import annotations

import shlex
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from report_core import utc_now, utc_stamp
from skellybench.hardware import detect_hardware, detect_libraries, environment_id, runner_identity


def make_run_id(args: Any) -> str:
    """Return the explicit or auto-generated benchmark run id."""
    explicit = getattr(args, "benchmark_run_id", None)
    if explicit:
        return str(explicit)
    return f"{utc_stamp()}-{uuid.uuid4().hex[:8]}"


def _sanitize_command_arg(value: str) -> str:
    """Replace absolute path values with their basename for report output."""
    left, separator, right = value.partition("=")
    if separator and left and Path(right).is_absolute():
        return f"{left}={Path(right).name}"
    path = Path(value)
    return path.name if path.is_absolute() else value


def _sanitize_command(argv: Sequence[str]) -> list[str]:
    return [_sanitize_command_arg(str(argument)) for argument in argv]


def make_run_context(
    args: Any,
    *,
    argv: Sequence[str] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build the shared run/hardware/libraries context."""
    hardware = detect_hardware()
    runner = runner_identity(hardware_id=hardware["id"])
    libraries = detect_libraries()
    command_argv = _sanitize_command(argv if argv is not None else sys.argv[1:])
    command = {
        "argv": command_argv,
        "display": shlex.join(command_argv),
    }
    return {
        "run_id": run_id or make_run_id(args),
        "started_at": utc_now().isoformat(),
        "command": command,
        "runner": runner,
        "hardware": hardware,
        "libraries": libraries,
        "labels": {
            "location": "local",
            "model_family": "rfdetr",
        },
    }


def finish_run_context(run: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with ``finished_at`` set."""
    finished = dict(run)
    finished["finished_at"] = utc_now().isoformat()
    return finished


def hardware_environment_ids(run: MappingLike) -> tuple[str, str]:
    """Return ``(hardware_id, environment_id)`` from a run context."""
    hardware = run.get("hardware") or {}
    libraries = run.get("libraries") or {}
    hardware_id = str(hardware.get("hardware_id") or hardware.get("id") or "")
    environment = environment_id(hardware, libraries) if hardware and libraries else ""
    return hardware_id, environment


MappingLike = dict[str, Any]


def report_root(exports_root: str | Path) -> Path:
    """Return the directory for cross-model benchmark artifacts."""
    return Path(exports_root)


__all__ = [
    "finish_run_context",
    "hardware_environment_ids",
    "make_run_context",
    "make_run_id",
    "report_root",
]

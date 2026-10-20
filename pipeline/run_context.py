"""The run context: one run id per invocation, plus the run, host, and environment blocks.

The probes in ``skellybench.probes`` gather the facts. This module never detects hardware itself.
"""

from __future__ import annotations

import logging
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from report_core import utc_now
from skellybench import blocks, make_run_id
from skellybench.probes import docker, local

LOGGER = logging.getLogger("rfdetr_exporter")

REPO_ROOT = Path(__file__).resolve().parents[1]
PRODUCER_NAME = "roboflow-exporter"


def project_version(pyproject_path: str | Path | None = None) -> str:
    """Read the exporter's own version from ``pyproject.toml``."""
    path = Path(pyproject_path) if pyproject_path is not None else REPO_ROOT / "pyproject.toml"
    with open(path, "rb") as handle:
        return str(tomllib.load(handle)["project"]["version"])


@dataclass
class RunContext:
    """Everything the reports of one run share."""

    run_id: str
    started_at: str
    run: dict[str, Any]
    host: dict[str, Any]
    environment: dict[str, Any]
    exports_root: Path
    warnings: list[str] = field(default_factory=list)

    @property
    def blocks(self) -> dict[str, Any]:
        """The ``run``, ``host`` and ``environment`` keyword arguments for a benchmark report."""
        return {"run": self.run, "host": self.host, "environment": self.environment}

    def warn(self, message: str) -> None:
        LOGGER.warning("%s", message)
        self.warnings.append(message)

    def state(self, *, status: str, exit_code: int | None = None, error: str | None = None) -> dict[str, Any]:
        """The run state stored in the run summary page."""
        return {
            "run_id": self.run_id,
            "status": status,
            "started_at": self.started_at,
            "finished_at": utc_now().isoformat() if status != "in_progress" else None,
            "command": self.run["command"],
            "hostname": self.host["hostname"],
            "producer": self.run["producer"],
            "exit_code": exit_code,
            "error": error,
            "warnings": list(self.warnings),
        }


def capture_run_context(
    exports_root: str | Path,
    *,
    repo_root: str | Path = REPO_ROOT,
    collect_local: Callable[..., Mapping[str, Any]] = local.collect,
    collect_docker: Callable[..., Mapping[str, Any] | None] = docker.collect,
    now: datetime | None = None,
) -> RunContext:
    """Probe this machine once and build the shared report blocks."""
    started = now or utc_now()
    repository = Path(repo_root)
    local_data = collect_local(repository=repository, lock_file=repository / "uv.lock")
    container = collect_docker()
    host = blocks.build_host(local_data, container)
    environment = blocks.build_environment(local_data, host)
    run_id = make_run_id(host["hostname"], started)
    producer = blocks.build_producer(
        name=PRODUCER_NAME,
        version=project_version(repository / "pyproject.toml"),
        git=local_data.get("git"),
        lock_file_sha256=local_data.get("lock_file_sha256"),
    )
    run = blocks.build_run(
        run_id=run_id,
        started_at=started.isoformat(),
        command=str(local_data.get("command") or "unknown"),
        producer=producer,
    )
    context = RunContext(
        run_id=run_id,
        started_at=started.isoformat(),
        run=run,
        host=host,
        environment=environment,
        exports_root=Path(exports_root),
    )
    if container is not None and not container.get("host_hostname"):
        context.warn(
            "running in a container without SKELLYBENCH_HOST_HOSTNAME; "
            f"the run id uses the container hostname {host['hostname']!r}"
        )
    if (producer.get("git_dirty")):
        context.warn("the exporter checkout has uncommitted changes; the reports record a diff hash")
    return context


__all__ = ["PRODUCER_NAME", "REPO_ROOT", "RunContext", "capture_run_context", "project_version"]

"""Model reports, lineage checks, sidecar gating, and HTML rebuilds."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rf_detr.identity import RfdetrModelIdentity
from rf_detr.model_report import (
    CHECKPOINT_FORMAT,
    ONNX_FORMAT,
    checkpoint_source,
    download_step,
    onnx_model_block,
    source_model_block,
)
from skellybench import (
    DEFAULT_FAIL_AP,
    DEFAULT_WARN_AP,
    accuracy_entry,
    build_model_report,
    compare_metrics,
    read_model_report,
    scan_family,
    supersede_model_report,
    write_model_report,
)
from skellybench.render import rebuild_all

from .accuracy import AccuracyResult
from .artifacts import ArtifactInfo, CheckpointInfo, graph_outputs
from .run_context import RunContext

LOGGER = logging.getLogger("rfdetr_exporter")


class LineageError(RuntimeError):
    """A reused artifact or checkpoint no longer matches its model report."""


def _creation(ctx: RunContext, *, identity: RfdetrModelIdentity, checkpoint: CheckpointInfo,
              parent: dict[str, Any] | None, steps: Iterable[dict[str, Any]]) -> dict[str, Any]:
    return {
        **ctx.blocks,
        "source": checkpoint_source(identity, sha256=checkpoint.sha256),
        "parent": parent,
        "config_sidecar": None,
        "steps": [dict(step) for step in steps],
    }


def write_source_model_report(
    ctx: RunContext,
    family_dir: Path,
    *,
    checkpoint: CheckpointInfo,
    result: AccuracyResult,
) -> Path | None:
    """Write the source checkpoint report when none exists and the accuracy was measured."""
    identity = checkpoint.identity
    if read_model_report(family_dir, identity.source_subject) is not None:
        return None
    if result.status != "measured":
        ctx.warn(f"model report not written for {identity.source_subject}: accuracy {result.status} ({result.reason})")
        return None
    report = build_model_report(
        report_id=identity.source_subject,
        created_run_id=ctx.run_id,
        model=source_model_block(identity, checkpoint=checkpoint.artifact),
        creation=_creation(ctx, identity=identity, checkpoint=checkpoint, parent=None,
                           steps=[download_step(identity, sha256=checkpoint.sha256)]),
        accuracy_self=accuracy_entry(family_dir, result.json_path),
    )
    return write_model_report(family_dir, report).json


def write_onnx_model_report(
    ctx: RunContext,
    family_dir: Path,
    *,
    info: ArtifactInfo,
    checkpoint: CheckpointInfo,
    self_result: AccuracyResult | None,
    parent_result: AccuracyResult | None,
    warn_ap: float = DEFAULT_WARN_AP,
    fail_ap: float = DEFAULT_FAIL_AP,
) -> dict[str, Any] | None:
    """Write the model report of an artifact this run created. Return it, or ``None`` with a warning."""
    stem = info.spec.stem
    if not info.created:
        return None
    for label, result in (("self", self_result), ("parent", parent_result)):
        if result is None:
            ctx.warn(f"model report not written for {stem}: no {label} accuracy benchmark in this run")
            return None
        if result.status != "measured":
            ctx.warn(f"model report not written for {stem}: {label} accuracy {result.status} ({result.reason})")
            return None
    assert self_result is not None and parent_result is not None
    identity = info.spec.identity
    if info.spec.precision == "fp32":
        parent = {"report_id": identity.source_subject, "format": CHECKPOINT_FORMAT,
                  "filename": checkpoint.path.name, "sha256": checkpoint.sha256}
    else:
        fp32 = identity.artifact_stem(info.spec.batch_size, "fp32")
        parent = {"report_id": fp32, "format": ONNX_FORMAT, "filename": f"{fp32}.onnx", "sha256": info.parent_sha256}
    self_entry = accuracy_entry(family_dir, self_result.json_path)
    parent_entry = accuracy_entry(family_dir, parent_result.json_path)
    comparison = compare_metrics(
        parent_entry["snapshot"]["accuracy"]["metrics"]["values"],
        self_entry["snapshot"]["accuracy"]["metrics"]["values"],
        warn_ap=warn_ap,
        fail_ap=fail_ap,
    )
    report = build_model_report(
        report_id=stem,
        created_run_id=ctx.run_id,
        model=onnx_model_block(
            identity,
            batch_size=info.spec.batch_size,
            precision=info.spec.precision,
            artifact=info.artifact,
            outputs=graph_outputs(info.path),
        ),
        creation=_creation(ctx, identity=identity, checkpoint=checkpoint, parent=parent, steps=info.steps),
        accuracy_self=self_entry,
        accuracy_parent=parent_entry,
        comparison=comparison,
    )
    write_model_report(family_dir, report)
    if comparison["status"] == "fail":
        ctx.warn(f"accuracy comparison failed for {stem}: delta AP {comparison['deltas']['delta_ap']:+.4f}")
    elif comparison["status"] == "warn":
        ctx.warn(f"accuracy comparison warning for {stem}: delta AP {comparison['deltas']['delta_ap']:+.4f}")
    return report


def supersede(ctx: RunContext, family_dir: Path, subjects: Iterable[str]) -> list[str]:
    """Move the current model reports of *subjects* to ``superseded/``. Return the moved subjects."""
    moved = []
    for subject in subjects:
        if supersede_model_report(family_dir, subject) is not None:
            LOGGER.info("superseded model report: %s", subject)
            moved.append(subject)
    return moved


def check_source_checkpoint(
    ctx: RunContext,
    family_dir: Path,
    checkpoint: CheckpointInfo,
    *,
    force: bool,
) -> list[str]:
    """Compare the downloaded checkpoint with its source model report.

    A changed checkpoint stops the run. With ``force``, the source report and every model report of
    that size are superseded instead. Return the superseded subjects.
    """
    identity = checkpoint.identity
    report = read_model_report(family_dir, identity.source_subject)
    if report is None:
        return []
    source = report["creation"]["source"]
    expected_md5 = source.get("md5")
    from rf_detr.identity import checkpoint_provenance

    changed = source.get("sha256") != checkpoint.sha256 or (
        expected_md5 is not None and expected_md5 != checkpoint_provenance(identity)["md5"]
    )
    if not changed:
        return []
    if not force:
        raise LineageError(
            f"the {identity.weights} checkpoint differs from its source model report; "
            "run with --force to supersede the source report and every model made from it"
        )
    descendants = [
        subject
        for subject in scan_family(family_dir).models
        if subject == identity.source_subject or subject.startswith(f"{identity.model_id}_b")
    ]
    moved = supersede(ctx, family_dir, descendants)
    ctx.warn(f"{identity.weights} changed: superseded {', '.join(moved)}")
    return moved


def check_fp16_parent(family_dir: Path, info: ArtifactInfo) -> None:
    """Stop when a reused fp16 artifact's model report names a different fp32 parent."""
    if info.created or info.spec.precision != "fp16":
        return
    report = read_model_report(family_dir, info.spec.stem)
    if report is None:
        return
    recorded = (report["creation"].get("parent") or {}).get("sha256")
    if recorded != info.parent_sha256:
        raise LineageError(
            f"{info.spec.stem} was converted from a different fp32 file than the published "
            f"{info.spec.identity.artifact_stem(info.spec.batch_size, 'fp32')}.onnx; run with --force"
        )


def blocked_artifacts(family_dir: Path) -> dict[str, str]:
    """Return ``{artifact filename: reason}`` for artifacts the sidecar must leave out.

    An artifact is blocked when its own model report or an ancestor's has a failed comparison.
    """
    models = scan_family(family_dir).models
    failed = {
        subject
        for subject, entry in models.items()
        if (entry.payload["accuracy"].get("comparison") or {}).get("status") == "fail"
    }
    blocked: dict[str, str] = {}
    for subject, entry in models.items():
        if entry.payload["model"]["format"] != ONNX_FORMAT:
            continue
        chain = [subject]
        parent = entry.payload["creation"].get("parent")
        while parent and parent.get("report_id") in models and parent["report_id"] not in chain:
            chain.append(parent["report_id"])
            parent = models[parent["report_id"]].payload["creation"].get("parent")
        failing = [name for name in chain if name in failed]
        if failing:
            blocked[entry.payload["model"]["artifact"]["filename"]] = f"accuracy comparison failed for {failing[0]}"
    return blocked


def rebuild_reports(exports_root: str | Path) -> dict[str, int]:
    """Re-render every HTML page from the JSON reports. Never writes JSON."""
    return rebuild_all(exports_root)


__all__ = [
    "LineageError",
    "blocked_artifacts",
    "check_fp16_parent",
    "check_source_checkpoint",
    "rebuild_reports",
    "supersede",
    "write_onnx_model_report",
    "write_source_model_report",
]

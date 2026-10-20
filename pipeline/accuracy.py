"""Accuracy passes: one report per subject, paired by run, images, batch chunks, and device.

Per size and batch, the passes run one after another over the same image list and the same batch
chunks: the source checkpoint (PyTorch), the fp32 ONNX artifact, then the fp16 ONNX artifact.
Each model is freed before the next one loads, so only one model is on the GPU at a time.

Each pass writes its predictions file first, then scores the same stored data, then writes its
accuracy benchmark report.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import time
from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onnx_runtime.inference import run_raw
from onnx_runtime.preprocess import preprocess_batch as onnx_preprocess_batch
from onnx_runtime.session import create_session
from report_core import sha256_file
from rf_detr.benchmark_contract import accuracy_device
from rf_detr.coco_format import convert_python_outputs
from rf_detr.identity import RfdetrModelIdentity
from rf_detr.model_report import accuracy_evaluation, onnx_subject, source_subject
from rf_detr.preprocess import load_image
from rf_detr.preprocess import preprocess_batch as python_preprocess_batch
from rf_detr.python_inference import raw_forward
from skellybench import (
    ScoringError,
    accuracy_protocol,
    benchmark_report_id,
    build_benchmark_report,
    encode_columns,
    ep_slug,
    read_predictions_file,
    score_columns,
    write_benchmark_predictions,
    write_benchmark_report,
)
from skellybench import blocks

from .artifacts import ArtifactInfo, CheckpointInfo
from .devices import TORCH_CUDA, ort_execution, torch_execution
from .run_context import RunContext

LOGGER = logging.getLogger("rfdetr_exporter")
DATASET_NAME = "coco-val2017"


@dataclass(frozen=True)
class AccuracyImages:
    """The images of one accuracy group and the shared ``dataset`` block."""

    paths: tuple[Path, ...]
    dataset: dict[str, Any]


@dataclass(frozen=True)
class AccuracyResult:
    """One accuracy benchmark report written by this run."""

    subject_id: str
    report_id: str
    json_path: Path
    status: str
    reason: str | None = None
    ap: float | None = None


def accuracy_images(
    dataset: Any,
    *,
    batch_size: int,
    limit: int | None,
    annotation_sha256: str,
) -> AccuracyImages:
    """Return the sorted image list, truncated by ``--limit`` and to complete batches."""
    available = sorted(
        path
        for path in Path(dataset.images_dir).iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    paths = available[:limit] if limit is not None else available
    usable = (len(paths) // batch_size) * batch_size
    if usable == 0:
        raise ValueError(f"need at least {batch_size} images for one complete batch")
    paths = paths[:usable]
    selection = "all" if len(paths) == len(available) else (f"first {len(paths)}" + (" (--limit)" if limit else ""))
    names = "\n".join(path.name for path in paths)
    return AccuracyImages(
        paths=tuple(paths),
        dataset={
            "name": DATASET_NAME,
            "annotation_sha256": annotation_sha256,
            "image_list_sha256": hashlib.sha256(names.encode("utf-8")).hexdigest(),
            "images_available": len(available),
            "images_used": len(paths),
            "selection": selection,
            "limit": limit,
        },
    )


class _ColumnBuilder:
    """Collects COCO records batch by batch into typed columns, grouped by image."""

    def __init__(self) -> None:
        self.image_ids: list[int] = []
        self.counts: list[int] = []
        self.categories = array("H")
        self.boxes = array("f")
        self.scores = array("f")

    def add(self, records: Sequence[Mapping[str, Any]], image_ids: Sequence[int]) -> None:
        by_image: dict[int, list[Mapping[str, Any]]] = {int(image_id): [] for image_id in image_ids}
        for record in records:
            by_image[int(record["image_id"])].append(record)
        for image_id in image_ids:
            rows = by_image[int(image_id)]
            self.image_ids.append(int(image_id))
            self.counts.append(len(rows))
            for record in rows:
                self.categories.append(int(record["category_id"]))
                self.boxes.extend(float(value) for value in record["bbox"])
                self.scores.append(float(record["score"]))

    def columns(self):
        uniform = len(set(self.counts)) <= 1
        return encode_columns(
            image_ids=self.image_ids,
            category_ids=self.categories,
            bboxes=self.boxes,
            scores=self.scores,
            per_image=(self.counts[0] if self.counts else 0) if uniform else None,
            counts=None if uniform else self.counts,
        )


@dataclass(frozen=True)
class _PassOutput:
    builder: _ColumnBuilder
    timing: dict[str, float]


def _sync(device: str) -> None:
    if not device.startswith("cuda"):
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timing(preprocess_s: float, inference_s: float, postprocess_s: float, images: int) -> dict[str, float]:
    total = preprocess_s + inference_s + postprocess_s
    return {
        "images_per_second": round(images / total, 3) if total > 0 else 0.0,
        "ms_per_image": round(total * 1000.0 / images, 4) if images else 0.0,
        "preprocess_ms": round(preprocess_s * 1000.0, 3),
        "inference_ms": round(inference_s * 1000.0, 3),
        "postprocess_ms": round(postprocess_s * 1000.0, 3),
        "total_ms": round(total * 1000.0, 3),
    }


def _run_pass(
    paths: Sequence[Path],
    *,
    batch_size: int,
    image_id_by_name: Mapping[str, int],
    target_hw: tuple[int, int],
    device: str,
    preprocess: Callable[[list[Any], int, int], Any],
    infer: Callable[[Any], Any],
    decode: Callable[[Any, list[int], list[tuple[int, int]]], list[dict[str, Any]]],
) -> _PassOutput:
    builder = _ColumnBuilder()
    pre_s = inf_s = post_s = 0.0
    height, width = target_hw
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        images = [load_image(path) for path in batch_paths]
        image_ids = [int(image_id_by_name[path.name]) for path in batch_paths]
        original_sizes = [(image.width, image.height) for image in images]

        started = time.perf_counter()
        batch = preprocess(images, height, width)
        _sync(device)
        pre_s += time.perf_counter() - started

        started = time.perf_counter()
        raw = infer(batch)
        _sync(device)
        inf_s += time.perf_counter() - started

        started = time.perf_counter()
        builder.add(decode(raw, image_ids, original_sizes), image_ids)
        post_s += time.perf_counter() - started
    return _PassOutput(builder, _timing(pre_s, inf_s, post_s, len(paths)))


def _write_report(
    *,
    ctx: RunContext,
    family_dir: Path,
    subject: Mapping[str, Any],
    execution: Mapping[str, Any],
    images: AccuracyImages,
    batch_size: int,
    evaluation: Mapping[str, Any],
    annotation_file: Path,
    output: _PassOutput | None,
    partner_report_id: str,
    reason: str | None = None,
) -> AccuracyResult:
    report_id = benchmark_report_id(
        str(subject["subject_id"]),
        "accuracy",
        str(execution["provider"]["slug"]),
        ctx.run_id,
        batch_size=batch_size if subject.get("batch_agnostic") else None,
    )
    common = {
        "benchmark_type": "accuracy",
        "execution": execution,
        "subject": subject,
        "dataset": images.dataset,
        "protocol": accuracy_protocol(batch_size=batch_size, images=len(images.paths), evaluation=evaluation),
        **ctx.blocks,
    }
    if output is None:
        report = build_benchmark_report(status="unavailable", reason=reason or "pass did not run", **common)
        path = write_benchmark_report(family_dir, report).json
        return AccuracyResult(str(subject["subject_id"]), report_id, path, "unavailable", reason)

    reference = write_benchmark_predictions(
        family_dir, subject_id=str(subject["subject_id"]), report_id=report_id, columns=output.builder.columns()
    )
    performance = {"records": [{"mode": "host", "timing_scope": "end_to_end", "timing": output.timing}]}
    try:
        stored = read_predictions_file(family_dir / reference["filename"])
        scored = score_columns(stored, annotation_file)
    except (ScoringError, ValueError) as exc:
        message = f"scoring failed: {type(exc).__name__}: {exc}"
        report = build_benchmark_report(status="error", reason=message, performance=performance, **common)
        path = write_benchmark_report(family_dir, report).json
        return AccuracyResult(str(subject["subject_id"]), report_id, path, "error", message)
    accuracy = {
        "evaluation": dict(evaluation),
        "metrics": scored.as_metrics_block(),
        "predictions": reference,
        "pair": {"run_id": ctx.run_id, "partner_report_id": partner_report_id},
    }
    report = build_benchmark_report(status="measured", performance=performance, accuracy=accuracy, **common)
    path = write_benchmark_report(family_dir, report).json
    return AccuracyResult(str(subject["subject_id"]), report_id, path, "measured", ap=scored.metrics["ap"])


def _unavailable_execution(ctx: RunContext, *, torch_pass: bool, reason: str) -> dict[str, Any]:
    """An execution block for a pass whose device could not start."""
    label = "PyTorch CUDA" if torch_pass else "CUDA"
    key = TORCH_CUDA if torch_pass else "cuda"
    return blocks.build_execution(
        host=ctx.host,
        runtime="pytorch" if torch_pass else "onnxruntime",
        runtime_version=None,
        provider_key=key,
        provider_slug=ep_slug(key),
        provider_label=label,
        ep_name="torch cuda:0" if torch_pass else "CUDAExecutionProvider",
        device_kind="gpu",
        device_name=f"cuda:0 ({reason})",
    )


def partner_ids(identity: RfdetrModelIdentity, batch_size: int, run_id: str, precisions: Sequence[str]) -> dict[str, str]:
    """Return ``{subject id: partner report id}`` for one size and batch."""
    source_id = benchmark_report_id(identity.source_subject, "accuracy", ep_slug(TORCH_CUDA), run_id, batch_size=batch_size)
    fp32 = identity.artifact_stem(batch_size, "fp32")
    fp32_id = benchmark_report_id(fp32, "accuracy", "cuda", run_id)
    partners = {identity.source_subject: fp32_id, fp32: source_id}
    if "fp16" in precisions:
        partners[identity.artifact_stem(batch_size, "fp16")] = fp32_id
    return partners


def run_source_passes(
    identity: RfdetrModelIdentity,
    *,
    ctx: RunContext,
    family_dir: Path,
    checkpoint: CheckpointInfo,
    batch_sizes: Sequence[int],
    images_by_batch: Mapping[int, AccuracyImages],
    image_id_by_name: Mapping[str, int],
    annotation_file: Path,
    load_model: Callable[[str], Any],
    partners: Mapping[int, Mapping[str, str]],
) -> dict[int, AccuracyResult]:
    """Load the source checkpoint once, run its pass for each batch size, then free it."""
    device = accuracy_device()
    torch_device = str(device["torch_device"])
    evaluation = accuracy_evaluation(identity)
    results: dict[int, AccuracyResult] = {}
    model = None
    reason = None
    try:
        model = load_model(torch_device)
    except Exception as exc:
        reason = f"source model could not load on {torch_device}: {type(exc).__name__}: {exc}"
        LOGGER.warning("%s", reason)
    try:
        for batch_size in batch_sizes:
            subject = source_subject(identity, batch_size=batch_size, checkpoint=checkpoint.artifact)
            output = None
            pass_reason = reason
            execution = None
            if model is not None:
                try:
                    output = _run_pass(
                        images_by_batch[batch_size].paths,
                        batch_size=batch_size,
                        image_id_by_name=image_id_by_name,
                        target_hw=identity.target_hw,
                        device=torch_device,
                        preprocess=python_preprocess_batch,
                        infer=lambda batch: raw_forward(model, batch, device=torch_device),
                        decode=lambda raw, ids, sizes: convert_python_outputs(
                            raw,
                            image_ids=ids,
                            original_sizes=sizes,
                            threshold=0.0,
                            num_select=identity.num_select,
                            background_class_id=identity.decode_background,
                        ),
                    )
                    execution = torch_execution(ctx.host, device_index=int(device["index"]))
                except Exception as exc:
                    pass_reason = f"source pass failed: {type(exc).__name__}: {exc}"
                    LOGGER.warning("%s", pass_reason)
                    output = None
            if execution is None:
                execution = _unavailable_execution(ctx, torch_pass=True, reason="unavailable")
            results[batch_size] = _write_report(
                ctx=ctx,
                family_dir=family_dir,
                subject=subject,
                execution=execution,
                images=images_by_batch[batch_size],
                batch_size=batch_size,
                evaluation=evaluation,
                annotation_file=annotation_file,
                output=output,
                partner_report_id=partners[batch_size][identity.source_subject],
                reason=pass_reason,
            )
    finally:
        model = None
        _free_gpu()
    return results


def run_onnx_pass(
    info: ArtifactInfo,
    *,
    ctx: RunContext,
    family_dir: Path,
    images: AccuracyImages,
    image_id_by_name: Mapping[str, int],
    annotation_file: Path,
    partner_report_id: str,
    plugin_paths: Mapping[str, str] | None = None,
) -> AccuracyResult:
    """Run one ONNX artifact on the accuracy device, then free its session."""
    from onnx_runtime.convert_rf_detr_coco import convert_rfdetr_coco

    identity = info.spec.identity
    batch_size = info.spec.batch_size
    device = accuracy_device()
    subject = onnx_subject(identity, batch_size=batch_size, precision=info.spec.precision, artifact=info.artifact)
    evaluation = accuracy_evaluation(identity)
    provider_key = "cuda" if device.get("type") == "cuda" else "cpu"
    device_index = int(device.get("index", 0))
    bundle = None
    output = None
    execution = None
    reason = None
    try:
        bundle = create_session(
            info.path,
            provider=provider_key,
            device_id=device_index,
            precision=info.spec.precision,
            batch_size=batch_size,
            plugin_paths=plugin_paths,
            run_first_inference=False,
            strict=True,
        )
        session = bundle.session
        output = _run_pass(
            images.paths,
            batch_size=batch_size,
            image_id_by_name=image_id_by_name,
            target_hw=identity.target_hw,
            device=str(device["torch_device"]),
            preprocess=onnx_preprocess_batch,
            infer=lambda batch: run_raw(session, batch),
            decode=lambda raw, ids, sizes: convert_rfdetr_coco(
                raw,
                image_ids=ids,
                original_sizes=sizes,
                threshold=0.0,
                num_select=identity.num_select,
                background_class_id=identity.decode_background,
            ),
        )
        execution = ort_execution(ctx.host, provider_key, bundle=bundle, device_id=device_index)
    except Exception as exc:
        reason = f"ONNX {device.get('ort_provider')} pass failed: {type(exc).__name__}: {exc}"
        LOGGER.warning("%s", reason)
        output = None
    finally:
        bundle = None
        _free_gpu()
    if execution is None:
        execution = _unavailable_execution(ctx, torch_pass=False, reason="unavailable")
    return _write_report(
        ctx=ctx,
        family_dir=family_dir,
        subject=subject,
        execution=execution,
        images=images,
        batch_size=batch_size,
        evaluation=evaluation,
        annotation_file=annotation_file,
        output=output,
        partner_report_id=partner_report_id,
        reason=reason,
    )


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - torch is optional for this cleanup
        pass


def annotation_sha256(annotation_file: str | Path) -> str:
    return sha256_file(annotation_file)


__all__ = [
    "AccuracyImages",
    "AccuracyResult",
    "accuracy_images",
    "annotation_sha256",
    "partner_ids",
    "run_onnx_pass",
    "run_source_passes",
]

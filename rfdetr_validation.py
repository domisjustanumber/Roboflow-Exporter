"""COCO ``val2017`` validation against a PyTorch baseline.

Two sweeps produce comparable numbers:

``validate_source_baseline``
    Runs ``RFDETR.predict()`` on **CUDA 0** over the split, chunked to exactly the artifact's static
    batch so the baseline and the ONNX artifact see identical tensor shapes. Cached per
    ``(size, batch)`` because a full matrix would otherwise repeat it for every precision.

``validate_onnx_artifact``
    Runs the ONNX artifact under ONNX Runtime and decodes with
    ``rfdetr.export._runtime.decode.decode_detections``, i.e. the same numpy decoder ``rfdetr``'s own
    benchmark uses. No public decoder exists, so the private import is isolated in
    :func:`_load_decoder` and pinned by a guard test.

Both sweeps score through ``CocoEvaluator`` from ``rfdetr.evaluation.coco_eval`` and record all
twelve COCO statistics. ``fp32`` is the **control**: torch ``PostProcess`` and numpy
``decode_detections`` are different implementations, so any AP gap on fp32 is a decode mismatch, not
precision loss. Callers must check fp32 first -- see ``FP32_MAX_ABS_AP_DELTA`` / ``FP32_FAIL_...``.

Deliberate choices:

* ``device="cuda:0"`` is explicit to match ``rfdetr.export.benchmark.main``. CUDA is required for
  this baseline; it never silently falls back to CPU.
* ``threshold`` defaults to ``0.001`` so ``COCOeval`` performs the ranking; the per-image
  ``max_dets=100`` cap inside ``COCOeval`` keeps the detections budget honest.
* Images are decoded once per batch into a ``PIL.Image`` and shared by both paths, avoiding the
  unclosed handles ``predict(paths)`` leaves behind on Windows.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

from rfdetr_coco_dataset import CocoValDataset, image_paths
from rfdetr_onnx_preprocess import (
    RFDetrInputContract,
    cpu_normalize_rgb_nchw_0_255,
    graph_batch_size,
    infer_rfdetr_input_contract,
    preprocess_to_nchw_0_255,
)
from rfdetr_report import TimingSplit, images_per_second
from rfdetr_sidecar import RfdetrModelIdentity

BASELINE_DEVICE = "cuda:0"
DEFAULT_THRESHOLD = 0.001
DEFAULT_MAX_DETS = 100
BASELINE_CACHE_LABEL = "fp32_cuda0_coco_val2017"
BASELINE_CACHE_SUFFIX = ".report.json"

FP32_MAX_ABS_AP_DELTA = 0.01
"""Decode-path tolerance for the fp32 control."""

FP32_FAIL_ABS_AP_DELTA = 0.05
"""Above this the torch/numpy decode paths disagree structurally; quantization deltas are meaningless."""

COCO_STAT_KEYS: tuple[str, ...] = (
    "ap",
    "ap50",
    "ap75",
    "ap_small",
    "ap_medium",
    "ap_large",
    "ar1",
    "ar10",
    "ar100",
    "ar_small",
    "ar_medium",
    "ar_large",
)
"""``COCOeval.stats[0..11]`` with unambiguous names.

There is no overall-AR slot -- ``AR100`` is the closest thing and is named explicitly rather than
published as a bare ``ar``.
"""


# --------------------------------------------------------------------------- small utilities


def sha256_file(path: str | Path) -> str:
    """sha256 of a file, memoised on ``(path, mtime, size)`` above a small-file threshold.

    Hashing ~130 MB of weights once per size instead of once per artifact matters: the matrix has
    three precisions per (size, batch). Small files are hashed uncached so a same-size rewrite that
    lands inside the filesystem timestamp granularity cannot return a stale digest.
    """
    resolved = Path(path).resolve()
    stat = resolved.stat()
    if stat.st_size < _HASH_CACHE_MIN_BYTES:
        return _sha256_uncached(str(resolved))
    return _sha256_cached(str(resolved), stat.st_mtime_ns, stat.st_size)


_HASH_CACHE_MIN_BYTES = 1024 * 1024

_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def _sha256_uncached(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_cached(path: str, mtime_ns: int, size: int) -> str:
    key = (path, mtime_ns, size)
    cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached
    value = _sha256_uncached(path)
    _HASH_CACHE[key] = value
    return value


def count_val_images(images_dir: str | Path) -> int:
    directory = Path(images_dir)
    return sum(
        1 for path in directory.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )


def compute_drop_last_stats(num_images: int, batch_size: int) -> dict[str, Any]:
    """How many images a static batch actually evaluates."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    evaluated = (num_images // batch_size) * batch_size
    return {
        "num_images": num_images,
        "batch_size": batch_size,
        "images_evaluated": evaluated,
        "images_dropped": num_images - evaluated,
        "drop_last": bool(num_images % batch_size),
    }


def iter_complete_batches(items: Sequence[Any], batch_size: int) -> Iterator[Sequence[Any]]:
    """Yield only full batches; a trailing partial batch is dropped."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    for start in range(0, len(items) - batch_size + 1, batch_size):
        yield items[start : start + batch_size]


def get_onnx_static_batch_size(path: str | Path) -> int:
    """Static batch size of an ONNX artifact (delegates to the preprocess module)."""
    return graph_batch_size(path)


def load_rgb_image(path: str | Path) -> Any:
    """Fully decode a JPEG into a detached RGB ``PIL.Image``.

    ``RFDETR.predict(paths)`` opens images with ``Image.open`` and never closes them; on Windows a
    5,000-image sweep risks handle exhaustion. Decoding here also guarantees the baseline and the
    ONNX path read identical pixels.
    """
    from PIL import Image

    with Image.open(path) as handle:
        handle.load()
        return handle.convert("RGB")


def _load_decoder() -> Any:
    """Import the numpy decoder, failing with an actionable message if rfdetr moved it."""
    try:
        from rfdetr.export._runtime.decode import decode_detections
    except ImportError as exc:  # pragma: no cover - guard
        raise RuntimeError(
            "rfdetr.export._runtime.decode.decode_detections is unavailable in rfdetr "
            f"{_package_version('rfdetr')}; the ONNX validation path depends on it. "
            "Pin rfdetr to a version that still provides it."
        ) from exc
    return decode_detections


def _load_evaluator() -> Any:
    """Import ``CocoEvaluator`` from the module that defines it.

    ``rfdetr.evaluation``'s ``__init__`` only exports keypoint symbols.
    """
    try:
        from rfdetr.evaluation.coco_eval import CocoEvaluator
    except ImportError as exc:  # pragma: no cover - guard
        raise RuntimeError(
            "rfdetr.evaluation.coco_eval.CocoEvaluator is unavailable in rfdetr "
            f"{_package_version('rfdetr')}"
        ) from exc
    return CocoEvaluator


def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:  # pragma: no cover
        return "not installed"


# --------------------------------------------------------------------------- result plumbing


@dataclass(frozen=True)
class ValidationResult:
    """Metrics plus provenance for one sweep."""

    metrics: dict[str, float]
    fps: float
    timings: dict[str, float]
    meta: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        payload = dict(self.meta)
        payload.update(
            {
                "metrics": {key: round(value, 6) for key, value in self.metrics.items()},
                "fps": round(self.fps, 3),
                "timings": self.timings,
            }
        )
        return payload


def metrics_from_stats(stats: Sequence[float]) -> dict[str, float]:
    """Map ``COCOeval``'s twelve stats onto :data:`COCO_STAT_KEYS`."""
    if len(stats) < len(COCO_STAT_KEYS):
        raise ValueError(f"expected {len(COCO_STAT_KEYS)} COCO stats, got {len(stats)}")
    return {key: float(value) for key, value in zip(COCO_STAT_KEYS, stats, strict=False)}


# --------------------------------------------------------------------------- context


@dataclass(frozen=True)
class ValidationContext:
    """Everything both sweeps need, resolved once per run."""

    identity: RfdetrModelIdentity
    dataset: CocoValDataset
    batch_size: int
    weights_path: Path
    weights_sha256: str
    annotation_sha256: str
    image_id_by_name: Mapping[str, int]
    paths: tuple[Path, ...]
    threshold: float = DEFAULT_THRESHOLD
    max_dets: int = DEFAULT_MAX_DETS
    limit: int | None = None
    """Optional cap on evaluated images.

    A truncated run is *not* comparable to a full one, so the cap is part of the baseline cache key
    (otherwise a short baseline would be silently reused for a full sweep) and is written into every
    report.
    """

    @property
    def truncated(self) -> bool:
        return self.limit is not None

    @property
    def num_select(self) -> int:
        return self.identity.num_select

    def image_id_for(self, path: Path) -> int:
        try:
            return self.image_id_by_name[path.name]
        except KeyError:
            raise KeyError(f"{path.name} is not listed in {self.dataset.annotation_file}") from None


def build_context(
    identity: RfdetrModelIdentity,
    dataset: CocoValDataset,
    *,
    batch_size: int,
    weights_path: str | Path,
    image_id_by_name: Mapping[str, int],
    threshold: float = DEFAULT_THRESHOLD,
    max_dets: int = DEFAULT_MAX_DETS,
    limit: int | None = None,
) -> ValidationContext:
    """Assemble a :class:`ValidationContext` for one (size, batch) pair."""
    paths = tuple(image_paths(dataset))
    if not paths:
        raise ValueError(f"no images found in {dataset.images_dir}")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        paths = paths[:limit]
    return ValidationContext(
        identity=identity,
        dataset=dataset,
        batch_size=batch_size,
        weights_path=Path(weights_path).resolve(),
        weights_sha256=sha256_file(weights_path),
        annotation_sha256=sha256_file(dataset.annotation_file),
        image_id_by_name=image_id_by_name,
        paths=paths,
        threshold=threshold,
        max_dets=max_dets,
        limit=limit,
    )


# --------------------------------------------------------------------------- baseline cache


def baseline_cache_path(cache_root: str | Path, size_key: str, batch_size: int) -> Path:
    root = Path(cache_root).resolve()
    return root / f"{size_key}.{BASELINE_CACHE_LABEL}_b{batch_size}{BASELINE_CACHE_SUFFIX}"


def build_baseline_key(context: ValidationContext) -> dict[str, Any]:
    """Full cache key; stored *inside* the JSON because the filename does not encode it."""
    return {
        "size_key": context.identity.size_key,
        "resolution": context.identity.resolution,
        "batch_size": context.batch_size,
        "weights_sha256": context.weights_sha256,
        "rfdetr_version": _package_version("rfdetr"),
        "torch_version": _package_version("torch"),
        "device": BASELINE_DEVICE,
        "annotation_sha256": context.annotation_sha256,
        "threshold": context.threshold,
        "max_dets": context.max_dets,
        "num_select": context.num_select,
        "decode_background": context.identity.decode_background,
        "image_count": len(context.paths),
        "limit": context.limit,
    }


def read_cached_baseline(cache_file: str | Path, expected_key: Mapping[str, Any]) -> ValidationResult | None:
    """Return the cached baseline only when its recorded key matches ``expected_key`` exactly."""
    path = Path(cache_file)
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (json.JSONDecodeError, OSError):
        return None

    if payload.get("key") != dict(expected_key):
        return None
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return None
    return ValidationResult(
        metrics={key: float(value) for key, value in metrics.items()},
        fps=float(payload.get("fps", 0.0)),
        timings=dict(payload.get("timings") or {}),
        meta={**dict(payload.get("meta") or {}), "cached": True},
    )


def store_cached_baseline(
    cache_file: str | Path,
    key: Mapping[str, Any],
    result: ValidationResult,
) -> Path:
    path = Path(cache_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "key": dict(key),
        "metrics": {name: float(value) for name, value in result.metrics.items()},
        "fps": result.fps,
        "timings": result.timings,
        "meta": {k: v for k, v in result.meta.items() if k != "cached"},
    }
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- shared plumbing


def _new_evaluator(context: ValidationContext, coco_gt: Any) -> Any:
    evaluator_cls = _load_evaluator()
    return evaluator_cls(coco_gt, ["bbox"], max_dets=context.max_dets, log_summary=False)


def _finalise(evaluator: Any) -> dict[str, float]:
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    stats = evaluator.coco_eval["bbox"].stats
    return metrics_from_stats(np.asarray(stats, dtype=np.float64).tolist())


def _validation_meta(
    context: ValidationContext,
    *,
    method: str,
    device: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    identity = context.identity
    meta: dict[str, Any] = {
        "method": method,
        "dataset": context.dataset.as_dict(),
        "size_key": identity.size_key,
        "resolution": identity.resolution,
        "batch_size": context.batch_size,
        "threshold": context.threshold,
        "max_dets": context.max_dets,
        "num_select": context.num_select,
        "decode_background": identity.decode_background,
        "device": device,
        "limit": context.limit,
        "truncated": context.truncated,
        **compute_drop_last_stats(len(context.paths), context.batch_size),
    }
    if extra:
        meta.update(extra)
    return meta


def assert_model_device(model: Any, *, device: str, label: str) -> None:
    """Fail unless the model and every parameter live on the requested device.

    ``RFDETR.model`` is a ``ModelContext`` wrapper (``.device`` plus an inner ``LWDETR`` module), not
    an ``nn.Module``, so both are inspected.
    """
    context = model.model
    devices: set[str] = set()

    declared = getattr(context, "device", None)
    if declared is not None:
        devices.add(str(declared))

    inner = getattr(context, "model", None)
    if inner is None and hasattr(context, "parameters"):
        inner = context
    if inner is not None and hasattr(inner, "parameters"):
        devices.update(str(parameter.device) for parameter in inner.parameters())

    unexpected = sorted(actual for actual in devices if actual != device)
    if not devices or unexpected:
        raise RuntimeError(
            f"{label} is on {sorted(devices)}, not {device}; refusing to run on a different device"
        )


def assert_cpu_model(model: Any, *, label: str) -> None:
    """Fail unless the model and every parameter live on CPU."""
    assert_model_device(model, device="cpu", label=label)


# --------------------------------------------------------------------------- baseline sweep


def validate_source_baseline(
    context: ValidationContext,
    *,
    coco_gt: Any,
    cache_root: str | Path,
    force: bool = False,
) -> ValidationResult:
    """Score the PyTorch model on CUDA 0, memoised per ``(size, batch)``.

    Chunking is mandatory: ``predict()`` stacks every supplied image into one tensor and runs a
    single forward pass, so passing all 5,000 paths at once exhausts memory. The chunk size equals
    the artifact's static batch.
    """
    key = build_baseline_key(context)
    cache_file = baseline_cache_path(cache_root, context.identity.size_key, context.batch_size)
    if not force:
        cached = read_cached_baseline(cache_file, key)
        if cached is not None:
            return cached

    import torch  # local import: keeps module import light for hermetic tests

    if not torch.cuda.is_available():
        raise RuntimeError("the RF-DETR source baseline requires CUDA on device cuda:0")

    identity = context.identity
    model = identity.model_cls(pretrain_weights=str(context.weights_path), device=BASELINE_DEVICE)

    evaluator = _new_evaluator(context, coco_gt)
    decode_ms = 0.0
    inference_ms = 0.0
    post_ms = 0.0
    evaluated_images = 0

    for batch_paths in iter_complete_batches(context.paths, context.batch_size):
        start = time.perf_counter()
        images = [load_rgb_image(path) for path in batch_paths]
        decode_ms += (time.perf_counter() - start) * 1000.0

        torch.cuda.synchronize(BASELINE_DEVICE)
        start = time.perf_counter()
        detections = model.predict(
            images,
            threshold=context.threshold,
            shape=identity.target_hw,
            include_source_image=False,
        )
        torch.cuda.synchronize(BASELINE_DEVICE)
        assert_model_device(model, device=BASELINE_DEVICE, label=f"baseline {identity.model_id}")
        inference_ms += (time.perf_counter() - start) * 1000.0
        if not isinstance(detections, list):
            detections = [detections]

        start = time.perf_counter()
        chunk: dict[int, dict[str, Any]] = {}
        for path, detection in zip(batch_paths, detections, strict=True):
            image_id = context.image_id_for(path)
            payload = _detections_to_torch(detection, torch)
            # Every evaluated image id must reach the evaluator, even with zero detections:
            # params.imgIds is derived from the ids passed to update().
            chunk[image_id] = payload
        evaluator.update(chunk)
        evaluated_images += len(batch_paths)
        post_ms += (time.perf_counter() - start) * 1000.0

    metrics = _finalise(evaluator)
    timings = TimingSplit(preprocess_ms=decode_ms, inference_ms=inference_ms, postprocess_ms=post_ms)
    result = ValidationResult(
        metrics=metrics,
        fps=images_per_second(evaluated_images, timings.total_ms),
        timings=timings.as_dict(),
        meta=_validation_meta(
            context,
            method="pytorch_predict",
            device=BASELINE_DEVICE,
            extra={
                "timing_scope": "end_to_end_including_decode",
                "images_evaluated": evaluated_images,
                "cached": False,
            },
        ),
    )
    store_cached_baseline(cache_file, key, result)
    return result


def _detections_to_torch(detection: Any, torch: Any) -> dict[str, Any]:
    """Convert a ``supervision.Detections`` into the torch tensors ``CocoEvaluator`` requires."""
    if detection is None or len(detection) == 0:
        return {}
    boxes = np.asarray(detection.xyxy, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(detection.confidence, dtype=np.float32).reshape(-1)
    class_id = detection.class_id
    if class_id is None:
        return {}
    labels = np.asarray(class_id, dtype=np.int64).reshape(-1)
    return {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32),
        "scores": torch.as_tensor(scores, dtype=torch.float32),
        "labels": torch.as_tensor(labels, dtype=torch.int64),
    }


# --------------------------------------------------------------------------- ONNX sweep


def _preprocess_batch(
    images: Sequence[Any],
    identity: RfdetrModelIdentity,
    contract: RFDetrInputContract,
) -> np.ndarray:
    height, width = identity.target_hw
    arrays = [preprocess_to_nchw_0_255(image, height, width) for image in images]
    stacked = np.concatenate(arrays, axis=0)
    if contract is RFDetrInputContract.FLOAT_RGB_NCHW_0_255:
        return stacked
    if contract is RFDetrInputContract.PRE_NORMALIZED:
        return cpu_normalize_rgb_nchw_0_255(stacked)
    raise NotImplementedError(f"validation does not support the {contract.value!r} input contract")


def validate_onnx_artifact(
    context: ValidationContext,
    artifact_path: str | Path,
    *,
    coco_gt: Any,
) -> ValidationResult:
    """Score a CUDA ONNX session with the numpy decode path used by RF-DETR's own benchmark."""
    import torch
    from onnx_runtime.providers import resolve_provider, unregister_provider
    from onnx_runtime.session import create_session

    artifact = Path(artifact_path)
    decode_detections = _load_decoder()

    resolution = resolve_provider("cuda")
    if not resolution.available:
        unregister_provider("cuda", resolution)
        raise RuntimeError(f"CUDAExecutionProvider is unavailable: {resolution.reason}")

    session = None
    bundle = None
    try:
        bundle = create_session(
            artifact,
            provider="cuda",
            device_id=0,
            batch_size=context.batch_size,
            resolution=resolution,
            run_first_inference=False,
            strict=True,
        )
        session = bundle.session
        contract = infer_rfdetr_input_contract(session, path=artifact)
        graph_batch = get_onnx_static_batch_size(artifact)
        if graph_batch != context.batch_size:
            raise RuntimeError(f"{artifact.name} has static batch {graph_batch}, expected {context.batch_size}")

        input_name = bundle.input_name
        output_index = {
            output.name: index for index, output in enumerate(session.get_outputs())
        }
        missing = {"dets", "labels"} - output_index.keys()
        if missing:
            raise RuntimeError(f"{artifact.name} is missing outputs {sorted(missing)}")

        evaluator = _new_evaluator(context, coco_gt)
        preprocess_ms = 0.0
        inference_ms = 0.0
        postprocess_ms = 0.0
        evaluated_images = 0
        identity = context.identity

        for batch_paths in iter_complete_batches(context.paths, context.batch_size):
            start = time.perf_counter()
            images = [load_rgb_image(path) for path in batch_paths]
            original_sizes = [(image.width, image.height) for image in images]
            batch_array = _preprocess_batch(images, identity, contract)
            preprocess_ms += (time.perf_counter() - start) * 1000.0

            torch.cuda.synchronize(BASELINE_DEVICE)
            start = time.perf_counter()
            raw_outputs = session.run(None, {input_name: batch_array})
            torch.cuda.synchronize(BASELINE_DEVICE)
            inference_ms += (time.perf_counter() - start) * 1000.0

            start = time.perf_counter()
            boxes_cwh = raw_outputs[output_index["dets"]]
            logits = raw_outputs[output_index["labels"]]
            chunk: dict[int, dict[str, Any]] = {}
            for row, (path, (original_width, original_height)) in enumerate(
                zip(batch_paths, original_sizes, strict=True)
            ):
                # image_size is the ORIGINAL (width, height): the decoder scales normalized cxcywh to
                # original pixels and clips to these bounds. Passing the square resize size corrupts
                # every box.
                decoded = decode_detections(
                    boxes_cwh[row],
                    logits[row],
                    image_size=(original_width, original_height),
                    threshold=context.threshold,
                    num_select=context.num_select,
                    background_class_id=identity.decode_background,
                )
                chunk[context.image_id_for(path)] = _decoded_to_torch(decoded, torch)
            evaluator.update(chunk)
            evaluated_images += len(batch_paths)
            postprocess_ms += (time.perf_counter() - start) * 1000.0

        metrics = _finalise(evaluator)
        timings = TimingSplit(
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            postprocess_ms=postprocess_ms,
        )
        return ValidationResult(
            metrics=metrics,
            fps=images_per_second(evaluated_images, timings.total_ms),
            timings=timings.as_dict(),
            meta=_validation_meta(
                context,
                method="onnxruntime_decode_detections",
                device=BASELINE_DEVICE,
                extra={
                    "input_contract": contract.value,
                    "timing_scope": "split_preprocess_inference_postprocess",
                    "images_evaluated": evaluated_images,
                    "artifact": str(artifact),
                },
            ),
        )
    finally:
        session = None
        bundle = None
        import gc

        gc.collect()
        unregister_provider("cuda", resolution)


def _decoded_to_torch(decoded: Any, torch: Any) -> dict[str, Any]:
    boxes = np.asarray(decoded.xyxy, dtype=np.float32).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return {}
    scores = np.asarray(decoded.confidence, dtype=np.float32).reshape(-1)
    labels = np.asarray(decoded.class_id, dtype=np.int64).reshape(-1)
    return {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32),
        "scores": torch.as_tensor(scores, dtype=torch.float32),
        "labels": torch.as_tensor(labels, dtype=torch.int64),
    }


# --------------------------------------------------------------------------- comparison


def compare_metrics(
    baseline: Mapping[str, float],
    converted: Mapping[str, float],
) -> dict[str, float]:
    """Signed deltas (``converted - baseline``) for every metric present in both."""
    return {
        f"delta_{key}": float(converted[key]) - float(baseline[key])
        for key in COCO_STAT_KEYS
        if key in baseline and key in converted
    }


def assess_delta(
    baseline: Mapping[str, float],
    converted: Mapping[str, float],
    *,
    is_control: bool,
) -> dict[str, Any]:
    """Summarise an AP delta, applying the stricter control threshold when ``is_control``."""
    delta = float(converted.get("ap", float("nan"))) - float(baseline.get("ap", float("nan")))
    limit = FP32_MAX_ABS_AP_DELTA if is_control else None
    fail_limit = FP32_FAIL_ABS_AP_DELTA if is_control else None

    status = "ok"
    if limit is not None and abs(delta) > FP32_FAIL_ABS_AP_DELTA:
        status = "fail"
    elif limit is not None and abs(delta) > limit:
        status = "warn"
    return {
        "delta_ap": round(delta, 6),
        "control": is_control,
        "tolerance": limit,
        "fail_threshold": fail_limit,
        "status": status,
    }

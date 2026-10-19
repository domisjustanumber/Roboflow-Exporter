"""Export RF-DETR (Nano/Small/Medium/Large) to ONNX at fp32 and fp16.

The run is a matrix: every selected size x batch size x precision. Each variant is materialised
into a family directory, structurally validated, scored against a PyTorch baseline on COCO
``val2017`` and described by a JSON/HTML report; the run then writes one ``rfdetr.yaml`` sidecar and
one aggregate overview.

Pipeline per (size, batch):

1. ``build/raw/<stem>.onnx``          -- ``model.export()``, fixed batch, opset 17, CPU.
2. ``build/<stem>.onnx``              -- Tier-1 in-graph normalization prepended (the fp32 artifact).
3. ``<exports>/.../<stem>.onnx``      -- fp32 copy, or a float16 conversion of the staged graph.

Staging is a cache (rebuilt only when missing); ``--force`` re-materialises variants from it. Delete
``build/`` to force a genuine re-export.

INT8 was implemented and removed: static QDQ quantization cost ~0.10 AP *and* ~25% more inference
time on CPU, and no PTQ knob recovered it. See the README section "Why int8 was dropped".
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rfdetr_benchmark import (
    MODES,
    PROVIDER_ORDER,
    BenchmarkProtocol,
    benchmark_artifact,
    detect_hardware,
    protocol_from_args,
    select_images,
)
from rfdetr_coco_dataset import (
    CocoDatasetError,
    CocoValDataset,
    ensure_coco_val_dataset,
    image_paths,
)
from rfdetr_onnx_preprocess import (
    RFDetrInputContract,
    apply_in_graph_preprocess,
    assert_fixed_batch,
)
from rfdetr_precision import export_fp16
from rfdetr_report import (
    BENCHMARK_SECTION,
    CONVERTED_SECTION,
    PYTORCH_BACKEND,
    benchmark_record,
    build_report_payload,
    format_filesize,
    iso_now,
    merge_report_payload,
    project_version,
    read_report,
    report_html_path,
    report_json_path,
    rewrite_report_html,
    utc_now,
    write_overview,
    write_report,
    write_report_html,
)
from rfdetr_sidecar import (
    PRECISIONS,
    RGB_MEAN,
    RGB_STD,
    SIDECAR_FILENAME,
    SIZE_ORDER,
    RfdetrModelIdentity,
    ensure_weights,
    export_dir,
    identity_for,
    write_family_sidecar,
)
from rfdetr_validation import (
    ValidationContext,
    ValidationResult,
    assess_delta,
    assert_cpu_model,
    build_context,
    compare_metrics,
    load_rgb_image,
    sha256_file,
    validate_onnx_artifact,
    validate_source_baseline,
)

LOGGER = logging.getLogger("rfdetr_exporter")

EXPORTS_ROOT_DEFAULT = Path("exports")
BUILD_ROOT_DEFAULT = Path("build")
CACHE_ROOT_DEFAULT = Path("model_cache")

DEFAULT_BATCH_SIZE = 1
"""b1 is the common ONNX consumer shape.

Deliberately different from the Ultralytics exporter's ``DEFAULT_BATCH_SIZE = 2``: that repo has a
"publish batch" concept this one does not.
"""

DEFAULT_PRECISIONS: tuple[str, ...] = ("fp16",)
"""Matches the reference's ``_selected_precisions`` fallback when no precision flag is given."""

OPSET_VERSION = 17
CONTROL_PRECISION = "fp32"


# --------------------------------------------------------------------------- parsing


def _parse_list(
    value: str,
    *,
    cast: Callable[[str], Any] = str,
    valid: Iterable[Any] | None = None,
    name: str = "value",
) -> list[Any]:
    """Parse ``a,b`` or ``[a, b]`` into an order-preserving, de-duplicated list."""
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    tokens = [token.strip() for token in text.split(",") if token.strip()]
    if not tokens:
        raise ValueError(f"{name} must not be empty")

    allowed = list(valid) if valid is not None else None
    parsed: list[Any] = []
    for token in tokens:
        try:
            item = cast(token)
        except (TypeError, ValueError):
            raise ValueError(f"{name} has an invalid value {token!r}") from None
        if allowed is not None and item not in allowed:
            raise ValueError(f"{name} has an invalid value {token!r}; expected one of {allowed}")
        if item not in parsed:
            parsed.append(item)
    return parsed


def _parse_sizes(value: str) -> list[str]:
    return [size for size in SIZE_ORDER if size in _parse_list(value, valid=SIZE_ORDER, name="--sizes")]


def _parse_batches(value: str) -> list[int]:
    batches = _parse_list(value, cast=int, name="--batch")
    invalid = [batch for batch in batches if batch < 1]
    if invalid:
        raise ValueError(f"--batch must be >= 1, got {invalid}")
    return batches


def _selected_precisions(args: argparse.Namespace) -> list[str]:
    requested = [precision for precision in PRECISIONS if getattr(args, precision, False)]
    if not requested:
        return list(DEFAULT_PRECISIONS)
    return [precision for precision in PRECISIONS if precision in requested]


def _parse_benchmark_providers(value: str | None) -> list[str]:
    if not value:
        return []
    requested = _parse_list(
        value,
        valid=(*PROVIDER_ORDER, "all"),
        name="--benchmark-providers",
    )
    if "all" in requested:
        return list(PROVIDER_ORDER)
    return [provider for provider in PROVIDER_ORDER if provider in requested]


def _parse_benchmark_modes(value: str) -> list[str]:
    requested = _parse_list(value, valid=(*MODES, "both"), name="--benchmark-modes")
    if "both" in requested:
        return list(MODES)
    return [mode for mode in MODES if mode in requested]


def _parse_ep_plugins(values: Sequence[str]) -> dict[str, str]:
    plugins: dict[str, str] = {}
    for value in values:
        name, separator, path = value.partition("=")
        name = name.strip()
        path = path.strip()
        if not separator or not name or not path:
            raise ValueError(
                f"--benchmark-ep-plugin expects NAME=PATH, got {value!r}"
            )
        if name not in PROVIDER_ORDER:
            raise ValueError(
                f"--benchmark-ep-plugin has an unknown provider {name!r}; "
                f"expected one of {list(PROVIDER_ORDER)}"
            )
        plugins[name] = str(Path(path).expanduser().resolve())
    return plugins


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export RF-DETR models to ONNX (fp32/fp16) with COCO val2017 validation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sizes",
        default=",".join(SIZE_ORDER),
        help="comma-separated subset of nano,small,medium,large",
    )
    parser.add_argument(
        "--batch",
        "--batches",
        dest="batches",
        default=str(DEFAULT_BATCH_SIZE),
        help="comma-separated fixed batch sizes to export",
    )
    parser.add_argument("--fp32", action="store_true", help="export the fp32 artifact")
    parser.add_argument("--fp16", action="store_true", help="export a float16 artifact")
    parser.add_argument("--coco-root", default=None, help="COCO val2017 root (overrides the env var)")
    parser.add_argument("--exports-root", default=str(EXPORTS_ROOT_DEFAULT))
    parser.add_argument("--build-root", default=str(BUILD_ROOT_DEFAULT), help="fp32 staging directory")
    parser.add_argument("--cache-root", default=str(CACHE_ROOT_DEFAULT), help="weights and baseline cache")
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="skip COCO validation (the report says so rather than implying the control passed)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="debug: evaluate only the first N images and record the truncation in the report",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-materialise and re-validate variants from the staged fp32 graphs (baseline cache kept)",
    )
    parser.add_argument(
        "--benchmark-providers",
        default=None,
        help=(
            "comma-separated execution providers to benchmark: "
            f"{','.join(PROVIDER_ORDER)} or 'all' (default: none)"
        ),
    )
    parser.add_argument(
        "--benchmark-modes",
        default="both",
        help="benchmark timing modes: device,host or both",
    )
    parser.add_argument(
        "--benchmark-images",
        type=int,
        default=120,
        help="images in the deterministic stride-sampled benchmark subset",
    )
    parser.add_argument(
        "--benchmark-warmup-passes",
        type=int,
        default=1,
        help="untimed passes over the benchmark subset before measuring",
    )
    parser.add_argument("--benchmark-passes", type=int, default=5, help="timed passes to record")
    parser.add_argument(
        "--benchmark-min-pass-seconds",
        type=float,
        default=1.0,
        help="cycle the subset until each timed pass covers at least this long",
    )
    parser.add_argument(
        "--benchmark-max-pass-seconds",
        type=float,
        default=30.0,
        help="hard cap for one timed pass",
    )
    parser.add_argument(
        "--benchmark-cpu-threads",
        type=int,
        default=0,
        help="ORT intra/inter-op threads for every provider (0 keeps the default)",
    )
    parser.add_argument(
        "--benchmark-ep-plugin",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="EP ABI plugin DLL for cuda/tensorrt_rtx (repeatable)",
    )
    parser.add_argument(
        "--benchmark-force",
        action="store_true",
        help="re-measure providers that already have a record on this hardware",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="benchmark existing artifacts without exporting or validating",
    )
    parser.add_argument(
        "--render-reports",
        action="store_true",
        help="rebuild report HTML (and the overview) from existing JSON, then exit",
    )
    parser.add_argument("--dry-run", action="store_true", help="print the matrix and exit, touching nothing")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        args.size_keys = _parse_sizes(args.sizes)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.batch_sizes = _parse_batches(args.batches)
    except ValueError as exc:
        parser.error(str(exc))

    args.precisions = _selected_precisions(args)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")

    try:
        args.benchmark_providers = _parse_benchmark_providers(args.benchmark_providers)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.benchmark_modes = _parse_benchmark_modes(args.benchmark_modes)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.benchmark_ep_plugins = _parse_ep_plugins(args.benchmark_ep_plugin)
    except ValueError as exc:
        parser.error(str(exc))

    if args.benchmark_images < 1:
        parser.error("--benchmark-images must be >= 1")
    if args.benchmark_warmup_passes < 0:
        parser.error("--benchmark-warmup-passes must be >= 0")
    if args.benchmark_passes < 1:
        parser.error("--benchmark-passes must be >= 1")
    if args.benchmark_min_pass_seconds < 0:
        parser.error("--benchmark-min-pass-seconds must be >= 0")
    if args.benchmark_max_pass_seconds <= 0:
        parser.error("--benchmark-max-pass-seconds must be > 0")
    if args.benchmark_max_pass_seconds < args.benchmark_min_pass_seconds:
        parser.error("--benchmark-max-pass-seconds must be >= --benchmark-min-pass-seconds")
    if args.benchmark_cpu_threads < 0:
        parser.error("--benchmark-cpu-threads must be >= 0")
    if args.benchmark_only and not args.benchmark_providers:
        parser.error("--benchmark-only requires --benchmark-providers")
    if args.benchmark_only and args.render_reports:
        parser.error("--benchmark-only and --render-reports are mutually exclusive")
    if args.render_reports and args.benchmark_providers and not args.benchmark_only:
        parser.error("--render-reports does not accept --benchmark-providers")

    args.exports_root = Path(args.exports_root).expanduser().resolve()
    args.build_root = Path(args.build_root).expanduser().resolve()
    args.cache_root = Path(args.cache_root).expanduser().resolve()
    return args


# --------------------------------------------------------------------------- matrix


@dataclass(frozen=True)
class Variant:
    identity: RfdetrModelIdentity
    batch_size: int
    precision: str

    @property
    def stem(self) -> str:
        return self.identity.artifact_stem(self.batch_size, self.precision)

    def __str__(self) -> str:
        return f"{self.identity.size_key} b{self.batch_size} {self.precision}"


def build_matrix(
    size_keys: Sequence[str],
    batch_sizes: Sequence[int],
    precisions: Sequence[str],
) -> list[Variant]:
    """Identity -> batch -> precision, always in that nesting order."""
    return [
        Variant(identity_for(size_key), batch_size, precision)
        for size_key in size_keys
        for batch_size in batch_sizes
        for precision in precisions
    ]


def _print_matrix(matrix: Sequence[Variant]) -> None:
    print(f"{len(matrix)} variant(s):")
    for index, variant in enumerate(matrix, start=1):
        print(f"  {index:>3}. {variant}")


# --------------------------------------------------------------------------- staging


def raw_staging_path(build_root: Path, stem: str) -> Path:
    return Path(build_root) / "raw" / f"{stem}.onnx"


def fp32_staging_path(build_root: Path, stem: str) -> Path:
    return Path(build_root) / f"{stem}.onnx"


class ExportPipeline:
    """Owns the model instances, staging and shared validation state for one run."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.exporter_version = project_version()
        self.dataset: CocoValDataset | None = None
        self.coco_gt: Any | None = None
        self.image_id_by_name: dict[str, int] | None = None
        self._models: dict[str, Any] = {}
        self._weights: dict[str, Path] = {}
        self._contexts: dict[tuple[str, int], ValidationContext] = {}
        self._baselines: dict[tuple[str, int], ValidationResult] = {}
        self._benchmark_images: list[Any] | None = None

    # -- preflight ---------------------------------------------------------

    def preflight(self, matrix: Sequence[Variant]) -> None:
        """Resolve weights (and COCO, when needed) before the first export happens."""
        needs_coco = not self.args.skip_validation or bool(self.args.benchmark_providers)
        if needs_coco:
            try:
                self.dataset = ensure_coco_val_dataset(self.args.coco_root)
            except CocoDatasetError as exc:
                raise SystemExit(f"error: {exc}") from exc
            LOGGER.info(
                "COCO val2017: %s (%d images)", self.dataset.images_dir, self.dataset.image_count
            )

        if not self.args.benchmark_only:
            for size_key in dict.fromkeys(variant.identity.size_key for variant in matrix):
                identity = identity_for(size_key)
                self._weights[size_key] = ensure_weights(identity, self.args.cache_root)
                LOGGER.info("weights: %s", self._weights[size_key])

        if not self.args.skip_validation and not self.args.benchmark_only:
            from rfdetr_coco_dataset import build_coco_ground_truth

            assert self.dataset is not None
            LOGGER.info("parsing %s (once for the whole matrix)", self.dataset.annotation_file)
            self.coco_gt, self.image_id_by_name = build_coco_ground_truth(self.dataset.annotation_file)

    def model_for(self, identity: RfdetrModelIdentity) -> Any:
        """One ``RFDETR`` instance per size; ``export()`` traces a deepcopy and restores it."""
        if identity.size_key not in self._models:
            LOGGER.info("constructing %s on cpu", identity.model_id)
            self._models[identity.size_key] = identity.model_cls(
                pretrain_weights=str(self._weights[identity.size_key]),
                device="cpu",
            )
            assert_cpu_model(self._models[identity.size_key], label=identity.model_id)
        return self._models[identity.size_key]

    # -- staging -----------------------------------------------------------

    def ensure_fp32_staging(self, variant: Variant) -> Path:
        """Build ``build/<stem>.onnx`` (and its raw source) when absent.

        Staging is a cache, not a resume-gated product: if ``build/`` was deleted or a different
        ``--build-root`` is in use, an ``--fp16``-only run still needs the fp32 graph it converts.
        """
        staged = fp32_staging_path(self.args.build_root, variant.stem)
        if staged.is_file() and staged.stat().st_size > 0:
            return staged

        identity = variant.identity
        raw_path = raw_staging_path(self.args.build_root, variant.stem)
        if not raw_path.is_file() or raw_path.stat().st_size == 0:
            raw_path = self._export_raw(variant, raw_path)

        LOGGER.info("preprocessing %s", staged.name)
        apply_in_graph_preprocess(
            raw_path,
            staged,
            contract=RFDetrInputContract.FLOAT_RGB_NCHW_0_255,
            target_hw=identity.target_hw,
            batch_size=variant.batch_size,
            exporter_version=self.exporter_version,
        )
        assert_fixed_batch(staged, variant.batch_size)
        return staged

    def _export_raw(self, variant: Variant, raw_path: Path) -> Path:
        identity = variant.identity
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        assert "." not in raw_path.stem, f"output_name must not contain dots: {raw_path.stem!r}"

        written = self.model_for(identity).export(
            shape=identity.target_hw,
            output_dir=str(raw_path.parent),
            # No dot suffixes: export() sanitises output_name by stripping one trailing suffix.
            output_name=raw_path.stem,
            batch_size=variant.batch_size,
            dynamic_batch=False,
            opset_version=OPSET_VERSION,
            verbose=False,
            notes={
                "exporter": "roboflow-exporter",
                "exporter_version": self.exporter_version,
                "model_id": identity.model_id,
                "batch_size": variant.batch_size,
                "resolution": identity.resolution,
                "device": "cpu",
            },
        )
        written = Path(written)
        if not written.is_file():
            raise RuntimeError(f"export() reported {written} but the file does not exist")
        assert_fixed_batch(written, variant.batch_size)
        LOGGER.info("exported %s", written.name)
        return written

    # -- variants ----------------------------------------------------------

    def artifact_path(self, variant: Variant) -> Path:
        return variant.identity.artifact_path(self.args.exports_root, variant.batch_size, variant.precision)

    def context_for(self, variant: Variant) -> ValidationContext:
        key = (variant.identity.size_key, variant.batch_size)
        if key not in self._contexts:
            assert self.dataset is not None and self.image_id_by_name is not None
            self._contexts[key] = build_context(
                variant.identity,
                self.dataset,
                batch_size=variant.batch_size,
                weights_path=self._weights[variant.identity.size_key],
                image_id_by_name=self.image_id_by_name,
                limit=self.args.limit,
            )
        return self._contexts[key]

    def baseline_for(self, variant: Variant) -> ValidationResult:
        key = (variant.identity.size_key, variant.batch_size)
        if key not in self._baselines:
            assert self.coco_gt is not None
            LOGGER.info("baseline sweep: %s b%d", variant.identity.model_id, variant.batch_size)
            self._baselines[key] = validate_source_baseline(
                self.context_for(variant),
                coco_gt=self.coco_gt,
                cache_root=self.args.cache_root,
            )
        return self._baselines[key]

    def run_variant(self, variant: Variant) -> bool:
        """Export (when stale), measure what was requested, and merge into the existing report."""
        staged = self.ensure_fp32_staging(variant)
        source_sha = sha256_file(staged)
        artifact = self.artifact_path(variant)

        existing = read_report(artifact)
        artifact_ok = artifact.is_file() and artifact.stat().st_size > 0
        if artifact_ok and not self.args.force:
            artifact_ok = self._artifact_provenance_matches(variant, existing, source_sha)

        materialized = False
        if not artifact_ok:
            self._materialize(variant, staged)
            materialized = True
            LOGGER.info("wrote %s (%s)", artifact.name, format_filesize(artifact.stat().st_size))

        performance: dict[str, Any] = {
            "dataset": self.dataset.as_dict() if self.dataset else None,
        }
        measured = False

        validation_needed = not self.args.skip_validation and (
            self.args.force or not self._has_validation(existing)
        )
        if validation_needed:
            performance.update(self._validation_performance(variant, artifact))
            if self.args.limit is not None:
                performance["validation_subset"] = self._validation_subset()
            measured = True
        elif self.args.skip_validation and not self._has_validation(existing):
            reason = "validation skipped via --skip-validation"
            performance[PYTORCH_BACKEND] = {"skipped": True, "reason": reason}
            performance[CONVERTED_SECTION] = {"skipped": True, "reason": reason}
            performance["validation_skipped"] = True

        benchmark_measured = False
        if self.args.benchmark_providers:
            block = self.benchmark_for(variant, artifact, existing)
            if block is not None:
                performance[BENCHMARK_SECTION] = block
                measured = True
                benchmark_measured = True

        if (
            not materialized
            and not measured
            and existing is not None
            and report_html_path(artifact).is_file()
        ):
            LOGGER.info("skip %s (complete)", variant)
            return False

        candidate = build_report_payload(
            artifact=self._artifact_info(variant, artifact, source_sha),
            performance=performance,
        )
        payload = merge_report_payload(
            existing,
            candidate,
            run_entry={
                "at": iso_now(),
                "exporter_version": self.exporter_version,
                "artifact_materialized": materialized,
                "validation_measured": validation_needed,
                "benchmark_providers": list(self.args.benchmark_providers) if benchmark_measured else [],
                "benchmark_modes": list(self.args.benchmark_modes) if benchmark_measured else [],
            },
        )
        write_report(artifact, payload)
        return True

    def run_benchmark_only(self, variant: Variant) -> bool:
        """Add benchmark records to an existing report without exporting or validating."""
        artifact = self.artifact_path(variant)
        if not artifact.is_file() or artifact.stat().st_size == 0:
            LOGGER.warning("skip %s (artifact missing)", variant)
            return False

        existing = read_report(artifact)
        block = self.benchmark_for(variant, artifact, existing)
        if block is None:
            if existing is not None and not report_html_path(artifact).is_file():
                write_report_html(artifact, existing)
                return True
            return False

        performance: dict[str, Any] = {
            "dataset": self.dataset.as_dict() if self.dataset else None,
            BENCHMARK_SECTION: block,
        }
        candidate = build_report_payload(
            artifact=self._artifact_info_from_existing(variant, artifact, existing),
            performance=performance,
        )
        payload = merge_report_payload(
            existing,
            candidate,
            run_entry={
                "at": iso_now(),
                "exporter_version": self.exporter_version,
                "benchmark_only": True,
                "benchmark_providers": list(self.args.benchmark_providers),
                "benchmark_modes": list(self.args.benchmark_modes),
            },
        )
        write_report(artifact, payload)
        return True

    def _artifact_provenance_matches(
        self,
        variant: Variant,
        existing: dict[str, Any] | None,
        source_sha: str,
    ) -> bool:
        recorded = (existing or {}).get("artifact") or {}
        if recorded.get("exporter_version") != self.exporter_version:
            return False
        if variant.precision == CONTROL_PRECISION:
            return True
        return recorded.get("source_fp32_sha256") == source_sha

    @staticmethod
    def _has_validation(existing: dict[str, Any] | None) -> bool:
        converted = ((existing or {}).get("performance") or {}).get(CONVERTED_SECTION) or {}
        return bool(converted.get("metrics"))

    def _benchmark_images_for_run(self) -> list[Any]:
        if self._benchmark_images is None:
            assert self.dataset is not None
            selected = select_images(image_paths(self.dataset), self.args.benchmark_images)
            self._benchmark_images = [load_rgb_image(path) for path in selected]
            LOGGER.info(
                "benchmark subset: %d image(s) from %s", len(selected), self.dataset.images_dir
            )
        return self._benchmark_images

    def benchmark_for(
        self,
        variant: Variant,
        artifact: Path,
        existing: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Measure only the requested (provider, mode) pairs that this hardware lacks."""
        benchmark = ((existing or {}).get("performance") or {}).get(BENCHMARK_SECTION) or {}
        hardware = detect_hardware()
        pending = [
            provider
            for provider in self.args.benchmark_providers
            if self.args.benchmark_force
            or any(
                benchmark_record(
                    benchmark,
                    provider=provider,
                    mode=mode,
                    hardware_id=hardware["id"],
                )
                is None
                for mode in self.args.benchmark_modes
            )
        ]
        if not pending:
            LOGGER.info("benchmark %s (complete on %s)", variant, hardware["id"])
            return None

        LOGGER.info(
            "benchmark %s: %s (%s)", variant, ",".join(pending), ",".join(self.args.benchmark_modes)
        )
        return benchmark_artifact(
            artifact,
            providers=pending,
            modes=self.args.benchmark_modes,
            protocol=protocol_from_args(self.args),
            precision=variant.precision,
            batch_size=variant.batch_size,
            resolution=variant.identity.resolution,
            images=self._benchmark_images_for_run(),
            plugin_paths=self.args.benchmark_ep_plugins,
            cache_root=self.args.cache_root,
        )

    def _materialize(self, variant: Variant, staged: Path) -> None:
        artifact = self.artifact_path(variant)
        artifact.parent.mkdir(parents=True, exist_ok=True)

        if variant.precision == CONTROL_PRECISION:
            _copy_atomic(staged, artifact)
        elif variant.precision == "fp16":
            export_fp16(staged, artifact)
        else:  # pragma: no cover - PRECISIONS is closed
            raise ValueError(f"unsupported precision {variant.precision!r}")

        assert_fixed_batch(artifact, variant.batch_size)

    # -- reporting ---------------------------------------------------------

    def _validation_subset(self) -> dict[str, Any]:
        return {
            "limit": self.args.limit,
            "note": (
                "truncated run: metrics cover a prefix of val2017 and are not comparable to a "
                "full-sweep report"
            ),
        }

    def _validation_performance(self, variant: Variant, artifact: Path) -> dict[str, Any]:
        baseline = self.baseline_for(variant)
        converted = validate_onnx_artifact(
            self.context_for(variant),
            artifact,
            coco_gt=self.coco_gt,
        )
        return {
            PYTORCH_BACKEND: baseline.as_dict(),
            CONVERTED_SECTION: converted.as_dict(),
            "comparison": {
                "deltas": compare_metrics(baseline.metrics, converted.metrics),
                "assessment": assess_delta(
                    baseline.metrics,
                    converted.metrics,
                    is_control=variant.precision == CONTROL_PRECISION,
                ),
                "note": (
                    "fp32 is the control: a non-trivial delta there means the torch and numpy decode "
                    "paths disagree, not that precision was lost."
                ),
            },
        }

    def _artifact_info(
        self,
        variant: Variant,
        artifact: Path,
        source_sha: str | None,
    ) -> dict[str, Any]:
        identity = variant.identity
        return {
            "model_id": identity.model_id,
            "display_name": identity.display_name,
            "base_model_id": identity.family_model_id,
            "size_key": identity.size_key,
            "precision": variant.precision,
            "batch_size": variant.batch_size,
            "resolution": identity.resolution,
            "weights": identity.weights,
            "onnx_path": str(artifact.resolve()),
            "sidecar_path": str((export_dir(self.args.exports_root) / SIDECAR_FILENAME)),
            "report_json_path": str(report_json_path(artifact).resolve()),
            "report_html_path": str(report_html_path(artifact).resolve()),
            "filesize_bytes": artifact.stat().st_size,
            "filesize_human": format_filesize(artifact.stat().st_size),
            "artifact_sha256": sha256_file(artifact),
            "input_contract": RFDetrInputContract.FLOAT_RGB_NCHW_0_255.value,
            "decode": {
                "box_format": "cxcywh_normalized",
                "background": "none",
                "num_select": identity.num_select,
                "confidence_threshold_default": identity.confidence_threshold_default,
            },
            "mean": RGB_MEAN,
            "std": RGB_STD,
            "exporter_version": self.exporter_version,
            "rfdetr_version": _rfdetr_version(),
            "source_fp32_sha256": None if variant.precision == CONTROL_PRECISION else source_sha,
        }

    def _artifact_info_from_existing(
        self,
        variant: Variant,
        artifact: Path,
        existing: dict[str, Any] | None,
    ) -> dict[str, Any]:
        info = dict((existing or {}).get("artifact") or {})
        if not info:
            return self._artifact_info(variant, artifact, None)
        info.update(
            {
                "onnx_path": str(artifact.resolve()),
                "sidecar_path": str((export_dir(self.args.exports_root) / SIDECAR_FILENAME)),
                "report_json_path": str(report_json_path(artifact).resolve()),
                "report_html_path": str(report_html_path(artifact).resolve()),
                "filesize_bytes": artifact.stat().st_size,
                "filesize_human": format_filesize(artifact.stat().st_size),
                "artifact_sha256": sha256_file(artifact),
            }
        )
        return info



# --------------------------------------------------------------------------- helpers


def _copy_atomic(source: Path, destination: Path) -> Path:
    tmp = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, tmp)
    os.replace(tmp, destination)
    return destination


def _rfdetr_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("rfdetr")
    except PackageNotFoundError:  # pragma: no cover
        return "not installed"


# --------------------------------------------------------------------------- entry point


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    matrix = build_matrix(args.size_keys, args.batch_sizes, args.precisions)
    if not matrix:
        LOGGER.error("no variants selected")
        return 1

    if args.dry_run:
        _print_matrix(matrix)
        print(
            f"\nexports root: {args.exports_root}\nbuild root:   {args.build_root}\n"
            f"cache root:   {args.cache_root}\nvalidation:   "
            f"{'skipped' if args.skip_validation else 'coco val2017'}\n"
            f"benchmark:    "
            f"{','.join(args.benchmark_providers) if args.benchmark_providers else 'none'}"
            + (f" ({','.join(args.benchmark_modes)})" if args.benchmark_providers else "")
        )
        return 0

    if args.render_reports:
        rewritten = rewrite_report_html(args.exports_root)
        overview_json, _ = write_overview(args.exports_root, generated_at=utc_now())
        LOGGER.info("re-rendered %d report(s); overview: %s", rewritten, overview_json)
        return 0

    pipeline = ExportPipeline(args)
    pipeline.preflight(matrix)

    if args.benchmark_only:
        measured = 0
        for variant in matrix:
            if pipeline.run_benchmark_only(variant):
                measured += 1
        sidecar = write_family_sidecar(args.exports_root, exporter_version=pipeline.exporter_version)
        LOGGER.info("sidecar: %s", sidecar)
        overview_json, _ = write_overview(args.exports_root, generated_at=utc_now())
        LOGGER.info("overview: %s", overview_json)
        LOGGER.info("done: %d/%d variant(s) benchmarked", measured, len(matrix))
        return 0

    built = 0
    for variant in matrix:
        if pipeline.run_variant(variant):
            built += 1

    sidecar = write_family_sidecar(args.exports_root, exporter_version=pipeline.exporter_version)
    LOGGER.info("sidecar: %s", sidecar)
    overview_json, _ = write_overview(args.exports_root, generated_at=utc_now())
    LOGGER.info("overview: %s", overview_json)

    LOGGER.info("done: %d/%d variant(s) built", built, len(matrix))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI for RF-DETR ONNX export, accuracy, benchmarking, and report orchestration.

The CLI only parses arguments, builds the size x batch x precision matrix, and dispatches to
:func:`pipeline.execute`. All export, accuracy, benchmark, and report behavior belongs to the
packages under the repository root.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from onnx_runtime.providers import MODES, PROVIDER_KEYS, provider_spec
from rf_detr.identity import PRECISIONS, SIZE_ORDER, RfdetrModelIdentity, identity_for

LOGGER = logging.getLogger("rfdetr_exporter")

EXPORTS_ROOT_DEFAULT = Path("exports")
BUILD_ROOT_DEFAULT = Path("build")
CACHE_ROOT_DEFAULT = Path("model_cache")

DEFAULT_BATCH_SIZE = 1
DEFAULT_PRECISIONS: tuple[str, ...] = ("fp16",)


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
        valid=(*PROVIDER_KEYS, "all"),
        name="--benchmark-providers",
    )
    if "all" in requested:
        return list(PROVIDER_KEYS)
    return [provider for provider in PROVIDER_KEYS if provider in requested]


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
            raise ValueError(f"--benchmark-ep-plugin expects NAME=PATH, got {value!r}")
        if name not in PROVIDER_KEYS:
            raise ValueError(
                f"--benchmark-ep-plugin has an unknown provider {name!r}; "
                f"expected one of {list(PROVIDER_KEYS)}"
            )
        spec = provider_spec(name)
        if not spec.plugin_env and not spec.plugin_package:
            raise ValueError(
                f"--benchmark-ep-plugin does not apply to {name!r}; "
                "that provider is built into onnxruntime"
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
        help="skip accuracy scoring; model reports omit accuracy and can be regenerated later",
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
        help="re-export artifacts and regenerate model reports",
    )
    parser.add_argument(
        "--benchmark-providers",
        default=None,
        help=(
            "comma-separated execution providers to benchmark: "
            f"{','.join(PROVIDER_KEYS)} or 'all' (default: none)"
        ),
    )
    parser.add_argument(
        "--benchmark-run-id",
        default=None,
        help="explicit benchmark run id; defaults to a UTC timestamp + random suffix",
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
        help="EP ABI plugin DLL for openvino_gpu/tensorrt_rtx (repeatable)",
    )
    parser.add_argument(
        "--benchmark-only",
        action="store_true",
        help="benchmark existing artifacts without exporting or validating",
    )
    parser.add_argument(
        "--render-reports",
        action="store_true",
        help="rebuild model/benchmark/summary HTML and indexes from existing JSON, then exit",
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
    if args.benchmark_run_id is not None:
        from skellybench.schema import RUN_ID_PATTERN

        if not RUN_ID_PATTERN.fullmatch(args.benchmark_run_id):
            parser.error("--benchmark-run-id must be Windows-safe (letters, digits, '.', '_', '-')")

    args.exports_root = Path(args.exports_root).expanduser().resolve()
    args.build_root = Path(args.build_root).expanduser().resolve()
    args.cache_root = Path(args.cache_root).expanduser().resolve()
    return args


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
        from pipeline import rebuild_reports

        counts = rebuild_reports(args.exports_root)
        LOGGER.info("re-rendered reports: %s", counts)
        return 0

    from pipeline import execute

    try:
        return execute(
            args,
            matrix,
            argv=list(argv) if argv is not None else None,
        )
    except FileExistsError as exc:
        LOGGER.error("%s", exc)
        return 1


__all__ = [
    "BUILD_ROOT_DEFAULT",
    "CACHE_ROOT_DEFAULT",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_PRECISIONS",
    "EXPORTS_ROOT_DEFAULT",
    "Variant",
    "build_matrix",
    "build_parser",
    "main",
    "parse_args",
]


if __name__ == "__main__":
    raise SystemExit(main())

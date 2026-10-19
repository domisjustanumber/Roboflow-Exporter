"""Hermetic tests for the ``export_all`` CLI surface.

Nothing here touches weights, COCO, ONNX Runtime or the network: the CLI's argument layer, matrix
construction and path layout are pure functions.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import export_all
from export_all import (
    DEFAULT_PRECISIONS,
    build_matrix,
    build_parser,
    fp32_staging_path,
    main,
    parse_args,
    raw_staging_path,
)


# --------------------------------------------------------------------------- defaults


def test_defaults() -> None:
    args = parse_args([])
    assert args.size_keys == ["nano", "small", "medium", "large"]
    assert args.batch_sizes == [1]
    assert args.precisions == list(DEFAULT_PRECISIONS) == ["fp16"]
    assert args.skip_validation is False
    assert args.force is False
    assert args.dry_run is False
    assert args.limit is None


def test_roots_are_resolved_to_absolute_paths() -> None:
    args = parse_args(["--exports-root", "./some/exports", "--build-root", "b", "--cache-root", "c"])
    for attribute in ("exports_root", "build_root", "cache_root"):
        value = getattr(args, attribute)
        assert isinstance(value, Path)
        assert value.is_absolute()


def test_default_precision_is_fp16_when_no_flag_given() -> None:
    """Matches the Ultralytics exporter's ``_selected_precisions`` fallback."""
    assert parse_args([]).precisions == ["fp16"]


# --------------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", [1]),
        ("1,2,3", [1, 2, 3]),
        ("[2, 3]", [2, 3]),
        (" 1 , 2 ", [1, 2]),
        ("1,1,2", [1, 2]),
    ],
)
def test_parse_batches_accepts_comma_and_bracket_forms(value: str, expected: list[int]) -> None:
    assert parse_args(["--batch", value]).batch_sizes == expected


def test_parse_batches_accepts_plural_alias() -> None:
    assert parse_args(["--batches", "2,3"]).batch_sizes == [2, 3]


@pytest.mark.parametrize("value", ["0", "-1", "1,0"])
def test_invalid_batch_exits_with_code_2(value: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--batch", value])
    assert excinfo.value.code == 2


def test_unknown_size_exits_with_code_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--sizes", "tiny"])
    assert excinfo.value.code == 2


def test_size_order_is_canonical_regardless_of_input_order() -> None:
    assert parse_args(["--sizes", "large,nano"]).size_keys == ["nano", "large"]


def test_precisions_are_ordered_canonically() -> None:
    assert parse_args(["--fp16", "--fp32"]).precisions == ["fp32", "fp16"]


def test_int8_is_no_longer_accepted() -> None:
    """int8 was measured, rejected and removed; the flag must be gone."""
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--int8"])
    assert excinfo.value.code == 2


def test_invalid_limit_exits_with_code_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--limit", "0"])
    assert excinfo.value.code == 2


def test_parser_help_mentions_both_batch_flags() -> None:
    help_text = build_parser().format_help()
    assert "--batch" in help_text
    assert "--batches" in help_text


# --------------------------------------------------------------------------- matrix


def test_matrix_nests_identity_then_batch_then_precision() -> None:
    matrix = build_matrix(["nano", "small"], [1, 2], ["fp32", "fp16"])
    assert [(v.identity.size_key, v.batch_size, v.precision) for v in matrix] == [
        ("nano", 1, "fp32"),
        ("nano", 1, "fp16"),
        ("nano", 2, "fp32"),
        ("nano", 2, "fp16"),
        ("small", 1, "fp32"),
        ("small", 1, "fp16"),
        ("small", 2, "fp32"),
        ("small", 2, "fp16"),
    ]


def test_full_matrix_has_24_variants() -> None:
    matrix = build_matrix(
        ["nano", "small", "medium", "large"],
        [1, 2, 3],
        ["fp32", "fp16"],
    )
    assert len(matrix) == 24


def test_variant_stem_matches_artifact_naming() -> None:
    variant = build_matrix(["nano"], [2], ["fp16"])[0]
    assert variant.stem == "rfdetr-nano_b2_fp16"


# --------------------------------------------------------------------------- staging paths


def test_raw_and_preprocessed_staging_paths_differ(tmp_path: Path) -> None:
    """Regression: ``output_name`` loses one trailing dot suffix, so ``.raw`` overwrote the artifact."""
    stem = "rfdetr-nano_b1_fp32"
    raw = raw_staging_path(tmp_path, stem)
    staged = fp32_staging_path(tmp_path, stem)

    assert raw != staged
    assert raw.parent.name == "raw"
    assert staged.parent == tmp_path
    assert "." not in raw.stem, "export() strips one dot suffix from output_name"
    assert raw.stem == staged.stem == stem


# --------------------------------------------------------------------------- dry run


def test_dry_run_creates_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exports_root = tmp_path / "exports"
    build_root = tmp_path / "build"
    cache_root = tmp_path / "cache"

    code = main(
        [
            "--sizes",
            "nano",
            "--batch",
            "1",
            "--fp32",
            "--dry-run",
            "--exports-root",
            str(exports_root),
            "--build-root",
            str(build_root),
            "--cache-root",
            str(cache_root),
        ]
    )

    assert code == 0
    assert not exports_root.exists()
    assert not build_root.exists()
    assert not cache_root.exists()

    output = capsys.readouterr().out
    assert "1 variant(s)" in output
    assert "nano b1 fp32" in output


def test_dry_run_lists_the_whole_matrix(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "--batch",
            "1,2,3",
            "--fp32",
            "--fp16",
            "--dry-run",
            "--exports-root",
            str(tmp_path / "e"),
            "--build-root",
            str(tmp_path / "b"),
            "--cache-root",
            str(tmp_path / "c"),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "24 variant(s)" in output
    assert output.index("nano b1 fp32") < output.index("nano b1 fp16")


# --------------------------------------------------------------------------- module hygiene


def test_module_is_importable_without_side_effects() -> None:
    """Tests import this module; it must not touch disk or start work at import time."""
    assert callable(export_all.main)
    assert export_all.CONTROL_PRECISION == "fp32"


# --------------------------------------------------------------------------- benchmark CLI


def test_benchmark_defaults_to_off() -> None:
    args = parse_args([])
    assert args.benchmark_providers == []
    assert args.benchmark_modes == ["device", "host"]
    assert args.benchmark_images == 120
    assert args.benchmark_warmup_passes == 1
    assert args.benchmark_passes == 5
    assert args.benchmark_force is False
    assert args.benchmark_only is False
    assert args.render_reports is False


def test_benchmark_providers_expand_all_in_canonical_order() -> None:
    args = parse_args(["--benchmark-providers", "all"])
    assert args.benchmark_providers == ["cpu", "openvino_gpu", "cuda", "tensorrt_rtx"]


def test_benchmark_providers_accept_subset_in_canonical_order() -> None:
    args = parse_args(["--benchmark-providers", "cuda,cpu"])
    assert args.benchmark_providers == ["cpu", "cuda"]


def test_invalid_benchmark_provider_exits_with_code_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--benchmark-providers", "vulkan"])
    assert excinfo.value.code == 2


def test_benchmark_modes_accepts_both_shorthand() -> None:
    assert parse_args(["--benchmark-modes", "both"]).benchmark_modes == ["device", "host"]
    assert parse_args(["--benchmark-modes", "host"]).benchmark_modes == ["host"]


def test_invalid_benchmark_mode_exits_with_code_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--benchmark-modes", "gpu"])
    assert excinfo.value.code == 2


def test_benchmark_only_requires_providers() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--benchmark-only"])
    assert excinfo.value.code == 2


def test_explicit_benchmark_run_id_is_accepted() -> None:
    assert parse_args(["--benchmark-run-id", "run-2026.10.19"]).benchmark_run_id == "run-2026.10.19"


def test_invalid_benchmark_run_id_exits_with_code_2() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--benchmark-run-id", "bad:run"])
    assert excinfo.value.code == 2


def test_benchmark_ep_plugin_is_parsed() -> None:
    args = parse_args(["--benchmark-ep-plugin", "cuda=C:/plugins/cuda.dll"])
    assert args.benchmark_ep_plugins["cuda"].endswith("cuda.dll")
    assert Path(args.benchmark_ep_plugins["cuda"]).is_absolute()


@pytest.mark.parametrize("value", ["cuda", "vulkan=C:/x.dll", "=C:/x.dll"])
def test_invalid_benchmark_ep_plugin_exits_with_code_2(value: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--benchmark-ep-plugin", value])
    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "flags",
    [
        ["--benchmark-images", "0"],
        ["--benchmark-passes", "0"],
        ["--benchmark-warmup-passes", "-1"],
        ["--benchmark-min-pass-seconds", "-1"],
        ["--benchmark-max-pass-seconds", "0"],
        ["--benchmark-max-pass-seconds", "1", "--benchmark-min-pass-seconds", "2"],
        ["--benchmark-cpu-threads", "-1"],
    ],
)
def test_invalid_benchmark_numbers_exit_with_code_2(flags: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(flags)
    assert excinfo.value.code == 2


def test_render_reports_rejects_benchmark_request() -> None:
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--render-reports", "--benchmark-providers", "cpu"])
    assert excinfo.value.code == 2


def test_dry_run_mentions_benchmark_configuration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--sizes",
            "nano",
            "--batch",
            "1",
            "--fp32",
            "--benchmark-providers",
            "cpu",
            "--benchmark-modes",
            "host",
            "--dry-run",
            "--exports-root",
            str(tmp_path / "e"),
            "--build-root",
            str(tmp_path / "b"),
            "--cache-root",
            str(tmp_path / "c"),
        ]
    )
    assert code == 0
    output = capsys.readouterr().out
    assert "benchmark:" in output
    assert "cpu (host)" in output

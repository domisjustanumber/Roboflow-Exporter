"""Hermetic tests for the local CUDA EP plugin wheel builder."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from scripts import install_cuda_ep


def test_asset_platform_maps_windows_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_cuda_ep.sys, "platform", "win32")
    monkeypatch.setattr(install_cuda_ep.platform, "machine", lambda: "ARM64")
    assert install_cuda_ep.asset_platform() == "win-arm64"


def test_asset_platform_maps_linux_aarch64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_cuda_ep.sys, "platform", "linux")
    monkeypatch.setattr(install_cuda_ep.platform, "machine", lambda: "aarch64")
    assert install_cuda_ep.asset_platform() == "linux-aarch64"


def test_asset_platform_maps_linux_x64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(install_cuda_ep.sys, "platform", "linux")
    monkeypatch.setattr(install_cuda_ep.platform, "machine", lambda: "x86_64")
    assert install_cuda_ep.asset_platform() == "linux-x64"


def test_release_url_points_at_the_pinned_asset() -> None:
    url = install_cuda_ep.release_url(
        cuda="13", version="0.3.0", asset_platform_name="win-x64"
    )
    assert url == (
        "https://github.com/microsoft/onnxruntime/releases/download/plugin-ep-cuda/"
        "v0.3.0/cuda_ep_cuda13_0.3.0_win-x64.zip"
    )


def test_find_library_picks_the_provider_and_ignores_metadata(tmp_path: Path) -> None:
    (tmp_path / "version.json").write_text("{}")
    library = tmp_path / "onnxruntime_providers_cuda.dll"
    library.write_bytes(b"MZ")
    assert install_cuda_ep.find_library(tmp_path) == library


def test_find_library_rejects_an_archive_without_the_provider(tmp_path: Path) -> None:
    (tmp_path / "version.json").write_text("{}")
    with pytest.raises(SystemExit):
        install_cuda_ep.find_library(tmp_path)


def test_build_wheel_mimics_the_official_package(tmp_path: Path) -> None:
    library = tmp_path / "onnxruntime_providers_cuda.dll"
    library.write_bytes(b"MZ fake provider")

    wheel = install_cuda_ep.build_wheel(
        library,
        cuda="13",
        version="0.3.0",
        out_dir=tmp_path / "wheels",
        platform_tag="win_amd64",
    )

    assert wheel.name == "onnxruntime_ep_cuda13-0.3.0-py3-none-win_amd64.whl"
    dist_info = "onnxruntime_ep_cuda13-0.3.0.dist-info"
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert "onnxruntime_ep_cuda/__init__.py" in names
        assert "onnxruntime_ep_cuda/lib/onnxruntime_providers_cuda.dll" in names
        assert archive.read("onnxruntime_ep_cuda/lib/onnxruntime_providers_cuda.dll") == (
            b"MZ fake provider"
        )

        init_source = archive.read("onnxruntime_ep_cuda/__init__.py").decode()
        assert "CUDAExecutionProvider" in init_source
        assert "onnxruntime_providers_cuda.dll" in init_source

        metadata = archive.read(f"{dist_info}/METADATA").decode()
        assert "Name: onnxruntime-ep-cuda13" in metadata
        assert "Version: 0.3.0" in metadata

        record = archive.read(f"{dist_info}/RECORD").decode()
        assert "onnxruntime_ep_cuda/lib/onnxruntime_providers_cuda.dll,sha256=" in record
        assert record.strip().endswith(f"{dist_info}/RECORD,,")


def test_main_builds_a_wheel_from_a_local_archive(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive_path = tmp_path / "cuda_ep_cuda13_0.3.0_win-x64.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("onnxruntime_providers_cuda.dll", b"MZ")
        archive.writestr("version.json", '{"version": "0.3.0"}')

    exit_code = install_cuda_ep.main(
        [
            "--url",
            archive_path.as_uri(),
            "--cache-root",
            str(tmp_path / "cache"),
            "--asset-platform",
            "win-x64",
            "--no-install",
        ]
    )

    assert exit_code == 0
    wheels = list((tmp_path / "cache" / "ep_wheels").glob("*.whl"))
    assert len(wheels) == 1
    assert "uv pip install" in capsys.readouterr().out

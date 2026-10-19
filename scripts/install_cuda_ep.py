"""Install the standalone CUDA EP ABI plugin as a local uv-managed wheel.

The CUDA Plugin EP is published as plain shared-library archives on GitHub, not as packages on
PyPI (``onnxruntime-ep-cuda12``/``onnxruntime-ep-cuda13`` return 404), so
``uv add onnxruntime-ep-cuda13`` cannot work yet. This script downloads the release archive for
this machine, wraps the provider library in a minimal wheel exposing the same
``onnxruntime_ep_cuda.get_library_path()``/``get_ep_name()`` API the official packages expose, and
installs it with ``uv pip install``. :func:`onnx_runtime.providers._plugin_module` then finds the
plugin on its own, so ``--benchmark-providers cuda`` needs no ``--benchmark-ep-plugin`` flag.

Usage::

    uv run python scripts/install_cuda_ep.py            # CUDA 13, install now
    uv run python scripts/install_cuda_ep.py --cuda 12  # CUDA 12 driver
    uv run python scripts/install_cuda_ep.py --no-install  # build the wheel, print the command

The CUDA runtime DLLs the plugin links against come from the ``benchmark-cuda`` dependency group
(``uv sync --group benchmark --group benchmark-cuda``).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import platform
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import urllib.request
import zipfile
from pathlib import Path

RELEASE_URL = (
    "https://github.com/microsoft/onnxruntime/releases/download/plugin-ep-cuda/"
    "v{version}/{asset}"
)
ASSET_TEMPLATE = "cuda_ep_cuda{cuda}_{version}_{asset_platform}.zip"
DEFAULT_VERSION = "0.3.0"
DEFAULT_EP_NAME = "CUDAExecutionProvider"
# Both official distributions (cuda12 and cuda13) expose this module.
MODULE_NAME = "onnxruntime_ep_cuda"
LIBRARY_PREFIXES = ("onnxruntime_providers_cuda", "libonnxruntime_providers_cuda")
LIBRARY_SUFFIXES = (".dll", ".so", ".dylib")

MODULE_TEMPLATE = '''"""Bundled ONNX Runtime CUDA execution-provider plugin (locally built wheel)."""

from pathlib import Path

__version__ = "{version}"

_EP_NAME = "{ep_name}"
_LIBRARY = Path(__file__).resolve().parent / "lib" / "{library_name}"


def get_library_path() -> str:
    """Absolute path to the bundled CUDA EP shared library."""
    return str(_LIBRARY)


def get_ep_name() -> str:
    """Execution-provider name the plugin registers."""
    return _EP_NAME
'''


def asset_platform() -> str:
    """Release asset suffix for the host (``win-x64``, ``linux-aarch64``, ...)."""
    machine = platform.machine().lower()
    if sys.platform == "win32":
        return "win-arm64" if machine in {"arm64", "aarch64"} else "win-x64"
    if sys.platform.startswith("linux"):
        return "linux-aarch64" if machine in {"aarch64", "arm64"} else "linux-x64"
    raise SystemExit(f"no CUDA Plugin EP release asset for this platform: {sys.platform}")


def wheel_platform_tag() -> str:
    """``win_amd64`` / ``linux_x86_64`` style tag for the built wheel."""
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


def release_url(*, cuda: str, version: str, asset_platform_name: str) -> str:
    asset = ASSET_TEMPLATE.format(
        cuda=cuda, version=version, asset_platform=asset_platform_name
    )
    return RELEASE_URL.format(version=version, asset=asset)


def _asset_name(*, cuda: str, version: str, asset_platform_name: str) -> str:
    return ASSET_TEMPLATE.format(
        cuda=cuda, version=version, asset_platform=asset_platform_name
    )


def download(url: str, destination: Path, *, force: bool = False) -> Path:
    """Download ``url`` to ``destination`` unless a cached copy exists."""
    if destination.is_file() and not force:
        print(f"archive: cached {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"archive: downloading {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "roboflow-exporter"})
    with urllib.request.urlopen(request) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle, length=1024 * 1024)
    print(f"archive: saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
    return destination


def _extract(archive: Path, destination: Path) -> None:
    if destination.is_dir():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(destination)
        return
    with tarfile.open(archive) as handle:  # pragma: no cover - Linux/macOS archives
        handle.extractall(destination, filter="data")


def find_library(directory: Path) -> Path:
    """Locate the provider shared library inside an extracted release archive."""
    candidates = [
        path
        for path in directory.rglob("*")
        if path.is_file()
        and path.name.startswith(LIBRARY_PREFIXES)
        and (path.suffix in LIBRARY_SUFFIXES or ".so." in path.name)
    ]
    if len(candidates) != 1:
        found = ", ".join(str(path) for path in candidates) or "none"
        raise SystemExit(f"expected exactly one CUDA EP library in {directory}; found {found}")
    return candidates[0]


def _record_line(name: str, data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
    return f"{name},sha256={digest},{len(data)}"


def build_wheel(
    library: Path,
    *,
    cuda: str,
    version: str,
    out_dir: Path,
    ep_name: str = DEFAULT_EP_NAME,
    platform_tag: str | None = None,
) -> Path:
    """Wrap ``library`` in a wheel that mimics the official CUDA EP plugin package."""
    platform_tag = platform_tag or wheel_platform_tag()
    dist_name = f"onnxruntime-ep-cuda{cuda}"
    dist_info = f"{dist_name.replace('-', '_')}-{version}.dist-info"
    wheel_path = out_dir / f"{dist_name.replace('-', '_')}-{version}-py3-none-{platform_tag}.whl"
    out_dir.mkdir(parents=True, exist_ok=True)
    if wheel_path.is_file():
        wheel_path.unlink()

    init_source = MODULE_TEMPLATE.format(
        version=version, ep_name=ep_name, library_name=library.name
    ).encode()
    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {dist_name}\n"
        f"Version: {version}\n"
        "Summary: ONNX Runtime CUDA execution-provider plugin (locally built wheel)\n"
        "Requires-Python: >=3.9\n"
    ).encode()
    wheel_metadata = (
        "Wheel-Version: 1.0\n"
        "Generator: roboflow-exporter/install_cuda_ep.py\n"
        "Root-Is-Purelib: false\n"
        f"Tag: py3-none-{platform_tag}\n"
    ).encode()

    members: list[tuple[str, bytes]] = [
        (f"{MODULE_NAME}/__init__.py", init_source),
        (f"{MODULE_NAME}/lib/{library.name}", library.read_bytes()),
        (f"{dist_info}/METADATA", metadata),
        (f"{dist_info}/WHEEL", wheel_metadata),
    ]
    records = [_record_line(name, data) for name, data in members]
    records.append(f"{dist_info}/RECORD,,")

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_STORED) as handle:
        for name, data in members:
            handle.writestr(name, data)
        handle.writestr(f"{dist_info}/RECORD", "\n".join(records) + "\n")
    print(f"wheel: built {wheel_path} ({wheel_path.stat().st_size / 1e6:.1f} MB)")
    return wheel_path


def install(wheel: Path) -> None:
    """Install the wheel into the active environment through uv."""
    command = ["uv", "pip", "install", "--force-reinstall", str(wheel)]
    print("install:", " ".join(command))
    subprocess.run(command, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cuda", choices=("12", "13"), default="13", help="CUDA major version")
    parser.add_argument("--version", default=DEFAULT_VERSION, help="Plugin EP release version")
    parser.add_argument(
        "--asset-platform",
        default=None,
        help="Release asset platform (default: detected from this machine)",
    )
    parser.add_argument(
        "--cache-root",
        default="model_cache",
        help="download and wheel cache directory (default: model_cache)",
    )
    parser.add_argument("--url", default=None, help="override the release archive URL")
    parser.add_argument(
        "--no-install",
        action="store_true",
        help="build the wheel but print the uv command instead of running it",
    )
    parser.add_argument("--force", action="store_true", help="re-download and rebuild")
    args = parser.parse_args(argv)

    platform_name = args.asset_platform or asset_platform()
    cache_root = Path(args.cache_root)
    url = args.url or release_url(
        cuda=args.cuda, version=args.version, asset_platform_name=platform_name
    )
    asset = _asset_name(
        cuda=args.cuda, version=args.version, asset_platform_name=platform_name
    )
    archive = download(url, cache_root / "ep_downloads" / asset, force=args.force)
    extract_dir = cache_root / "ep_downloads" / archive.stem
    _extract(archive, extract_dir)
    library = find_library(extract_dir)
    print(f"library: {library}")

    wheel = build_wheel(
        library,
        cuda=args.cuda,
        version=args.version,
        out_dir=cache_root / "ep_wheels",
        platform_tag=wheel_platform_tag(),
    )
    if args.no_install:
        print(f'next: uv pip install --force-reinstall "{wheel}"')
        return 0
    install(wheel)
    print("done: --benchmark-providers cuda now resolves the plugin without a DLL flag")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

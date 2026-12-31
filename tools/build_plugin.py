"""Build the zip of the converter plugin, and unpack it for a test.

    uv run python tools/build_plugin.py --out temp/plugin

The zip holds only what `uv sync --frozen --no-dev` and the launch need: the project files of `export_env/`, the licence
and the modules that the plugin uses. Two builds of the same files give the same bytes. The script prints the SHA-256
of the zip. It writes `files.json`, the SHA-256 of each file, for the list file of a plugin source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
NOT_IN_THE_PLUGIN = ("export/published.py", "parity/", "sidecar/pipeline.py")
"""The publishing layer, relative to `roboflow_exporter/`."""


def plugin_files(root: Path) -> dict[str, Path]:
    """Return each file of the zip, by its path in the zip."""
    environment, package = root / "export_env", root / "roboflow_exporter"
    files = [environment / "pyproject.toml", environment / "uv.lock", *environment.glob("*.whl"), root / "LICENSE"]
    modules = {path.relative_to(package).as_posix(): path for path in package.rglob("*.py")}
    return {path.name: path for path in files} | {
        f"{package.name}/{name}": path for name, path in sorted(modules.items()) if not name.startswith(NOT_IN_THE_PLUGIN)
    }


def build(root: Path, out: Path) -> Path:
    """Write the zip, its unpacked folder and `files.json`. Return the zip."""
    files = plugin_files(root)
    project = tomllib.loads(files["pyproject.toml"].read_text(encoding="utf-8"))
    name = f"{project['tool']['freemocap']['plugin']['name']}-{project['project']['version']}"
    archive, folder = out / f"{name}.zip", out / name
    if folder.exists():
        shutil.rmtree(folder)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w") as target:
        for path, source in files.items():
            # A fixed date, so that the bytes depend only on the files.
            target.writestr(zipfile.ZipInfo(path, (1980, 1, 1, 0, 0, 0)), source.read_bytes(), zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as source:
        source.extractall(folder)
    hashes = {path: hashlib.sha256(source.read_bytes()).hexdigest() for path, source in files.items()}
    (out / "files.json").write_text(json.dumps(hashes, indent=1) + "\n", encoding="utf-8", newline="\n")
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "temp" / "plugin")
    written = build(ROOT, parser.parse_args().out)
    print(written, hashlib.sha256(written.read_bytes()).hexdigest())

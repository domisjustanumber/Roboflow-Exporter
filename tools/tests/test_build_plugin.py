"""The zip of the converter plugin holds what the launch needs, and nothing of the publishing layer."""
import json
import re
import zipfile
from pathlib import Path

from tools.build_plugin import ROOT, build


def test_the_zip_holds_each_module_that_its_modules_import(tmp_path: Path) -> None:
    archive = build(ROOT, tmp_path)
    with zipfile.ZipFile(archive) as opened:
        names = set(opened.namelist())
        text = "\n".join(opened.read(name).decode("utf-8") for name in names if name.endswith(".py"))
    assert {"pyproject.toml", "uv.lock", "LICENSE", "roboflow_exporter/plugin/__main__.py"} <= names
    assert not [name for name in names if "published" in name or "parity" in name]
    for module in set(re.findall(r"^\s*from (roboflow_exporter[\w.]*) import", text, re.MULTILINE)):
        path = module.replace(".", "/")
        assert {f"{path}.py", f"{path}/__init__.py"} & names, module
    assert json.loads((tmp_path / "files.json").read_text(encoding="utf-8")).keys() == names
    assert build(ROOT, tmp_path / "again").read_bytes() == archive.read_bytes()

"""The YAML form of each file that the writers write."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class Quoted(str):
    """A string that the YAML file holds in double quotes: a hash or a version can load as a number."""


class _Dumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


_Dumper.add_representer(Quoted, lambda dumper, data: dumper.represent_scalar("tag:yaml.org,2002:str", str(data), style='"'))


def dump(data: Any, path: Path) -> None:
    """Write a YAML file with LF line ends."""
    text = yaml.dump(data, Dumper=_Dumper, sort_keys=False, explicit_start=True, width=120, allow_unicode=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")

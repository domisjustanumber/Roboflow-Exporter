"""The adapters. Each family has one folder: its plain values in `__init__.py`, and the upstream calls in `upstream.py`."""
from typing import NamedTuple


class Size(NamedTuple):
    """The facts of one size of a family. An item of the dict `SIZES` of the family."""

    upstream_class: str
    side: int
    """The input side in pixels."""
    checkpoint: str
    url: str
    sha256: str
    """The SHA-256 of the checkpoint."""

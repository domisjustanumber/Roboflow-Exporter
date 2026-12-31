"""The adapters. Each family has one folder: its plain values in `__init__.py`, and the upstream calls in `upstream.py`."""
from typing import NamedTuple


class Size(NamedTuple):
    """The facts of one published size of a family. An item of the dict `SIZES` of the family."""

    upstream_class: str
    side: int
    """The input side in pixels."""
    checkpoint: str
    url: str
    sha256: str
    """The SHA-256 of the checkpoint."""


class ModelFacts(NamedTuple):
    """The facts of one model, read from its checkpoint. A published model and the model of a user both have them."""

    upstream_class: str
    side: int
    """The input side in pixels."""
    queries: int
    logits: int
    top_k: int
    classes: list[str | None]
    """The class of each logit slot. None is a slot with no class."""


class MissingClassNamesError(ValueError):
    """The checkpoint does not record class names, or too many for its head. The caller must give them."""

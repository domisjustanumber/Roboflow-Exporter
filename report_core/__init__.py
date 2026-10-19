"""Small, dependency-free helpers shared by report writers.

The package deliberately knows nothing about RF-DETR, ONNX Runtime, or any benchmark implementation.
Callers pass plain data in; these helpers only handle the concerns every report needs: atomic file
writes, stable hashes, timestamps, environment capture, and human-readable formatting.
"""

from __future__ import annotations

from .environment import DEFAULT_TRACKED_PACKAGES, collect_environment, package_version, project_version
from .formatting import format_filesize, format_number, format_percent
from .hashing import describe_file, sha256_bytes, sha256_file, sha256_text
from .io import atomic_write_json, atomic_write_text, read_json
from .timestamps import iso_now, utc_now, utc_stamp

__all__ = [
    "DEFAULT_TRACKED_PACKAGES",
    "atomic_write_json",
    "atomic_write_text",
    "collect_environment",
    "describe_file",
    "format_filesize",
    "format_number",
    "format_percent",
    "iso_now",
    "package_version",
    "project_version",
    "read_json",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
    "utc_now",
    "utc_stamp",
]

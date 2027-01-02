"""Read the public file rf-detr-large-experimental.pth, and compare it with the released large file and the other start files.

Run: uv run --project export_env python decisions/scripts/<this file> START_FOLDER RELEASED_FOLDER
START_FOLDER has rf-detr-<size>-experimental.pth, and RELEASED_FOLDER has rf-detr-large-2026.pth.
The script runs no code of a file: it lists the names in the pickle, and torch loads only data.
"""

import hashlib
import pickletools
import sys
import zipfile
from pathlib import Path

import torch

start_folder, released_folder = map(Path, sys.argv[1:])


def read(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


path = start_folder / "rf-detr-large-experimental.pth"
with zipfile.ZipFile(path) as archive:
    raw = archive.read(next(name for name in archive.namelist() if name.endswith("data.pkl")))
print(hashlib.sha256(path.read_bytes()).hexdigest())
print("types:", sorted({arg for op, arg, _ in pickletools.genops(raw) if op.name == "GLOBAL"}))
start = read(path)
print("keys:", list(start), "class slots:", len(start["model"]["class_embed.bias"]))
large, released = start["model"], read(released_folder / "rf-detr-large-2026.pth")["model"]
assert {key: value.shape for key, value in large.items()} == {key: value.shape for key, value in released.items()}
change = max(float((large[key].float() - released[key].float()).norm() / released[key].float().norm().clamp_min(1e-12)) for key in released)
print(f"against the released large file: {len(released)} tensors, largest relative change of a tensor: {change:.4f}")
for size in ("nano", "small", "medium"):
    other = read(start_folder / f"rf-detr-{size}-experimental.pth")["model"]
    shared = [key for key in large if key in other and other[key].shape == large[key].shape]
    print(f"against the start file of {size}: {sum(torch.equal(large[key], other[key]) for key in shared)} of {len(shared)} tensors with the same shape are equal")

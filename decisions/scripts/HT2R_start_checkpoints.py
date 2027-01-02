"""Read what the start checkpoints of RF-DETR say about their training, and compare them with the released checkpoints.

Run: uv run --project export_env python decisions/scripts/HT2R_start_checkpoints.py START_FOLDER RELEASED_FOLDER
START_FOLDER has rf-detr-<size>-experimental.pth, and RELEASED_FOLDER has rf-detr-<size>.pth.
The script runs no code of a file: it lists the names in the pickle, and torch loads only data.
"""

import argparse
import hashlib
import pickletools
import sys
import types
import zipfile
from pathlib import Path

import torch

start_folder, released_folder = map(Path, sys.argv[1:])
for size in ("nano", "small", "medium"):
    path = start_folder / f"rf-detr-{size}-experimental.pth"
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(next(name for name in archive.namelist() if name.endswith("data.pkl")))
    print(size, hashlib.sha256(path.read_bytes()).hexdigest())
    print("  types:", sorted({arg for op, arg, _ in pickletools.genops(raw) if op.name == "GLOBAL"}))
    start = torch.load(path, map_location="cpu", weights_only=True)
    print("  keys:", list(start), "class slots:", len(start["model"]["class_embed.bias"]))
    with torch.serialization.safe_globals([argparse.Namespace, types.SimpleNamespace]):
        released = torch.load(released_folder / f"rf-detr-{size}.pth", map_location="cpu", weights_only=True)
    print("  released:", {key: getattr(released["args"], key) for key in ("resume", "dataset_file", "encoder")})
    before, after = start["model"], released["model"]
    assert {key: value.shape for key, value in before.items()} == {key: value.shape for key, value in after.items()}
    change = max(float((before[key].float() - after[key].float()).norm() / after[key].float().norm().clamp_min(1e-12)) for key in after)
    print(f"  tensors: {len(after)}, largest relative change of a tensor: {change:.4f}")

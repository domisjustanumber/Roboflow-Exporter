"""Write `parity.yaml`, the manifest of the array files, after `compare` passed for each size. Commit the parity code first:

    uv run python -m roboflow_exporter.parity.manifest rfdetr --list <parity-images.yaml> --out temp/parity
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from roboflow_exporter.artifacts import PRECISIONS, sha256
from roboflow_exporter.parity import FLAT
from roboflow_exporter.sidecar.writer import SOURCE
from roboflow_exporter.sidecar.yaml_file import Quoted, dump

RAW_LIMITS = {"fp32": {"dets": 0.05, "labels": 0.0001}, "fp16": {"dets": 1.0, "labels": 0.002}}
"""The package against the stored outputs of the same file. `dets` is in pixels here, and a part of the input side in the manifest."""


def manifest(folder: Path, reports: dict[str, dict[str, Any]], images: list[dict[str, Any]], commit: str, upstream: dict[str, str], runtime: str) -> dict[str, Any]:
    failed = [size for size, report in reports.items() if not report["pass"]]
    if failed:
        raise ValueError(f"the comparison failed for: {', '.join(failed)}")
    width, height = FLAT["size"]
    flat = np.full((height, width, 3), FLAT["value"], np.uint8)
    dataset = [{"key": image["key"], "source": "coco-val2017", "id": image["id"], "sha256": Quoted(image["sha256"]), "stop_gap": True} for image in images]
    return {
        "parity_format": 2, "exporter": SOURCE, "commit": Quoted(commit), "script": "roboflow_exporter/parity/compare.py",
        "upstream": {"library": upstream["library"], "version": Quoted(upstream["version"])}, "onnx_runtime": Quoted(runtime), "seed": 0,
        "images": [*dataset, {"key": "flat", "made": FLAT, "pixels_sha256": Quoted(hashlib.sha256(flat.tobytes()).hexdigest()), "stop_gap": True}],
        "files": [
            {
                "path": f"{size}.{precision}.npz", "sha256": Quoted(sha256(folder / f"{size}.{precision}.npz")),
                "raw_limit": {**RAW_LIMITS[precision], "dets": RAW_LIMITS[precision]["dets"] / report["side"]},
                "final_limit": report[precision]["export"]["final_limit"],
                "inputs": {key: Quoted(value) for key, value in report[precision]["inputs"].items()},
            }
            for size, report in reports.items() for precision in PRECISIONS
        ],
    }


def main() -> None:
    import onnxruntime  # skellytracker brings it

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("--list", type=Path, required=True, help="parity-images.yaml of skellyspecs")
    parser.add_argument("--out", type=Path, required=True, help="the folder of compare.py")
    args = parser.parse_args()
    if subprocess.check_output(["git", "status", "--porcelain", "--", "roboflow_exporter"], text=True):
        raise SystemExit("commit the code first: the manifest names the commit of the script")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    family = importlib.import_module(f"roboflow_exporter.families.{args.family}")
    reports = {size: json.loads((args.out / f"{size}.json").read_text(encoding="utf-8")) for size in family.SIZES}
    images = yaml.safe_load(args.list.read_text(encoding="utf-8"))["images"]
    folder = args.out / "parity"
    dump(manifest(folder, reports, images, commit, family.UPSTREAM, onnxruntime.__version__), folder / "parity.yaml")
    print(folder / "parity.yaml", len(reports) * len(PRECISIONS), "files")


if __name__ == "__main__":
    main()

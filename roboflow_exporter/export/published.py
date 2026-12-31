"""Export the published sizes: the convert step two times, the hashes and the lineage record of each file.

Run it in the export environment, from the root of the repository:

    uv run --project export_env python -m roboflow_exporter.export.published rfdetr --sizes nano,small

It exports each file two times and stops when the two files differ. The export root gets the files of a size
only after this check.
"""
from __future__ import annotations

import argparse
import importlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import onnx

from roboflow_exporter.artifacts import (
    PRECISIONS,
    lineage_name,
    onnx_name,
    published_checkpoint,
    sha256,
)
from roboflow_exporter.export.chain import FLOAT32_OPS, convert

BATCHES = (1, 2, 3, 6)


def lineage_record(values: Any, size: str, batch: int, precision: str, path: Path) -> dict[str, Any]:
    graph, facts = onnx.load(path, load_external_data=False), values.SIZES[size]
    return {
        "file": path.name, "family": values.MODEL_ID, "size": size, "precision": precision, "batch": batch,
        "upstream": values.UPSTREAM,
        "checkpoint": {"url": facts.url, "sha256": facts.sha256},
        "export": {"tool": f"torch {version('torch')}", "opset": graph.opset_import[0].version, "ir_version": graph.ir_version},
        "graph_changes": values.GRAPH_CHANGES,
        "fp16": {
            "tool": f"onnxconverter-common {version('onnxconverter-common')}",
            "settings": {"keep_io_types": True, "op_block_list": f"default and {', '.join(FLOAT32_OPS)}"},
            "steps": "drop_noop_casts, casts to float16, value_info removed",
        } if precision == "fp16" else None,
        "sha256": sha256(path), "bytes": path.stat().st_size, "published": None,
    }


def export_size(values: Any, upstream: Any, size: str, weights: Path, root: Path) -> None:
    """Convert one size two times. When the two runs agree, put its files and its lineage file in the export root."""
    model, _ = upstream.open_checkpoint(published_checkpoint(values.SIZES[size], weights))
    facts = upstream.model_facts(model, [name for name in values.CLASSES if name])
    if facts != values.published_facts(size):
        raise ValueError(f"{size}: the facts of the checkpoint are not the published facts: {facts}")
    folder = root / values.FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    # In the export root, so that each move is a rename on one disk.
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        first, second = Path(temporary) / "first", Path(temporary) / "second"
        for run in (first, second):
            run.mkdir()
            convert(upstream, model, run, values.MODEL_ID, size, BATCHES)
        records = []
        for batch in BATCHES:
            for precision in PRECISIONS:
                record = lineage_record(values, size, batch, precision, first / onnx_name(values.MODEL_ID, size, batch, precision))
                if record["sha256"] != sha256(second / record["file"]):
                    raise RuntimeError(f"two exports of {record['file']} differ")
                records.append(record)
        for record in records:
            (first / record["file"]).replace(folder / record["file"])
            print(record["file"], record["sha256"][:12], record["bytes"], flush=True)
    # One lineage file for each size, so that two sizes can export at the same time.
    (folder / lineage_name(values.MODEL_ID, size)).write_text(json.dumps(records, indent=1) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family")
    parser.add_argument("--sizes", help="comma list; default: each size of the family")
    parser.add_argument("--weights", type=Path, default=Path("model_cache"))
    parser.add_argument("--root", type=Path, default=Path("exports"))
    args = parser.parse_args()
    values = importlib.import_module(f"roboflow_exporter.families.{args.family}")
    upstream = importlib.import_module(f"roboflow_exporter.families.{args.family}.upstream")
    for size in args.sizes.split(",") if args.sizes else values.SIZES:
        export_size(values, upstream, size, args.weights, args.root)


if __name__ == "__main__":
    main()

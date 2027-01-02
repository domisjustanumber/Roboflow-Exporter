"""Do the files of `roboflow_exporter/parity/` pass with another thread count? Run it after the three steps, in the main environment:

    uv run python -m decisions.scripts.6KHN_threads nano 3 temp/parity

It prints the largest difference from the stored raw rows, and the gate of the package against the stored limit.
"""
import json
import sys
from pathlib import Path

import numpy as np
import skellytracker.core.eps.session as eps
from skellytracker.core.detectors import create_detector
from skellytracker.core.detectors.generic.inference import run_batches

from roboflow_exporter.parity.compare import check_gate, compare_image
from roboflow_exporter.sidecar.writer import SOURCE, project_version

size, threads, folder = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
eps.cpu_thread_count = lambda cpu_threads=None: threads
host, reference = np.load(folder / f"{size}.host.npz"), np.load(folder / f"{size}.reference.npz")
report = json.loads((folder / f"{size}.json").read_text(encoding="utf-8"))
keys = [name.removesuffix("/image") for name in host.files if name.endswith("/image")]
for precision in ("fp32", "fp16"):
    detector = create_detector(f"rfdetr@{SOURCE}=={project_version()}", execution_provider="cpu", size=size, precision=precision, user_root=Path("exports"))
    assert detector.session.get_session_options().intra_op_num_threads == threads
    raw = run_batches(detector.session, detector.sidecar, np.stack([host[f"{key}/{precision}/input"] for key in keys]))
    stored = np.load(folder / "parity" / f"{size}.{precision}.npz")
    worst = {
        name: max(float(np.abs(raw[name][row][stored[f"{key}__raw_rows"]].astype(np.float64) - stored[f"{key}__raw_{name}"]).max()) for row, key in enumerate(keys))
        for name in ("dets", "labels")
    }
    images = []
    for key, found in zip(keys, detector.detect([host[f"{key}/image"] for key in keys], min_score=0.3), strict=True):
        package = {"boxes": np.asarray(found.boxes), "scores": np.asarray(found.scores), "classes": np.asarray(found.class_indices)}
        accepted = {name: reference[f"{key}/accepted/{name}"] for name in package}
        images.append(compare_image(accepted, package, np.tile(report["side"] / np.array(host[f"{key}/image"].shape[1::-1]), 2), 0.5))
    limit = report[precision]["export"]["final_limit"]
    print(size, precision, threads, "threads, raw:", worst, "gate:", check_gate(images, limit, report["side"], 0.5), "limit:", limit)
    detector.close()

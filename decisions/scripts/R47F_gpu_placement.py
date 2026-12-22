"""The nodes on the CPU for each file on each GPU EP, and the effect of TF32 on the fp32 result.

Run it in the environment of skellytracker:

    python decisions/scripts/R47F_gpu_placement.py temp/parity cuda trt-rtx
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[2]))
from skellytracker.core.detectors.catalog import get_detector, load_detector_sidecar  # noqa: E402
from skellytracker.core.detectors.generic import open_session  # noqa: E402

from roboflow_exporter.sidecar.writer import project_version  # noqa: E402

folder, providers = Path(sys.argv[1]), sys.argv[2:]
key = f"rfdetr@roboflow-exporter=={project_version()}"
entry, sidecar = get_detector(key, "exports"), load_detector_sidecar(key, "exports")


def scores(session, tensor):
    logits = session.run(["labels"], {"input": np.repeat(tensor[None], session.get_inputs()[0].shape[0], 0)})[0][0]
    return np.sort((1 / (1 + np.exp(-logits.astype(np.float64)))).max(1))[::-1][:20]


for provider in providers:
    for size in sidecar.sizes:
        tensor = np.load(folder / f"{size}.npz")["coco_000000001000/input"].astype(np.float32)
        truth = scores(open_session(entry, sidecar, size, "fp32", execution_provider="cpu", batch=1)[0], tensor)
        for precision, batch, options in (("fp32", 1, None), ("fp32", 1, {"use_tf32": "0"}), ("fp16", 1, None), ("fp16", 3, None)):
            if options and provider != "cuda":
                continue
            start = time.perf_counter()
            try:
                session, report = open_session(entry, sidecar, size, precision, execution_provider=provider, batch=batch, ep_options=options)
                error = float(np.abs(scores(session, tensor) - truth).max())
                print(provider, size, precision, f"b{batch}", options or "", f"cpu_nodes {report.cpu_nodes} {report.cpu_op_types} score change {error:.1e} ({time.perf_counter() - start:.0f} s)", flush=True)
            except Exception as failure:  # noqa: BLE001 - the script reports each failure and goes on
                print(provider, size, precision, f"b{batch}", options or "", type(failure).__name__, str(failure)[:300], flush=True)

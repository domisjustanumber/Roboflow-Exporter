"""Compare the files of the export chain with the unchanged upstream export, and the converted with the native batches.

First write the unchanged upstream export of each size, in the export environment. Then compare, in an
environment of skellytracker. The inputs are seeded noise and the input tensors of `parity/reference.py`:

    uv run --project export_env python decisions/scripts/E6AD_graph_changes.py raw nano temp/raw
    python decisions/scripts/E6AD_graph_changes.py compare nano temp/raw temp/parity
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))
from roboflow_exporter.families.rfdetr import FOLDER, SIZES  # noqa: E402

command, size, raw = sys.argv[1], sys.argv[2], Path(sys.argv[3])
if command == "raw":
    from roboflow_exporter.export.chain import OPSET
    from roboflow_exporter.families.rfdetr.upstream import load, raw_export

    print(raw_export(load(size, Path("model_cache")), 3, OPSET, raw / size, patched=False))
    sys.exit()

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from skellytracker.core.detectors.generic.batch_conversion import (  # noqa: E402
    model_batch_convert,
)

options = ort.SessionOptions()
options.log_severity_level = 3
reference = np.load(Path(sys.argv[4]) / f"{size}.npz")
images = np.stack([reference[name] for name in sorted(reference.files) if name.endswith("/input")][:6]).astype(np.float32)
side = SIZES[size][1]
inputs = {"noise": np.random.default_rng(0).standard_normal((6, 3, side, side), dtype=np.float32), "images": images}


def same(one, other, batch):
    sessions = [ort.InferenceSession(str(model) if isinstance(model, Path) else model, options, providers=["CPUExecutionProvider"]) for model in (one, other)]
    result = []
    for name, tensor in inputs.items():
        a, b = (session.run(None, {"input": tensor[:batch]}) for session in sessions)
        equal = all(np.array_equal(left, right) for left, right in zip(a, b, strict=True))
        result.append(f"{name} {'bit-identical' if equal else 'DIFFERENT'}")
    return ", ".join(result)


def file(batch, precision):
    return Path("exports") / FOLDER / f"rfdetr-{size}_b{batch}_{precision}.onnx"


(unchanged,) = (raw / size).glob("*.onnx")
print(size, "fp32 b3 against the unchanged upstream export:", same(file(3, "fp32"), unchanged, 3), flush=True)
for precision in ("fp32", "fp16"):
    for batch in (1, 2, 6):
        converted = model_batch_convert(str(file(3, precision)), source_batch=3, target_batch=batch)
        print(size, precision, f"b3 converted to b{batch} against the native export:", same(converted, file(batch, precision), batch), flush=True)

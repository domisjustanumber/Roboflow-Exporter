"""Show the detection whose box moves most between the CPU EP and a GPU EP, and the slots of the model that give it. In the main environment:

    uv run python decisions/scripts/TYS3_moved_box.py small fp32 cuda trt-rtx --device gpu:10de:2484:0
    uv run python decisions/scripts/TYS3_moved_box.py small fp32 cuda trt-rtx --device gpu:10de:2484:0 --image coco_000000413552 [--tf32 0]

It runs each EP two times, each time in a new session. A slot is a row of `dets` and `labels`. Each box is in pixels of the model input.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from skellytracker.core.detectors.models.catalog import get_detector, load_detector_sidecar
from skellytracker.core.detectors.models.session import open_session
from skellytracker.core.detectors.processing.post.object_selection_top_k import decode_top_k

sys.path.insert(0, str(Path(__file__).parents[2]))
from roboflow_exporter.parity import sigmoid  # noqa: E402
from roboflow_exporter.parity.compare import iou  # noqa: E402
from roboflow_exporter.sidecar.writer import SOURCE, project_version  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("size")
parser.add_argument("precision")
parser.add_argument("providers", nargs="+")
parser.add_argument("--device")
parser.add_argument("--image", help="look only at this image. Each image runs, so the batches stay the same")
parser.add_argument("--tf32", choices=("0", "1"), help="the option use_tf32 of the EP cuda")
parser.add_argument("--parity", type=Path, default=Path("temp/parity"))
args = parser.parse_args()
KEY = f"rfdetr@{SOURCE}=={project_version()}"
entry, sidecar = get_detector(KEY, "exports"), load_detector_sidecar(KEY, "exports")
with np.load(args.parity / f"{args.size}.host.npz") as host:
    keys = [name.removesuffix("/image") for name in host.files if name.endswith("/image")]
    tensors = np.stack([host[f"{key}/{args.precision}/input"] for key in keys])
side = tensors.shape[-1]


def run(provider, precision):
    """Return the raw outputs of each image. The batches are those of C1BQ_gpu_and_overflow.py."""
    device = {} if provider == "cpu" else {"device_key": args.device}
    if provider == "cuda" and args.tf32:
        device["ep_options"] = {"use_tf32": args.tf32}
    session, _ = open_session(entry, sidecar, args.size, precision, execution_provider=provider, **device)
    batch = session.get_inputs()[0].shape[0]
    rows = np.arange(-(-len(tensors) // batch) * batch) % len(tensors)
    parts = [session.run(["dets", "labels"], {"input": tensors[part]}) for part in rows.reshape(-1, batch)]
    return [np.concatenate(part)[:len(tensors)] for part in zip(*parts, strict=True)]


def decode(dets, labels):
    return decode_top_k(dets, labels, sidecar.object.decode, sidecar.object.classes, (side, side), None)


def slots(dets, labels, box, label):
    """Return the slots of this class that overlap the box, the best score first: the slot, its score, its box and the IoU."""
    xyxy = np.concatenate([dets[:, :2] - dets[:, 2:] / 2, dets[:, :2] + dets[:, 2:] / 2], axis=1).astype(np.float64) * side
    scores, near = sigmoid(labels)[:, label], iou(box[None], xyxy)[0]
    order = [slot for slot in np.argsort(-scores, kind="stable") if near[slot] > 0.5][:4]
    return [f"slot {slot}: score {scores[slot]:.4f}, box {np.round(xyxy[slot], 1).tolist()}, IoU {near[slot]:.3f}" for slot in order]


reference, first = run("cpu", args.precision), {}
for provider in args.providers:
    for number in (1, 2):
        found, worst = run(provider, args.precision), None
        same = f", equal to run 1: {all(np.array_equal(a, b) for a, b in zip(first[provider], found, strict=True))}" if number == 2 else ""
        first.setdefault(provider, found)
        for image in range(len(keys)) if not args.image else [keys.index(args.image)]:
            one, other = decode(reference[0][image], reference[1][image]), decode(found[0][image], found[1][image])
            near = iou(one["boxes"], other["boxes"]) * (one["class_indices"][:, None] == other["class_indices"][None])
            while near.size and near.max() > 0:
                a, b = np.unravel_index(near.argmax(), near.shape)
                moved = float(np.abs(one["boxes"][a] - other["boxes"][b]).max())
                if worst is None or moved > worst[0]:
                    worst = (moved, float(near[a, b]), image, one, int(a), other, int(b))
                near[a], near[:, b] = 0, 0
        moved, overlap, image, one, a, other, b = worst
        label = int(one["class_indices"][a])
        print(f"{provider} run {number}{same}: {keys[image]}, {sidecar.object.classes[label]}, the box moves {moved:.2f} px, IoU {overlap:.4f}")
        for name, row, index, raw in (("cpu", one, a, reference), (provider, other, b, found)):
            box = row["boxes"][index]
            print(f"  {name}: slot {row['rows'][index]}, score {row['scores'][index]:.4f}, size {box[2] - box[0]:.1f} x {box[3] - box[1]:.1f}, box {np.round(box, 1).tolist()}")
            for text in slots(raw[0][image], raw[1][image], box, label):
                print("     ", text)
        slot = int(one["rows"][a])
        print(f"  the same slot {slot} on {provider}: largest raw box change {float(np.abs(reference[0][image][slot] - found[0][image][slot]).max()) * side:.2f} px")

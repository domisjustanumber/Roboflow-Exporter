"""Compare each published file on a GPU EP, and look for an overflow in each fp16 file. The rules are in "Opset and GPU placement" of
`model-sidecars/model-addition-workflow/validation-and-publishing.md` of skellyspecs. Run it in the main environment, one EP at a time:

    uv run python decisions/scripts/C1BQ_gpu_and_overflow.py gpu trt-rtx --device gpu:10de:2484:0 --out temp/gpu
    uv run python decisions/scripts/C1BQ_gpu_and_overflow.py overflow --out temp/gpu

The inputs are the tensors of `<size>.host.npz` of `roboflow_exporter.parity.host`. Each slot of a batch has another image.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from skellytracker.core.detectors.models.catalog import get_detector, load_detector_sidecar
from skellytracker.core.detectors.models.session import open_session
from skellytracker.core.detectors.processing.post.object_selection_top_k import decode_top_k

sys.path.insert(0, str(Path(__file__).parents[2]))
from roboflow_exporter.parity.compare import clear_difference, compare_image  # noqa: E402
from roboflow_exporter.sidecar.writer import SOURCE, project_version  # noqa: E402

LIMIT = 32752
"""Half of the largest finite float16 number."""
OUTPUTS = 150
"""The inner tensors of one run. More of them need more memory."""
KEY, ROOT = f"rfdetr@{SOURCE}=={project_version()}", "exports"


def batches(tensors, size):
    """Give each batch `size` different inputs. The first inputs fill the last batch."""
    rows = np.arange(-(-len(tensors) // size) * size) % len(tensors)
    return [tensors[part] for part in rows.reshape(-1, size)]


def tensors_of(folder, size, precision):
    with np.load(folder / f"{size}.host.npz") as host:
        keys = [name.removesuffix("/image") for name in host.files if name.endswith("/image")]
        return np.stack([host[f"{key}/{precision}/input"] for key in keys])


def run(session, tensors, sidecar):
    """Return the decoded rows of each input in model-input pixels, and if each raw value of the input is finite."""
    size = session.get_inputs()[0].shape[0]
    parts = [session.run(["dets", "labels"], {"input": batch}) for batch in batches(tensors, size)]
    dets, labels = (np.concatenate(part)[:len(tensors)] for part in zip(*parts, strict=True))
    finite = np.isfinite(dets).all(axis=(1, 2)) & np.isfinite(labels).all(axis=(1, 2))
    rows = []
    for boxes, logits in zip(dets, labels, strict=True):
        found = decode_top_k(boxes, logits, sidecar.object.decode, sidecar.object.classes, tensors.shape[-2:], None)
        rows.append({"boxes": found["boxes"], "scores": found["scores"], "classes": found["class_indices"]})
    return rows, finite


def compare(expected, found):
    images = [compare_image(one, other, np.ones(4), 0) for one, other in zip(expected, found, strict=True)]
    boxes = np.concatenate([image.box for image in images])
    return {**clear_difference(images), "pairs": int(np.isfinite(boxes).sum()), "one_side": int(np.isinf(boxes).sum()),
            "largest_box": float(boxes[np.isfinite(boxes)].max(initial=0)),
            "largest_score": float(max((value for image in images for value in image.score if np.isfinite(value)), default=0))}


def gpu(args, entry, sidecar):
    report = {}
    for size in args.sizes or sidecar.sizes:
        tensors = tensors_of(args.parity, size, "fp32")
        session, _ = open_session(entry, sidecar, size, "fp32", execution_provider="cpu")
        reference, finite = run(session, tensors, sidecar)
        del session
        on_gpu = {}
        for precision in ("fp32", "fp16"):
            name = f"{size} {precision}"
            try:
                session, placed = open_session(entry, sidecar, size, precision, execution_provider=args.provider, device_key=args.device)
                on_gpu[precision], now_finite = run(session, tensors_of(args.parity, size, precision), sidecar)
            except Exception as failure:  # noqa: BLE001 - a failed run is a result
                report[name] = {"pass": False, "error": f"{type(failure).__name__}: {failure}"[:600]}
                print(args.provider, name, json.dumps(report[name]), flush=True)
                continue
            expected = reference if precision == "fp32" else on_gpu.get("fp32")
            if expected is None:
                report[name] = {"pass": False, "error": "fp32 did not run on this EP, so fp16 has no reference"}
                continue
            result = compare(expected, on_gpu[precision])
            lost = int((finite & ~now_finite).sum())
            report[name] = {
                **result, "pass": result["pass"] and not lost, "lost": lost, "inputs": len(tensors), "batch": session.get_inputs()[0].shape[0],
                "cpu_nodes": placed.cpu_nodes, "cpu_op_types": list(placed.cpu_op_types), "gpu": args.device,
                # The rows of the next input must fail. If they pass, the comparison sees nothing.
                "control_fails": not compare(expected, on_gpu[precision][1:] + on_gpu[precision][:1])["pass"],
            }
            print(args.provider, name, json.dumps(report[name]), flush=True)
            del session
    return report


def twins(fp32, fp16):
    """Return the fp32 tensor of each float16 tensor, and the float16 tensors with no twin."""
    types = {value.name: value.type.tensor_type.elem_type for value in onnx.shape_inference.infer_shapes(fp16, strict_mode=True).graph.value_info}
    producer = {name: node for node in fp16.graph.node for name in node.output}
    if missing := [name for name in producer if name not in types and name not in {value.name for value in fp16.graph.output}]:
        raise ValueError(f"no type for {missing[:5]}")
    checked = [name for name in producer if types.get(name) == onnx.TensorProto.FLOAT16]
    checked += [tensor.name for tensor in fp16.graph.initializer if tensor.data_type == onnx.TensorProto.FLOAT16]
    known = {name for node in fp32.graph.node for name in node.output} | {value.name for value in (*fp32.graph.initializer, *fp32.graph.input)}
    final = {node.input[0]: node.output[0] for node in fp16.graph.node if node.op_type == "Cast" and node.output[0] in {value.name for value in fp16.graph.output}}
    found = {}
    for name in checked:
        cast = producer.get(name)
        read = cast.input[0] if cast is not None and cast.op_type == "Cast" else None
        found[name] = next((twin for twin in (name, read, final.get(name)) if twin in known), None)
    return {name: twin for name, twin in found.items() if twin}, [name for name, twin in found.items() if not twin]


def overflow(args, entry, sidecar):
    report = {}
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    for size in args.sizes or sidecar.sizes:
        fp32, fp16 = (onnx.load(entry.artifact(size, precision).path) for precision in ("fp32", "fp16"))
        pairs, no_twin = twins(fp32, fp16)
        constants = {tensor.name: onnx.numpy_helper.to_array(tensor) for tensor in fp32.graph.initializer}
        largest = {name: float(np.abs(constants[name]).max(initial=0)) for name in pairs.values() if name in constants}
        tensors = tensors_of(args.parity, size, "fp32")
        largest |= {"input": float(np.abs(tensors).max())} if "input" in pairs.values() else {}
        inner = sorted(set(pairs.values()) - set(largest))
        outputs = list(fp32.graph.output)
        for start in range(0, len(inner), OUTPUTS):
            names = inner[start:start + OUTPUTS]
            del fp32.graph.output[:]
            fp32.graph.output.extend([next((value for value in outputs if value.name == name), onnx.ValueInfoProto(name=name)) for name in names])
            session = ort.InferenceSession(fp32.SerializeToString(), options, providers=["CPUExecutionProvider"])
            for batch in batches(tensors, session.get_inputs()[0].shape[0]):
                for name, value in zip(names, session.run(names, {"input": batch}), strict=True):
                    here = float(np.nan_to_num(np.abs(value.astype(np.float64)), nan=np.inf).max(initial=0))
                    largest[name] = max(largest.get(name, 0), here)
        first = sorted(largest.items(), key=lambda item: -item[1])[:3]
        report[size] = {"pass": first[0][1] <= LIMIT, "checked": len(pairs) + len(no_twin), "twins": len(largest), "no_twin": no_twin, "largest": first}
        print(size, json.dumps(report[size]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("check", choices=("gpu", "overflow"))
    parser.add_argument("provider", nargs="?", default="cpu")
    parser.add_argument("--device", help="the device key of the GPU. Without it, skellytracker chooses the GPU")
    parser.add_argument("--sizes", type=lambda text: text.split(","))
    parser.add_argument("--parity", type=Path, default=Path("temp/parity"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entry, sidecar = get_detector(KEY, ROOT), load_detector_sidecar(KEY, ROOT)
    report = (gpu if args.check == "gpu" else overflow)(args, entry, sidecar)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.check}-{args.provider}.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

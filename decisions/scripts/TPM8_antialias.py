"""The effect of an antialiased resize on RF-DETR: COCO AP, and the persons of 1080p frames.

Each command compares `off` (cv2.INTER_LINEAR, the sidecar) with `on` (a triangle filter that grows with the
downscale, as in torchvision with antialias=True). Run the first command in the export environment, and the other
commands in the environment of the exporter:

    uv run --project export_env python decisions/scripts/TPM8_antialias.py reference <val2017> temp/tpm8
    uv run python decisions/scripts/TPM8_antialias.py resize temp/tpm8
    uv run python decisions/scripts/TPM8_antialias.py coco <size> <val2017> <instances_val2017.json> [area]
    uv run python decisions/scripts/TPM8_antialias.py persons <size> <3DPW folder> <folder of videos>

- `reference` and `resize` compare the two filters of this file with torchvision.
- `coco` gives the AP and a paired bootstrap over the images. With `area`, `on` is cv2.INTER_AREA.
- `persons` gives the recall of the labelled persons of 3DPW, with a bootstrap over the sequences. For each video, it
  gives the number of frames with a person.
"""
import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np

SIDE = {"nano": 384, "small": 512, "medium": 576, "large": 704}
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
ARMS = ("off", "on")
PERSON = 1


@cache
def triangle(source, target):
    """The weights of the antialiased bilinear filter, one row for each target pixel."""
    scale = source / target
    support, centre = max(scale, 1.0), (np.arange(target)[:, None] + 0.5) * scale
    low, high = np.floor(centre - support + 0.5).clip(0), np.floor(centre + support + 0.5).clip(max=source)
    index = np.arange(source)[None]
    weight = (1 - np.abs(index + 0.5 - centre) / support).clip(0) * ((index >= low) & (index < high))
    return (weight / weight.sum(1, keepdims=True)).astype(np.float32)


def resize(rgb, side, arm):
    image = rgb.astype(np.float32) / 255
    if arm != "on":
        import cv2

        return cv2.resize(image, (side, side), interpolation={"off": cv2.INTER_LINEAR, "area": cv2.INTER_AREA}[arm])
    height, width = image.shape[:2]
    rows = (triangle(height, side) @ image.reshape(height, -1)).reshape(side, width, 3)
    return np.einsum("sw,hwc->hsc", triangle(width, side), rows, optimize=True)


def read(path):
    import cv2

    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION), cv2.COLOR_BGR2RGB)


def decode(boxes, logits, shape):
    """The 300 best rows (x, y, w, h, score, class) in source pixels."""
    scores = 1 / (1 + np.exp(-logits.astype(np.float64))).reshape(-1)
    best = np.argsort(-scores, kind="stable")[:300]
    query, label = best // 91, best % 91
    x, y, w, h = boxes[query].astype(np.float64).T
    return np.stack([(x - w / 2) * shape[1], (y - h / 2) * shape[0], w * shape[1], h * shape[0], scores[best], label], 1)


def detect(size, frames, on="on"):
    """Run the fp32 file on `trt-rtx`. `frames` are calls that give an RGB image. Return {arm: [rows]}."""
    import cv2
    from skellytracker.core.detectors.catalog import get_detector, load_detector_sidecar
    from skellytracker.core.detectors.generic import open_session

    sys.path.insert(0, str(Path(__file__).parents[2]))
    from roboflow_exporter.sidecar.writer import project_version

    cv2.setNumThreads(1)
    key = f"rfdetr@roboflow-exporter=={project_version()}"
    entry, sidecar = get_detector(key, "exports"), load_detector_sidecar(key, "exports")
    session = open_session(entry, sidecar, size, "fp32", execution_provider="trt-rtx", batch=6)[0]
    batch, side, rows = session.get_inputs()[0].shape[0], SIDE[size], {arm: [] for arm in ARMS}

    def prepare(frame):
        rgb = frame()
        return rgb.shape[:2], *(((resize(rgb, side, arm) - MEAN) / STD).transpose(2, 0, 1) for arm in ("off", on))

    with ThreadPoolExecutor(10) as pool:
        for start in range(0, len(frames), 24):
            ready = list(pool.map(prepare, frames[start:start + 24]))
            for number, arm in enumerate(ARMS, 1):
                for first in range(0, len(ready), batch):
                    part = ready[first:first + batch]
                    tensor = np.stack([item[number] for item in part] + [part[-1][number]] * (batch - len(part)))
                    boxes, logits = session.run(["dets", "labels"], {"input": tensor})
                    rows[arm] += [decode(boxes[i], logits[i], item[0]) for i, item in enumerate(part)]
    return rows


def overlap(one, many, crowd=False):
    """The IoU of one box with many boxes. For a crowd box, the union is the area of `one`, as in COCO."""
    low, high = np.maximum(one[:2], many[:, :2]), np.minimum(one[:2] + one[2:4], many[:, :2] + many[:, 2:4])
    inner, area = (high - low).clip(0).prod(1), one[2] * one[3]
    return inner / np.where(crowd, area, area + many[:, 2] * many[:, 3] - inner)


def match(rows, truth, classes):
    """The COCO match for all areas and 100 detections. Return {class: (image, true positive, ignored)}, by score."""
    found = {label: [] for label in classes}
    for image, detections in enumerate(rows):
        for label in np.unique(detections[:, 5]).astype(int):
            if label not in found:
                continue
            boxes = detections[detections[:, 5] == label][:100]
            labels = truth.get((image, label), [])
            hit, ignored = np.zeros((2, 10, len(boxes)), bool)
            if labels:
                target, crowd = np.array([item["bbox"] for item in labels], float), np.array([item["iscrowd"] for item in labels], bool)
                values = [overlap(box, target, crowd) for box in boxes]
                for level, limit in enumerate(np.linspace(0.5, 0.95, 10)):
                    used = crowd.copy()
                    for row, value in enumerate(values):
                        free = np.where(used, -1, value)
                        if free.max() >= limit:
                            used[free.argmax()] = hit[level, row] = True
                        else:
                            ignored[level, row] = (value[crowd] >= limit).any()
            found[label].append((np.full(len(boxes), image), boxes[:, 4], hit, ignored))
    result = {}
    for label, parts in found.items():
        if parts:
            image, score, hit, ignored = (np.concatenate(part, -1) for part in zip(*parts, strict=True))
            order = np.argsort(-score, kind="stable")
            result[label] = image[order], hit[:, order], ignored[:, order]
    return result


def precision(matches, positives, weight):
    """The COCO AP of all classes and of the class person, in percent. `weight` is the count of each image."""
    result = {}
    for label, count in positives.items():
        total = (count * weight).sum()
        if total == 0:
            continue
        if label not in matches:
            result[label] = 0.0
            continue
        image, hit, ignored = matches[label]
        good, bad = np.cumsum(hit * weight[image], 1), np.cumsum((~hit & ~ignored) * weight[image], 1)
        curve = np.maximum.accumulate((good / np.maximum(good + bad, 1e-12))[:, ::-1], 1)[:, ::-1]
        curve = np.pad(curve, ((0, 0), (0, 1)))
        steps = [np.searchsorted(recall, np.linspace(0, 1, 101)) for recall in good / total]
        result[label] = np.mean([line[step].mean() for line, step in zip(curve, steps, strict=True)])
    return np.array([np.mean(list(result.values())), result.get(PERSON, 0)]) * 100


def interval(values):
    return np.percentile(values, [2.5, 97.5], axis=0).T.round(3).tolist()


def coco(size, folder, annotations, on="on"):
    data = json.loads(Path(annotations).read_text(encoding="utf-8"))
    files = sorted(Path(folder).glob("*.jpg"))
    number, classes = {int(path.stem): i for i, path in enumerate(files)}, [item["id"] for item in data["categories"]]
    truth, positives = {}, {label: np.zeros(len(files)) for label in classes}
    for item in data["annotations"]:
        image = number[item["image_id"]]
        truth.setdefault((image, item["category_id"]), []).append(item)
        positives[item["category_id"]][image] += not item["iscrowd"]
    rows = detect(size, [lambda path=path: read(path) for path in files], on)
    matches, one = {arm: match(rows[arm], truth, classes) for arm in ARMS}, np.ones(len(files))
    ap = {arm: precision(matches[arm], positives, one) for arm in ARMS}
    random, change = np.random.default_rng(0), []
    for _ in range(200):
        weight = np.bincount(random.integers(0, len(files), len(files)), minlength=len(files)).astype(float)
        change.append(precision(matches["on"], positives, weight) - precision(matches["off"], positives, weight))
    return {"size": size, "on": on, "images": len(files), "AP all, person": {arm: value.round(2).tolist() for arm, value in ap.items()},
            "change": (ap["on"] - ap["off"]).round(3).tolist(), "interval": interval(change)}


class NumpyOnly(pickle.Unpickler):
    """The label files of 3DPW are pickle files. This class loads no code except the array types of NumPy."""

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" or (module, name) == ("_codecs", "encode"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name} is not permitted")


def persons(size, folder, videos):
    import cv2

    files, people, sequence = [], [], []
    for labels in sorted(Path(folder, "sequenceFiles").glob("*/*.pkl")):
        with labels.open("rb") as stream:
            points = NumpyOnly(stream, encoding="latin1").load()["poses2d"]
        for path in sorted(Path(folder, "imageFiles", labels.stem).glob("*.jpg")):
            frame = int(path.stem.split("_")[1])
            files.append(path)
            sequence.append(labels.stem)
            seen = [person[frame][:2, person[frame][2] > 0.3] for person in points if frame < len(person)]
            people.append([point for point in seen if point.shape[1] >= 8])
    rows = detect(size, [lambda path=path: read(path) for path in files])
    scores, name = [], []
    for frame, seen in enumerate(people):
        for point in seen:
            box, line = np.concatenate([point.min(1), np.ptp(point, 1)]), []
            for arm in ARMS:
                found = rows[arm][frame][rows[arm][frame][:, 5] == PERSON]
                inside = ((point.T[None] > found[:, None, :2]) & (point.T[None] < found[:, None, :2] + found[:, None, 2:4])).all(2).mean(1)
                line.append(found[(overlap(box, found) >= 0.4) & (inside >= 0.8), 4].max(initial=0))
            scores.append(line)
            name.append(sequence[frame])
    recall, names = (np.array(scores) >= 0.5) * 100.0, sorted(set(name))
    groups, random = [recall[np.array(name) == item] for item in names], np.random.default_rng(0)
    change = [np.diff(np.concatenate([groups[i] for i in random.integers(0, len(names), len(names))]).mean(0))[0] for _ in range(2000)]
    result = {"size": size, "frames": len(files), "persons": len(scores), "sequences": len(names), "recall": recall.mean(0).round(2).tolist(),
              "change": round(float(np.diff(recall.mean(0))[0]), 3), "interval": interval(change), "videos: frames, with a person": []}
    for path in sorted(Path(videos).glob("*.mp4")):
        capture, frames = cv2.VideoCapture(str(path)), []
        while (image := capture.read()[1]) is not None:
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        rows = detect(size, [lambda image=image: image for image in frames])
        seen = [sum(bool(((row[:, 5] == PERSON) & (row[:, 4] >= 0.5)).any()) for row in rows[arm]) for arm in ARMS]
        result["videos: frames, with a person"].append([len(frames), *seen])
    return result


def reference(folder, out):
    import torchvision.transforms.functional as functional
    from PIL import Image

    arrays = {}
    for path in sorted(Path(folder).glob("*.jpg"))[::500]:
        image = Image.open(path).convert("RGB")
        arrays[path.stem] = np.asarray(image)
        for side in SIDE.values():
            for arm in ARMS:
                arrays[f"{path.stem} {side} {arm}"] = functional.resize(functional.to_tensor(image), [side, side], antialias=arm == "on").numpy()
            arrays[f"{path.stem} {side} pil"] = functional.to_tensor(functional.resize(image, [side, side])).numpy()
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out, "reference.npz"), **arrays)


def compare_resize(out):
    """The largest difference from torchvision, on the 0-255 scale. `pil` is the resize of the upstream training."""
    largest = {}
    with np.load(Path(out, "reference.npz")) as arrays:
        for key in arrays.files:
            if " " in key:
                image, side, arm = key.split()
                mine = resize(arrays[image], int(side), "off" if arm == "off" else "on").transpose(2, 0, 1)
                largest[arm] = max(largest.get(arm, 0.0), float(np.abs(mine - arrays[key]).max() * 255))
    return {arm: round(value, 4) for arm, value in largest.items()}


if __name__ == "__main__":
    command = {"reference": reference, "resize": compare_resize, "coco": coco, "persons": persons}[sys.argv[1]]
    print(json.dumps(command(*sys.argv[2:])))

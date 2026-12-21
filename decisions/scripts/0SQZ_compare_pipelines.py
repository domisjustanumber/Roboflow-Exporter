"""Compare `rfdetr-rtmw-wholebody` with the built-in `yolox-rtmw-wholebody` on a synchronized recording.

Run it in an environment of skellytracker. The folder holds one video for each camera:

    python <this file> <folder of videos> <EP> <frames> <step>

- `pipeline`: each pipeline as it is, on consecutive frames.
- `detector`: the same pipelines with a detection request on each frame, on one frame of each `step`. This run
  gives the detector time and the frames with no person of the detector.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from skellytracker.core.pipelines import Frame, load_pipeline, start_pipeline

ROOT = Path("exports")
KEYS = {"yolox": "yolox-rtmw-wholebody@skellytracker", "rfdetr": "rfdetr-rtmw-wholebody@roboflow-exporter==0.2.0"}
folder, provider, count, step = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
videos = {path.stem: path for path in sorted(folder.glob("*.mp4"))}


def frames(stride):
    """Give the frames of all cameras of one time, at each `stride`-th time."""
    captures = {camera: cv2.VideoCapture(str(path)) for camera, path in videos.items()}
    for index in range(count):
        images = {camera: capture.read()[1] for camera, capture in captures.items()}
        if any(image is None for image in images.values()):
            return
        if index % stride == 0:
            yield {camera: Frame(image, frame_index=index, timestamp_ms=index * 1000 / 30) for camera, image in images.items()}


def run(config, stride):
    events, boxes, points, scores, ran, found = [], [], [], [], [], []
    with start_pipeline(config, camera_ids=list(videos), running_mode="video", execution_provider=provider, timing_sink=events.append, user_root=ROOT) as active:
        models = {node: (values.get("size"), values.get("precision")) for node, values in active.models.items()}
        for batch in frames(stride):
            for result in active.process_batch(batch).values():
                body, box = result["wholebody"], result["boxes"]
                boxes.append(box.xyxy[0]); ran.append(bool(box.detector_ran[0]))
                found.append(bool(box.present[0] and body.present[0]))
                points.append(body.xy[0]); scores.append(body.score[0])
    # The first 5 calls of the detector warm it up.
    spans = {}
    for event in events:
        if event.get("node_id") == "person":
            spans.setdefault(event["span"], []).append((event["end_ns"] - event["start_ns"]) / 1e6 / event["batch_size"])
    time = {span: round(float(np.median(values[5:] or values)), 2) for span, values in spans.items()}
    return {"models": models, "found": np.array(found), "boxes": np.array(boxes), "xy": np.array(points), "score": np.array(scores), "ran": np.array(ran), "ms_per_image": time, "calls": len(next(iter(spans.values()), []))}


def overlap(a, b):
    low, high = np.maximum(a[:, :2], b[:, :2]), np.minimum(a[:, 2:], b[:, 2:])
    inner = np.clip(high - low, 0, None).prod(1)
    return inner / ((a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inner)


for mode, stride in (("pipeline", 1), ("detector", step)):
    results = {}
    for name, key in KEYS.items():
        config = load_pipeline(key, user_root=ROOT)
        if mode == "detector":
            values = config.model_dump(mode="json", exclude_none=True)
            values["instrumentation"]["timing_spans"] = ["person.preprocess", "person.inference", "person.postprocess"]
            next(node for node in values["nodes"] if node["id"] == "trigger")["params"]["max_frames_without_redetect"] = 1
            config = load_pipeline(values, user_root=ROOT)
        results[name] = found = run(config, stride)
        print(provider, mode, name, json.dumps(found["models"]), f"found {found['found'].sum()}/{len(found['found'])}", f"detector ran on {found['ran'].sum()}", f"ms/image {found['ms_per_image']} ({found['calls']} calls)", flush=True)
    a, b = results["yolox"], results["rfdetr"]
    both = a["found"] & b["found"]
    iou = overlap(a["boxes"][both], b["boxes"][both])
    height = (a["boxes"][both][:, 3] - a["boxes"][both][:, 1])[:, None]
    good = (a["score"][both] >= 0.4) & (b["score"][both] >= 0.4)
    distance = np.linalg.norm(a["xy"][both] - b["xy"][both], axis=2)
    values, relative = distance[good], (distance / height)[good]
    print(provider, mode, "yolox against rfdetr:", f"both {both.sum()}, only yolox {(a['found'] & ~b['found']).sum()}, only rfdetr {(b['found'] & ~a['found']).sum()};",
          f"box IoU median {np.median(iou):.3f}, min {iou.min():.3f}, below 0.5: {(iou < .5).sum()};",
          f"keypoints {len(values)}: median {np.median(values):.2f} px, p95 {np.percentile(values, 95):.2f} px, p99 {np.percentile(values, 99):.2f} px, median {100 * np.median(relative):.2f} % of the box height;",
          f"points at score 0.4 or more: yolox {(a['score'] >= .4).sum()}, rfdetr {(b['score'] >= .4).sum()}", flush=True)

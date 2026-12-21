# 0SQZ — RF-DETR medium against YOLOX in the whole-body pipeline

**Status:** evidence, 2026-12-21.

## Decision

This entry is a measurement. The two pipelines give almost the same keypoints on the FreeMoCap sample
recording. The RF-DETR pipeline found the person in 6 fewer of 3324 camera frames. So it does not
meet the test "at least as many frames" of the user.

## Evidence

**Method.** `decisions/scripts/0SQZ_compare_pipelines.py`, skellytracker `dom/sidecars-pipelines` at
`fe45b1e4` with the `top_k` decode, ONNX Runtime 1.30.0, RTX 3070. The recording has 3 cameras, 720 x
1280, with 1108 frames each. Batch 3. One run. "Pipeline" is each pipeline as it is. "Detector" asks
for a detection on each frame, on each 10th frame.

| | CUDA, fp16 | CPU, fp32 |
|---|---|---|
| Pipeline: camera frames | 3324 | 300 |
| Person found, YOLOX | 3252 | 300 |
| Person found, RF-DETR | 3246 | 300 |
| Keypoint difference: median, p95, p99 | 1.13, 3.77, 7.87 px | 1.26, 4.16, 8.45 px |
| Median difference, of the box height | 0.13 % | 0.14 % |
| Box IoU: median, smallest | 0.996, 0.686 | 0.995, 0.861 |
| Detector: camera frames | 333 | 30 |
| Person found, YOLOX and RF-DETR | 325 and 325 | 30 and 30 |
| Detector time for an image, YOLOX | 7.5 ms | 71.7 ms |
| Detector time for an image, RF-DETR | 14.1 ms | 119.9 ms |

- The detector time is the sum of the medians of `preprocess`, `inference` and `postprocess`.
  Inference on CUDA is 6.6 ms for YOLOX and 8.4 ms for RF-DETR. The preprocess of RF-DETR is 4.4 ms,
  and the preprocess of YOLOX is 0.5 ms.
- In the pipeline, each detector ran on 96 or 102 of the 3324 camera frames.
- No box of the two pipelines had an IoU below 0.5, so no false detection of RF-DETR replaced the
  person.

**The 6 frames.** They are frames 1098 and 1099 of camera 1, and frames 1067 to 1070 of camera 2. The
person walks out of the image there. No detector found a person on these frames. The YOLOX pipeline
kept the box of the previous keypoints for 2 to 4 more frames. On frame 1097 of camera 1, RF-DETR
found the person and YOLOX did not.

**Limit.** The recording shows one person. This measurement does not test a scene with more persons.

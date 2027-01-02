# TYS3 — TF32 of the CUDA EP moves one box of RF-DETR small by 18.5 px

**Status:** evidence, 2027-01-01 (request of the skellytracker session).

## Decision

This entry is a measurement. It explains the box of 18.53 px of small in fp32 on `cuda` in
[ADR-C1BQ](C1BQ-gpu-minimum-and-overflow-test.md). With TF32, two slots of the model exchange their roles for one person. Without TF32,
the box does not move. The file is not the cause.

## Evidence

**Method.** `decisions/scripts/TYS3_moved_box.py`, with the inputs, the batches, the versions and the GPU of
[ADR-C1BQ](C1BQ-gpu-minimum-and-overflow-test.md). Two runs for each EP, each in a new session. The raw outputs of the two runs are
bit-identical on each EP. A slot is one of the 300 rows of the output. Each box is in pixels of the model input, which has a side
of 512.

**The detection.** COCO val2017 image 413552, class `person`. COCO has two persons in this image, and their boxes overlap. The
moved box is the detection with the lower score of the two. Its IoU with the box of the CPU EP is 0.936.

| EP | Slot 0: score, height of the box | Slot 27: score, height of the box | Detection above 0.5 |
|---|---|---|---|
| CPU | 0.5237, 395.6 | 0.1764, 377.0 | slot 0, 419.0 x 395.6 |
| `cuda`, the default (TF32) | 0.1849, 462.5 | 0.5588, 377.1 | slot 27, 415.2 x 377.1 |
| `cuda`, `use_tf32=0` | 0.5237, 395.6 | 0.1765, 377.0 | slot 0, 419.0 x 395.6 |
| `trt-rtx` | 0.4322, 396.3 | 0.2367, 377.1 | none |

- The two slots do not have almost the same score: on the CPU EP, the scores are 0.5237 and 0.1764. No run looked for the operator
  that starts the exchange.
- With `use_tf32=0`, no box of the 14 images moves by 0.005 px or more. So TF32 causes the change. This agrees with
  [ADR-R47F](R47F-parity-with-upstream-and-gpu-placement.md).
- On `trt-rtx`, the score of slot 0 falls below `min_score`. This is the one detection of one side of small in fp32 in
  [ADR-C1BQ](C1BQ-gpu-minimum-and-overflow-test.md). The largest move of a box on `trt-rtx` is 3.10 px: image 64084, class `bowl`,
  score 0.5291 on the CPU EP and 0.5559 on `trt-rtx`, the same slot, IoU 0.969.
- No run measured the time of `use_tf32=0`.

# R71A — The plugin compares each converted file with upstream before an import

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2026-12-31 (accepted on 2026-12-31: user).

## Decision

1. **ONNX Runtime.** `export_env/` has the CPU package `onnxruntime`. Only the comparison of the plugin uses it. The main
   environment takes its ONNX Runtime from skellytracker, as before.
2. **Picture.** The plugin asks for a picture that shows what the model finds. With no picture, it uses a photo of a person
   from `matplotlib`. It compares the picture, its mirror image and the picture upside down in one batch.
3. **Pairs.** The rows of the two results have no fixed order. The plugin compares each detection, a row with a score of
   0.5 or more, with the nearest row of the other result, in the two directions.
4. **Limits.** fp32: 0.5 px and 0.01 score. fp16: 10 px and 0.4 score. A file with a NaN is bad.
5. **A bad file.** A bad fp32 file stops the import. A bad fp16 file is left out, and the user gets a notice.
6. **Report.** The user sees the largest difference, and the picture with the detections of the fp32 file. When there is
   no detection to compare, a notice says that the plugin could not compare the files. This is not a pass.

## Reason

- Item 1: the reason of the rule against ONNX Runtime is a second copy in one environment. FreeMoCap starts each plugin in
  an environment of its own, so the plugin cannot use the copy of FreeMoCap, and its copy meets no other one.
- Item 3: a lost detection, an added detection and an output of zeros each give a large difference.
- Item 4: a limit must find a damaged file, and a good file must always pass. So each limit is above the largest
  difference of a good file, more than 10 times for fp32 and 2 times for fp16.

## Evidence

`decisions/scripts/R71A_difference.py`, ONNX Runtime 1.30.0, CPU EP, `rfdetr` 1.13.2, 2026-12-31. The models are the four
published sizes and one nano model of the Roboflow platform. The pictures are the photo of item 2 and four pictures of
football matches, each in three views. One run. The table gives the largest box and score difference of the five models.

| Compared rows | fp32 | fp16 |
|---|---|---|
| Score of 0.5 or more, 1070 rows | 0.0015 px, 3.2e-4 | 1.7 px, 0.030 |
| Score of 0.3 or more, 1524 rows | 0.026 px, 6.1e-4 | 40 px, 0.24 |
| The 10 strongest of an image, 2 pictures | 1.7 px, 0.098 | 44 px, 0.24 |

- A weak row changes also in a good file. The first form of the comparison used the 10 strongest rows, and its limits
  refused the good fp32 file of the published small model. The photo has only 1 or 2 detections in a view.
- [ADR-R47F](R47F-parity-with-upstream-and-gpu-placement.md) has larger differences of detections, on 13 other
  pictures: 0.021 px and 3.8e-4 for fp32, 4.3 px and 0.18 for fp16.

## Limits

- ONNX Runtime calculates much of an fp16 file in float32 on the CPU. The comparison does not find a value that is too
  large for float16. In the five fp32 files, the largest inner value was 8660, a constant. The limit of float16 is 65504.
- The comparison uses the input tensor of upstream. It does not test how skellytracker prepares an image.

## Alternatives rejected

- A comparison in FreeMoCap, with its own ONNX Runtime. The original model runs only in the environment of the plugin, so
  the interface of all plugins would have to change.

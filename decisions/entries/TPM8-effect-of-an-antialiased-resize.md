# TPM8 — The effect of an antialiased resize on RF-DETR

**Status:** evidence, 2026-12-23.

## Decision

This entry is a measurement. The training of the released checkpoints very probably used an antialiased
resize. The sidecar uses a resize with no antialias, as `predict()` of `rfdetr` 1.13.2 does by default.
An antialiased resize increases the COCO AP by 0.37 for nano, 0.18 for small and 0.11 for medium. It
gives no measurable change in the persons that the models find in 1080p frames. The sidecar stays as it is.

## Evidence

**Training resize.** No source proves it. A checkpoint has no field for the antialias option, and the
training code of Roboflow is not public. The dates and the public code are the evidence:

- The date of the nano, small and medium files on the server is 2025-07-22. The date of the large file is 2026-01-22
  (`Last-Modified` header, read on 2026-12-23).
- Release 1.2.0 of 2025-07-23 resizes PIL images in
  [`SquareResize`](https://github.com/roboflow/rf-detr/blob/bec32f711b25f865379d698ec7ab47f2db56376b/rfdetr/datasets/transforms.py#L227-L234).
  Release 1.4.0 of 2026-01-22
  [does the same](https://github.com/roboflow/rf-detr/blob/48062d9374294fd58f7a2ad9ee8e183c182f4953/rfdetr/datasets/transforms.py#L231-L238).
  A resize of a PIL image always uses antialias.
- The resize of Albumentations uses no antialias. It came
  [on 2026-02-18](https://github.com/roboflow/rf-detr/commit/f4a4e05ba8412d4204d0488b0e8f5cc298b0dee3), after all four files.
- The arguments in the nano, small and medium files have `square_resize_div_64=True`. They also have keys that
  release 1.2.0 does not have, so a private version of the code did the training. The large file has no arguments.
- A contributor writes that the training used the resize of Albumentations
  ([issue 1203](https://github.com/roboflow/rf-detr/issues/1203)). The dates do not agree with this.

**Method.** `decisions/scripts/TPM8_antialias.py` with skellytracker at `3ea8e4f5`, ONNX Runtime 1.30.0, OpenCV
5.1.0 and an RTX 3070. The EP is `trt-rtx`, the precision is fp32 and the batch is 6. The two resize filters agree
with torchvision 0.29.1 to 0.013 on the 0-255 scale. The antialiased filter agrees with the 8-bit resize of PIL to 1.0.
There were two runs, the first with an earlier form of the script. Each number of the first
run was the same. The first run gave no range for large.

**COCO val2017.** 5000 images, AP 50:95 of all classes. The range is a paired bootstrap of the images, with 200
samples, at 95 %. The last column is the AP that Roboflow gives [@rf-detr-readme].

| Size | No antialias | Antialias | Change | Range | Change for `person` | Roboflow |
|---|---|---|---|---|---|---|
| nano | 48.03 | 48.41 | +0.37 | 0.23 to 0.50 | +0.26 | 48.4 |
| small | 52.80 | 52.98 | +0.18 | 0.07 to 0.33 | +0.11 | 53.0 |
| medium | 54.64 | 54.75 | +0.11 | 0.04 to 0.23 | +0.05 | 54.7 |
| large | 56.57 | 56.58 | +0.01 | -0.02 to 0.05 | +0.01 | 56.5 |

- The row of large is not a test. Its input is larger than each COCO image, so the resize only enlarges, and the
  two filters are equal.
- `interpolation: area` is a value of the sidecar spec. For nano it gave 48.24, a change of +0.21 (0.09 to 0.32).
- The scorer of the script gave the same AP as `faster-coco-eval` 1.8.0 for each size.

**Frames of 1080p.** 3DPW: 1753 frames of 29 sequences, with 2293 labelled persons. The recall is the part of the
persons with a detection of score 0.5 or more. The range is a bootstrap of the sequences, with 2000 samples, at 95 %.

| Size | No antialias | Antialias | Change | Range |
|---|---|---|---|---|
| nano | 96.69 % | 96.60 % | -0.09 | -0.38 to 0.22 |
| small | 96.90 % | 96.90 % | 0.00 | -0.19 to 0.23 |
| medium | 96.77 % | 96.64 % | -0.13 | -0.39 to 0.10 |
| large | 96.77 % | 96.64 % | -0.13 | -0.36 to 0.09 |

**FreeMoCap sample recording.** 3 cameras, 720 x 1280, with 222 frames each. For each size, both filters found a
person in 220, 214 and 216 frames.

**Limit.** No run tested an image larger than 1080p, a fine-tuned checkpoint or an fp16 file. The labels of 3DPW
do not name each person in a frame, so this measurement gives no false detections.

## Not repeated

- Do not use COCO to test the antialias option of large. No COCO image becomes smaller at 704 x 704.

_Edited 2026-12-23 (no PR): citation repair._

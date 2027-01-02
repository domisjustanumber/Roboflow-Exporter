# 6KHN — The exported files against the original model

**Status:** evidence; used by [8X7D](8X7D-accepted-differences-from-the-original.md), 2027-01-01.

## Decision

This entry is a measurement. Each of the 8 published files passes the three checks of skellyspecs
"The comparison with the original". The numbers replace the table "CPU EP" of
[ADR-R47F](R47F-parity-with-upstream-and-gpu-placement.md). The other measurements of that entry stay.

## Evidence

**Method.** `roboflow_exporter/parity/` at the commit of this entry: `host`, `reference` and `compare`. The images are
the 13 standard parity images and one flat image with no object. `rfdetr` 1.13.2 with PyTorch 2.14.1, ONNX Runtime
1.30.0, CPU EP with 10 threads, batch 3. One run. Each box difference is in pixels of the model input.

**Export error.** The ONNX file and upstream in float32 get the input tensor of the package, and the two use the sigmoid
of the package. The limits are 0.05 px and 0.001 for each fp32 value, and 1.0 px and 0.01 for the 95 % point of fp16.

| Size | Precision | Detections | Box: 95 %, largest | Score: 95 %, largest | Result |
|---|---|---|---|---|---|
| nano | fp32 | 58 | 0.0013, 0.0097 | 3.4e-5, 8.7e-5 | pass |
| small | fp32 | 66 | 0.0001, 0.0012 | 2.9e-6, 7.8e-5 | pass |
| medium | fp32 | 69 | 0.0001, 0.0003 | 2.4e-6, 6.5e-6 | pass |
| large | fp32 | 72 | 0.0001, 0.0016 | 2.2e-6, 7.2e-6 | pass |
| nano | fp16 | 58 | 0.14, 0.22 | 0.0040, 0.028 | pass |
| small | fp16 | 66 | 0.37, 2.85 | 0.0130, 0.090 | pass with the drift |
| medium | fp16 | 69 | 0.28, 1.40 | 0.0080, 0.011 | pass |
| large | fp16 | 72 | 0.51, 0.71 | 0.0068, 0.0095 | pass |

- The score of small in fp16 is above 0.01. The 95 % point of upstream in float16 against itself in float32 is 0.0191,
  with one thread. Two times this drift is the limit, 0.0382.
- In fp16, medium and large each have one detection that only one side keeps, near `min_score`.

**Clear difference.** Against the unchanged upstream library on the image, the largest mean score difference is 0.0032,
with the limit 0.05. At most 1 of 69 positions fails, with the limit 10 %.

**Gate.** skellytracker on the image is in the export error of each file. A box has the rounding allowance of the spec, and
nothing has another margin.

**Thread count.** `decisions/scripts/6KHN_threads.py`, one run. With 3 threads for each size, and with 1 thread for nano,
the stored raw rows are equal in each bit, and each file passes the gate. This is one computer. No run tested another CPU.

**Effect of the accepted steps.** Upstream in float32 with the input tensor and the sigmoid of the package, against the
unchanged upstream library. The input difference is on the 0-255 scale, with the limit 0.05.

| Size | Input | Box | Score |
|---|---|---|---|
| nano | 0.0092 | 0.0019 | 0.000045 |
| small | 0.0001 | 0.0006 | 0.000077 |
| medium | 0.0133 | 0.0177 | 0.000372 |
| large | 0.0105 | 0.0372 | 0.000164 |

**Array files.** With 100 raw rows for each image, an fp32 file has 480 KiB and an fp16 file has 283 KiB. The limit is
512 KiB.

**Raw limit of `dets`.** The boxes of `dets` are normalized. The manifest has 0.05 px (fp32) and 1.0 px (fp16), divided by
the side of the square input. The spec names this division only for `keypoint_coordinates`. Without it, the limit is 5 % of
the image for fp32.

## Consequences

- A session of skellytracker measured 0.00037187 for the score effect of medium, and this run measured 0.00037175. The
  cause is not tested (a message, not committed here).
- `decisions/scripts/R47F_precision_floor.py` uses `parity/pairing.py`, which this work removed. The script runs at the
  commit of its entry.

## Not repeated

- The GPU EPs. This comparison runs on the CPU EP.

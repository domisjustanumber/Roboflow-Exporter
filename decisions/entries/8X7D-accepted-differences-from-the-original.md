# 8X7D — The comparison with the original, and the differences that the user accepted

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2027-01-01 (accepted on 2027-01-01: user).

## Decision

1. **Comparison.** Each exported file of a published model must pass "The comparison with the original" and "The gate on
   the reference files" of skellyspecs. `roboflow_exporter/parity/` makes the comparison, and its limits are those of the
   spec. Do not make a limit larger for a file that fails.
2. **Accepted for RF-DETR nano, small, medium and large: the resize of the input.**
   - Upstream: `torchvision` `resize` with `antialias=False`, in float32
     ([core.py](https://github.com/roboflow/rf-detr/blob/0a3c21b362e0655b3b89d5bce66e74a264a317f5/src/rfdetr/_prediction/core.py#L1715)).
   - Sidecar: `stretch`, `linear`, `float32`. The package uses `cv2.resize` with `INTER_LINEAR`.
   - Measured effect: 0.013 on the 0-255 scale of the input, 0.04 px for a box and 0.0004 for a score.
     The score effect of each size is 0.000045 (nano), 0.000077 (small), 0.000372 (medium) and 0.000164 (large).
3. **Accepted for the same models: the sigmoid of the score.**
   - Upstream: `torch.sigmoid`, in float32
     ([postprocess.py](https://github.com/roboflow/rf-detr/blob/0a3c21b362e0655b3b89d5bce66e74a264a317f5/src/rfdetr/models/postprocess.py#L212)).
   - Sidecar: `score_activation: sigmoid`. The package calculates `1 / (1 + exp(-x))` in numpy float32.
   - Measured effect: 0.00000012 for a score.
4. An accepted difference stays a difference. The intake row stays `near-miss`, and the model card lists it with its size
   and with the person who accepted it. An agent never accepts a difference.

## Reason

- The effect of items 2 and 3 is below the limit of the spec for the export error of an fp32 file, 0.05 px and 0.001.
- The gate has no margin. Without the acceptance, the resize alone makes the gate fail for a correct package.

## Evidence

[ADR-6KHN](6KHN-export-error-against-the-original.md) has the measurements.

**Words of the user**, 2027-01-01. The user answered in a session of skellytracker, and that session sent the words here.

- Question: "Do you accept these for RF-DETR, and have them listed on its model page? Picture resizing: we resize slightly
  differently from the original. The largest difference is 0.013 on the 0–255 colour scale, which moves a box by at most
  0.04 of a pixel. Score rounding: scores can differ by 0.00000012." Answer: "174, yes".
- Question: "Do you also accept that our slightly different resizing changes RF-DETR's scores by up to 0.00037, for example
  0.9000 becoming 0.9004?" Answer: "Q175,176,177 yes".
- Question: "Do you accept that our resizing changes RF-DETR's scores by up to 0.0004, for example 0.9000 becoming 0.9004,
  instead of the 0.00037 I gave you before?" Answer: "Yes". This answer replaces the number 0.00037. That number was the
  measured 0.000372, rounded down.
- The questions did not name the upstream value and the sidecar value in technical words. Items 2 and 3 give them.

## Consequences

- The model card on Hugging Face gets the differences at the next upload. An upload needs the word of the user.

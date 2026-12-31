# VK8H — One convert step for the published models and the models of users

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2026-12-30 (accepted on 2026-12-30: items 1 and 2 by the user, items 3 to 5 from the measurement below).

## Decision

This repository becomes the Roboflow converter plugin of FreeMoCap, with a publishing layer on top. The
plugin converts an RF-DETR model that a user trained.

1. **One step.** `convert` in `roboflow_exporter/export/chain.py` makes the files of a published model and of
   the model of a user. The publishing layer `roboflow_exporter/export/published.py` calls it, and adds
   only the checks and records of a published model.
2. **Safe load.** `open_checkpoint` opens each checkpoint with `weights_only=True`. The only other types that
   it permits are the two namespace types of the training arguments. The SHA-256 check of
   [ADR-957B](957B-export-tool-opset-fp16-and-licence.md) stays for the published checkpoints.
3. **Size and input side.** They come from the weights: the number of decoder layers and the size of the
   position table. They do not come from the file name.
4. **Class names.** They come from the checkpoint or from the caller. Without them, or with more names than class
   slots, `model_facts` raises `MissingClassNamesError`. The caller gets the facts before the export.
5. **Scope.** The step takes the detection models nano, small, medium and large. It refuses a segmentation
   model, a keypoint model and an older size.

## Reason

- Item 1: each export of a published model then also tests the step that a user runs.
- Item 2: a full pickle load can run code from the file. A user can get a checkpoint from an other person.
- Item 3: `RFDETR.from_checkpoint` of `rfdetr` 1.13.2 does not find the size of each file. See the evidence.
- Item 4: when a file has no class names, `rfdetr` uses the 80 COCO names and gives no error. The labels
  of a fine-tuned model are then wrong.
- Item 5: the sidecar format has no decode for a mask or for the output `keypoints` of this library. Upstream
  trains an older size with a fixed position table, so the weights do not give its input side.

## Evidence

Read and run on the four published checkpoints with `rfdetr` 1.13.2 and torch 2.14.1, one run each. The code
of `rfdetr` is
[`detr.py`](https://github.com/roboflow/rf-detr/blob/0a3c21b362e0655b3b89d5bce66e74a264a317f5/src/rfdetr/detr.py),
function `from_checkpoint`. `tests/test_upstream.py` tests each item on models with random weights.

| Checkpoint | Strict load | With the namespace types | `from_checkpoint` | Class names | Decoder layers | Position table |
|---|---|---|---|---|---|---|
| nano | refused | loads | finds the size in the file name | none | 2 | 24 x 24 |
| small | refused | loads | finds the size in the file name | none | 3 | 32 x 32 |
| medium | refused | loads | finds the size in the file name | none | 4 | 36 x 36 |
| large | loads | loads | error: no training arguments | none | 4 | 44 x 44 |

The patch has 16 pixels, so the position table gives the input side. Medium and large have the same weights
shapes, except the position table. The upstream configurations of the two differ only in the input side and
in the file name.

## Alternatives rejected

- `RFDETR.from_checkpoint`. It refuses the large checkpoint, and it can take the size from the file name.
- A question to the user about the size. The weights give the answer.

## Not repeated

- Upstream does not build the older size `RFDETRBase` without a download from Hugging Face. The test makes such a
  file from a nano model.

## Open work

See [open-work.md](../open-work.md).

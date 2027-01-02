# HT2R — The sidecar says which training data of RF-DETR is not confirmed

**Status:** superseded by [JW6X](JW6X-datasets-of-sam2-in-the-list-and-two-accepted-differences.md), 2027-01-02 (PR: pending). Was: absorbed into
[AGENTS.md](../../AGENTS.md#4-project-rules), 2027-01-01 (accepted on 2027-01-01: user, for the form and for the SAM2 rule; a session
wrote the text of the reasons).

## Decision

This entry supersedes [ADR-7Q19](7Q19-training-data-that-upstream-does-not-confirm.md). Item 2 of that entry is wrong now. The list of
its item 1 and its item 3 stay, as the heading of the status says.

1. Each of the three datasets has the key `unconfirmed_reason` in the sidecar. The model card has the same facts under the
   heading "Training data that is not confirmed".
2. The datasets of SAM2 are not in the list. The reason of Objects365 names the doubt about the labels.

The rules are in `model-sidecars/common/license.md` of skellyspecs (skellyspecs ADR-Z4Y7 and ADR-ATK9).

## Reason

- Words of the user, 2027-01-01, in a session of skellytracker: "we probably won't ever know, so we need a way to publish with a
  status like this that says something like unconfirmed and people can decide how to interpret it".
- Question on SAM2: "Should we list the other model's training data only when the maker clearly says its labels trained this model,
  and otherwise just mention the doubt in the note?" Answer: "Yes to both." The answer is also for one other question.

## Evidence

**Correction.** ADR-7Q19 says that upstream did not publish the start checkpoints. That is wrong for nano, small and medium. The
server of Roboflow has them at `https://repo.roboflow.com/rfdetr/rf-detr-<size>-experimental.pth`. The user permitted the
download on 2027-01-01. `decisions/scripts/HT2R_start_checkpoints.py` read them, with torch 2.14.1:

| Size | SHA-256 of the start checkpoint | Largest relative change of a tensor to the released file |
|---|---|---|
| nano | `dfe2cb898d0e4002ff6d632bc85d75fc3517e97e3ada6adf9026e5e8c8bb008f` | 0.0549 |
| small | `2beffe7535b0b6ec3adc1f1044fd17af11084726b8062665519a15d1cbee81d6` | 0.0421 |
| medium | `b1cc9f1a3db6f7f527464cabccc992db56c4abcaeb0128401c03b84c983b013e` | 0.0144 |

Each file has only the key `model`, with the same tensors as the released file. It has no settings and no name of a dataset or of one
more checkpoint. Its head has 91 class slots, the number of the COCO ids. So it possibly also learned from COCO, but this is an
inference.

**What upstream says**, read on 2027-01-01:

| Dataset | Source | Not confirmed |
|---|---|---|
| COCO 2017 | `args.dataset_file` of nano, small and medium; the docs [@rf-detr-docs-pretrained] and the model cards [@rf-detr-large-model-card] for all sizes | large; the year and the split of each size |
| Objects365 | the paper, for the family [@rf-detr-paper]. A member of Roboflow calls it an inference for nano ([issue 1772](https://github.com/roboflow/rf-detr/issues/1772) of `rf-detr`, answer of 2026-12-03) | each size |
| LVD-142M | the model card of DINOv2 [@dinov2-model-card]; the paper gives DINOv2-S as the backbone of each size | each size |

- No source names the start checkpoint of large. Its released file has no settings.
- SAM2: the main text of the paper names SAM2 labels for the segmentation models. Appendix A names them for "the segmentation and
  detection heads" [@rf-detr-paper]. SAM2 learned from SA-V, SA-1B and a dataset that is not public [@sam2-paper]. SA-1B is
  only for research [@sa-1b].

## Consequences

- The sidecar version is 0.2.1-alpha.3, and the pipeline version is 0.2.2-alpha.3. No ONNX file changed.
- A skellytracker older than `d5574634db2e137dcf02de7801c00698800db1ed` refuses the sidecar.
- The plugin does not write this key. The user gives the licence of their own model.

## Alternatives rejected

- Remove the datasets that are not confirmed: this hides their limits from a user.
- List the datasets of SAM2: the paper does not clearly say that its labels trained the detection models.

# 7Q19 — The training data of RF-DETR that upstream does not confirm

**Status:** superseded by [HT2R](HT2R-the-sidecar-says-which-training-data-is-not-confirmed.md), 2027-01-01 (branch dom/parity-original). Was: absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2027-01-01 (accepted on 2027-01-01: user).

## Decision

1. `license.training_data` of the RF-DETR sidecar keeps the three datasets: COCO 2017, Objects365 and LVD-142M. This is the list of
   item 6 of [ADR-957B](957B-export-tool-opset-fp16-and-licence.md).
2. The model card says which parts of the list upstream does not confirm. The sidecar has no field for such a note, so it gets
   no new key.
3. No text says that the list is proven.

## Reason

- Some of these datasets limit the use of a model. The value `unknown` would hide these limits from a user.

## Evidence

**What the files and the pages of upstream show**, read on 2027-01-01 with `rfdetr` 1.13.2:

| Dataset | Sizes | Source | Confirmed |
|---|---|---|---|
| COCO 2017 | nano, small, medium | `args.dataset_file` of each checkpoint is `coco` | yes, with no year and no split |
| COCO 2017 | large | the README only: the checkpoint has no `args` | no |
| Objects365 | all | the paper only [@rf-detr-paper]: upstream did not publish the start checkpoints | no |
| LVD-142M | all | the model card of DINOv2, the public model of the backbone [@dinov2-model-card] | no |

**Words of the user**, 2027-01-01, in a session of skellytracker:

- Question: "Can we keep listing COCO, Objects365 and LVD-142M as its training data, with a note saying which parts we couldn't
  fully confirm?" The session also told the user which parts are confirmed, as in the table above. Answer: "yes to boht".
  The answer is for this question and for one more question, on the push of a branch.

## Alternatives rejected

- Ask Roboflow for the training data. This needs a separate yes of the user.
- Write `training_data: unknown`.

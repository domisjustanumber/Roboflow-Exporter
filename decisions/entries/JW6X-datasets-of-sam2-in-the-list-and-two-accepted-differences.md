# JW6X — The datasets of SAM2 are in the list, and the two accepted differences with their exact values

**Status:** absorbed into [AGENTS.md](../../AGENTS.md#4-project-rules), 2027-01-02 (accepted on 2027-01-02: user; a session wrote the
text of the reasons).

## Decision

This entry supersedes [ADR-HT2R](HT2R-the-sidecar-says-which-training-data-is-not-confirmed.md). Its item 2 is changed. Its item 1
stays, as the heading of the status says.

1. **The datasets of SAM2 (changed item 2).** `license.training_data` also has the three datasets of the released SAM2 model: SA-1B,
   SA-V and the internal dataset of the SAM2 paper. Each one has `use: pretraining` and `unconfirmed_reason`. The internal dataset
   has the licence `unknown`. The reason of Objects365 keeps the fact about the labels.
2. **Accepted for RF-DETR nano, small, medium and large: the resize of the input.**
   - Upstream: torchvision `resize` ([core.py](https://github.com/roboflow/rf-detr/blob/0a3c21b362e0655b3b89d5bce66e74a264a317f5/src/rfdetr/_prediction/core.py#L1715)).
   - Sidecar: `stretch`, `linear`, `float32`. The package uses OpenCV `cv2.resize`.
   - Largest measured effect: 0.0133 on the 0-255 scale of the input, 0.04 px for a box and 0.0004 for a score.
3. **Accepted for the same models: the sigmoid of the score.**
   - Upstream: PyTorch `sigmoid` ([postprocess.py](https://github.com/roboflow/rf-detr/blob/0a3c21b362e0655b3b89d5bce66e74a264a317f5/src/rfdetr/models/postprocess.py#L212)).
   - Sidecar: `score_activation: sigmoid`. The package calculates the same formula in NumPy.
   - Largest measured effect: 0.00000012 for a score.

Items 2 and 3 repeat the acceptance of [ADR-8X7D](8X7D-accepted-differences-from-the-original.md), whose questions did not name the
values of upstream and of the sidecar. The rules of that entry stay.

## Reason

**Words of the user**, 2027-01-02, in a session of skellytracker: "q188-191 yes". The questions for this repository:

- Q189: "Should we list SAM2's training data for RF-DETR after all, marked "not confirmed"?" The user was told that a member of
  Roboflow names these labels for the model family with no record for each file, that one dataset is only for research, and
  that the licence of RF-DETR does not change.
- Q190: "Can the Roboflow session download `rf-detr-large-experimental.pth`, 136 MB, from Roboflow's own site?"
- Q191: "Do you accept these two differences for all four RF-DETR sizes?" The question had a table with the two values and the
  effects of items 2 and 3.

## Evidence

- **SAM2 made the labels.** Appendix A of the paper: "we pseudo-label Objects-365 with SAM2 to allow us to pre-train the segmentation and
  detection heads on the same data" [@rf-detr-paper]. A member of Roboflow says the same for the family
  ([ADR-SS6K](SS6K-corrections-to-the-training-data-sources.md)). The main text names these labels only for the segmentation models.
- **The datasets of SAM2.** "Our released model is trained on SA-V manual + Internal and SA-1B" [@sam2-paper]. Versions 1 and 2 of that
  paper have the same sentence. SA-1B is only for research [@sa-1b]. SA-V has the licence CC BY 4.0 [@sa-v]. The paper gives no
  licence for the internal dataset.
- **The start checkpoint of large.** `decisions/scripts/JW6X_large_start_checkpoint.py` read `rf-detr-large-experimental.pth`, one run with
  torch 2.14.1. SHA-256: `57db827b556ba7bc1efad502ec6a1a24d80cddf579409f6e304ada41f8aec85e`.
  - It has only the key `model`: no settings, no dataset and no name of one more checkpoint. Its head has 91 class slots.
  - Its 509 tensors have the names and the shapes of the released large file. The largest relative change of a tensor is 0.0041.
  - Each tensor that has the same name and shape in the start file of nano (464), small (486) or medium (508) is equal to it.
  - So large very probably started from this file. This is an inference from the weights, and no source says it.
- [ADR-6KHN](6KHN-export-error-against-the-original.md) has the measurements of items 2 and 3.

## Consequences

- The sidecar version is 0.2.1-alpha.5, and the pipeline version is 0.2.2-alpha.5. No ONNX file changed.
- A host can show that the training data has a limit to research.

## Alternatives rejected

- Name only the doubt, as ADR-HT2R did: the answer of the member of Roboflow makes the claim stronger.
- List the dataset that the image encoder of SAM2 started from: the SAM2 paper does not name it.

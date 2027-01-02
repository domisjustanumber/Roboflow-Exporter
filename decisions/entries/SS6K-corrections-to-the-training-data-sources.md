# SS6K — Corrections to the sources for the training data of RF-DETR

**Status:** evidence; used by [JW6X](JW6X-datasets-of-sam2-in-the-list-and-two-accepted-differences.md), 2027-01-02 (PR: pending). Was: evidence, 2027-01-01 (from the review of the model
bundle).

## Decision

This entry corrects the Evidence of [ADR-HT2R](HT2R-the-sidecar-says-which-training-data-is-not-confirmed.md). The Decision of that entry
does not change: each dataset keeps `unconfirmed_reason`.

## Evidence

Each source was read again on 2027-01-01, in full.

- **The year of COCO.** ADR-HT2R says that no source confirms the year. The model cards of Roboflow do name it: "trained on the
  standard COCO 2017 object detection dataset label space" [@rf-detr-large-model-card]. The cards of the four sizes have the same
  sentence. They name no split. A model card is a secondary source, so the year stays in the reason as not confirmed.
- **The start checkpoint of large.** ADR-HT2R gives public start checkpoints only for nano, small and medium. The server of
  Roboflow also has `https://repo.roboflow.com/rfdetr/rf-detr-large-experimental.pth`: 135933061 bytes, last changed on
  2025-11-04. A name that does not exist gives HTTP 403. No source says that large started from this file, and nobody read it
  yet. So no text says that it is the start checkpoint of large.
- **LVD-142M.** The [code of DINOv2](https://github.com/facebookresearch/dinov2/blob/9c7e3245797cf7be5b5729445a4af1272bd610df/dinov2/hub/backbones.py#L64-L66)
  also names LVD-142M for DINOv2-S. Only the DINOv2 file that Roboflow used is not known.
- **SAM2.** The member of Roboflow in [issue 1772](https://github.com/roboflow/rf-detr/issues/1772#issuecomment-7387471151) also writes,
  for the model family: "detection and segmentation heads pretrained on Objects365 pseudo-labeled with SAM2 (Appendix A)". The
  user decides again if the datasets of SAM2 go in the list.

The cause of the first error was a search result that was cut off.

## Consequences

- The reasons in the sidecar have the corrected facts. The sidecar version is 0.2.1-alpha.4, and the pipeline version is
  0.2.2-alpha.4. No ONNX file changed.

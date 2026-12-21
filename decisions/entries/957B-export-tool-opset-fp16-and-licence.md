# 957B — Export tool, opset, fp16 form, published files and licence block

**Status:** accepted, 2026-12-21 (follows the exporter guide and ADR-ZJD9).

## Decision

1. **Export tool.** The upstream call `RFDETR.export()` of `rfdetr` 1.13.2 with torch 2.14.1 writes the raw
   graph. The adapter `roboflow_exporter/families/rfdetr/upstream.py` checks the SHA-256 of the
   checkpoint first. Each weight of the checkpoint must be in the model, unchanged.
2. **Opset.** Each file has opset 20 and IR version 9.
3. **Two runs.** The chain exports each file two times. It stops when the two hashes differ.
4. **fp16.** `onnxconverter-common` 1.16.0 writes the fp16 file from the fp32 file. The inputs and the
   outputs stay float32. `GridSample` also stays float32.
5. **Published files.** A size has one file for each precision, at batch 3. skellytracker converts it
   to an other batch.
6. **Licence block.** `license.training_data` names COCO 2017, Objects365 and LVD-142M. The licence of
   LVD-142M is `unknown`.

## Reason

- Item 2: the upstream call uses the TorchScript exporter of torch. Opset 20 is the newest opset that
  this exporter supports. A higher number gives a file that the exporter does not support.
- Item 4: ONNX Runtime 1.30.0 ran 2 to 4 `GridSample` nodes of each fp16 file on the CPU, on the EP
  `cuda`. The spec calls such a node an exporter defect. With `GridSample` in float32, no node is on the CPU
  ([ADR-R47F](R47F-parity-with-upstream-and-gpu-placement.md)). The result on the CPU EP did not change by one bit, because the CPU EP already ran this
  node in float32.
- Item 6: the spec wants each dataset of a start checkpoint. The authors use Objects365 for
  pre-training and a DINOv2 backbone [@rf-detr-paper]. They do not give the datasets of each released
  checkpoint, so the block names all of them. The Objects365 page permits the dataset only for
  academic use, and gives CC BY 4.0 for the annotations [@objects365-download]. The DINOv2 model card
  names LVD-142M and gives no licence for it [@dinov2-model-card]. The weights have the licence
  Apache-2.0.

## Alternatives rejected

- More float32 operators in the fp16 file. A test on nano kept the backbone, the decoder, `MatMul`,
  `Softmax` or `LayerNormalization` in float32. No option put the scores in the limit of the spec.

# Artifact Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to `pipeline/artifacts.py`, `rf_detr/export.py`, and every published ONNX artifact.

## fp32 artifacts

- An fp32 artifact must be byte-identical to the raw `model.export()` output.
- Do not edit a published fp32 graph.
- Do not add normalization nodes.
- Do preprocessing on the host: `to_tensor`, resize with `antialias=False`, then normalize.
- Keep graph inputs and outputs as float32.
- Keep the output names `dets` and `labels`.
- The graph must have a static batch.
- The graph must not contain `rfdetr_prep_scale` or `rfdetr_prep_bias`.

## fp16 artifacts

- Convert an fp16 artifact from the published fp32 artifact of the same size and batch.
- Do not convert from `build/raw`.
- `--fp16` also exports fp32, because fp32 is the parent of fp16.
- An fp16 artifact must use float32 graph I/O.
- An fp16 artifact must not contain preprocessing initializers.
- Read [`onnx_convert/FP16_CONTRACT.md`](../onnx_convert/FP16_CONTRACT.md) before you change the conversion.
- Run `onnx.checker.check_model(..., full_check=True)` after each conversion.
- Do not skip the full check.
- Do not weaken `_assert_float32_io`.

## Reuse and replacement

- Validate an existing artifact before you reuse it.
- Do not reuse an artifact that fails the contract.
- Use `--force` to replace an artifact.
- A new fp32 artifact always comes from a fresh raw export in the same run.
- `--force` on fp32 also re-exports the fp16 child when it is on disk.
- When a reused fp16 artifact's model report names a different fp32 SHA-256, stop the run.
- When the checkpoint differs from the source model report, stop the run.
  `--force` then supersedes the source report and every report made from it.
- Back up the reports before you replace legacy artifacts.
- Do not use `--benchmark-only` on legacy artifacts.
- The command does not validate the input contract.

## Sidecar

- Each export run writes `rfdetr.yaml` beside the artifacts, after the model reports.
- The sidecar follows the skellytracker model sidecar spec.
- The run scans the family directory and validates each artifact against this contract.
- The sidecar lists only the artifacts that pass.
- The sidecar also leaves out an artifact whose accuracy comparison failed.
  It leaves out every artifact made from that artifact too.
- The run logs a warning for each artifact that fails.
- The sidecar reads tensor names, dtypes, and shapes from the graphs.
- The run also writes `detectors/shared/class_ids/coco91.yaml`.
- The sidecar refers to that file through `$ref`.
- Do not edit the sidecar by hand.

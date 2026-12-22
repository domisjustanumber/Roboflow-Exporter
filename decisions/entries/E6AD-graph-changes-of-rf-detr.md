# E6AD — Two graph changes let the batch 3 file convert to each batch

**Status:** accepted, 2026-12-21 (the rule of the user in ADR-ZJD9 item 8).

## Decision

1. **Encoder proposals.** The adapter calculates the anchor proposals of the encoder one time, and
   expands them to the batch. The export must have no padding.
2. **Reshape targets.** The chain writes -1 at the batch dimension of each constant Reshape target.
3. Each fp32 file must stay bit-identical to the unchanged upstream export for the same input.

## Reason

- The upstream trace stores the proposals as float constants with the batch size in their shape. It
  also stores the batch size in Reshape targets, one time as a multiple of 4. A file with these
  constants does not convert to an other batch.
- The changes do not change a value, so [ADR-ZJD9](ZJD9-scope-and-rulings-of-the-rebuild.md) item 8 permits them with no question.

## Evidence

`decisions/scripts/E6AD_graph_changes.py`, ONNX Runtime 1.30.0, CPU EP, one run. The inputs are seeded
noise and six images of the parity set. For nano, small, medium and large:

- The fp32 batch 3 file and the unchanged upstream export gave bit-identical outputs.
- The batch 3 file, converted to batch 1, 2 and 6, and the native export at that batch gave
  bit-identical outputs, in fp32 and fp16.

The command `batch` of `intake_gate.py` of skellytracker (branch `dom/sidecars-pipelines-jpegs`) gave
`converts` for the same files.

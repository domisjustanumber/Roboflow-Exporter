# 2MDY — The upload of the pre-release sidecar and pipeline

**Status:** accepted, 2026-12-23 (user).

This entry replaces the consequence of [ADR-VD4R](VD4R-skellytracker-branch-and-the-declared-format-versions.md)
that keeps the files on Hugging Face at sidecar version 0.2.0 and pipeline version 0.2.1.

## Decision

1. `domscott/freemocap-experimental` holds the RF-DETR sidecar 0.2.1-alpha.1, with `schema_version`
   `2.0.0-alpha.1`, and the pipeline 0.2.2-alpha.1.
2. This is an exception to the publish ban of the sidecar spec. The condition of the user was that
   skellytracker takes the new sidecars first.

## Evidence

- Hugging Face commit `e5f9de91d65652a3508e3709da39942985437e12`.
- The published files loaded in skellytracker at `a513a17b` (`dom/sidecars-pipelines-jpegs`) and at
  `6cbd4cea` (`dom/sidecars-pipelines`), after a refresh of the source `experimental`.
- No ONNX file changed.

## Consequences

- The pipeline version 0.2.1 is only in the history of that repository. The `README.md` names
  0.2.2-alpha.1.

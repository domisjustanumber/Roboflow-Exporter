# Report Contract

This document uses ASD-STE100 Simplified Technical English.

## Scope

This contract applies to `pipeline/orchestrator.py`, `pipeline/reports.py`, `pipeline/accuracy.py`,
`pipeline/benchmark.py`, `pipeline/run_context.py`, and `pipeline/devices.py`.
The data format is in the
[skellybench report contract](https://github.com/domisjustanumber/skellybench/blob/main/src/skellybench/REPORT_CONTRACT.md).

## Reports

| Report | JSON | HTML | One per |
|---|---|---|---|
| Benchmark report | yes, write-once | yes | run, subject, benchmark type, execution provider |
| Predictions file | yes, write-once | no | accuracy benchmark report |
| Model report | yes, write-once | yes | model artifact or source checkpoint |
| Run summary | no | yes | run |
| Family overview | no | yes | model family |

- JSON reports are the source of truth.
- Write each JSON report once. Do not replace it. Do not edit it.
- Render every HTML page from JSON. You can delete and rebuild any HTML page.
- `--render-reports` rebuilds HTML only. It does not write JSON.

## Layout and names

- Write model reports to `<family dir>/<subject>.model.json`.
- Write benchmark reports to `<family dir>/benchmarks/<subject>/<subject>.<type>.<ep>[.b<batch>].<run_id>.json`.
- Add `.b<batch>` only for a source checkpoint.
- Write the predictions file beside the accuracy report: `<report_id>.predictions.json`.
- Write run summaries to `<exports root>/runs/<run_id>.html`.
- A subject must not contain `.`.
- Store every path in a JSON report relative to the family directory.
- Do not store an absolute local path in a JSON report.

## Run ID

- One invocation has one run ID: `<UTC YYYYMMDDTHHMMSSZ>-<hostname slug>`.
- In a container, use `SKELLYBENCH_HOST_HOSTNAME` for the hostname when it is set.
- Claim the run ID before the run writes anything: create `runs/<run_id>.html` with exclusive create.
- If the file exists, stop the run.
- If the run fails after the claim, write a "run failed" summary.
- `--dry-run` and `--render-reports` do not claim a run ID.

## Environment

- Get hardware, library, and container facts from `skellybench.probes` only.
- Probe the machine once per run.
- Record every installed package, not a curated list.
- Map a CUDA device index to a GPU by UUID. Do not rely on index order.
- Do not set `CUDA_DEVICE_ORDER`.
- Record the native libraries that the provider loaded, after its first inference.
- List only the libraries of that provider.

## Benchmark reports

- Write one performance report for each artifact and execution provider.
- Write a report with `status: "unavailable"` when a provider cannot start.
- Write one accuracy report for each accuracy pass.
- Write the predictions file before you score. Score the stored predictions.

## Model reports

- Write a model report only for an artifact that the run created.
- The model report needs measured accuracy of the model and of its parent from the same run.
- A source checkpoint report needs only its own accuracy. Use the smallest batch measured in the run.
- Do not write a model report for a `--limit` run or a `--skip-validation` run.
- Before you write a model report for a re-exported artifact, move the old one to
  `superseded/<created_run_id>/`.
- Show the reason for each missing model report in the run summary.

## Lineage

- The parent of an fp32 artifact is the source checkpoint.
- The parent of an fp16 artifact is the fp32 artifact.
- `--fp16` also exports fp32.
- `--force` on fp32 also re-exports the fp16 child when it is on disk.
- When a reused fp16 artifact names a different fp32 parent, stop the run.
- When a checkpoint differs from its source model report, stop the run.
  With `--force`, supersede the source report and every report made from it.

## Accuracy comparison

- `fail`: `abs(ΔAP) > 0.01`. `warn`: `abs(ΔAP) > 0.001`. Else `ok`.
- On `fail`, the sidecar leaves out the artifact and every artifact made from it.
- On `fail`, the run exits with code 1 after it writes all reports.
- Write the sidecar after the model reports.

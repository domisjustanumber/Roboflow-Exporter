---
name: change-module
description: Use before you change code or tests in export_all.py, pipeline/, rf_detr/, onnx_runtime/, onnx_convert/, or report_core/, or before you change a dependency pin. It has the project layout, the change workflow, and the list of module contracts.
---

# Change a Module

This skill uses ASD-STE100 Simplified Technical English.

## Workflow

1. Read the README and the target module.
2. Read the module contract in the "Module Contracts" section.
3. Make the smallest change that meets the requirement.
4. Add or update tests.
5. Run the focused tests.
6. Run the full test suite.
7. Update the documentation if behavior changes.

Run one test file:

```powershell
uv run pytest tests/test_pipeline.py
```

Run the full suite:

```powershell
uv run pytest
```

Do not change dependency pins without a reason.
Run `uv sync` and the full test suite after a dependency change.

## Project Layout

| Path | Role |
|---|---|
| `export_all.py` | Thin CLI |
| `pipeline/` | Export, accuracy, benchmark, sidecar, and report orchestration |
| `report_core/` | Atomic I/O, hashing, timestamps, and formatting |
| `skellybench` (external) | Report schema, scoring, HTML pages, and environment probes |
| `onnx_runtime/` | ONNX Runtime sessions, providers, preprocessing, and decode |
| `onnx_convert/` | fp16 conversion and graph repairs |
| `rf_detr/` | RF-DETR identity, export, source inference, decode, sidecar, and report metadata |

## Module Contracts

Read the contract before you change a module.

- `pipeline/ARTIFACT_CONTRACT.md`
- `pipeline/REPORT_CONTRACT.md`
- `rf_detr/ACCURACY_CONTRACT.md`
- `rf_detr/DECODE_RULES.md`
- `onnx_runtime/DECODE_RULES.md`
- `onnx_convert/FP16_CONTRACT.md`
- `skellybench` report contract:
  https://github.com/domisjustanumber/skellybench/blob/main/src/skellybench/REPORT_CONTRACT.md
- `skellybench` documentation:
  https://github.com/domisjustanumber/skellybench
- skellytracker model sidecar spec:
  https://github.com/domisjustanumber/skellytracker/blob/philip/sidecar_implementation/specs/sidecar-spec.md

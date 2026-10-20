# Repository Instructions

All documentation must use ASD-STE100 Simplified Technical English.
This rule applies to `README.md`, `AGENTS.md`, and module docstrings.
Use short sentences. Use active voice. Use one instruction per sentence.

## 1. Purpose

This repository exports RF-DETR detection models to ONNX.
It publishes fp32 and fp16 artifacts.
It writes model reports and benchmark reports.
It writes one model sidecar for the family.

The main entry point is `export_all.py`.
`main.py` is a stub. Do not use `main.py`.

## 2. Requirements

- Python 3.14 or later.
- The `uv` package manager.
- An NVIDIA GPU and a compatible driver for accuracy validation.
- The COCO `val2017` dataset for accuracy and benchmarking.

Accuracy uses CUDA device 0 for `rfdetr==1.11.2`.
macOS cannot run accuracy validation because the contract requires CUDA.

## 3. Install

1. Open a terminal at the repository root.
2. Run `uv sync`.
3. Run `uv run pytest`.

Use `uv run` for project commands.
Do not depend on an activated virtual environment.
All tests must pass.
The tests do not need network access, model weights, or COCO data.

For optional benchmark providers, run `uv sync --group benchmark`.
CUDA is built into `onnxruntime-gpu`.
Do not add the standalone CUDA EP plugin or the NVIDIA runtime wheels.

## 4. Dataset

Accuracy and benchmark runs need COCO `val2017`.
The program finds the dataset in this order:

1. The `--coco-root` option.
2. The `RF_EXPORTER_DATA_ROOT` environment variable.
3. The `../_datasets/coco_data/coco_val2017` directory.

The dataset root must contain:

```text
coco/images/val2017/*.jpg
coco/annotations/instances_val2017.json
```

Do not commit dataset files.

## 5. Run

Use `uv run python export_all.py --help` to list all options.

Preview the work matrix:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --fp16 --dry-run
```

Run an export-only smoke test:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --skip-validation
```

Run an export and accuracy check:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32
```

Run the full matrix:

```powershell
uv run python export_all.py --sizes nano,small,medium,large --batch 1,2,3 --fp32 --fp16
```

Run benchmarks:

```powershell
uv run --group benchmark python export_all.py --sizes nano --batch 1 --fp32 --benchmark-providers cpu
```

Rebuild reports from existing JSON:

```powershell
uv run python export_all.py --render-reports
```

Use `--limit N` only for a debug run.
The report records the limit.
Use `--force` only to replace artifacts or regenerate model reports.

If `exports/` contains legacy artifacts, back up the reports first.
Then do a full re-export with `--force`.
Do not use `--benchmark-only` on legacy artifacts.
The command does not validate the input contract.

## 6. Modify

1. Read the README and the target module.
2. Read the module contract in section 9.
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

Do not add tests that need network access, model weights, or COCO data.
Use fake objects, temporary paths, and monkeypatch.

Do not change dependency pins without a reason.
Run `uv sync` and the full test suite after a dependency change.

Do not commit `exports/`, `build/`, `logs/`, or `model_cache/`.
Commit source changes and test changes in one logical change.

## 7. Project Layout

| Path | Role |
|---|---|
| `export_all.py` | Thin CLI |
| `pipeline/` | Export, accuracy, benchmark, sidecar, and report orchestration |
| `report_core/` | Atomic I/O, hashing, timestamps, and environment capture |
| `skellybench` (external) | Model and benchmark reports |
| `onnx_runtime/` | ONNX Runtime sessions, providers, preprocessing, and decode |
| `onnx_convert/` | fp16 conversion and graph repairs |
| `rf_detr/` | RF-DETR identity, export, source inference, decode, sidecar, and report metadata |
| `scripts/` | Legacy migration |

## 8. Dependency Rules

- `skellybench` must use plain data.
- Do not vendor `skellybench`. It is an external dependency.
- `onnx_runtime` must not import `rf_detr` or `skellybench`.
- `rf_detr` must not import `onnx_runtime`.
- `onnx_convert` must not import RF-DETR or report code.
- `export_all.py` must stay a thin CLI.
- `pipeline` may connect all packages.
- Only `skellybench` may import `faster_coco_eval`. The exporter parses annotations with `json`.

Do not add an import that breaks these rules.

## 9. Module Contracts

Read the contract before you change a module.

- `pipeline/ARTIFACT_CONTRACT.md`
- `rf_detr/ACCURACY_CONTRACT.md`
- `rf_detr/DECODE_RULES.md`
- `onnx_runtime/DECODE_RULES.md`
- `onnx_convert/FP16_CONTRACT.md`
- `skellybench` model report contract:
  https://github.com/domisjustanumber/skellybench/blob/main/src/skellybench/model_reports/MODEL_REPORT_CONTRACT.md
- `skellybench` documentation:
  https://github.com/domisjustanumber/skellybench
- skellytracker model sidecar spec:
  https://github.com/domisjustanumber/skellytracker/blob/philip/sidecar_implementation/specs/sidecar-spec.md

## 10. Duplicated RF-DETR COCO Decoders

`onnx_runtime/convert_rf_detr_coco.py` and `rf_detr/coco_format.py` contain independent copies of the same decode rules:

- Per-class sigmoid over `labels` logits.
- Background-slot exclusion.
- Deterministic top-`num_select` query and class selection before thresholding.
- Normalized `cxcywh` to pixel `xyxy` and `xywh` conversion with each image's original size.

The two files cover different runtimes.
They have no runtime cross-check.

If you change the decode rules in one file, apply the same change to the other file in the same change.
Update `tests/test_onnx_runtime.py` and `tests/test_rf_detr_adapters.py` in the same change.
Update the `decode` block in `rf_detr/sidecar.py` and `tests/test_sidecar.py` in the same change.

Do not replace one copy with an import from the other package.
Do not add a runtime cross-check.
The packages are independent on purpose.
An ONNX runtime bug must not hide a Python decode bug.
A Python decode bug must not hide an ONNX runtime bug.

These files are part of the repository instructions.

## 10. Project Rules

- Write only the spec sidecar `rfdetr.yaml` and its `coco91.yaml` fragment.
- Do not add per-artifact sidecars.
- Do not restore the old `rfdetr_*` modules.
- Do not add int8 export. The project rejected int8.
- Do not add an import that breaks section 8.
- Do not skip a module contract because a change looks small.

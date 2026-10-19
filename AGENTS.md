# Repository Instructions

All documentation must use ASD-STE100 Simplified Technical English.
This rule applies to `README.md`, `AGENTS.md`, and module docstrings.
Use short sentences. Use active voice. Use one instruction per sentence.

## 1. Purpose

This repository exports RF-DETR detection models to ONNX.
It publishes fp32 and fp16 artifacts.
It writes model reports and benchmark reports.

The main entry point is `export_all.py`.
`main.py` is a stub. Do not use `main.py`.

## 2. Requirements

- Python 3.14 or later.
- The `uv` package manager.
- An NVIDIA GPU and a compatible driver for accuracy validation.
- The COCO `val2017` dataset for accuracy and benchmarking.

Accuracy always uses CUDA device 0.
The `rfdetr==1.11.2` benchmark contract sets this device.
macOS cannot run accuracy validation because the contract requires CUDA.

## 3. Install

1. Open a terminal at the repository root.
2. Run `uv sync`.
3. Run `uv run pytest`.

Use `uv run` for project commands.
Do not depend on an activated virtual environment.
All tests must pass.
The tests do not need network access, model weights, or COCO data.

For optional benchmark providers, run:

```powershell
uv sync --group benchmark
```

For the standalone CUDA plugin, run:

```powershell
uv run python scripts/install_cuda_ep.py
```

`uv sync` can remove the local CUDA plugin wheel.
Add `--inexact` to each `uv run` command.
Or run the install script again.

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
2. Make the smallest change that meets the requirement.
3. Add or update tests.
4. Run the focused tests.
5. Run the full test suite.
6. Update the README or this file if behavior changes.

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

| Path | Responsibility |
|---|---|
| `export_all.py` | CLI only. It parses arguments and calls `pipeline.execute`. |
| `pipeline/` | Export, accuracy, benchmark, and report orchestration. |
| `pipeline/coco_dataset.py` | COCO `val2017` discovery, validation, and image-id mapping. |
| `report_core/` | Atomic I/O, hashing, timestamps, and environment capture. |
| `model_reports/` | Model report schema, generate-once gate, HTML, and overview. |
| `skellybench/` | Benchmark schema, scoring, reports, summaries, and index. |
| `onnx_runtime/` | ONNX Runtime sessions, providers, preprocessing, inference, and decode. |
| `onnx_convert/` | fp16 conversion and graph repairs. |
| `rf_detr/` | RF-DETR identity, export, source inference, decode, and report metadata. |
| `scripts/migrate_reports.py` | Legacy report migration. |
| `scripts/install_cuda_ep.py` | Standalone CUDA EP wheel builder. |

## 8. Dependency Rules

- `skellybench` and `model_reports` must use plain data.
- `onnx_runtime` must not import `rf_detr` or `skellybench`.
- `rf_detr` must not import `onnx_runtime`.
- `onnx_convert` must not import RF-DETR or report code.
- `export_all.py` must stay a thin CLI.
- `pipeline` may connect all packages.

Do not add an import that breaks these rules.

## 9. Contract Rules

- An fp32 artifact must be byte-identical to the raw `model.export()` output.
- Do not add normalization nodes to a published graph.
- Do preprocessing on the host: `to_tensor`, resize with `antialias=False`, then normalize.
- Keep graph inputs and outputs as float32.
- Keep the output names `dets` and `labels`.
- An fp16 artifact must use float32 I/O and no preprocessing initializers.
- Run `onnx.checker.check_model(..., full_check=True)` after each fp16 conversion.
- Do not skip the full check.
- Accuracy must use the device from `rf_detr/benchmark_contract.py`.
- If the `rfdetr` version changes, review and update the benchmark contract.
- An unknown `rfdetr` version must fail closed.
- Accuracy must use exactly two passes: `python` and `onnx`.
- Both passes must use the same images, preprocessing, settings, and device.
- Do not write local paths to reports.
- Do not embed raw prediction records in model reports.
- Do not edit generated report files by hand.
- Use `--render-reports` to rebuild report HTML and indexes.
- Model reports are generated once. Use `--force` to regenerate them.
- Benchmark reports are immutable for one run ID.
- A benchmark-only run must not modify a model report.
- Do not add sidecars.
- Do not restore the old `rfdetr_*` modules.
- Do not add int8 export. The project rejected int8.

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

Do not replace one copy with an import from the other package.
Do not add a runtime cross-check.
The packages are independent on purpose.
An ONNX runtime bug must not hide a Python decode bug.
A Python decode bug must not hide an ONNX runtime bug.

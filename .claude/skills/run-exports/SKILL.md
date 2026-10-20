---
name: run-exports
description: Use when you run export_all.py for exports, accuracy validation, benchmarks, report rebuilds, --force re-exports, or a migration of reports from before schema version 3. Also use to set up the COCO dataset or the benchmark providers.
---

# Run Exports

This skill uses ASD-STE100 Simplified Technical English.
The README sections "Setup", "Dataset", "Usage", "Flags", and "Benchmarking" have more detail.

## Requirements

- Python 3.14 or later.
- The `uv` package manager.
- An NVIDIA GPU and a compatible driver for accuracy validation.
- The COCO `val2017` dataset for accuracy and benchmarking.

Accuracy uses CUDA device 0 for `rfdetr==1.11.2`.
macOS cannot run accuracy validation because the contract requires CUDA.

## Benchmark Providers

For optional benchmark providers, run `uv sync --group benchmark`.
CUDA is built into `onnxruntime-gpu`.
Do not add the standalone CUDA EP plugin or the NVIDIA runtime wheels.

## Dataset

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

## Commands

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

## Flag Rules

Use `--limit N` only for a debug run.
A debug run writes no model reports.
Use `--force` only to replace artifacts.
`--force` moves the old model reports to `superseded/`.

`--fp16` also exports fp32, because fp32 is the parent of fp16.

## Legacy Reports

If `exports/` contains reports from before schema version 3, back up `exports/` first.
Then delete the old reports and do a full re-export with `--force`.
Do not use `--benchmark-only` on legacy artifacts.
The command does not validate the input contract.

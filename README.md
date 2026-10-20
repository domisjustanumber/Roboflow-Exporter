# Roboflow Exporter

This document uses ASD-STE100 Simplified Technical English.

Roboflow Exporter converts RF-DETR detection models to ONNX.
It supports the nano, small, medium, and large models.
It writes fp32 and fp16 artifacts.
It also writes model reports and benchmark reports.

The fp32 artifact is the raw `model.export()` output.
The file is byte-identical to the raw output.
Preprocessing is external:

```text
to_tensor -> bilinear resize (antialias=False) -> ImageNet normalize
```

The exporter does not add normalization nodes to the graph.

The code uses these modules:

- `report_core/` contains atomic I/O, hashing, timestamps, and environment capture.
- `skellybench/scoring/` contains COCO scoring and prediction sanitizing.
- `skellybench/model_reports/` contains model-report schemas, checks, and lifecycle.
- `skellybench/benchmark_reports/` contains benchmark reports, summaries, and benchmark indexes.
- `skellybench/file_writer.py` contains shared atomic JSON and HTML writes.
- `skellybench/html_reports/` contains HTML rendering and shared formatting.
- `onnx_runtime/` contains ONNX Runtime sessions, providers, preprocessing, inference, and decode.
- `onnx_convert/` contains fp16 conversion and graph repairs.
- `rf_detr/` contains RF-DETR identity, export, source inference, decode, and report metadata.
- `pipeline/` contains export, accuracy, benchmark, and report orchestration.
- `export_all.py` is the thin CLI over the pipeline.

The fp16 conversion is adapted from
[`../OpenMMLab-Exporter/exporter/quantize.py`](../OpenMMLab-Exporter/exporter/quantize.py).
It includes the topological sort and the Cast repair steps.

## Setup

Requirements:

- Python 3.14 or later.
- The `uv` package manager.
- An NVIDIA GPU and a compatible driver for accuracy validation.
- The COCO `val2017` dataset for accuracy and benchmark runs.

Install the project:

1. Open a terminal at the repository root.
2. Run `uv sync`.
3. Run `uv run pytest`.

Use `uv run` for project commands.
Do not depend on an activated virtual environment.
All tests must pass.
The tests do not need network access, model weights, or COCO data.

`rfdetr==1.11.2` pins the model code.
Accuracy uses the device of the rf-detr benchmark.
For `rfdetr==1.11.2`, the device is `cuda:0` with `CUDAExecutionProvider`.
Throughput benchmarks can use other providers.

On Windows and Linux, `uv sync` installs CUDA-enabled PyTorch, torchvision, and ONNX Runtime wheels.
RF-DETR and ONNX validation can then use CUDA.
An NVIDIA GPU and a compatible driver are necessary.
Export tracing uses the CPU.
Both accuracy passes use `cuda:0`.

macOS uses CPU wheels.
macOS cannot run accuracy validation because the contract requires CUDA.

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

## Usage

Use `uv run python export_all.py --help` to list all options.

Preview the work matrix:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --fp16 --dry-run
```

Run an export-only smoke test:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --skip-validation
```

Run an export and an accuracy check:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32
```

Run the full matrix:

```powershell
uv run python export_all.py --sizes nano,small,medium,large --batch 1,2,3 --fp32 --fp16
```

Run the full matrix and all benchmark providers:

```powershell
uv sync --group benchmark
uv run --group benchmark python export_all.py `
  --sizes nano,small,medium,large `
  --batch 1,2,3 `
  --fp32 --fp16 `
  --benchmark-providers all `
  --benchmark-modes both
```

For an export-only run, remove the benchmark options.

### Run outputs

| Output | Notes |
|---|---|
| ONNX artifacts (`rfdetr-<size>_b<N>_<precision>.onnx`) | 24 files for four sizes, three batches, and two precisions |
| ONNX model reports (`<artifact>.model.report.json/.html`) | One report per artifact. The report is generated once. |
| Source model reports (`exports/models/rfdetr-<size>_b<N>_source.model.report.json/.html`) | One report per size and batch checkpoint |
| Benchmark reports (`<artifact>.benchmark-<run_id>.json/.html`) | One report per scenario, artifact, and run |
| Run summaries (`benchmark-summary-<run_id>.json/.html`) | Accuracy runs and throughput runs are separate. |
| Model overview (`model-report-overview-<UTC>.json/.html`) | A disk scan of model reports |
| Benchmark index (`benchmark-overview-<UTC>.json/.html`) | A disk scan of benchmark reports and snapshots |
| Raw exports (`build/raw/<stem>.onnx`) | The source file for byte-identical fp32 publication |

The accuracy pipeline runs the Python source model and the ONNX artifact on the same device.
It uses the same images, preprocessing, and evaluation settings.
The device comes from `rfdetr.export.benchmark.main`.
For `rfdetr==1.11.2`, the device is `cuda:0` with `CUDAExecutionProvider`.
The program uses CPU only when the source benchmark uses CPU.
If CUDA is necessary but unavailable, the model report records `accuracy.status = "unavailable"` with a reason.

### Debug runs

Use `--limit N` only for a debug run.
The report records the limit.

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --limit 200
```

### Re-export artifacts

Use `--force` only to replace artifacts or to regenerate model reports.

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --force
```

If `exports/` contains legacy artifacts, back up the reports first.
Then do a full re-export with `--force`.
Do not use `--benchmark-only` on legacy artifacts.
The command does not validate the input contract.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--sizes` | all four | Comma-separated subset of `nano,small,medium,large`. The option also accepts `[nano,small]`. |
| `--batch`, `--batches` | `1` | Comma-separated fixed batch sizes. `b1` is the common ONNX consumer shape. |
| `--fp32`, `--fp16` | `--fp16` when neither is given | Precisions to create |
| `--coco-root` | Environment variable, then `../_datasets/coco_data/coco_val2017` | Dataset root |
| `--exports-root` | `exports/` | Published artifacts and reports |
| `--build-root` | `build/` | Raw `model.export()` staging |
| `--cache-root` | `model_cache/` | Checkpoints and provider caches |
| `--limit` | none | Debug option. Evaluate only the first N images. The report records the limit. |
| `--skip-validation` | off | Export without accuracy. You can add accuracy later. |
| `--force` | off | Re-export artifacts and regenerate model reports |
| `--benchmark-providers` | none | Comma-separated `cpu,openvino_gpu,cuda,tensorrt_rtx`, or `all` |
| `--benchmark-run-id` | generated | Explicit benchmark run ID |
| `--benchmark-modes` | `both` | `device` (io_binding), `host` (session.run), or both |
| `--benchmark-images` | `120` | Deterministic stride-sampled subset size |
| `--benchmark-warmup-passes` | `1` | Untimed passes before measurement |
| `--benchmark-passes` | `5` | Timed passes. Each pass cycles the subset until `--benchmark-min-pass-seconds`. |
| `--benchmark-min-pass-seconds` | `1.0` | Minimum duration of a timed pass |
| `--benchmark-max-pass-seconds` | `30.0` | Maximum duration of a timed pass |
| `--benchmark-cpu-threads` | `0` | ORT intra-op and inter-op threads. `0` uses the default. |
| `--benchmark-ep-plugin` | none | `NAME=PATH` EP ABI plugin DLL. You can repeat the option. |
| `--benchmark-only` | off | Benchmark existing artifacts. Do not export, validate, or change model reports. |
| `--render-reports` | off | Restore missing benchmark files from snapshots. Re-render HTML and rebuild indexes. |

Invalid input fails through `parser.error` with exit code 2.
Examples are `--batch 0`, an unknown `--sizes` token, and an invalid run ID.
The program fails before it downloads or writes data.

## Report lifecycle

Model reports are generated once.
A run skips a model report when these conditions are true:

- The JSON file and the HTML file exist.
- The schema is valid.
- The provenance matches the artifact or source checkpoint.

A report from `--skip-validation` is complete for export-only work.
It does not satisfy a later accuracy run because the accuracy requirement changes.
Use `--force` to regenerate the report.

Benchmark reports are immutable for one `run_id`.
Each invocation creates a new run.
An explicit `--benchmark-run-id` that already has report files is rejected.
The program does not overwrite the previous run.
A benchmark-only run does not modify model reports.

The model report embeds a full snapshot of the benchmark reports that existed when the program created the model report.
The snapshot does not contain raw predictions.
If you delete benchmark files, the model report is still readable.
Use `--render-reports` to restore missing benchmark JSON and HTML files from the snapshots.
The command also rebuilds the index.

Accuracy is a matched Python-vs-ONNX comparison.
It uses the source library benchmark device.
Throughput measurement is separate.
It writes throughput-only benchmark reports.
A model report embeds the benchmark snapshot from the invocation that created it.

## Accuracy

Both passes score the same images.
They use the same static-batch chunks and the same evaluator settings:

- `threshold=0.0`
- `max_dets=100`
- `num_select=300`
- `background=None`

The Python pass does these steps:

1. Preprocess the images on the host.
2. Run `RFDETR.model.model(batch)`.
3. Convert the raw output with `rf_detr/coco_format.py`.
4. Write COCO records.

The ONNX pass does these steps:

1. Preprocess the images on the host.
2. Run ONNX Runtime inference.
3. Convert the raw output with `onnx_runtime/convert_rf_detr_coco.py`.
4. Write COCO records.

`skellybench` scores the two record files with `faster-coco-eval`.
It recomputes the metrics when the annotation file is available.
It accepts precomputed metrics as provenance when the annotation file is not available.
A missing annotation file never produces fabricated metrics.

The accuracy device is not inferred from local defaults.
`rf_detr/benchmark_contract.py` records that `rfdetr.export.benchmark.main` uses `CUDAExecutionProvider` at `cuda:0`.
Both passes use that device.
The program uses CPU only if the source benchmark uses CPU.
If CUDA is unavailable, accuracy is `unavailable` with a reason.
The program does not silently run CPU as a comparable result.

`--limit N` truncates the run.
The evaluation block records the limit.

The two COCO decoders are independent copies.
You must copy a decode change in `onnx_runtime/convert_rf_detr_coco.py` to `rf_detr/coco_format.py` in the same change.
See `AGENTS.md`.

## Benchmarking

`--benchmark-providers` accepts a one-item list.
The default CUDA-enabled ONNX Runtime provides `CUDAExecutionProvider` directly.
The standalone CUDA plugin is an optional alternative for systems that keep the CPU ONNX Runtime wheel.
See [Install providers with uv](#install-providers-with-uv).

Run CUDA benchmarks only, with both timing modes, during a normal export:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --fp16 --benchmark-providers cuda --benchmark-modes both
```

Add CUDA benchmark reports to artifacts that already exist:

```powershell
uv run python export_all.py --benchmark-only `
  --sizes nano --batch 1 --fp32 --fp16 `
  --benchmark-providers cuda --benchmark-modes both
```

This command does not re-export artifacts.
It does not rerun accuracy.
It does not change model reports.
Use this command only on artifacts from this repository.
The command does not validate the input contract.

For `openvino_gpu` or `tensorrt_rtx`, add `--group benchmark` to `uv run`:

```powershell
uv run --group benchmark python export_all.py --sizes nano --batch 1 --fp32 --benchmark-providers openvino_gpu
```

If you use the CPU `onnxruntime` wheel and load CUDA from the release DLL, add the plugin path:

```powershell
uv run --group benchmark-cuda python export_all.py `
  --sizes nano --batch 1 --fp32 `
  --benchmark-providers cuda `
  --benchmark-ep-plugin cuda=C:\plugins\onnxruntime_providers_cuda.dll
```

If you installed that wheel manually, add `--inexact` to `uv run`.
Then uv does not remove the wheel.

Replace `cuda` with `openvino_gpu`, `tensorrt_rtx`, or `cpu` to select one provider.
`cpu` does not need a plugin path.
`--benchmark-modes host` records only the `session.run` path.
The default is `both`.
Add `--benchmark-run-id` to set an explicit run ID.
If you do not set a run ID, the program uses a UTC timestamp and a random suffix.
Each invocation writes new benchmark report files.
A benchmark-only run never changes a complete model report.

### Measurement protocol

The benchmark uses 120 stride-sampled `val2017` images.
The selection is deterministic.
The protocol uses one warmup pass and five timed passes.
Each timed pass cycles the subset until it covers at least 1 s.
The hard cap is 30 s.

This protocol adapts to a slow CPU and to a GPU.
It does not hard-code an image count for each provider.

`device` mode uses `io_binding` with preallocated buffers.
GPU providers bind buffers on the device.
CPU and OpenVINO bind host buffers.
`host` mode uses the `session.run` feed and fetch path.

The program times session creation and the first inference separately.
It excludes those times from throughput.

### Benchmark runs are additive

Each invocation writes `<artifact>.benchmark-<run_id>.json/.html` and a run summary.
A model report embeds the benchmark results from its creation run.
A later `--benchmark-only` run does not change the model report.

The cross-machine index is a disk scan.
It includes rows from benchmark reports.
It also includes rows from model report snapshots when a benchmark file is missing.
The program never embeds predictions.
Accuracy prediction stores use a filename, a SHA-256 hash, and a record count.

Example benchmark sequence:

```powershell
# 1. Export, then run CPU accuracy and CPU performance.
uv run python export_all.py --sizes nano --batch 1 --fp32 --fp16 --benchmark-providers cpu

# 2. Add OpenVINO iGPU numbers. Do not re-export or revalidate.
uv run --group benchmark python export_all.py --benchmark-only `
  --sizes nano --batch 1 --fp32 --fp16 `
  --benchmark-providers openvino_gpu

# 3. Add CUDA and TensorRT RTX numbers.
# --inexact keeps the local CUDA plugin wheel.
uv run --inexact --group benchmark python export_all.py --benchmark-only --benchmark-providers cuda,tensorrt_rtx

# 4. Rebuild HTML and indexes from JSON after a renderer change.
uv run python export_all.py --render-reports
```

If a requested provider cannot start, the report records it under `benchmark.unavailable` with a reason.
The rest of the matrix still runs.

## Supported providers

| Key | Execution provider | Notes |
|---|---|---|
| `cpu` | `CPUExecutionProvider` | Always available |
| `openvino_gpu` | `OpenVINOExecutionProvider` | `onnxruntime-ep-openvino` plugin. Intel iGPU with `ov_device` `GPU` or `GPU.0`. |
| `cuda` | `CUDAExecutionProvider` | Standalone `onnxruntime-ep-cuda12/13` plugin, or `onnxruntime-gpu` |
| `tensorrt_rtx` | `nv_tensorrt_rtx` plugin, or `NvTensorRTRTXExecutionProvider` built-in | TensorRT for RTX. EP ABI plugin. RTX 30xx or later. |

## Install providers with uv

OpenVINO and TensorRT RTX use wheels.
The wheels contain their runtimes and the EP plugin.
You do not need a manual DLL download.
You do not need an environment variable.

```powershell
uv sync --group benchmark
```

Run benchmark commands with the same group:

```powershell
uv run --group benchmark python export_all.py --sizes nano --batch 1 --fp32 --benchmark-providers openvino_gpu
```

This group installs:

- `onnxruntime-ep-openvino==1.6.1` with OpenVINO and TBB
- `onnxruntime-ep-nv-tensorrt-rtx-cu13==0.4.0` with the TensorRT RTX runtime

If your driver supports CUDA 12 but not CUDA 13, install the CUDA 12 wheel:

```powershell
uv add onnxruntime-ep-nv-tensorrt-rtx-cu12==0.4.0
```

> OpenVINO plugin 1.7.0 and 1.8.0 use ONNX Runtime EP ABI v28.
> ONNX Runtime 1.31 exposes v27.
> The plugins then fall back to CPU.
> Pin 1.6.1 until you upgrade the base runtime.
> The exporter fails if the requested EP is missing from `session.get_providers()`.
> It does not time the CPU fallback.

### Standalone CUDA plugin

CUDA also has a standalone EP ABI plugin.
The distributions are `onnxruntime-ep-cuda12` and `onnxruntime-ep-cuda13`.
Both expose the `onnxruntime_ep_cuda` module.
The plugin keeps the standard `onnxruntime` wheel.
It needs only the plugin package.

The distributions are not on PyPI yet.
An install of `onnxruntime-ep-cuda13` returns "no matching distribution".
The release ships DLL archives.
`scripts/install_cuda_ep.py` builds the missing wheel from the official archive.
It then installs the wheel with uv.

```powershell
# CUDA 13. Install onnxruntime-ep-cuda13.
uv run python scripts/install_cuda_ep.py

# CUDA 12 driver.
uv run python scripts/install_cuda_ep.py --cuda 12

# Build the wheel and print the uv command. Do not install it.
uv run python scripts/install_cuda_ep.py --no-install
```

Version 0.3.0 matches ONNX Runtime 1.31.0.
The minimum ONNX Runtime version is 1.24.4.

The wheel contains the provider library.
It exposes the same `get_library_path()` and `get_ep_name()` API as the official packages.
The exporter detects the wheel automatically.
`--benchmark-providers cuda` does not need a DLL flag.

The download and the wheel are cached under `model_cache/`.
A second run of the script is cheap.

`uv sync` removes packages that are not in the lockfile.
This includes the local wheel.
Add `--inexact` to each `uv run` command:

```powershell
uv run --inexact --group benchmark python export_all.py --sizes nano --batch 1 --fp32 --benchmark-providers cuda
```

Or run the install script again after `uv sync`.

### Manual DLL alternative

The release archive also works as a plain DLL override.
The asset `cuda_ep_cuda13_0.3.0_win-x64.zip` contains `onnxruntime_providers_cuda.dll`.
Use the `cuda12` asset for CUDA 12 drivers.
Point the CLI at the DLL:

```powershell
uv run --group benchmark python export_all.py --benchmark-only `
  --sizes nano --batch 1 --fp32 `
  --benchmark-providers cuda `
  --benchmark-ep-plugin cuda=C:\plugins\onnxruntime_providers_cuda.dll
```

The default Windows and Linux environment installs `onnxruntime-gpu` and the CUDA runtime wheels.
The standalone plugin is optional.
The GPU wheel also provides `CPUExecutionProvider`.
CPU throughput benchmarks remain available.
CUDA inference needs a compatible NVIDIA driver.

The program registers plugins at runtime with `onnxruntime.register_execution_provider_library`.
OpenVINO and TensorRT RTX find their library paths in their packages.
The OpenVINO EP must run through an `OrtEpDevice`.
The device must have `ep_metadata["ov_device"] == "GPU"`.
The program ignores the legacy `device_type`, `precision`, and `cache_dir` options.
It uses `load_config` JSON instead.

Manual DLLs are also supported.
Use `--benchmark-ep-plugin cuda=C:\path\cuda.dll`.
Or use the environment variables `RF_EXPORTER_CUDA_EP_LIB` and `RF_EXPORTER_TRT_RTX_EP_LIB`.

## Output layout

```text
exports/
├── detectors/object_detectors/rfdetr/
│   ├── rfdetr-nano_b1_fp32.onnx
│   ├── rfdetr-nano_b1_fp32.onnx.model.report.json
│   ├── rfdetr-nano_b1_fp32.onnx.model.report.html
│   ├── rfdetr-nano_b1_fp32.onnx.benchmark-<run_id>.json
│   ├── rfdetr-nano_b1_fp32.onnx.benchmark-<run_id>.html
│   └── ...
├── models/
│   ├── rfdetr-nano_b1_source.model.report.json
│   └── rfdetr-nano_b1_source.model.report.html
├── predictions/<accuracy_run_id>/
│   ├── rfdetr-nano_b1_fp32.python.coco.jsonl
│   └── rfdetr-nano_b1_fp32.onnx.coco.jsonl
├── benchmark-summary-<run_id>.json
├── benchmark-summary-<run_id>.html
├── benchmark-overview-<UTC>.json
├── benchmark-overview-<UTC>.html
├── model-report-overview-<UTC>.json
└── model-report-overview-<UTC>.html

build/
└── raw/rfdetr-nano_b1_fp32.onnx
```

The `build/raw` file is the `model.export()` output.

The model overview, benchmark index, and run summaries use a disk rescan.
They do not include only the subset from the current invocation.

## Input contract

Every artifact takes float32 RGB NCHW input.
The input is ImageNet-normalized.
The resolution is square and fixed by the checkpoint.
Preprocessing is external.
It is identical for the Python and ONNX passes:

```text
load -> RGB -> stretch resize (bilinear, antialias=False) -> HWC to NCHW -> ImageNet normalize
```

The exporter does not add normalization nodes to the published graph.
fp32 is the raw `model.export()` output.
fp16 is a precision-only conversion.
It uses float32 I/O and the same external contract.

| Size | Resolution | Weights |
|---|---|---|
| nano | 384×384 | `rf-detr-nano.pth` |
| small | 512×512 | `rf-detr-small.pth` |
| medium | 576×576 | `rf-detr-medium.pth` |
| large | 704×704 | `rf-detr-large-2026.pth` |

The batch is always static.
The exporter traces the graph at the exported batch.
The batch size appears in the filename and in every report.

### Artifact outputs

Each artifact has two float32 tensors:

| Name | Shape | Meaning |
|---|---|---|
| `dets` | `[B, 300, 4]` | Normalized `cxcywh` boxes |
| `labels` | `[B, 300, 91]` | Class logits. Apply `sigmoid`, then a threshold. |

`labels` has 91 slots.
The slot index is the COCO category ID.
The IDs are 1 to 90.
Slot 0 is unused because COCO category IDs are sparse.
COCO has 80 real classes.
Decode with `background_class_id=None`.
The decoder default `-1` drops category 90, which is toothbrush.

## Reports

### Model reports

`<artifact>.model.report.json` and `.html` contain:

- `model`: artifact identity, precision, batch, input signature, and SHA-256
- `provenance`: upstream checkpoint URL and MD5, tools, command, and config
- `scoring.accuracy`: exactly two passes, `python` and `onnx`, on the source benchmark device. It has metrics and Python-vs-ONNX deltas.
- `scoring.performance`: embedded benchmark snapshots. The snapshots have run metadata, protocol, hardware, runner, software, provider details, and timing records.

Schema v2 stores hardware under `hardware` and Python/package versions under `libraries`.
Each package uses a normalized distribution name and a version string.
Model reports use the same blocks under `environment`.
Schema v1 inputs and reports remain readable.

A model report never embeds raw predictions.
Reports use filenames, hashes, and counts.
Reports do not contain local paths.

A source checkpoint report has this path:
`exports/models/<size>_b<N>_source.model.report.json`.
It has the same provenance and accuracy data for the Python side of the comparison.

### Benchmark reports

`<artifact>.benchmark-<run_id>.json` and `.html` contain `run`, `model`, and a throughput-only `performance` block.
The report links to the model report.
It never contains accuracy metrics.
The `scenario` is `throughput_adaptive` or `accuracy_full_dataset`.
The program never merges timings from different scenarios or timing scopes.

`skellybench` writes model reports, benchmark reports, summaries, and cross-machine overviews.
See [`skellybench/README.md`](skellybench/README.md) for the full data format and capability contract.

## Known limitations

- Accuracy requires the internal benchmark device.
  For `rfdetr==1.11.2`, the device is CUDA device 0.
  A machine without CUDA records `accuracy.status = "unavailable"`.
  Install the CUDA stack and use `--force` to rerun.
- The exporter does not write int8 artifacts.
  fp16 is the only reduced precision.
  int8 was measured at ΔAP ≈ −0.10 and was about 25% slower than fp32 on CPU.
  See [Why int8 was dropped](#why-int8-was-dropped).
- Batch 3 evaluates 4,998 of 5,000 images.
  The program drops the last incomplete batch.
  The Python and ONNX passes drop the same two images.
  Scoring uses only the evaluated image IDs.
  The evaluation block records the count.
- The exporter supports detection only.
  Graph inspection rejects segmentation and keypoint variants with `masks` or `keypoints` outputs.
- Sidecars and the old `rfdetr_*` pipeline are removed.
  The runtime does not read legacy `*.onnx.report.json` files.
  Run `uv run python scripts/migrate_reports.py exports` to convert them.
  The migration marks old CPU accuracy as `unavailable`.
  Old CPU accuracy is not comparable to the CUDA matched comparison.
  The migration keeps the old payload under `legacy`.
  It also creates the source-checkpoint model reports.
  The migration does not convert old artifacts.
  Re-export legacy artifacts with `--force`.

## Why int8 was dropped

The project implemented int8 with static QDQ and calibrated it on `val2017`.
The project measured it and then removed it.
The implementation was correct.
The precision was not worth shipping.

Static post-training quantization uses one scale for each activation tensor.
The calibration data sets the scale from the maximum absolute value:

$$\Delta = \frac{\max |x|}{127}$$

The result depends on that one value.
The method works well for convolutional networks.
In a convolutional network, each channel has a narrow and stable activation range.
RF-DETR is a transformer detector.
It breaks three assumptions:

1. **Heavy-tailed activations.**
   A few outliers in LayerNorm outputs and residual streams make `max|x|` large.
   Typical values then use only a few levels.
   The outlier sets the resolution, not the signal.
2. **No per-channel activation quantization.**
   ONNX Runtime static QDQ supports per-channel weights only.
   Activations use one scale per tensor.
   Transformers need per-token or per-channel activation quantization.
   SmoothQuant-style methods and `LLM.int8()` use this approach.
   This exporter does not have that quantizer.
   Post-training quantization cannot reach the accuracy of QAT.
3. **Rank-1 LayerNorm parameters.**
   LayerNorm gains have rank 1.
   Per-channel axis 1 is then out of range.
   The converter reports this condition:
   `Axis 1 is out-of-range for weight '...norm1.weight' with rank 1`
   Those tensors use coarse handling.
   LayerNorm then propagates the error through the model.

The measured error matches this diagnosis.
The loss is not only a small box offset.

| Metric | Baseline | int8 | Delta |
|---|---|---|---|
| AP50 | 0.7711 | 0.7268 | −0.044 |
| AP (IoU .50:.05:.95) | 0.5953 | 0.4933 | −0.102 |

The loss more than doubles between AP50 and AP.
The loss is largest at tight IoU.
Box coordinates lose precision.
Near-tied queries change order.

The project tested two changes.
Neither change helped.
`quint8` activations were worse.
Excluding `MatMul`, `Gemm`, and `Softmax` output quantization changed AP by zero.
The weights and inputs stayed quantized.
The damage was in other operations, such as norms, residual adds, and gated MLP multiplies.

The int8 graph was also about 25% slower than fp32 on CPU.
The only benefit was file size:
102.8 MB to 27.6 MB.

A better result needs a finer quantization scheme:

- Per-channel or per-token activation quantization, such as SmoothQuant or `LLM.int8()`
- QAT with fake-quantization nodes and a straight-through estimator

ONNX Runtime static QDQ does not offer the first option.
The second option needs the training loop, the dataset, and GPU time.
It changes the artifact provenance.
It is a training task, not an export task.

The project ships fp16 instead.
fp16 gives half the file size.
It keeps float32 I/O.
The measured ΔAP is about +0.002.

If you revisit int8, try hybrid precision first.
Keep `/transformer/` or the detection head in fp32 with `nodes_to_exclude`.
Quantize only the backbone.
The numbers above are the target to beat.

## Tests

```powershell
uv run pytest
uv run pytest tests/test_pipeline.py tests/test_model_reports.py tests/test_skellybench.py -v
```

Most tests are hermetic.
They use synthetic ONNX graphs, fake ORT sessions, `tmp_path`, and `monkeypatch`.
They do not need weights, COCO data, network access, or `exports/`.
Provider installation tests are in `tests/test_install_cuda_ep.py`.

## Migration

```powershell
# Report only.
uv run python scripts/migrate_reports.py exports --check

# Convert legacy *.onnx.report.json files without deletion.
uv run python scripts/migrate_reports.py exports

# Delete legacy files only after the new model reports validate.
uv run python scripts/migrate_reports.py exports --prune-legacy
```

The migration writes `<artifact>.model.report.json` and `.html`.
It creates `exports/models/<size>_b<N>_source.model.report.json` and `.html`.
It converts old benchmark records into `benchmark_report` files when possible.
It keeps the old payload under `legacy`.
It rebuilds the model overview and the benchmark index.

The migration deletes a legacy file only when both new model reports pass validation.
The new reports are the ONNX model report and the source model report.

## Module map

| Path | Role |
|---|---|
| `export_all.py` | CLI, matrix, dry run, and dispatch to `pipeline.execute` |
| `pipeline/` | Artifact staging, accuracy, benchmarks, model reports, summaries, and indexes |
| `pipeline/coco_dataset.py` | COCO `val2017` discovery, validation, and image ID mapping |
| `report_core/` | Atomic I/O, hashing, timestamps, and environment capture |
| `skellybench/scoring/` | COCO scoring and prediction sanitizing |
| `skellybench/model_reports/` | Model-report validation, identity checks, and lifecycle |
| `skellybench/benchmark_reports/` | Benchmark reports, summaries, and benchmark indexes |
| `skellybench/file_writer.py` | Shared atomic JSON and HTML writes |
| `skellybench/html_reports/` | HTML rendering and shared formatting |
| `onnx_runtime/` | ORT providers, sessions, preprocessing, inference, decode, and throughput |
| `onnx_convert/` | fp16 conversion and graph repairs |
| `rf_detr/` | Identity, export, source inference, COCO decode, benchmark contract, and report metadata |
| `scripts/migrate_reports.py` | Non-destructive legacy report migration |
| `scripts/install_cuda_ep.py` | Build and install the standalone CUDA EP ABI wheel |

`main.py` is an untouched hello-world stub.
The runtime path is the package layout above.
There is no legacy report or validation pipeline.

# Roboflow Exporter

This document uses ASD-STE100 Simplified Technical English.

Roboflow Exporter converts RF-DETR detection models to ONNX.
It supports the nano, small, medium, and large models.
It writes fp32 and fp16 artifacts.
It writes benchmark reports, model reports, a run summary, and a family overview.
It writes one model sidecar for skellytracker beside the artifacts.

The fp32 artifact is the raw `model.export()` output.
The file is byte-identical to the raw output.
Preprocessing is external:

```text
to_tensor -> bilinear resize (antialias=False) -> ImageNet normalize
```

The exporter does not add normalization nodes to the graph.

The code uses these modules:

- `report_core/` contains atomic I/O, hashing, timestamps, and formatting.
- `skellybench` is an external dependency. It scores runs, writes and renders reports, and probes the environment.
  See [skellybench](https://github.com/domisjustanumber/skellybench).
- `onnx_runtime/` contains ONNX Runtime sessions, providers, preprocessing, inference, and decode.
- `onnx_convert/` contains fp16 conversion and graph repairs.
- `rf_detr/` contains RF-DETR identity, export, source inference, decode, sidecar, and report metadata.
- `pipeline/` contains export, accuracy, benchmark, sidecar, and report orchestration.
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

`skellybench[scoring]` supplies COCO scoring and report writing.
`faster-coco-eval` is installed by that extra.
The exporter parses annotations with the standard `json` module.
It does not import `faster-coco-eval`.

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
| Model sidecar (`rfdetr.yaml`) | One file for the family. See [Model sidecar](#model-sidecar). |
| Class-id fragment (`exports/detectors/shared/class_ids/coco91.yaml`) | The sidecar `class_id_map`. The sidecar refers to it through `$ref`. |
| Model reports (`<stem>.model.json/.html`) | One report for each artifact, and one for each source checkpoint (`rfdetr-<size>_source`). The JSON is written once. |
| Benchmark reports (`benchmarks/<stem>/<stem>.<type>.<ep>[.b<N>].<run_id>.json/.html`) | One report for each run, subject, type, and execution provider |
| Predictions files (`benchmarks/<stem>/<report_id>.predictions.json`) | One file for each accuracy report |
| Run summary (`exports/runs/<run_id>.html`) | One page for each run. HTML only. |
| Family overview (`rfdetr.overview.html`) | One page for the family. HTML only. |
| Raw exports (`build/raw/<stem>.onnx`) | The source of the byte-identical fp32 publication |

See [Reports](#reports) for the content of each report.

### `--fp16` also exports fp32

fp32 is the parent of fp16.
The program converts fp16 from the published fp32 file.
So `--fp16` also exports fp32 for the same size and batch.
The default precision is fp16, so the default run exports both precisions.
`--benchmark-only` is the exception: it benchmarks only the precisions that you request.

### Debug runs

Use `--limit N` only for a debug run.
A debug run writes accuracy benchmark reports.
It does not write model reports, because a debug subset must not become the permanent record.

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --limit 200
```

### Re-export artifacts

Use `--force` to replace artifacts.

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --force
```

`--force` moves the old model reports to `superseded/<created_run_id>/`.
It never overwrites a model report.
`--force` on an fp32 artifact also re-exports its fp16 child, if the child is on disk.
Then no fp16 report refers to a superseded parent.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--sizes` | all four | Comma-separated subset of `nano,small,medium,large`. The option also accepts `[nano,small]`. |
| `--batch`, `--batches` | `1` | Comma-separated fixed batch sizes. `b1` is the common ONNX consumer shape. |
| `--fp32`, `--fp16` | `--fp16` when neither is given | Precisions to create. `--fp16` also creates fp32. |
| `--coco-root` | Environment variable, then `../_datasets/coco_data/coco_val2017` | Dataset root |
| `--exports-root` | `exports/` | Published artifacts and reports |
| `--build-root` | `build/` | Raw `model.export()` staging |
| `--cache-root` | `model_cache/` | Checkpoints and provider caches |
| `--limit` | none | Debug option. Evaluate only the first N images. Writes no model report. |
| `--skip-validation` | off | Export without accuracy. Writes no model report. |
| `--force` | off | Re-export artifacts and supersede their model reports |
| `--benchmark-providers` | none | Comma-separated `cpu,openvino_gpu,cuda,tensorrt_rtx`, or `all` |
| `--benchmark-modes` | `both` | `device` (io_binding), `host` (session.run), or both |
| `--benchmark-images` | `120` | Deterministic stride-sampled subset size |
| `--benchmark-warmup-passes` | `1` | Untimed passes before measurement |
| `--benchmark-passes` | `5` | Timed passes. Each pass cycles the subset until `--benchmark-min-pass-seconds`. |
| `--benchmark-min-pass-seconds` | `1.0` | Minimum duration of a timed pass |
| `--benchmark-max-pass-seconds` | `30.0` | Maximum duration of a timed pass |
| `--benchmark-cpu-threads` | `0` | ORT intra-op and inter-op threads. `0` uses the default. |
| `--benchmark-ep-plugin` | none | `NAME=PATH` EP ABI plugin DLL for `openvino_gpu` or `tensorrt_rtx`. You can repeat the option. |
| `--benchmark-only` | off | Benchmark existing artifacts. Do not export, validate, or write model reports. |
| `--render-reports` | off | Rebuild every HTML page from the JSON reports. Writes no JSON. |

Invalid input fails through `parser.error` with exit code 2.
Examples are `--batch 0` and an unknown `--sizes` token.
The program fails before it downloads or writes data.

The exit code is 1 when an accuracy comparison fails.
See [Accuracy comparison](#accuracy-comparison).

## Report lifecycle

JSON reports are immutable.
The program writes each JSON report once and never replaces it.
HTML pages are not immutable.
The program renders them from the JSON and rewrites them when new reports arrive.
`--render-reports` rebuilds every HTML page from the JSON.

Each invocation has one run ID: `<UTC YYYYMMDDTHHMMSSZ>-<hostname>`, for example `20261020T153239Z-gerald`.
At the start, the run claims its ID: it creates `exports/runs/<run_id>.html`.
If the file exists, the run stops.
If the run fails, the summary page shows the error.
`--dry-run` and `--render-reports` do not claim a run ID.

A run writes a model report only for an artifact that it created.
The model report needs the accuracy of the model and of its parent from the same run.
Thus a run writes no model report in these cases:

- `--skip-validation`
- `--limit`
- The accuracy of the model or its parent is `unavailable` or `error`.
- The artifact exists and the run did not export it.
  The program cannot recreate the creation record of a file that it did not write.
  Re-export the artifact with `--force`.

The run summary shows the reason for each missing model report.

A source checkpoint can change upstream.
If its hash differs from the source model report, the run stops.
`--force` then supersedes the source report and every report made from it.

## Accuracy

Lineage: `rf-detr-<size>.pth` → `<stem>_fp32.onnx` → `<stem>_fp16.onnx`.
Each accuracy benchmark scores one subject.
A model report compares its own accuracy with the accuracy of its parent from the same run.

For each size and batch, the passes run one after another over the same images and batch chunks:

1. The source checkpoint, in PyTorch on `cuda:0` (`torch-cuda`).
2. The fp32 artifact, in ONNX Runtime with `CUDAExecutionProvider` (`cuda`).
3. The fp16 artifact, in ONNX Runtime with `CUDAExecutionProvider` (`cuda`).

The program frees each model before the next one loads.
Only one model is on the GPU at a time.

All passes use the same evaluator settings:

- `threshold=0.0`
- `max_dets=100`
- `num_select=300`
- `background=None`

The Python pass uses `RFDETR.model.model(batch)` and `rf_detr/coco_format.py`.
The ONNX pass uses ONNX Runtime and `onnx_runtime/convert_rf_detr_coco.py`.
Each pass writes its predictions file first.
`skellybench` then scores the stored predictions with `faster-coco-eval`.
So the stored data is the data that was scored.

The accuracy device is not inferred from local defaults.
`rf_detr/benchmark_contract.py` records that `rfdetr.export.benchmark.main` uses `CUDAExecutionProvider` at `cuda:0`.
If CUDA is unavailable, the accuracy report has `status: "unavailable"` with a reason.
The program does not silently run CPU as a comparable result.

### Accuracy comparison

The model report compares AP with the parent:

| Status | Rule | Effect |
|---|---|---|
| `ok` | `abs(ΔAP) <= 0.001` | none |
| `warn` | `0.001 < abs(ΔAP) <= 0.01` | The run summary and the model page show a warning. |
| `fail` | `abs(ΔAP) > 0.01` | The sidecar leaves out the model and every model made from it. The run exits with code 1. |

The two COCO decoders are independent copies.
You must copy a decode change in `onnx_runtime/convert_rf_detr_coco.py` to `rf_detr/coco_format.py` in the same change.
See `rf_detr/DECODE_RULES.md`.

## Benchmarking

`--benchmark-providers` accepts a one-item list.
`onnxruntime-gpu` provides `CUDAExecutionProvider` directly.
CUDA needs no plugin.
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

CUDA uses `onnxruntime-gpu` and needs no plugin path:

```powershell
uv run python export_all.py --sizes nano --batch 1 --fp32 --benchmark-providers cuda
```

Replace `cuda` with `openvino_gpu`, `tensorrt_rtx`, or `cpu` to select one provider.
`cpu` needs no extra package.
`openvino_gpu` and `tensorrt_rtx` need `--group benchmark`.
`--benchmark-modes host` records only the `session.run` path.
The default is `both`.
Each invocation writes new benchmark report files.
A benchmark-only run never changes a model report.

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

Each invocation writes one report for each artifact and execution provider in `benchmarks/<stem>/`.
A provider that cannot start writes a report with `status: "unavailable"` and the reason.
A later `--benchmark-only` run adds reports.
It does not change model reports.
The model page and the family overview show every run.

Example benchmark sequence:

```powershell
# 1. Export, run accuracy, and run CPU performance.
uv run python export_all.py --sizes nano --batch 1 --fp16 --benchmark-providers cpu

# 2. Add OpenVINO iGPU numbers. Do not re-export or revalidate.
uv run --group benchmark python export_all.py --benchmark-only `
  --sizes nano --batch 1 --fp32 --fp16 `
  --benchmark-providers openvino_gpu

# 3. Add CUDA and TensorRT RTX numbers.
uv run --group benchmark python export_all.py --benchmark-only --sizes nano --batch 1 --fp32 --fp16 --benchmark-providers cuda,tensorrt_rtx

# 4. Rebuild the HTML pages after a renderer change.
uv run python export_all.py --render-reports
```

## Supported providers

| Key | Execution provider | Notes |
|---|---|---|
| `cpu` | `CPUExecutionProvider` | Always available |
| `openvino_gpu` | `OpenVINOExecutionProvider` | `onnxruntime-ep-openvino` plugin. Intel iGPU with `ov_device` `GPU` or `GPU.0`. |
| `cuda` | `CUDAExecutionProvider` | Built into `onnxruntime-gpu` |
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

### CUDA

CUDA comes from the `onnxruntime-gpu` wheel on Windows and Linux.
The wheel provides `CUDAExecutionProvider` and `CPUExecutionProvider`.
No plugin download, environment variable, or DLL flag is needed.
CUDA inference needs a compatible NVIDIA driver.

CPU throughput benchmarks remain available.
The `cpu` provider works on every platform.

Future goal: use the CPU `onnxruntime` wheel with separate EP ABI plugins.
Do this only after a CUDA EP ABI wheel is published.
`onnxruntime-ep-cuda13` is not on PyPI, so the exporter cannot depend on it yet.

The program registers plugins at runtime with `onnxruntime.register_execution_provider_library`.
OpenVINO and TensorRT RTX find their library paths in their packages.
The OpenVINO EP must run through an `OrtEpDevice`.
The device must have `ep_metadata["ov_device"] == "GPU"`.
The program ignores the legacy `device_type`, `precision`, and `cache_dir` options.
It uses `load_config` JSON instead.

A manual DLL override remains available for plugin providers.
Use `--benchmark-ep-plugin tensorrt_rtx=C:\path\onnxruntime_providers_nv_tensorrt_rtx.dll`.
Or use the environment variable `RF_EXPORTER_TRT_RTX_EP_LIB`.
`cuda` is rejected because the provider is built into onnxruntime.

## Output layout

```text
exports/
├── detectors/object_detectors/rfdetr/
│   ├── rfdetr.yaml
│   ├── rfdetr.overview.html
│   ├── rfdetr-nano_b1_fp32.onnx
│   ├── rfdetr-nano_b1_fp32.model.json
│   ├── rfdetr-nano_b1_fp32.model.html
│   ├── rfdetr-nano_source.model.json
│   ├── rfdetr-nano_source.model.html
│   ├── benchmarks/
│   │   ├── rfdetr-nano_b1_fp32/
│   │   │   ├── rfdetr-nano_b1_fp32.accuracy.cuda.<run_id>.json
│   │   │   ├── rfdetr-nano_b1_fp32.accuracy.cuda.<run_id>.html
│   │   │   ├── rfdetr-nano_b1_fp32.accuracy.cuda.<run_id>.predictions.json
│   │   │   ├── rfdetr-nano_b1_fp32.performance.cpu.<run_id>.json
│   │   │   └── rfdetr-nano_b1_fp32.performance.cuda.<run_id>.json
│   │   └── rfdetr-nano_source/
│   │       └── rfdetr-nano_source.accuracy.torch-cuda.b1.<run_id>.json
│   └── superseded/<created_run_id>/      (only after --force)
├── detectors/shared/class_ids/coco91.yaml
└── runs/<run_id>.html

build/
└── raw/rfdetr-nano_b1_fp32.onnx
```

The filename rule is `<subject>.<type>.<ep>[.b<batch>].<run_id>`.
The `.b<batch>` part appears only for a source checkpoint.
A name sort in one folder groups the reports by type, then by EP, then by time.
For example, `ls benchmarks/rfdetr-nano_b1_fp32/*.performance.cuda.*` lists every CUDA performance run of one artifact.

Every path in a JSON report is relative to the family directory.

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

## Model sidecar

Each export run writes `exports/detectors/object_detectors/rfdetr/rfdetr.yaml` after it writes the model reports.
The file follows the [skellytracker model sidecar spec](https://github.com/domisjustanumber/skellytracker/blob/philip/sidecar_implementation/specs/sidecar-spec.md).
It describes the input contract, the outputs, and the decode for every size, batch, and precision.

The run scans the family directory.
It validates each artifact against the artifact contract.
The sidecar lists only the artifacts that pass.
It also leaves out an artifact whose accuracy comparison failed, and every artifact made from it.
A partial run keeps the valid artifacts from earlier runs.
The run logs a warning for each artifact that fails, such as a legacy artifact with in-graph preprocessing.
Re-export legacy artifacts with `--force` to add them to the sidecar.

The sidecar declares this contract:

| Part | Value |
|---|---|
| Input | `input`, float32 NCHW, RGB, `imagenet_rgb` normalization |
| Resize | `stretch` to the size resolution, `linear`, no antialias |
| Outputs | `dets` as `boxes`, and `labels` as `class_logits` |
| Selection | `top_k: 300` over the query and class pairs, after `sigmoid` |
| Boxes | `cxcywh`, `normalized_01`, clamped to the image |
| Classes | `class_id_map` from `coco91.yaml`. Slot 0 and the 10 COCO ID gaps are `-1`. |
| Threshold | `confidence_threshold_default: 0.5`. The comparison is strict. |

The spec revision is still the `vNEXT` placeholder.
`rf_detr/sidecar.py` writes `schema_version: vNEXT`.
Change `SCHEMA_VERSION` when skellytracker publishes that revision.

## Reports

`skellybench` writes and renders every report.
Read the [skellybench report contract](https://github.com/domisjustanumber/skellybench/blob/main/src/skellybench/REPORT_CONTRACT.md) for the full data format.

### Benchmark reports

A benchmark report covers one run, one subject, one type, and one execution provider.

- An accuracy report has COCO metrics, the end-to-end timing of the pass, and a link to its predictions file.
- A performance report has the timing of each mode. It has no accuracy metrics.

Each benchmark report records enough to reproduce the run:

- `run`: run ID, full command, producer version, git commit, dirty flag and diff hash, and `uv.lock` hash
- `host`: hostname, OS, virtualization (WSL, container, VM), CPU, memory, and GPUs with UUIDs and drivers
- `environment`: Python and every installed package, with the source of each git or editable package
- `execution`: the execution provider, the physical device, the driver, and the loaded native libraries
- `dataset` and `protocol`: annotation hash, image list hash, and every timing and evaluation setting

The `execution.label` names the provider and the device, for example `CUDA (RTX 3070)` or `CPU (i7-14700K)`.

### Model reports

A model report covers one artifact or one source checkpoint.
It records how the model was made:

- The host, environment, and command of the run that made it
- The source checkpoint URL, MD5, and SHA-256
- The parent model and its SHA-256
- Each creation step with its tool, version, settings, and output hash

It also holds full copies of two accuracy benchmark reports from that run: the model's own and its parent's.
The copies stay readable if the benchmark files are lost.
A source checkpoint report has no parent.

The model page also shows every later benchmark of the same file:
a sortable accuracy table, a speed chart for each execution provider and device, and links to every benchmark page.

### Run summary

`exports/runs/<run_id>.html` links to every report of one run.
It also shows warnings, unavailable providers, and failed comparisons.

### Family overview

`rfdetr.overview.html` compares every variant on one page.
Select a machine, a device, a batch size, and a mode.
The page then shows the fastest variant, the most accurate variant, and the best balance.
It also shows an accuracy-against-speed chart, a device-by-variant table, and a batch scaling chart.

## Known limitations

- Accuracy requires the internal benchmark device.
  For `rfdetr==1.11.2`, the device is CUDA device 0.
  A machine without CUDA writes accuracy reports with `status: "unavailable"` and no model reports.
  It can still write performance reports for existing artifacts.
- The exporter does not write int8 artifacts.
  fp16 is the only reduced precision.
  int8 was measured at ΔAP ≈ −0.10 and was about 25% slower than fp32 on CPU.
  See [Why int8 was dropped](#why-int8-was-dropped).
- Batch 3 evaluates 4,998 of 5,000 images.
  The program drops the last incomplete batch.
  The Python and ONNX passes drop the same two images.
  Scoring uses only the evaluated image IDs.
  The `dataset` block records the count.
- The exporter supports detection only.
  Graph inspection rejects segmentation and keypoint variants with `masks` or `keypoints` outputs.
- Reports from before schema version 3 are not migrated.
  The renderers skip them.
  Back up `exports/`, delete the old reports, and re-export with `--force`.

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
uv run pytest tests/test_pipeline.py -v
```

The tests are hermetic.
They use synthetic ONNX graphs, fake models and sessions, fake probes, `tmp_path`, and `monkeypatch`.
They do not need weights, COCO data, network access, or `exports/`.

## Run in a container

A process in a container cannot see its own image digest or the host name.
Set these variables so that the reports record them:

| Variable | Meaning |
|---|---|
| `SKELLYBENCH_IMAGE` | The image reference |
| `SKELLYBENCH_IMAGE_DIGEST` | The image digest |
| `SKELLYBENCH_HOST_HOSTNAME` | The host name. The run ID uses it. |

```powershell
docker run --gpus all `
  -e SKELLYBENCH_IMAGE=ghcr.io/org/exporter:2026-10-20 `
  -e SKELLYBENCH_IMAGE_DIGEST=sha256:<digest> `
  -e SKELLYBENCH_HOST_HOSTNAME=$env:COMPUTERNAME `
  ghcr.io/org/exporter:2026-10-20 uv run python export_all.py --sizes nano --fp16
```

The reports also record the container runtime, the base OS, and the CPU and memory limits.
Without `SKELLYBENCH_HOST_HOSTNAME`, the run ID uses the container hostname and the run logs a warning.

## Module map

| Path | Role |
|---|---|
| `export_all.py` | CLI, matrix, dry run, and dispatch to `pipeline.execute` |
| `pipeline/` | Artifact staging, accuracy, benchmarks, model reports, and the sidecar |
| `pipeline/run_context.py` | Run ID, run claim, and the shared report blocks |
| `pipeline/devices.py` | Links each execution provider to its physical device |
| `pipeline/coco_dataset.py` | COCO `val2017` discovery, validation, and image ID mapping |
| `report_core/` | Atomic I/O, hashing, timestamps, and formatting |
| `skellybench` (external) | Report schema, COCO scoring, HTML pages, and the environment probes |
| `onnx_runtime/` | ORT providers, sessions, preprocessing, inference, decode, and throughput |
| `onnx_convert/` | fp16 conversion and graph repairs |
| `rf_detr/` | Identity, export, source inference, COCO decode, benchmark contract, sidecar, and report data |

`main.py` is an untouched hello-world stub.
The runtime path is the package layout above.
There is no legacy report or validation pipeline.

# Roboflow Exporter

Export RF-DETR detection models (Nano → Large) to ONNX at **fp32** and **fp16**, score every ONNX
artifact with an apples-to-apples Python-vs-ONNX COCO comparison, and publish **model reports** plus
separate **throughput benchmark reports**.

Published fp32 artifacts are byte-identical to rf-detr's raw `model.export()` output. Preprocessing
is external: `to_tensor -> bilinear resize(antialias=False) -> ImageNet normalize`. No normalization
nodes are added to the graph.

The runtime is split into library-agnostic packages:

- `report_core/` — atomic I/O, hashing, timestamps, environment capture.
- `model_reports/` — model provenance/scoring reports, generate-once gate, overview.
- `skellybench/` — benchmark schema, capabilities, scoring, throughput reports, summaries, index.
- `onnx_runtime/` — ORT sessions/providers, preprocessing, raw inference, decode, throughput.
- `onnx_convert/` — fp16 conversion and graph repairs.
- `rf_detr/` — RF-DETR identity, export, source inference, decode, report metadata.
- `pipeline/` — export/accuracy/benchmark/report orchestration.
- `export_all.py` — thin CLI over the pipeline.

The fp16 conversion is adapted from
[`../OpenMMLab-Exporter/exporter/quantize.py`](../OpenMMLab-Exporter/exporter/quantize.py), including
its topological-sort and Cast-repair steps.

## Setup

```bash
uv sync                      # installs runtime + dev dependencies
uv run pytest                # hermetic: no weights, no COCO, no network
```

Requires Python >= 3.14. `rfdetr==1.11.2` pins the model code. Accuracy follows the device used by
rf-detr's own benchmark (`CUDAExecutionProvider`, `cuda:0`); install the `benchmark` and
`benchmark-cuda` groups or a CUDA-enabled ONNX Runtime when running accuracy. Throughput benchmarking
can still measure every available provider.

Scoring and benchmark images need COCO `val2017`. Resolution order:

1. `--coco-root`
2. `RF_EXPORTER_DATA_ROOT`
3. `../_datasets/coco_data/coco_val2017` (the shared checkout next to this repo)

Expected layout under the root: `coco/images/val2017/*.jpg` and
`coco/annotations/instances_val2017.json`.

## Usage

Export the whole matrix, run the apples-to-apples accuracy pass for every artifact, and benchmark
every requested execution provider:

```powershell
uv sync --group benchmark --group benchmark-cuda

uv run --group benchmark --group benchmark-cuda python export_all.py --sizes nano,small,medium,large `
  --batch 1,2,3 --fp32 --fp16 --benchmark-providers all --benchmark-modes both
```

For an export-only run, drop the benchmark flags:

```bash
uv run python export_all.py --sizes nano,small,medium,large --batch 1,2,3 --fp32 --fp16
```

Outputs:

| Output | Notes |
|---|---|
| ONNX artifacts (`rfdetr-<size>_b<N>_<precision>.onnx`) | 24 for four sizes × three batches × two precisions |
| ONNX model reports (`<artifact>.model.report.json/.html`) | One per artifact, generated once |
| Source model reports (`exports/models/rfdetr-<size>_b<N>_source.model.report.json/.html`) | One per size × batch checkpoint |
| Benchmark reports (`<artifact>.benchmark-<run_id>.json/.html`) | One per scenario per artifact per run |
| Run summaries (`benchmark-summary-<run_id>.json/.html`) | Accuracy and throughput runs are separate |
| Model overview (`model-report-overview-<UTC>.json/.html`) | Disk rescan of model reports |
| Benchmark index (`benchmark-overview-<UTC>.json/.html`) | Disk rescan of benchmark reports and snapshots |
| Raw exports (`build/raw/<stem>.onnx`) | Byte-identical source for fp32 publication |

Accuracy runs the Python source model and the ONNX artifact on the same device, over the same
images, with the same preprocessing and evaluation settings. The device is selected from
`rfdetr.export.benchmark.main`: for `rfdetr==1.11.2` that is `cuda:0` with
`CUDAExecutionProvider`. CPU is used only when the source benchmark uses CPU; if CUDA is required
but unavailable, the model report records `accuracy.status = "unavailable"` with a reason.

Start with a smoke run:

```bash
# Export nano b1 fp32, no accuracy or benchmark work.
uv run python export_all.py --sizes nano --batch 1 --fp32 --skip-validation

# Preview the matrix without touching the disk.
uv run python export_all.py --batch 1,2,3 --fp32 --fp16 --dry-run

# Truncated accuracy check on the first 200 images (recorded in the report).
uv run python export_all.py --sizes nano --batch 1 --fp32 --limit 200
```

### Benchmarking a single provider

`--benchmark-providers` accepts a one-item list. Install the standalone CUDA plugin first with
`uv run python scripts/install_cuda_ep.py` (see
[Installing providers with uv](#installing-providers-with-uv)); then no DLL flag is needed, and
`--inexact` keeps the locally installed wheel from being pruned by uv's sync.

**CUDA only, both timing modes, during a normal export:**

```powershell
uv run --inexact python export_all.py --sizes nano --batch 1 --fp32 --fp16 `
  --benchmark-providers cuda --benchmark-modes both
```

**Add CUDA benchmark reports to artifacts that already exist** (no re-export, no accuracy rerun,
no model-report changes):

```powershell
uv run --inexact python export_all.py --benchmark-only --sizes nano --batch 1 --fp32 --fp16 `
  --skip-validation --benchmark-providers cuda --benchmark-modes both
```

For `openvino_gpu` or `tensorrt_rtx`, invoke uv with `--group benchmark`:
`uv run --group benchmark python export_all.py ...`.

If you keep the CPU `onnxruntime` wheel and load CUDA from the release DLL instead, add
`--benchmark-ep-plugin cuda=C:\plugins\onnxruntime_providers_cuda.dll` to either command and run
uv with `--group benchmark-cuda` so the CUDA 13 runtime DLLs are installed.

Swap `cuda` for `openvino_gpu`, `tensorrt_rtx` or `cpu` to target another single provider; `cpu`
needs no plugin path. `--benchmark-modes host` records only the `session.run` path (the default is
`both`). Add `--benchmark-run-id` to make a run explicit; otherwise a UTC timestamp plus a random
suffix is used. Each invocation writes new benchmark report files and never mutates a complete model
report.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--sizes` | all four | Comma-separated subset of `nano,small,medium,large` (also accepts `[nano,small]`) |
| `--batch` / `--batches` | `1` | Comma-separated **fixed** batch sizes. `b1` is the common ONNX consumer shape |
| `--fp32` / `--fp16` | `--fp16` when neither is given | Precisions to materialise |
| `--coco-root` | env, then `../_datasets/coco_data/coco_val2017` | Dataset root |
| `--exports-root` | `exports/` | Where artifacts and reports are published |
| `--build-root` | `build/` | Raw `model.export()` staging |
| `--cache-root` | `model_cache/` | Checkpoints and provider caches |
| `--limit` | none | Debug: evaluate only the first *N* images, recorded as truncated |
| `--skip-validation` | off | Export without accuracy; model reports omit accuracy and can be regenerated later |
| `--force` | off | Re-export and regenerate model reports |
| `--benchmark-providers` | none | Comma-separated `cpu,openvino_gpu,cuda,tensorrt_rtx`, or `all` |
| `--benchmark-run-id` | generated | Explicit immutable benchmark run id |
| `--benchmark-modes` | `both` | `device` (io_binding), `host` (session.run), or both |
| `--benchmark-images` | `120` | Deterministic stride-sampled subset size |
| `--benchmark-warmup-passes` | `1` | Untimed passes before measuring |
| `--benchmark-passes` | `5` | Timed passes; each cycles the subset until `--benchmark-min-pass-seconds` |
| `--benchmark-min-pass-seconds` | `1.0` | Minimum duration of a timed pass |
| `--benchmark-max-pass-seconds` | `30.0` | Hard cap for a timed pass |
| `--benchmark-cpu-threads` | `0` | ORT intra/inter-op threads (0 = default) |
| `--benchmark-ep-plugin` | none | `NAME=PATH` EP ABI plugin DLL; repeatable |
| `--benchmark-force` | off | Legacy compatibility flag; new benchmark runs are always new run ids |
| `--benchmark-only` | off | Benchmark existing artifacts; no export, accuracy, or model-report changes |
| `--render-reports` | off | Rebuild model/benchmark/summary HTML and indexes from JSON |
| `--dry-run` | off | Print the matrix and exit — no weights, no directories, no reports |

Invalid input (`--batch 0`, an unknown `--sizes` token, an invalid run id) fails through
`parser.error` with exit code 2 *before* anything is downloaded or written.

### Resuming and report lifecycle

Model reports are generated once. A run skips a model report when both JSON and HTML exist, the
schema validates, and its provenance matches the artifact/source checkpoint. A report produced with
`--skip-validation` is complete for export-only work but does not satisfy a later accuracy run
because the accuracy requirement changes. `--force` regenerates it.

Benchmark reports are immutable per `run_id`; each invocation creates a new run. Benchmark-only runs
never modify model reports. The model report embeds a full snapshot of the benchmark reports that
existed when it was created, excluding raw predictions. Deleting benchmark files does not make the
model report unreadable, and `--render-reports` rebuilds the index from those snapshots when needed.

## Benchmarking execution providers

Accuracy is an apples-to-apples Python-vs-ONNX comparison on the source library's internal
benchmark device. Throughput measurement is separate and writes throughput-only benchmark reports.
A model report embeds the benchmark snapshot from the invocation that created it.

Supported providers:

| Key | EP | Notes |
|---|---|---|
| `cpu` | `CPUExecutionProvider` | Always available |
| `openvino_gpu` | `OpenVINOExecutionProvider` | `onnxruntime-ep-openvino` plugin, Intel iGPU (`ov_device` `GPU`/`GPU.0`) |
| `cuda` | `CUDAExecutionProvider` | Standalone `onnxruntime-ep-cuda12/13` plugin, or `onnxruntime-gpu` |
| `tensorrt_rtx` | `nv_tensorrt_rtx` (plugin) / `NvTensorRTRTXExecutionProvider` (built-in) | TensorRT for RTX, EP ABI plugin, RTX 30xx+ |

### Installing providers with uv

OpenVINO and TensorRT RTX ship as wheels that bundle their runtimes and the EP plugin, so no
manual DLL download or environment variable is needed:

```powershell
uv sync --group benchmark
```

Run the benchmark commands with the same flag (`uv run --group benchmark python export_all.py ...`) so
the optional group is present in the execution environment. That installs
`onnxruntime-ep-openvino==1.6.1` (bundled OpenVINO + TBB) and
`onnxruntime-ep-nv-tensorrt-rtx-cu13==0.4.0` (bundled TensorRT-RTX runtime). If your driver
supports CUDA 12 but not CUDA 13, install the alternative wheel instead:
`uv add onnxruntime-ep-nv-tensorrt-rtx-cu12==0.4.0`.

> OpenVINO plugin 1.7.0/1.8.0 target ONNX Runtime's EP ABI v28 and fall back to CPU on ONNX Runtime
> 1.31 (which exposes v27). Pin 1.6.1 until the base runtime is upgraded; the exporter now fails
> loudly if the requested EP is missing from `session.get_providers()` instead of timing the CPU
> fallback.

CUDA also has a standalone EP ABI plugin: `onnxruntime-ep-cuda12` / `onnxruntime-ep-cuda13`,
both exposing the `onnxruntime_ep_cuda` module. It keeps the vanilla `onnxruntime` wheel and only
needs the plugin package. Those distributions are **not published to PyPI yet** (installing
`onnxruntime-ep-cuda13` returns "no matching distribution") and the release only ships DLL archives,
so `scripts/install_cuda_ep.py` builds the missing wheel from the official archive and installs it
with uv (0.3.0 is matched with ONNX Runtime 1.31.0; minimum 1.24.4):

```powershell
uv run python scripts/install_cuda_ep.py              # CUDA 13, installs onnxruntime-ep-cuda13
uv run python scripts/install_cuda_ep.py --cuda 12    # CUDA 12 driver
uv run python scripts/install_cuda_ep.py --no-install # build the wheel, print the uv command
```

The wheel bundles the provider library and exposes the same `get_library_path()` / `get_ep_name()`
API as the official packages, so the exporter auto-detects it and `--benchmark-providers cuda` needs
no DLL flag. The download and the wheel are cached under `model_cache/`, so re-running the script is
cheap.

`uv sync` removes packages that are not in the lockfile, including this locally built wheel. Either
run the benchmark commands with `--inexact` (`uv run --inexact --group benchmark ...`), or re-run the
install script after a sync.

**Manual DLL alternative.** The release archive also works as a plain DLL override. The
`cuda_ep_cuda13_0.3.0_win-x64.zip` asset (use the `cuda12` asset for CUDA 12 drivers) contains
`onnxruntime_providers_cuda.dll`; point the CLI at it:

```powershell
uv run --group benchmark python export_all.py --benchmark-only --sizes nano --batch 1 --fp32 `
  --benchmark-providers cuda --benchmark-ep-plugin cuda=C:\plugins\onnxruntime_providers_cuda.dll
```

The plugin links against the CUDA 13 runtime, which is not part of the base `onnxruntime` wheel.
Install the NVIDIA runtime wheels once from the `benchmark-cuda` group; the exporter adds their
`nvidia/*/bin` directories to the process DLL search path (`os.add_dll_directory`) before loading
any plugin, so no `PATH` edits or `ort.preload_dlls()` call is needed:

```powershell
uv sync --group benchmark-cuda
```

`benchmark-cuda` only adds the runtime DLLs; keep `--group benchmark` on the same `uv sync`/`uv run`
command when you also want the OpenVINO and TensorRT RTX plugins.

If the standalone plugin is not an option, fall back to `onnxruntime-gpu`, which bundles CUDA into
the same distribution as the runtime and therefore replaces the CPU wheel:

```powershell
uv remove onnxruntime
uv add onnxruntime-gpu==1.31.0
```

The GPU wheel still provides `CPUExecutionProvider`, so CPU benchmarks keep working. Accuracy
still follows the source library's internal benchmark device (CUDA for `rfdetr==1.11.2`). It needs a CUDA 12.x/13.x driver, and on Windows cuDNN 9 on `PATH`.

The plugins are registered at runtime with `onnxruntime.register_execution_provider_library`.
OpenVINO and TensorRT RTX resolve their library paths from their packages; the OpenVINO EP must run
through an `OrtEpDevice` selected by `ep_metadata["ov_device"] == "GPU"`, and legacy
`device_type`/`precision`/`cache_dir` options are ignored in favour of `load_config` JSON. Manual
DLLs remain supported as an override: `--benchmark-ep-plugin cuda=C:\path\cuda.dll` or the
environment variables `RF_EXPORTER_CUDA_EP_LIB` / `RF_EXPORTER_TRT_RTX_EP_LIB`.

Measurement protocol: 120 stride-sampled `val2017` images (deterministic), 1 warmup pass, 5 timed
passes, and each pass cycles the subset until it covers at least 1 s (capped at 30 s). That adapts to
both a 16 img/s CPU and a GPU without hard-coding an image count per provider. `device` mode uses
`io_binding` with preallocated buffers (GPU providers bind on the device; CPU/OpenVINO bind host
buffers); `host` mode uses `session.run` feed/fetch. Session creation and the first inference are
timed separately and excluded from throughput.

**Runs are additive by run id.** Each invocation writes
`<artifact>.benchmark-<run_id>.json/.html` plus a run summary. A model report embeds the benchmarks
from its creation run; later `--benchmark-only` runs do not modify it. The cross-machine index is a
disk rescan and includes rows from benchmark reports or embedded model-report snapshots when a
benchmark file has been deleted. Predictions are never embedded: accuracy prediction stores are
referenced by filename, sha256, and record count.

```bash
# 1. Export + CPU accuracy and CPU performance.
uv run python export_all.py --sizes nano --batch 1 --fp32 --fp16 --benchmark-providers cpu

# 2. Later: add OpenVINO iGPU numbers to the same reports (no re-export, no re-validation).
uv run --group benchmark python export_all.py --benchmark-only --sizes nano --batch 1 --fp32 --fp16 \
  --skip-validation --benchmark-providers openvino_gpu

# 3. Later still: add CUDA and TensorRT RTX records.
#    --inexact keeps the locally installed CUDA plugin wheel (see above).
uv run --inexact --group benchmark python export_all.py --benchmark-only \
  --benchmark-providers cuda,tensorrt_rtx

# Rebuild HTML/overview from JSON after a renderer change.
uv run python export_all.py --render-reports
```

A requested provider that cannot start is recorded under `benchmark.unavailable` with the reason;
the rest of the matrix still runs.

## Output layout

```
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
└── raw/rfdetr-nano_b1_fp32.onnx                     # model.export() output
```

The model overview, benchmark index, and run summaries are rebuilt by rescanning disk. They never
include only the subset touched by the current invocation.

## Input contract

Every artifact takes **float32 RGB NCHW, ImageNet-normalized** at a square resolution fixed by the
checkpoint. Preprocessing is external and identical for the Python and ONNX passes:

```text
load -> RGB -> stretch resize (bilinear, antialias=False) -> HWC->NCHW -> ImageNet normalize
```

No normalization nodes are added to the published graph. fp32 is the raw `model.export()` output;
fp16 is a precision-only conversion with float32 I/O and the same external contract.

| Size | Resolution | Weights |
|---|---|---|
| nano | 384×384 | `rf-detr-nano.pth` |
| small | 512×512 | `rf-detr-small.pth` |
| medium | 576×576 | `rf-detr-medium.pth` |
| large | 704×704 | `rf-detr-large-2026.pth` |

**Batch is always static.** The graph is traced at the batch it is exported for, and the batch size
appears in the filename and every report.

### Outputs

Two float32 tensors per artifact:

| Name | Shape | Meaning |
|---|---|---|
| `dets` | `[B, 300, 4]` | normalized `cxcywh` boxes |
| `labels` | `[B, 300, 91]` | class **logits** — apply `sigmoid`, then threshold |

`labels` has **91 slots where the index equals the COCO category id** (1–90); slot 0 is unused
because COCO category ids are sparse (80 real classes). Decode with `background_class_id=None` — the
decoder's `-1` default would silently drop category 90 (toothbrush).

## Reports

### Model reports

`<artifact>.model.report.json` / `.html` contains:

- `model`: artifact identity, precision, batch, input signature, sha256.
- `provenance`: upstream checkpoint URL + md5, tools, command, config.
- `scoring.accuracy`: exactly two passes, `python` and `onnx`, on the source benchmark device, with
  metrics and Python-vs-ONNX deltas.
- `scoring.performance`: embedded benchmark snapshots (run metadata, protocol, hardware/runner,
  software, provider/EP details, timing records). Raw predictions are never embedded.

A source checkpoint report (`exports/models/<size>_b<N>_source.model.report.json`) carries the same
provenance and accuracy data for the Python side of the comparison.

### Benchmark reports

`<artifact>.benchmark-<run_id>.json` / `.html` contains `run`, `model`, and a throughput-only
`performance` block. It links to the model report but never contains accuracy metrics. The
`scenario` is `throughput_adaptive` or `accuracy_full_dataset`; timings from different scenarios or
timing scopes are never merged.

`skellybench` writes the schema, scoring, HTML, summaries, and cross-machine index. See
[`skellybench/README.md`](skellybench/README.md) for the full data format and capability contract.

## How accuracy works

Both passes score the same images with the same static-batch chunks and the same evaluator settings
(`threshold=0.0`, `max_dets=100`, `num_select=300`, `background=None`):

- **Python pass**: host preprocessing -> `RFDETR.model.model(batch)` raw forward ->
  `rf_detr/coco_format.py` -> COCO records.
- **ONNX pass**: host preprocessing -> ONNX Runtime raw inference ->
  `onnx_runtime/convert_rf_detr_coco.py` -> COCO records.

`skellybench` scores the two record files with `faster-coco-eval`. Metrics are recomputed when the
annotation is available; precomputed metrics are accepted as provenance when it is not. A missing
annotation never produces fabricated metrics.

The accuracy device is not inferred from local defaults. `rf_detr/benchmark_contract.py` records
that `rfdetr.export.benchmark.main` uses `CUDAExecutionProvider` at `cuda:0`, so both passes use that
device. CPU is used only if the source benchmark uses CPU. If CUDA is unavailable, accuracy is
`unavailable` with a reason; it is never silently run on CPU as a comparable result.

`--limit N` truncates the run and is recorded in the evaluation block.

The two COCO decoders are intentionally independent copies. Changes to
`onnx_runtime/convert_rf_detr_coco.py` must be mirrored in `rf_detr/coco_format.py` in the same
change; see `AGENTS.md`.

## Why int8 was dropped

INT8 was implemented (static QDQ, calibrated from `val2017`), measured, and then **removed**. The
implementation was correct; the precision was not worth shipping. Static post-training quantization
picks **one scale per activation tensor** from the maximum absolute value seen during calibration:

$$\Delta = \frac{\max |x|}{127}$$

Everything hinges on that single number. It works well for convnets, where each channel's activation
distribution is narrow and stationary. RF-DETR is a transformer detector, which breaks three
assumptions at once:

1. **Heavy-tailed activations.** A handful of outliers in LayerNorm outputs and residual streams
   stretch $\max|x|$, so the *typical* value lands on a few levels and is mostly rounded to zero. The
   resolution that matters is set by the outlier, not the signal.
2. **No per-channel activations.** ONNX Runtime's static QDQ supports per-channel *weights* only;
   activations are per-tensor. Transformers need per-token / per-channel activation quantization —
   that is the entire premise of SmoothQuant-style methods and of `LLM.int8()`. It is not available
   in this exporter's quantization path, so PTQ cannot reach the accuracy QAT reaches.
3. **Scale-only parameters are lost.** LayerNorm gains are rank-1, so per-channel axis 1 is
   out of range — the converter says so, dozens of times per export:
   `Axis 1 is out-of-range for weight '...norm1.weight' with rank 1`. Those tensors fall back to
   coarse handling, and LayerNorm is exactly where normalization precision propagates everywhere.

The measured error pattern matches this diagnosis rather than a "boxes are slightly off" story:

| | baseline | int8 | Δ |
|---|---|---|---|
| AP50 | 0.7711 | 0.7268 | **−0.044** |
| AP (IoU .50:.05:.95) | 0.5953 | 0.4933 | **−0.102** |

The loss more than doubles between AP50 and AP, i.e. it concentrates at tight IoU: coordinates lose
precision and near-tied queries get re-ordered. Two knobs were tested and neither helps —
`quint8` activations are worse, and excluding `MatMul`/`Gemm`/`Softmax` *output* quantization changes
AP by exactly zero (weights and inputs stay quantized, so the damage is elsewhere: norms, residual
adds, gated MLP multiplies). On top of the accuracy loss, the int8 graph was **~25% slower** than
fp32 at inference on CPU, so the only win was file size: 102.8 MB → 27.6 MB.

Closing that gap would need a finer-grained quantization *scheme*, not a better flag:

* **Per-channel / per-token activation quantization** (SmoothQuant-style, `LLM.int8()`-style) — the
  thing that actually makes transformer int8 work. ONNX Runtime's static QDQ does not offer it, so it
  is out of reach for this exporter without a custom quantizer.
* **QAT** — fake-quantization nodes inside the training graph plus a straight-through estimator, so
  weights learn to sit on the quantization grid and observers learn ranges from the loss instead of
  from `max|x|`. This needs the training loop, the dataset and GPU time, and it changes the
  artifact's provenance: a *training* project, not an *export* one. It does not belong in this
  repository.

fp16 captures the win that is actually available here: **half the file size, ΔAP ≈ +0.002, float32
I/O preserved.** If int8 is ever revisited, the cheapest first experiment is hybrid precision — keep
`/transformer/` or the detection head in fp32 via `nodes_to_exclude` and quantize only the backbone —
but the numbers above are the bar to beat.

## Known limitations

* **Accuracy requires the internal benchmark device.** For `rfdetr==1.11.2` that is CUDA device 0.
  A CUDA-unavailable machine records `accuracy.status = "unavailable"`; rerun with the CUDA stack or
  use `--force` after installing it.
* **No int8 artifacts.** fp16 is the only reduced precision offered. INT8 was implemented, measured
  at ΔAP ≈ −0.10 *and* ~25% slower than fp32 on CPU, and removed — see
  [Why int8 was dropped](#why-int8-was-dropped).
* **Batch 3 evaluates 4,998 of 5,000 images** (drop-last). Python and ONNX drop the identical two
  images; the evaluation block records the count.
* Detection-only. Segmentation and keypoint variants (`masks`/`keypoints` outputs) are rejected by
  graph inspection rather than silently mis-described.
* Sidecars are out of scope for the new report pipeline. The legacy sidecar module remains only for
  migration and compatibility tests.
* Legacy `*.onnx.report.json` files are not read by the runtime. Run
  `python scripts/migrate_reports.py exports` to convert them; the migration marks old CPU accuracy
  as `unavailable` because it is not comparable to the CUDA apples-to-apples run, and preserves the
  old payload under `legacy`.

## Tests

```bash
uv run pytest
uv run pytest tests/test_pipeline.py tests/test_model_reports.py tests/test_skellybench.py -v
```

Most tests are hermetic: synthetic ONNX graphs, fake ORT sessions, `tmp_path`, and `monkeypatch`.
They do not need weights, COCO, network, or `exports/`. Provider-installation instructions are
exercised separately in `tests/test_install_cuda_ep.py`.

## Migration

```powershell
# Report only.
uv run python scripts/migrate_reports.py exports --check

# Convert legacy *.onnx.report.json files non-destructively.
uv run python scripts/migrate_reports.py exports

# Delete legacy files only after their new model report validates.
uv run python scripts/migrate_reports.py exports --prune-legacy
```

The migration writes `<artifact>.model.report.json/.html`, converts old benchmark records into
`benchmark_report` files where possible, preserves the old payload under `legacy`, and rebuilds the
model overview and benchmark index. It never deletes a legacy file unless the new model report
passes validation.

## Module map

| Path | Role |
|---|---|
| `export_all.py` | CLI, matrix, dry-run, dispatch to `pipeline.execute` |
| `pipeline/` | Artifact staging, accuracy, benchmarks, model reports, summaries, indexes |
| `report_core/` | Atomic I/O, hashing, timestamps, environment capture |
| `model_reports/` | Model-report schema, generate-once gate, HTML, overview |
| `skellybench/` | Benchmark schema/capabilities, scoring, throughput reports, summary, index |
| `onnx_runtime/` | ORT providers/sessions, preprocessing, raw inference, decode, throughput |
| `onnx_convert/` | fp16 conversion and graph repairs |
| `rf_detr/` | Identity, export, source inference, COCO decode, benchmark contract, report metadata |
| `rfdetr_coco_dataset.py` | `val2017` discovery/validation (shared dataset discovery only) |
| `scripts/migrate_reports.py` | Non-destructive legacy report migration |
| `scripts/install_cuda_ep.py` | Build/install the standalone CUDA EP ABI wheel |

The `rfdetr_*` modules other than `rfdetr_coco_dataset.py` are legacy implementations retained for
migration/compatibility tests; the runtime path is the package layout above. `main.py` is an
untouched hello-world stub.

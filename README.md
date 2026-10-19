# Roboflow Exporter

Export RF-DETR detection models (Nano → Large) to ONNX at **fp32** and **fp16**, score every artifact
against a PyTorch baseline on COCO `val2017`, and publish per-artifact reports plus a family YAML
sidecar.

The architecture follows [`../Ultralytics-Exporter`](../Ultralytics-Exporter): an argparse CLI over a
size × batch × precision matrix, a role-branched output layout, `.report.json`/`.report.html` per
artifact, `report-overview-<timestamp>.json`/`.html` summaries, and one `<family>.yaml` describing
the whole family. The fp16 conversion is adapted from
[`../OpenMMLab-Exporter/exporter/quantize.py`](../OpenMMLab-Exporter/exporter/quantize.py), including
its topological-sort and Cast-repair steps.

## Setup

```bash
uv sync                      # installs runtime + dev dependencies (uv's native dev group)
uv run pytest                # hermetic: no weights, no COCO, no network
```

Requires Python >= 3.14. `rfdetr==1.11.2` pins the model code; `onnxruntime` supplies the CPU
runtime used for both quantization and validation.

Validation needs COCO `val2017`. Resolution order:

1. `--coco-root`
2. `RF_EXPORTER_DATA_ROOT`
3. `../_datasets/coco_data/coco_val2017` (the shared checkout next to this repo)

Expected layout under the root: `coco/images/val2017/*.jpg` and
`coco/annotations/instances_val2017.json`.

## Usage

Export everything **and benchmark every execution provider in both timing modes** — all four
sizes, batches 1/2/3, both precisions. The OpenVINO and TensorRT RTX plugins install as ordinary
uv packages (see [Installing providers with uv](#installing-providers-with-uv)); CUDA uses the
standalone EP ABI plugin there, with `onnxruntime-gpu` as a fallback. Providers that are not
available are recorded under `benchmark.unavailable` and the rest still run:

```powershell
uv sync --group benchmark --group benchmark-cuda

uv run --group benchmark --group benchmark-cuda python export_all.py --sizes nano,small,medium,large `
  --batch 1,2,3 --fp32 --fp16 --benchmark-providers all --benchmark-modes both
```

For an export-only run, drop the two benchmark flags:

```bash
uv run python export_all.py --sizes nano,small,medium,large --batch 1,2,3 --fp32 --fp16
```

Either command produces:

| Output | Count |
|---|---|
| ONNX artifacts (`rfdetr-<size>_b<N>_<precision>.onnx`) | **24** (4 sizes × 3 batches × 2 precisions) |
| Per-artifact report files (`*.onnx.report.json` + `*.onnx.report.html`) | **48** (24 artifacts × 2) |
| Family sidecar (`rfdetr.yaml`) | **1** |
| Overview pair (`report-overview-<UTC>.json` + `.html`) | **1** pair, **48 rows** (24 PyTorch baseline + 24 ONNX) |
| Cached PyTorch baselines (`model_cache/<size>.fp32_cpu_coco_val2017_b<N>.report.json`) | **12** (4 sizes × 3 batches) |

⚠️ This is a multi-hour CPU job. Twelve baseline sweeps plus twenty-four artifact sweeps over 5,000
images each dominate the wall clock (`large` at batch 1 is roughly a second per image). Benchmarking
`all` providers adds up to 192 scenario runs (24 artifacts × 4 providers × 2 modes, each with a
warmup and five timed passes); GPU providers are quick, the CPU rows are the long pole. Start with:

```bash
# Fast smoke: one size, one batch, both precisions, no validation.
uv run python export_all.py --sizes nano --batch 1 --fp32 --fp16 --skip-validation

# Preview the matrix without touching the disk.
uv run python export_all.py --batch 1,2,3 --fp32 --fp16 --dry-run

# Quick validated check on a 200-image prefix (recorded in the report as truncated).
uv run python export_all.py --sizes nano --batch 1 --fp32 --limit 200
```

### Benchmarking a single provider

`--benchmark-providers` accepts a one-item list, so benchmarking just CUDA is the same command with
`cuda` selected. Install the standalone CUDA plugin first with
`uv run python scripts/install_cuda_ep.py` (see
[Installing providers with uv](#installing-providers-with-uv)); then no DLL flag is needed, and
`--inexact` keeps the locally installed wheel from being pruned by uv's sync.

**CUDA only, both timing modes, during a normal export:**

```powershell
uv run --inexact python export_all.py --sizes nano --batch 1 --fp32 --fp16 `
  --benchmark-providers cuda --benchmark-modes both
```

**Add CUDA to reports that already exist** (no re-export, no re-validation):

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
`both`). Add `--benchmark-force` to replace an existing CUDA record instead of skipping it. The
numbers land in `performance.benchmark.results["cuda/<mode>/<hardware_id>"]` in the artifact's
`.report.json` and in its HTML benchmark table.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--sizes` | all four | Comma-separated subset of `nano,small,medium,large` (also accepts `[nano,small]`) |
| `--batch` / `--batches` | `1` | Comma-separated **fixed** batch sizes. `b1` is the common ONNX consumer shape |
| `--fp32` / `--fp16` | `--fp16` when neither is given | Precisions to materialise |
| `--coco-root` | env, then `../_datasets/coco_data/coco_val2017` | Dataset root |
| `--exports-root` | `exports/` | Where artifacts and reports are published |
| `--build-root` | `build/` | fp32 staging (`raw/` + Tier-1 graph) |
| `--cache-root` | `model_cache/` | Weights and cached PyTorch baselines |
| `--limit` | none | Debug: evaluate only the first *N* images, recorded as truncated in the report |
| `--skip-validation` | off | Export without scoring; reports say `skipped` rather than implying a pass |
| `--force` | off | Re-materialise and re-validate from the staged fp32 graphs (baseline cache is kept) |
| `--benchmark-providers` | none | Comma-separated `cpu,openvino_gpu,cuda,tensorrt_rtx`, or `all` |
| `--benchmark-modes` | `both` | `device` (io_binding), `host` (session.run), or both |
| `--benchmark-images` | `120` | Deterministic stride-sampled subset size |
| `--benchmark-warmup-passes` | `1` | Untimed passes before measuring |
| `--benchmark-passes` | `5` | Timed passes; each cycles the subset until `--benchmark-min-pass-seconds` |
| `--benchmark-min-pass-seconds` | `1.0` | Minimum duration of a timed pass |
| `--benchmark-max-pass-seconds` | `30.0` | Hard cap for a timed pass |
| `--benchmark-cpu-threads` | `0` | ORT intra/inter-op threads (0 = default) |
| `--benchmark-ep-plugin` | none | `NAME=PATH` EP ABI plugin DLL; repeatable |
| `--benchmark-force` | off | Re-measure providers that already have a record |
| `--benchmark-only` | off | Add benchmarks to existing artifacts; no export or validation |
| `--render-reports` | off | Rebuild report HTML and the overview from existing JSON |
| `--dry-run` | off | Print the matrix and exit — no weights, no directories, no overview |

Invalid input (`--batch 0`, an unknown `--sizes` token) fails through `parser.error` with exit code 2
*before* anything is downloaded or written.

### Resuming

Each variant is skipped only when its artifact, both report files, and all provenance fields match:
exporter version, `rfdetr` version, and (for fp16) the sha256 of the staged fp32 graph it was
derived from. A `--skip-validation` report does not satisfy a later validated run.

`--force` re-materialises variants from the staged fp32 graphs; it never discards the PyTorch
baseline cache, because recomputing 12 sweeps per forced run is prohibitive. Delete `build/` to force
a genuine re-export.

## Benchmarking execution providers

Accuracy validation stays CPU-only and deterministic. Performance is measured separately and stored
in the **same** report, under `performance.benchmark`, so a report always carries both.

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

The GPU wheel still provides `CPUExecutionProvider`, so CPU validation and CPU benchmarks keep
working. It needs a CUDA 12.x/13.x driver, and on Windows cuDNN 9 on `PATH`.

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

**Runs are additive.** Each report's benchmark section is keyed by
`<provider>/<mode>/<hardware_id>`; a run measures only the keys it does not already have, then merges
and re-renders the HTML. Validation metrics are overwritten only when the run actually recomputed
them, so `--skip-validation` can never erase them and `--benchmark-only` never touches them.
Re-measuring the same key replaces it; `run_history` records the last 20 runs. If the artifact hash
changes, older records are marked `stale` and excluded from the overview's best-provider summary
rather than deleted.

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
│   ├── rfdetr.yaml                                  # family sidecar
│   ├── rfdetr-nano_b1_fp32.onnx
│   ├── rfdetr-nano_b1_fp32.onnx.report.json
│   ├── rfdetr-nano_b1_fp32.onnx.report.html
│   ├── rfdetr-nano_b1_fp16.onnx
│   └── ...
├── report-overview-20261017T180405Z.json
└── report-overview-20261017T180405Z.html

build/
├── raw/rfdetr-nano_b1_fp32.onnx                     # model.export() output
└── rfdetr-nano_b1_fp32.onnx                         # + Tier-1 normalization (staged)

model_cache/
├── rf-detr-nano.pth
└── nano.fp32_cpu_coco_val2017_b1.report.json        # cached PyTorch baseline
```

The sidecar is rebuilt by **scanning** the family directory, so a `--sizes nano` run or a fully
resumed run never shrinks `rfdetr.yaml` to the subset it happened to touch. The overview is likewise
a full rescan: it always reports every report file on disk.

## Input contract

Every artifact takes **float32 RGB NCHW in `[0, 255]`** at a square resolution fixed by the
checkpoint, with **ImageNet normalization inside the graph** (one `Mul` + one `Add`, with
`scale = 1/(255·σ)` and `bias = −μ/σ`). The contract is stamped into ONNX metadata as
`rfdetr_input_contract`; a graph without it is rejected rather than guessed at.

The host still does: load → RGB → stretch resize (bilinear, `antialias=False`) → HWC→NCHW → ×255.
Nothing else.

| Size | Resolution | Weights |
|---|---|---|
| nano | 384×384 | `rf-detr-nano.pth` |
| small | 512×512 | `rf-detr-small.pth` |
| medium | 576×576 | `rf-detr-medium.pth` |
| large | 704×704 | `rf-detr-large-2026.pth` |

**Batch is always static.** There is no dynamic-batch mode: the graph is traced at the batch it is
exported for, and the batch size appears in the filename, the report and the sidecar.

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

`*.report.json` mirrors the Ultralytics schema:

```jsonc
{
  "artifact":    { "model_id", "precision", "batch_size", "onnx_path", "filesize_human",
                   "input_contract", "exporter_version", "rfdetr_version", "source_fp32_sha256" },
  "performance": { "dataset", "pytorch", "converted", "comparison", "benchmark" },
  "environment": { "python", "platform", "packages": { } }
}
```

All twelve COCO statistics are recorded with unambiguous names — `ap`, `ap50`, `ap75`, `ap_small`,
`ap_medium`, `ap_large`, `ar1`, `ar10`, `ar100`, `ar_small`, `ar_medium`, `ar_large`. There is no
overall-AR slot, so `ar100` is the number to quote.

`fps` is **images** per second (`1000 · images / total_ms`), not batches per second.

## How validation works

Both sides score the same images in the same static-batch chunks:

* **PyTorch baseline** — `RFDETR.predict()` on CPU, batched, `threshold=0.001`, scored by
  `rfdetr.evaluation.coco_eval.CocoEvaluator`.
* **ONNX artifact** — ONNX Runtime + `rfdetr.export._runtime.decode.decode_detections`, boxes decoded
  against each image's **original** `(w, h)`, fed to the same `CocoEvaluator`.

**fp32 is the control, not just another artifact.** The two paths use different decode
implementations, so an AP gap can come from the decode rather than from quantization. The fp32
artifact is validated first and its delta must stay small (warn above 0.01 AP, hard-fail above 0.05)
before any fp16 delta is trusted. Measured on `nano` b1: **ΔAP ≈ −3 × 10⁻⁶** — the torch and
numpy decode paths agree, so fp16 deltas are attributable to precision.

`RFDETR` auto-selects CUDA when available and `rfdetr` enables TF32 matmuls at import, so every model
in this pipeline is constructed with `device="cpu"` and asserted to be there — otherwise the "CPU
fp32" baseline would silently be something else.

`--limit N` truncates the sweep and is part of the baseline cache key and of every report, so a short
run can never be mistaken for a full one.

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

* **No int8 artifacts.** fp16 is the only reduced precision offered: fp32 and fp16 are the whole
  matrix. INT8 was implemented, measured at ΔAP ≈ −0.10 *and* ~25% slower than fp32 on CPU, and
  removed — see [Why int8 was dropped](#why-int8-was-dropped). Anything expecting an `int8` filename
  will not find one.
* **Batch 3 evaluates 4,998 of 5,000 images** (drop-last). Baseline and artifact drop the identical
  two images, so the comparison stays valid; the report records `images_dropped`.
* PyTorch timings are end-to-end and include image I/O; only the ONNX path is split into
  preprocess/inference/postprocess. They are not directly comparable.
* `rfdetr.export._runtime.decode` is a **private** import that upstream marks "not to be imported".
  It is the only way to decode without PyTorch, so it is contained: single import site,
  `rfdetr==1.11.2` pinned, and a guard test fails loudly if the symbol disappears.
* COCO-pretrained class layout only (sparse category ids 1–90, slot 0 unused).
* Detection-only. Segmentation and keypoint variants (`masks`/`keypoints` outputs) are rejected by
  graph inspection rather than silently mis-described.

## Tests

```bash
uv run pytest                                              # 228 hermetic tests
uv run pytest tests/test_rfdetr_onnx_preprocess.py -v
```

Everything is hermetic — synthetic ONNX graphs + `tmp_path` + `monkeypatch`, no weights, no COCO, no
network, no `exports/` — except the pinned-import guard tests, which only import `rfdetr` symbols.

`scripts/phase0_gate.py` is a dependency smoke test proving `convert_float_to_float16` works on the
pinned `onnxconverter-common`/`onnxruntime` pair without needing weights, including the two graph
shapes that the converter itself gets wrong:

```bash
$env:PYTHONPATH='.'; uv run python scripts/phase0_gate.py
```

## Module map

| File | Role |
|---|---|
| `export_all.py` | CLI, matrix, staging, orchestration, overview |
| `rfdetr_sidecar.py` | Identity registry, artifact naming/discovery, graph inspection, `rfdetr.yaml` |
| `rfdetr_precision.py` | fp16 conversion and its graph repairs |
| `rfdetr_validation.py` | Weights fingerprint, baseline cache, PyTorch and ONNX validation sweeps |
| `rfdetr_coco_dataset.py` | `val2017` discovery/validation, instance parsing |
| `rfdetr_report.py` | Report payloads, additive merge, atomic JSON/HTML writers, overview, environment capture |
| `rfdetr_benchmark.py` | EP registry/plugins, adaptive throughput protocol, io_binding and host modes |
| `rfdetr_onnx_preprocess.py` | Tier-1 in-graph normalization and contract detection |

`main.py` is an untouched hello-world stub.

# RF-DETR in-graph preprocessing (Tier 1)

> **Superseded (2026-10-17).** This implemented as designed in `rfdetr_onnx_preprocess.py`, with two
> deliberate deviations:
>
> * The **uint8 input variant** listed below as "optional via flag" is **not built**. Every artifact
>   accepts float32 RGB NCHW in `[0, 255]`; int8 is produced later by static QDQ quantization and
>   still keeps float32 I/O, so a uint8 Cast branch would be permanently untested surface.
> * The **mtime-based cache and `ensure_rfdetr_preprocess_onnx` are gone.** Preprocessing now writes
>   to an explicit destination via `apply_in_graph_preprocess(src, out, ...)`, and the batch
>   dimension is never symbolized — artifacts are static-batch by design.
>
> See `README.md` for the current pipeline.

**Overview:** Prepend an ONNX preprocessing subgraph to existing RF-DETR detector models so Tier 1 accepts fixed-size NCHW RGB input (uint8 or float [0,255]) and performs ImageNet normalization inside the graph—matching YOLOX’s pattern while keeping stretch resize and BGR→RGB on the CPU.

## Todos

- [ ] Add `_rfdetr_onnx_preprocess.py`: prepend norm subgraph, cache paths, `infer_rfdetr_input_contract`
- [ ] Wire `rfdetr_in_graph_preprocess` config, `ensure_rfdetr_preprocess_onnx` in `create()`, TRT cache suffix bump
- [ ] Add slim resize+RGB+NCHW paths in `rtm_preprocessing`; branch `_detect_rfdetr_batched` by input contract
- [ ] Add `test_rfdetr_onnx_preprocess.py`, extend preprocess tests, update CLAUDE.md/Skellycam docs, bench script

---

## Goal

Move **as much preprocessing as is practical** into the RF-DETR ONNX graph for the first release, per your choice of **Tier 1 (fixed spatial)**:

| Step | Tier 1 (in-graph) | Stays on CPU (host) |
|------|-------------------|---------------------|
| Stretch resize to model `(H, W)` | No | Yes ([`_rfdetr_resize_norm_hwc`](skellytracker/utilities/gpu_utils/rtm_preprocessing.py)) |
| BGR → RGB | No | Yes |
| uint8 → float32 | **Yes** (optional path) | — |
| Scale `/255` + ImageNet mean/std | **Yes** | — |
| HWC → NCHW | No (input is already NCHW) | Yes (`transpose` / `preprocess_into`) |
| Postprocess (`orig_size`, person filter) | No | Yes ([`rfdetr_postprocess_*`](skellytracker/trackers/rtmpose_tracker/rfdetr_local_onnx.py)) |

Target host path after Tier 1:

```mermaid
flowchart LR
  subgraph host [CPU host]
    A[BGR uint8 HWC] --> B[resize BGR]
    B --> C[cvtColor RGB]
    C --> D[transpose to NCHW]
  end
  subgraph onnx [ONNX graph]
    D --> E[Cast optional]
    E --> F["Div(255) Sub Mul norm"]
    F --> G[RF-DETR backbone]
    G --> H[dets labels]
  end
  H --> I[Python postprocess]
```

**Out of scope for Tier 1:** dynamic `(N,3,H,W)` resize inside ONNX (Tier 2), OpenCV→ORT zero-copy, moving postprocess into ONNX.

---

## Current contract (baseline)

- Export traces `model(pre_normalized_input)` — graph starts at normalized float32 ([`rtm_preprocessing.py`](skellytracker/utilities/gpu_utils/rtm_preprocessing.py) L369–371).
- Session feeds `(N,3,Hm,Wm)` float32 after full CPU preprocess ([`_detect_rfdetr_batched`](skellytracker/trackers/rtmpose_tracker/rtmpose_session.py)).
- Dynamic batch: [`ensure_dynamic_batch_onnx`](skellytracker/utilities/gpu_utils/ort_session_utils.py) (batch dim only; no Reshape surgery for RF-DETR).
- YOLOX precedent: uint8 letterbox on host, norm inside ONNX ([`yolox_letterbox_preprocess`](skellytracker/utilities/gpu_utils/rtm_preprocessing.py) L215–222).

---

## Tier 1 input contracts (support two host feeds)

Define `RFDetrInputContract` in [`rfdetr_local_onnx.py`](skellytracker/trackers/rtmpose_tracker/rfdetr_local_onnx.py) (mirror `RFDetrOutputContract`):

| Contract | ONNX input dtype/shape | Host supplies |
|----------|------------------------|---------------|
| `pre_normalized` | float32 `(N,3,Hm,Wm)` — **legacy** | Current fused norm (no graph prepend) |
| `float_rgb_nchw_0_255` | float32 `(N,3,Hm,Wm)` | Resize + RGB + NCHW, pixels in `[0,255]` |
| `uint8_rgb_nchw` | uint8 `(N,3,Hm,Wm)` | Same geometry, uint8 |

Prepend subgraph for the latter two (same math, `Cast` only for uint8):

```text
x_f32 = Cast(x) if uint8 else x
x_01  = x_f32 / 255
y     = (x_01 - mean) / std   # implemented as Mul + Add with fused constants (same as _RFDETR_SCALE/_BIAS)
y     -> original graph input tensor name
```

Use **per-channel** `mean`/`std` constants `(1,3,1,1)` in NCHW form matching existing CPU constants in [`rtm_preprocessing.py`](skellytracker/utilities/gpu_utils/rtm_preprocessing.py) L310–313.

---

## Implementation

### 1. ONNX prepend module: [`_rfdetr_onnx_preprocess.py`](skellytracker/trackers/rtmpose_tracker/_rfdetr_onnx_preprocess.py)

New file (pattern similar to [`_yolox_dynamic_batch.py`](skellytracker/trackers/rtmpose_tracker/_yolox_dynamic_batch.py)):

**`ensure_rfdetr_preprocess_onnx(src_path, *, contract, target_hw) -> Path`**

- Cached sibling: `rfdetr-medium.preprocess_fp32.onnx` / `.preprocess_uint8.onnx` (mtime vs source).
- Load ONNX with `onnx.load`, read existing input `name`, `Hm`, `Wm`, element type.
- **Do not** change output names (`dets`, `labels`) or postprocess contract.
- Prepend nodes wired to the **original first consumer** (inspect `graph.node[0].input` or value_info; RF-DETR reports first node is `Shape` for pos-embed — feed normalized tensor into the same edge the old `input` used).
- Preserve or re-apply dynamic batch on the **new** outer input via existing `_symbolize_batch_dim` from [`ort_session_utils.py`](skellytracker/utilities/gpu_utils/ort_session_utils.py).
- Run `onnx.checker.check_model` after surgery.

**`infer_rfdetr_input_contract(session) -> RFDetrInputContract`**

- Detect from input elem_type + optional metadata prop `rfdetr_input_contract` embedded at rewrite time (string attribute on model doc or custom metadata key for unambiguous tests).

**`probe_preprocess_onnx(path) -> bool`**

- Quick check for prepended norm nodes (e.g. known initializer names `rfdetr_prep_mean` / `rfdetr_prep_inv_std`).

### 2. Resolution wiring

In [`wholebody_model_resolve.py`](skellytracker/trackers/rtmpose_tracker/wholebody_model_resolve.py) or [`rtmpose_session.py`](skellytracker/trackers/rtmpose_tracker/rtmpose_session.py) `create()`:

- Add config ([`rtmpose_session_config.py`](skellytracker/trackers/rtmpose_tracker/rtmpose_session_config.py)):

```python
rfdetr_in_graph_preprocess: Literal["off", "auto", "on"] = "auto"
# auto: prepend Tier-1 subgraph when loading local ONNX (cache .preprocess_*.onnx)
```

- When `auto`/`on`: `det_onnx_raw = ensure_rfdetr_preprocess_onnx(det_onnx_raw, contract="float_rgb_nchw_0_255", target_hw=det_input_size)` (default contract; uint8 variant optional via flag).
- Log once: `RF-DETR using in-graph preprocess (contract=float_rgb_nchw_0_255)`.

**TRT / engine cache:** bump cache subdir or suffix (e.g. `dynbatch_v2` → `dynbatch_v2_prep`) in [`ort_session_utils.py`](skellytracker/utilities/gpu_utils/ort_session_utils.py) when preprocess ONNX is used, so old engines are not reused with wrong input layout.

### 3. Slim CPU preprocess path

In [`rtm_preprocessing.py`](skellytracker/utilities/gpu_utils/rtm_preprocessing.py):

- Add `_rfdetr_resize_rgb_nchw_0_255(img, model_input_size) -> NDArray` — resize BGR, cvtColor, `astype(float32)` **without** `/255` or mean/std.
- Add `_rfdetr_resize_rgb_nchw_uint8(...)` if uint8 contract is enabled.
- `rfdetr_preprocess_into` / `rfdetr_preprocess_batch` accept `input_contract: RFDetrInputContract | None`; when contract is in-graph, skip norm (and skip float norm for uint8 path).

Thread contract from `RTMPoseSession._rfdetr_input_contract` set at `create()` from `infer_rfdetr_input_contract(det_session)`.

### 4. Session / IO binding

[`GpuIoBindingRunner`](skellytracker/utilities/gpu_utils/ort_io_binding.py) buffers remain float32 for Tier 1 default contract; uint8 path would use a separate buffer type if enabled later.

No change required to streaming/postprocess semantics — `orig_size` still comes from host image shape before resize.

### 5. Optional: upstream re-export script (documentation + future)

Add [`scripts/export_rfdetr_onnx_with_preprocess.md`](scripts/export_rfdetr_onnx_with_preprocess.md) (or section in [`Skellycam ONNX_MODEL_SOURCES.md`](Skellycam%20ONNX_MODEL_SOURCES.md)) describing how to re-export from RF-DETR PyTorch with `Resize → ToTensor → Normalize` in the trace so surgery is unnecessary. **Not required for Tier 1 ship** if prepend surgery passes parity tests.

### 6. Tests

| Test | File | Assert |
|------|------|--------|
| Prepend parity | `test_rfdetr_onnx_preprocess.py` | For each catalog size key (384/512/576/704), random RGB NCHW float `[0,255]`: `session_legacy(pre_norm)` vs `session_new(in_graph)` on **same** weights — `dets`/`labels` allclose |
| Contract inference | same | `infer_rfdetr_input_contract` matches |
| CPU preprocess parity | extend [`test_rfdetr_preprocess.py`](skellytracker/tests/test_rfdetr_preprocess.py) | Slim host path + full old path produce same tensor into legacy model |
| Integration | [`test_rfdetr_batched.py`](skellytracker/tests/test_rfdetr_batched.py) | Mock or minimal ONNX with prepended subgraph; `_detect_rfdetr_batched` still returns valid shapes |
| Regression | `test_ort_session_utils` | Unchanged for non–RF-DETR models |

Use minimal identity-backbone ONNX for fast CI where full RF-DETR weights are absent; add optional `@pytest.mark.gpu` test against real `models/rf-detr/medium/rfdetr-medium.onnx` when present.

### 7. Bench / verification

Extend or add `scripts/bench_rfdetr_preprocess.py`:

- Compare **host preprocess ms** before/after Tier 1 (norm removed from CPU).
- Compare end-to-end `predict_batch` person_detection stage ms with TRT/CUDA when models available.

Update [`CLAUDE.md`](CLAUDE.md) and [`Skellycam ONNX_MODEL_SOURCES.md`](Skellycam%20ONNX_MODEL_SOURCES.md): new input contracts, cache filenames, TRT cache invalidation note.

---

## Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Numeric drift vs CPU fused norm | Fused constants copied from `_RFDETR_*`; parity tests with tight atol |
| TRT uses stale engine | New engine cache path when preprocess ONNX active |
| Bilinear resize still on CPU vs upstream bicubic | Unchanged from today; document; Tier 2 re-export can switch |
| Graph surgery breaks pos-embed `Shape` | Wire prep output to exact tensor name the backbone consumed |
| `pre_normalized` legacy ONNX | `rfdetr_in_graph_preprocess="off"` uses raw file; `auto` detects metadata |

---

## Future Tier 2 (not in this plan)

Dynamic `(N,3,H,W)` uint8 BGR in-graph: `Resize` + channel reorder + norm; TRT min/opt/max profiles per camera resolution. Plan separately after Tier 1 parity and TRT validation.

---

## Implementation order

1. `_rfdetr_onnx_preprocess.py` — prepend + cache + checker + contract metadata  
2. Config + resolve in `RTMPoseSession.create()` + engine cache bump  
3. Slim `rtm_preprocessing` + `_detect_rfdetr_batched` contract branch  
4. Tests + docs + bench script  

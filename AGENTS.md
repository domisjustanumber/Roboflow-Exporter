# Repository Instructions

All documentation must use ASD-STE100 Simplified Technical English.
This rule applies to `README.md`, `AGENTS.md`, skills, contracts, and module docstrings.
Use short sentences. Use active voice. Use one instruction per sentence.

## 1. Purpose

This repository exports RF-DETR detection models to ONNX in fp32 and fp16.
It writes benchmark reports, model reports, run summaries, a family overview, and one model sidecar for the family.
The main entry point is `export_all.py`.
`main.py` is a stub. Do not use `main.py`.

## 2. Skills

Load the skill that matches the task.
If your agent does not support skills, read the skill file.

| Skill | Use it to |
|---|---|
| `.claude/skills/run-exports/SKILL.md` | Run exports, accuracy checks, benchmarks, or report rebuilds. Set up the dataset. Migrate legacy reports. |
| `.claude/skills/change-module/SKILL.md` | Change code, tests, or dependency pins. It has the layout, the workflow, and the contract list. |

## 3. Install and Test

Run `uv sync`.
Run `uv run pytest`.
All tests must pass.
Use `uv run` for project commands.
Do not depend on an activated virtual environment.

Do not add tests that need network access, model weights, or COCO data.
Use fake objects, temporary paths, and monkeypatch.

## 4. Dependency Rules

- `skellybench` must use plain data.
- Do not vendor `skellybench`. It is an external dependency.
- `onnx_runtime` must not import `rf_detr` or `skellybench`.
- `rf_detr` must not import `onnx_runtime`.
- `onnx_convert` must not import RF-DETR or report code.
- `export_all.py` must stay a thin CLI.
- `pipeline` may connect all packages.
- Only `skellybench` may import `faster_coco_eval`. The exporter parses annotations with `json`.
- Only `skellybench.probes` may detect hardware, library versions, or containers.
  The probe files use the standard library only and do not import each other.
- `pipeline/devices.py` maps an execution provider to a probed device. It does not detect hardware.

## 5. Contracts

Before you change a package, read the `*_CONTRACT.md` and `DECODE_RULES.md` files in that package.
Do not skip a contract because a change looks small.

`onnx_runtime/convert_rf_detr_coco.py` and `rf_detr/coco_format.py` are independent copies of the same decoder.
If you change one file, apply the same change to the other file in the same change.
Read `rf_detr/DECODE_RULES.md` before you change either file.

## 6. Project Rules

- Write only the spec sidecar `rfdetr.yaml` and its `coco91.yaml` fragment.
- Do not overwrite a JSON report. JSON reports are written once.
- Do not add a report that only exists as JSON in the `exports/` root. Run summaries and the family overview are HTML only.
- Do not add per-artifact sidecars.
- Do not restore the old `rfdetr_*` modules.
- Do not add int8 export. The project rejected int8.
- Do not add an import that breaks section 4.
- Do not commit `exports/`, `build/`, `logs/`, or `model_cache/`.
- Commit source changes and test changes in one logical change.

## 7. Tool Calls

Before a tool call that needs user permission, write a one-line summary of the call.
The summary must tell what the call does and what it changes.
Write the summary in the message text, not only in the tool description.

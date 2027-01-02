# Decision log

This log records the technical decisions of Roboflow-Exporter, with their reasons and evidence. Read this
file and [open-work.md](open-work.md) before you change the export code, the sidecar writer, the parity code, the CI or the agent instructions. The
[Rules](#rules) tell you which entries to read
([ADR-0001](entries/0001-decision-log-agents-md-and-private-data.md)).

Each entry gives the decision, its reason, the evidence (when there is evidence), the alternatives
rejected and a "Not repeated" section for pitfalls already found. When a decision changes, add a new
entry that supersedes the old entry in full. The body of a decided entry changes only by the edits
that the skill [`change-decision-log`](../.agents/skills/change-decision-log/SKILL.md) allows. To write an entry,
load that skill and use [template.md](template.md).

## Index

### Active

These entries are `accepted`.

| # | Decision | Status |
|---|----------|--------|
| [0001](entries/0001-decision-log-agents-md-and-private-data.md) | Decision log and its rules; `AGENTS.md` files hold the instructions; `plans/` is local; no private data | accepted |
| [ZJD9](entries/ZJD9-scope-and-rulings-of-the-rebuild.md) | Scope: RF-DETR nano to large, the pipeline, and the rulings of the user against the guide | accepted |
| [VCR5](entries/VCR5-kit-commit-answers-and-skipped-units.md) | Kit commit, answers to the kit questions and skipped units | accepted |
| [VD4R](entries/VD4R-skellytracker-branch-and-the-declared-format-versions.md) | skellytracker from `dom/sidecars-pipelines-jpegs`; environments and folders; declared format versions; pre-release versions | accepted |
| [2MDY](entries/2MDY-upload-of-the-pre-release-sidecar.md) | The pre-release sidecar and pipeline are on Hugging Face, as an exception to the publish ban | accepted |
| [957B](entries/957B-export-tool-opset-fp16-and-licence.md) | Export tool, opset 20, `GridSample` in float32 in fp16, batch 3 files, licence block | accepted |
| [E6AD](entries/E6AD-graph-changes-of-rf-detr.md) | Two bit-identical graph changes let the batch 3 file convert to each batch | accepted |

### Proposed

These entries wait for a decision of the user. Section is the section or area of the change, or
`none`.

| # | Decision | Section | Status |
|---|----------|---------|--------|
| [36CN](entries/36CN-sidecar-format-alpha-2.md) | Sidecar format `2.0.0-alpha.2`, pipeline format `2.0.0-alpha.3`, and skellytracker from `dom/more-models` | none | proposed |

The entries that are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX`, `evidence; replaced by XXXX` or `done` are in [historical.md](historical.md).
The entries that are `evidence` are in [evidence.md](evidence.md).

## Open work

The open work is in [open-work.md](open-work.md).

## Rules

<!-- kit:reading-rules -->
- Read the Active entries that apply to your task. Then you do not repeat a settled question. Before
  you make a measurement, scan the rows of `evidence.md` of each log, and read the entries that
  apply. Then you do not repeat a completed measurement. `evidence.md` and its entries are not in
  the read path. Read a Proposed entry only for work in its section, or when a skill
  tells you to. Read an entry of [historical.md](historical.md) only to find the reason for a
  decision.
- A decision that a document or code refers to must be in an entry. "This log" in an older entry or
  in the Rules means all logs.
- Delete an open-work item when the work is done. Put a dated fact in `open-work.md` or in an
  entry, not in `AGENTS.md`.
- Before you add or change an entry, a status or a row of a table, load the skill
  [`change-decision-log`](../.agents/skills/change-decision-log/SKILL.md). It gives the rules for
  each change to a log.
<!-- /kit -->

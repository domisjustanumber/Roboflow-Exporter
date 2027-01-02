# VD4R — The skellytracker branch, the environments and the declared format versions

**Status:** superseded by [36CN](36CN-sidecar-format-alpha-2.md), 2027-01-01 (branch dom/parity-original). Was: accepted, 2026-12-23 (user).

This entry supersedes [ADR-ECW1](ECW1-skellytracker-dependency-and-folders.md) in full. It also replaces
item 7 of [ADR-ZJD9](ZJD9-scope-and-rulings-of-the-rebuild.md). Items 1, 5 and 6 are new or changed. The
other items are the kept rules of ECW1.

## Decision

1. **skellytracker (changed).** The exporter environment takes skellytracker from GitHub at one full
   commit SHA of the branch `dom/sidecars-pipelines-jpegs`, as the guide says. `pyproject.toml` holds
   the commit.
2. `rfdetr` and torch are in a second environment, `export_env/`, with its own `uv.lock`.
3. The package is `roboflow_exporter/`. Its adapter is `families/rfdetr/`. The shared parts are
   `export/`, `sidecar/` and `parity/`. The export root is `exports/`.
4. The payload drafts are in `plans/payload/`. Git does not track them.
5. **Declared format versions (new).** `[tool.skellyspecs]` of `pyproject.toml` holds the skellyspecs
   commit and the versions of the sidecar format and the pipeline format that the writers write.
   `tests/test_skellyspecs.py` is an unchanged copy of the launcher of skellyspecs, and it checks the
   declaration. The table has no conformance suite, because the exporter has no host code.
6. **Versions (new).** The sidecar has `schema_version` `2.0.0-alpha.1`. Until that format is
   released, the package version and the pipeline version are pre-releases.

## Reason

- Item 1: the sidecar format `2.0.0-alpha.1` needs a loader that takes it. The branch now also has the
  decode of `selection: top_k`.
- Item 2: `rfdetr` needs `supervision`, which can install a second OpenCV distribution. The exporter
  environment must have only one.
- Item 5: the implementer guide of skellyspecs (ADR-GWF3) and its rules for file format versions
  (ADR-YA05).
- Item 6: the launcher refuses a final version that writes a pre-release format.

## Consequences

- The files on Hugging Face stay at sidecar version 0.2.0 and pipeline version 0.2.1. The `README.md`
  names that pipeline version until the user approves a new upload.

# ECW1 — The skellytracker dependency, the environments and the folder names

**Status:** superseded by [VD4R](VD4R-skellytracker-branch-and-the-declared-format-versions.md), 2026-12-23 (branch main). Was: accepted, 2026-12-21 (follows the exporter guide and ADR-ZJD9).

## Decision

1. The exporter environment takes skellytracker from GitHub at one full commit SHA of the branch
   `dom/sidecars-pipelines` ([ADR-ZJD9](ZJD9-scope-and-rulings-of-the-rebuild.md) item 7).
   `pyproject.toml` holds the commit. The commit of the spec text is `1e971bf9a5eb1920d55557f20016cc67285690be`
   of `skellyspecs`.
2. `rfdetr` and torch are in a second environment, `export_env/`, with its own `uv.lock`.
3. The package is `roboflow_exporter/`. Its adapter is `families/rfdetr/`. The shared parts are
   `export/`, `sidecar/` and `parity/`. The export root is `exports/`.
4. The payload drafts are in `plans/payload/`. Git does not track them.

## Reason

- Item 2: `rfdetr` needs `supervision`, which can install a second OpenCV distribution. The exporter
  environment must have only one.

# 36CN — The sidecar format 2.0.0-alpha.2, and the skellytracker that reads it

**Status:** accepted, 2027-01-01 (user). Was: proposed, 2027-01-01 (request of the skellytracker session). It stays `accepted`,
because no absorb document states items 1, 2, 4, 5 and 6.

## Decision

This entry supersedes [ADR-VD4R](VD4R-skellytracker-branch-and-the-declared-format-versions.md) in full, and with it item 7 of
[ADR-ZJD9](ZJD9-scope-and-rulings-of-the-rebuild.md). Items 1 and 2 are changed. The other items are the kept rules of VD4R.

1. **skellytracker (changed item 1).** The exporter environment takes skellytracker from GitHub at one full commit SHA of the
   branch `dom/more-models`. `pyproject.toml` holds the commit.
2. **Versions (changed item 6).** The sidecar has `schema_version` `2.0.0-alpha.2`, and the pipeline has `2.0.0-alpha.3`. The
   sidecar version is 0.2.1-alpha.2, and the pipeline version is 0.2.2-alpha.2. Until these formats are released, the package
   version and the pipeline version are pre-releases.
3. `rfdetr` and torch are in a second environment, `export_env/`, with its own `uv.lock`.
4. The package is `roboflow_exporter/`. Its adapter is `families/rfdetr/`. The shared parts are `export/`, `sidecar/` and
   `parity/`. The export root is `exports/`.
5. The payload drafts are in `plans/payload/`. Git does not track them.
6. `[tool.skellyspecs]` of `pyproject.toml` holds the skellyspecs commit and the versions of the sidecar format and the pipeline
   format that the writers write. `tests/test_skellyspecs.py` is an unchanged copy of the launcher of skellyspecs, and it checks
   the declaration. The table has no conformance suite, because the exporter has no host code.

## Reason

- The model review of skellyspecs wants the current format.
- A host reads only the formats that it implements. The branch `dom/sidecars-pipelines-jpegs` refuses `2.0.0-alpha.2`.
  `dom/more-models` reads only `2.0.0-alpha.2` and the pipeline format `2.0.0-alpha.3`.
- Items 3 to 6: the reasons of [ADR-VD4R](VD4R-skellytracker-branch-and-the-declared-format-versions.md) stay.

## Evidence

- Rows 57 to 110 of the changelog of the sidecar spec at skellyspecs `667fd9316195bd0f0397a23bcb8ba14d84b73b89` change no field
  that the RF-DETR sidecar has. The writer changed only `schema_version` and `source.version`.
- The pipeline file changed in `schema_version`, `source.version` and the two hashes of its sidecars.
- The two files load in skellytracker `db6483ca9ebd72d813825f3182eaae4074007410`. The results of the models did not change
  ([ADR-C1BQ](C1BQ-gpu-minimum-and-overflow-test.md)). No ONNX file changed.

**Words of the user**, 2027-01-01, in a session of skellytracker. Question: "Can the Roboflow exporter switch to the SkellyTracker
version on `dom/more-models`, and push its last commits to the same `dom/parity-original` branch?" Answer: "Q181 yes". The rest of
the answer is for another question.

## Consequences

- The pinned skellytracker cannot load the files that are on Hugging Face now. The `README.md` says this. The next upload
  corrects it, and it needs the word of the user.
- The scripts of older entries import modules that the new skellytracker moved. Run them at the commit of their entry.

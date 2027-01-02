# 36CN — The sidecar format 2.0.0-alpha.2, and the skellytracker that reads it

**Status:** proposed, 2027-01-01 (request of the skellytracker session).

## Decision

When the user accepts this entry, it supersedes
[ADR-VD4R](VD4R-skellytracker-branch-and-the-declared-format-versions.md). Items 2 to 5 of that entry stay.

1. **skellytracker (changed item 1).** The exporter environment takes skellytracker from GitHub at one full commit SHA of the
   branch `dom/more-models`. `pyproject.toml` holds the commit.
2. **Versions (changed item 6).** The sidecar has `schema_version` `2.0.0-alpha.2`, and the pipeline has `2.0.0-alpha.3`. The
   sidecar version is 0.2.1-alpha.2, and the pipeline version is 0.2.2-alpha.2.

## Reason

- The model review of skellyspecs wants the current format.
- A host reads only the formats that it implements. The branch `dom/sidecars-pipelines-jpegs` refuses `2.0.0-alpha.2`.
  `dom/more-models` reads only `2.0.0-alpha.2` and the pipeline format `2.0.0-alpha.3`.

## Evidence

- Rows 57 to 110 of the changelog of the sidecar spec at skellyspecs `667fd9316195bd0f0397a23bcb8ba14d84b73b89` change no field
  that the RF-DETR sidecar has. The writer changed only `schema_version` and `source.version`.
- The pipeline file changed in `schema_version`, `source.version` and the two hashes of its sidecars.
- The two files load in skellytracker `db6483ca9ebd72d813825f3182eaae4074007410`. The results of the models did not change
  ([ADR-C1BQ](C1BQ-gpu-minimum-and-overflow-test.md)). No ONNX file changed.

## Consequences

- The pinned skellytracker cannot load the files that are on Hugging Face now. The `README.md` says this. The next upload
  corrects it, and it needs the word of the user.
- The scripts of older entries import modules that the new skellytracker moved. Run them at the commit of their entry.

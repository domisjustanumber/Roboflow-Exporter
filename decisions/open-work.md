# Open work

This file holds the open work of the [decision log](README.md). Read the items that apply to your
task. Delete an item when its work is done. The PR that closes an item records the result.

- Test the convert step on a model that a person trained in a local run of `rfdetr`. The tests use only models that
  we made, and one model of the Roboflow platform
  ([ADR-VK8H](entries/VK8H-one-convert-step-for-published-and-user-models.md)).
- Test the plugin on a Mac, and add it to `systems`
  ([ADR-R2M5](entries/R2M5-the-converter-plugin.md)).
- Upload the sidecar, the pipeline and the model card in the new formats ([ADR-36CN](entries/36CN-sidecar-format-alpha-2.md)).
  The user put this upload on hold on 2027-01-02. The hold ends when a skellytracker that people run reads the sidecar format
  `2.0.0-alpha.2` or its successor. The upload then needs the word of the user. If the format is not final, it also needs an
  exception from the publish ban, as in [ADR-2MDY](entries/2MDY-upload-of-the-pre-release-sidecar.md). Before the upload, compare
  the files with Hugging Face again. After it, change the part "Run the pipeline" of the `README.md`.
- Find why an fp16 file does not open on `directml`, and test a GPU of another maker
  ([ADR-C1BQ](entries/C1BQ-gpu-minimum-and-overflow-test.md)).

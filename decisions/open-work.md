# Open work

This file holds the open work of the [decision log](README.md). Read the items that apply to your
task. Delete an item when its work is done. The PR that closes an item records the result.

- Test the convert step on a model that a person trained in a local run of `rfdetr`. The tests use only models that
  we made, and one model of the Roboflow platform
  ([ADR-VK8H](entries/VK8H-one-convert-step-for-published-and-user-models.md)).
- Test the plugin on a Mac, and add it to `systems`
  ([ADR-R2M5](entries/R2M5-the-converter-plugin.md)).
- Upload the sidecar and the pipeline in the new formats, and change the pipeline version in the `README.md`, after the word of
  the user ([ADR-36CN](entries/36CN-sidecar-format-alpha-2.md)).
- Find why an fp16 file does not open on `directml`, and test a GPU of another maker
  ([ADR-C1BQ](entries/C1BQ-gpu-minimum-and-overflow-test.md)).

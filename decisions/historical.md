# Decision log: historical entries

<!-- kit:historical-intro -->
These entries are `rejected`, `superseded by XXXX`, `absorbed into <path>#<anchor>`,
`evidence; used by XXXX`, `evidence; replaced by XXXX` or `done`. They are not in the read path. Read an entry here only to find
the reason for a decision. The [index](README.md) has the Active and Proposed entries and the
[Rules](README.md#rules).
<!-- /kit -->

### Historical

| # | Decision | Status |
|---|----------|--------|
| [JW6X](entries/JW6X-datasets-of-sam2-in-the-list-and-two-accepted-differences.md) | The list of training data has the three datasets of SAM2, each not confirmed; the user accepted the resize and the sigmoid with their exact values | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [SS6K](entries/SS6K-corrections-to-the-training-data-sources.md) | The model cards of RF-DETR name COCO 2017, and a possible start checkpoint of large is public | evidence; used by JW6X |
| [HT2R](entries/HT2R-the-sidecar-says-which-training-data-is-not-confirmed.md) | Each training dataset of RF-DETR has `unconfirmed_reason` in the sidecar; the datasets of SAM2 are not in the list | superseded by JW6X |
| [7Q19](entries/7Q19-training-data-that-upstream-does-not-confirm.md) | The sidecar names three training datasets, and the model card says which parts upstream does not confirm | superseded by HT2R |
| [8X7D](entries/8X7D-accepted-differences-from-the-original.md) | The comparison of each published file with the original, and the two differences that the user accepted | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [6KHN](entries/6KHN-export-error-against-the-original.md) | The exported files against the original model: the 8 files pass | evidence; used by 8X7D |
| [B605](entries/B605-licence-of-this-repository.md) | The licence of this repository is AGPL-3.0-or-later | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [VK8H](entries/VK8H-one-convert-step-for-published-and-user-models.md) | One convert step for the published models and the models of users; safe load; facts from the weights | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [R2M5](entries/R2M5-the-converter-plugin.md) | The converter plugin `roboflow`: environment, zip, sources, sign-in and pipelines | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [R71A](entries/R71A-comparison-before-an-import.md) | The plugin compares each converted file with upstream before an import: its ONNX Runtime, the limits and the picture | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [BGT9](entries/BGT9-which-class-slot-has-which-name.md) | Which class slot of an RF-DETR file has which name: platform files, old local files, names that are not valid | absorbed into [AGENTS.md](../AGENTS.md#4-project-rules) |
| [R47F](entries/R47F-parity-with-upstream-and-gpu-placement.md) | Parity: fp32 has the noise of the upstream model, fp16 is over the limits of the spec; GPU placement | evidence; used by 957B |
| [VD4R](entries/VD4R-skellytracker-branch-and-the-declared-format-versions.md) | skellytracker from `dom/sidecars-pipelines-jpegs`; environments and folders; declared format versions; pre-release versions | superseded by 36CN |
| [ECW1](entries/ECW1-skellytracker-dependency-and-folders.md) | The skellytracker dependency, the environments and the folder names | superseded by VD4R |

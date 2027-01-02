# Roboflow-Exporter

This repository exports the [RF-DETR](https://github.com/roboflow/rf-detr/tree/0a3c21b362e0655b3b89d5bce66e74a264a317f5)
object detectors of Roboflow to ONNX for [skellytracker](https://github.com/domisjustanumber/skellytracker),
the tracking backend of FreeMoCap. It also writes the files that skellytracker needs to run them:

- a **sidecar**: a YAML file that describes the input, the output and the licence of a model;
- a **pipeline**: a YAML file that connects models. The pipeline `rfdetr-rtmw-wholebody` finds a person
  with RF-DETR medium, then finds 133 whole-body keypoints with RTMW.

The models and the pipeline are experimental. The ONNX files are not in git. Get them from
[freemocap-experimental](https://huggingface.co/domscott/freemocap-experimental) on Hugging Face.

## Models

Each model detects the 80 COCO classes. The default score threshold is 0.5.

| Size | Input | fp32 file | fp16 file |
|---|---|---|---|
| nano | 384 x 384 | 108 MB | 54 MB |
| small | 512 x 512 | 115 MB | 58 MB |
| medium | 576 x 576 | 122 MB | 61 MB |
| large | 704 x 704 | 124 MB | 62 MB |

The published files have batch size 3. skellytracker converts them to the batch size that it needs.

## Run the pipeline

You need [uv](https://docs.astral.sh/uv/). Run `uv sync` in a clone of this repository. It installs a
skellytracker that can run RF-DETR. An older skellytracker cannot run the pipeline.

The files on Hugging Face have an older format, which the skellytracker of this version cannot load. Until the next upload,
use the commit [`623103f`](https://github.com/domisjustanumber/Roboflow-Exporter/tree/623103f9abbbaab4b850fab06c42920cf69fdeac)
of this repository to run the code below.

Then run this code with `uv run python`:

```python
import cv2
from skellytracker.core.detectors.model_download import download_models
from skellytracker.core.detectors.source_refresh import refresh_model_source
from skellytracker.core.pipelines import Frame, load_pipeline, plan_pipeline_download, start_pipeline

refresh_model_source("experimental")  # gets the YAML files from Hugging Face
config = load_pipeline("rfdetr-rtmw-wholebody@roboflow-exporter==0.2.2-alpha.1")
download_models(plan_pipeline_download(config))  # gets the ONNX files

with start_pipeline(config, camera_ids=["cam0"], running_mode="image", execution_provider="cpu") as run:
    result = run.process(Frame(cv2.imread("image.jpg"), frame_index=0))

body = result["wholebody"]
if body.present[0]:
    print(body.point_names[0], body.xy[0, 0], body.score[0, 0])
```

You must give the version `==0.2.2-alpha.1`. skellytracker does not load an experimental pipeline without it.

## Export the models

1. Download the checkpoints into `model_cache/`.
   [`families/rfdetr/__init__.py`](roboflow_exporter/families/rfdetr/__init__.py) gives the file name, the
   address and the SHA-256 of each one. The export stops when a hash is different.
2. Export the ONNX files. This command uses a second environment, which has `rfdetr` and torch:

   ```
   uv run --project export_env python -m roboflow_exporter.export.published rfdetr
   ```

   To export only some sizes, add for example `--sizes nano,small`.
3. Write the sidecar. Then write the pipeline, which holds the hash of the sidecar:

   ```
   uv run python -m roboflow_exporter.sidecar.writer rfdetr
   uv run python -m roboflow_exporter.sidecar.pipeline
   ```

The files go in `exports/`. Do not edit a sidecar or a pipeline by hand.

## The FreeMoCap plugin

This repository also holds a converter plugin for FreeMoCap. It brings an RF-DETR object detector that you
trained into FreeMoCap, from a weights file or from your Roboflow account. Before the import, it compares the
converted model with the original on a picture, and shows what the model finds. The Plugins tab of FreeMoCap
installs plugins. The GitHub releases of this repository hold the zip of the plugin. To build the zip, run
`uv run python -m freemocap_plugin_kit.pack export_env temp/plugin`.

## Known limits

- **Differences from the original models.** Each file passes the comparison with the original model of the sidecar
  spec. A box is in pixels of the model input ([ADR-6KHN](decisions/entries/6KHN-export-error-against-the-original.md)).

  | Size | fp32: largest box, score | fp16: 95 % of the values, box, score | fp16: largest box, score |
  |---|---|---|---|
  | nano | 0.0097, 0.00009 | 0.14, 0.004 | 0.22, 0.028 |
  | small | 0.0012, 0.00008 | 0.37, 0.013 | 2.85, 0.090 |
  | medium | 0.0003, 0.00001 | 0.28, 0.008 | 1.40, 0.011 |
  | large | 0.0016, 0.00001 | 0.51, 0.007 | 0.71, 0.010 |

  The score of small in fp16 is above the usual limit of 0.01. The original model changes more than this when it runs in
  float16. skellytracker also resizes an image and rounds a score in a slightly different way than `rfdetr`. The user
  accepted these two differences ([ADR-8X7D](decisions/entries/8X7D-accepted-differences-from-the-original.md)).
- **Speed.** On an RTX 3070, RF-DETR medium took 14.1 ms for an image, and the YOLOX detector of the
  built-in pipeline took 7.5 ms. The keypoints of the two pipelines had a median difference of 1.1 px
  ([ADR-0SQZ](decisions/entries/0SQZ-pipeline-comparison-rf-detr-and-yolox.md)).
- **One person.** The pipeline follows one person. No test used a scene with more than one person.

## Licence

This repository has the licence [AGPL-3.0-or-later](LICENSE), the same as skellytracker. If you distribute a
changed copy, or let people use it over a network, you must give them its source code. The licence does
not cover:

- the skill [`writing-for-agents`](.agents/skills/writing-for-agents/LICENSE), which has the MIT licence;
- the agent files and tools from [freemocap/project](https://github.com/freemocap/project), which has no licence
  file. [`kit.toml`](kit.toml) lists them;
- the model weights.

The RF-DETR weights have the licence Apache-2.0. The sidecar also names the training datasets, and it says
which parts upstream does not confirm. Objects365 is available only for academic use [@objects365-download], and
SA-1B is available only for research [@sa-1b]. For the details, read
[ADR-957B](decisions/entries/957B-export-tool-opset-fp16-and-licence.md) and
[ADR-JW6X](decisions/entries/JW6X-datasets-of-sam2-in-the-list-and-two-accepted-differences.md).

## Development

```
uv sync
uv run pre-commit install
uv run pytest
```

[`AGENTS.md`](AGENTS.md) gives the rules of this repository and the role of each folder.
[`decisions/`](decisions/README.md) gives the reason for each decision. The sidecar and pipeline formats
are in [skellyspecs](https://github.com/domisjustanumber/skellyspecs).

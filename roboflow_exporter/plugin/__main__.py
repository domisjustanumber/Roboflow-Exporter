"""The conversation with the user. FreeMoCap starts this module."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from freemocap_plugin_kit import PluginError, connect
from pydantic import BaseModel, Field, FilePath

from roboflow_exporter.families import MissingClassNamesError, ModelFacts
from roboflow_exporter.plugin.account import weights_from_the_account
from roboflow_exporter.plugin.describe import (
    PLUGIN,
    UNKNOWN,
    detector_node,
    model_id_for,
    pipeline_with_the_model,
    sidecar,
    size_name,
)
from roboflow_exporter.sidecar.yaml_file import dump

NO_PIPELINE = "none"
LICENSES = {
    "Apache-2.0": "Apache-2.0", "MIT": "MIT", "CC-BY-4.0": "CC-BY-4.0", "CC-BY-NC-4.0": "CC-BY-NC-4.0",
    "AGPL-3.0-or-later": "AGPL-3.0-or-later", UNKNOWN: "I do not know",
}


class ChooseFile(BaseModel):
    """Choose the weights of an RF-DETR detection model: nano, small, medium or large."""

    file: FilePath = Field(
        title="Weights file",
        description="From a training run: checkpoint_best_total.pth in its output folder. From a download with the Python package of Roboflow: weights.pt.",
    )


def pick(title: str, options: dict[str, str], **more: Any) -> dict[str, Any]:
    return {"title": title, "oneOf": [{"const": value, "title": text} for value, text in options.items()], **more}


def screen(title: str, fields: dict[str, Any], description: str = "") -> dict[str, Any]:
    return {"title": title, "description": description, "type": "object", "properties": fields, "required": list(fields)}


def read_facts(host: Any, upstream: Any, model: Any, names: list[str] | None, account_names: list[str]) -> ModelFacts:
    """Return the facts of the model. Ask for the class names when the file does not have them.

    A file with no names comes from the Roboflow platform. Its first slot is the background, and the classes come after it.
    A file that `rfdetr` wrote has the first class in the first slot.
    """
    background = [] if names else [None]
    count = model.model.model.class_embed.bias.shape[0] - 1
    try:
        return upstream.model_facts(model, names)
    except MissingClassNamesError:
        given = host.ask(screen(
            "Name the classes",
            {"names": {"title": "Class names", "type": "array", "items": {"type": "string"}, "minItems": count, "maxItems": count,
                       **({"default": account_names} if len(account_names) == count else {})}},
            f"The file does not say what the model finds. Check or give its {count} class names, in the order of the training. "
            "Roboflow uses the alphabetical order.",
        ))["names"]
        return upstream.model_facts(model, [*background, *given])


def details_screen(facts: ModelFacts, pipelines: dict[str, str], name: str) -> dict[str, Any]:
    classes = {name: name for name in facts.classes if name}
    fields = {
        "name": {"title": "Name", "type": "string", "minLength": 1, "maxLength": 40, "default": name[:40]},
        "license": pick("License of your model", LICENSES),
    }
    if pipelines:
        fields["pipeline"] = pick("Use it in", {**pipelines, NO_PIPELINE: "No pipeline. Import only the model."}, description=(
            "Your model finds boxes, not points. FreeMoCap can put it in the place of the detector of a pipeline that you have."
        ))
        fields["track"] = pick("Class to follow", classes, default="person" if "person" in classes else next(iter(classes)), description=(
            "The points model of the pipeline must know this class. The built-in pipelines find the points of a person."
        ))
    return screen("Tell how FreeMoCap must run the model", fields)


def main() -> None:
    with connect() as host:
        account_names: list[str] = []
        if host.choose("Where is your model?", {"file": "In a file on this computer", "account": "In my Roboflow account"}) == "file":
            path: Path = host.ask(ChooseFile).file
            name = path.parent.name
        else:
            path, name, account_names = weights_from_the_account(host)
        host.progress(None, "Reading the model")
        from roboflow_exporter.export.chain import convert  # slow imports, after the first screen
        from roboflow_exporter.families.rfdetr import upstream

        try:
            model, names = upstream.open_checkpoint(path)
        except ValueError as error:
            raise PluginError(f"FreeMoCap cannot import this file: {error}.") from error
        except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
            raise PluginError(
                f"{path.name} is not a weights file of RF-DETR, or it holds code that could run on your computer. Choose another file."
            ) from error
        facts = read_facts(host, upstream, model, names, account_names)

        models = host.list_models()
        installed = {item["key"]: (item["name"], host.get_pipeline(item["key"])) for item in host.list_pipelines()}
        usable = {key: (name, pipeline) for key, (name, pipeline) in installed.items() if detector_node(pipeline, models)}
        if not usable:
            host.notice("Your model finds boxes, not points. You have no pipeline that can use it, so only the model is imported.")
        while True:
            answers = host.ask(details_screen(facts, {key: name for key, (name, _) in usable.items()}, name))
            model_id = model_id_for(answers["name"])
            if host.claim_name(model_id):
                break
            host.notice("Give the model another name.")

        host.progress(None, "Converting the model. This takes a few minutes.")
        folder = host.work_folder / PLUGIN / model_id
        folder.mkdir(parents=True)
        files = convert(upstream, model, folder, model_id, size_name(facts))
        host.progress(0.95, "Writing the sidecar")
        sidecar_file, pipeline_files = folder / f"{model_id}.yaml", []
        dump(sidecar(facts, files, model_id, answers["name"], answers["license"]), sidecar_file)
        if answers.get("pipeline", NO_PIPELINE) != NO_PIPELINE:
            _, pipeline = usable[answers["pipeline"]]
            pipeline_files = [host.work_folder / "pipelines" / f"{model_id}.pipeline.yaml"]
            dump(pipeline_with_the_model(pipeline, detector_node(pipeline, models), facts, model_id, answers["name"], answers["track"]), pipeline_files[0])
        host.done(models=[sidecar_file], pipelines=pipeline_files)


if __name__ == "__main__":
    main()

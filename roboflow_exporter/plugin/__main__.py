"""The conversation with the user. FreeMoCap starts this module."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from freemocap_plugin_kit import PluginError, connect
from freemocap_plugin_kit.converter import (
    LICENSES,
    ask_detector_place,
    class_names,
    detector_pipeline,
    model_folder,
    model_id,
    write_files,
)
from PIL import Image
from pydantic import BaseModel, Field, FilePath, field_validator

from roboflow_exporter.families import ModelFacts
from roboflow_exporter.plugin.account import weights_from_the_account
from roboflow_exporter.plugin.describe import PLUGIN, sidecar, size_name


class ChooseFile(BaseModel):
    """Choose the weights of an RF-DETR detection model: nano, small, medium or large."""

    file: FilePath = Field(
        title="Weights file",
        description="From a training run: checkpoint_best_total.pth in its output folder. From a download with the Python package of Roboflow: weights.pt.",
    )


class ChoosePicture(BaseModel):
    """The plugin compares the converted model with the original on a picture, and shows what it finds."""

    picture: FilePath | None = Field(
        default=None, title="Test picture",
        description="Choose a picture like those that you trained the model with. Without one, the plugin uses a photo of a person, "
        "and a model that did not learn from such photos can give wrong labels on it.",
    )

    @field_validator("picture")
    @classmethod
    def opens(cls, picture: Path | None) -> Path | None:
        if picture:
            try:
                Image.open(picture).load()
            except OSError as error:
                raise ValueError("This file is not a picture. Choose a JPEG or PNG file.") from error
        return picture


def screen(title: str, fields: dict[str, Any], description: str = "") -> dict[str, Any]:
    return {"title": title, "description": description, "type": "object", "properties": fields, "required": list(fields)}


def read_facts(host: Any, upstream: Any, model: Any, names: list[str | None] | None, account_names: list[str]) -> ModelFacts:
    """Return the facts of the model. Ask for the class names when those of the file are not valid.

    A file with no names comes from the Roboflow platform. Its first slot is the background, and the classes come after it.
    """
    def facts_with(given: list[str | None]) -> ModelFacts:
        return upstream.model_facts(model, class_names(given))

    try:
        return facts_with(names or [])
    except ValueError as error:
        problem = error
    background = [] if names else [None]
    count = model.model.model.class_embed.bias.shape[0] - 1
    suggested = [name or "" for name in names or account_names]

    def refuse(answer: dict[str, list[str]]) -> dict[str, str]:
        try:
            facts_with([*background, *answer["names"]])
        except ValueError as error:
            return {"names": str(error)}
        return {}

    field = {"title": "Class names", "type": "array", "items": {"type": "string"}, "minItems": count, "maxItems": count}
    given = host.ask(screen(
        "Name the classes",
        {"names": field | ({"default": suggested} if len(suggested) == count else {})},
        f"FreeMoCap must know what the model finds. {problem} Check or give its {count} class names, in the order of the training. "
        "Roboflow uses the alphabetical order.",
    ), refuse)["names"]
    return facts_with([*background, *given])


def main() -> None:
    with connect() as host:
        account_names: list[str] = []
        if host.choose("Where is your model?", {"file": "In a file on this computer", "account": "In my Roboflow account"}) == "file":
            path: Path = host.ask(ChooseFile).file
            suggested = path.parent.name
        else:
            path, suggested, account_names = weights_from_the_account(host)
        host.progress(None, "Reading the model")
        from roboflow_exporter.export.chain import convert  # slow imports, after the first screen
        from roboflow_exporter.families.rfdetr import upstream
        from roboflow_exporter.plugin import compare

        try:
            model, names = upstream.open_checkpoint(path)
        except ValueError as error:
            raise PluginError(f"FreeMoCap cannot import this file: {error}.") from error
        except (RuntimeError, TypeError, KeyError, AttributeError, IndexError, ImportError) as error:  # weights of an other form
            raise PluginError(f"{path.name} is not a weights file that this plugin knows. Choose another file.") from error
        facts = read_facts(host, upstream, model, names, account_names)
        upstream.record_classes(model, facts)

        place = ask_detector_place(host, facts.classes)
        picture = host.ask(ChoosePicture).picture
        answer = host.ask_name(screen("Name the model", {
            "license": {"title": "License of your model", "oneOf": [{"const": key, "title": text} for key, text in LICENSES.items()]},
            "name": {"title": "Name", "type": "string", "minLength": 1, "maxLength": 40, "default": suggested[:40]},
        }))
        name = answer["name"]

        host.progress(None, "Converting the model. This takes a few minutes.")
        images = compare.views(picture)
        wanted = [upstream.predict(model, image) for image in images]
        model_name, size = model_id(name), size_name(facts)
        files = convert(upstream, model, model_folder(host.work_folder, PLUGIN, model_name), model_name, size)
        host.progress(0.9, "Comparing the converted model with the original")
        results = compare.remove_bad_files(host, files, wanted, facts.side)
        drawing = host.work_folder / "found.png"
        compare.draw(images[0], results[0], facts.classes, drawing)
        host.show_picture(drawing, "What the converted model finds")
        host.done(**write_files(
            host.work_folder,
            [sidecar(facts, files, model_name, name, answer["license"])],
            [detector_pipeline(place, PLUGIN, model_name, name, size)] if place else [],
        ))


if __name__ == "__main__":
    main()

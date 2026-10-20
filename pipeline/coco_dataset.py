"""Discovery and validation of the COCO ``val2017`` split used for validation.

The pipeline needs exactly three things from the dataset: the image files, the instances JSON and
the annotations' ``file_name -> image_id`` mapping. It never asks ``rfdetr`` to build a dataset
object, because the accuracy and throughput passes consume plain paths. A hardlinking "native
dataset layout" adapter is therefore deliberately **not** implemented: it would add a second,
untested on-disk contract for no consumer.

Root resolution precedence is CLI ``--coco-root`` > ``RF_EXPORTER_DATA_ROOT`` > the sibling
``../_datasets/coco_data/coco_val2017`` checkout shared with the other exporter repos.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENV_VAR = "RF_EXPORTER_DATA_ROOT"

# ``pipeline/coco_dataset.py`` -> repository root -> sibling shared dataset checkout.
DEFAULT_DATA_ROOT = (
    Path(__file__).resolve().parents[2]
    / "_datasets"
    / "coco_data"
    / "coco_val2017"
)

ANNOTATION_RELATIVE = Path("coco") / "annotations" / "instances_val2017.json"
IMAGES_RELATIVE = Path("coco") / "images" / "val2017"

EXPECTED_IMAGE_COUNT = 5000


class CocoDatasetError(RuntimeError):
    """The COCO validation split is missing or incomplete."""


@dataclass(frozen=True)
class CocoValDataset:
    """Resolved, validated view of the COCO val2017 split."""

    root: Path
    images_dir: Path
    annotation_file: Path
    image_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": "coco_val2017",
            "root": str(self.root),
            "images_dir": str(self.images_dir),
            "annotation_file": str(self.annotation_file),
            "image_count": self.image_count,
        }


def resolve_dataset_root(cli_root: str | Path | None = None) -> Path:
    """Resolve the dataset root using the documented precedence and return an absolute path."""
    if cli_root is not None:
        return Path(cli_root).expanduser().resolve()
    from_env = os.environ.get(ENV_VAR)
    if from_env:
        return Path(from_env).expanduser().resolve()
    return DEFAULT_DATA_ROOT.resolve()


def list_image_paths(dataset: CocoValDataset) -> list[Path]:
    """Sorted JPEG paths in the split (deterministic order for baselines and artifacts)."""
    return sorted(
        path
        for path in dataset.images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )


def ensure_validation_dataset(
    root: str | Path | None = None,
    *,
    require_full_split: bool = True,
) -> CocoValDataset:
    """Validate the split under ``root`` and return a :class:`CocoValDataset`.

    Args:
        root: dataset root; when ``None`` the env var / default is used.
        require_full_split: require the canonical 5,000 images (validation assumes the full split).

    Raises:
        CocoDatasetError: listing everything that is missing so a preflight failure is actionable.
    """
    resolved = resolve_dataset_root(root)
    images_dir = resolved / IMAGES_RELATIVE
    annotation_file = resolved / ANNOTATION_RELATIVE

    problems: list[str] = []
    if not resolved.is_dir():
        problems.append(f"dataset root does not exist: {resolved}")
    if not images_dir.is_dir():
        problems.append(f"missing images directory: {images_dir}")
    if not annotation_file.is_file():
        problems.append(f"missing annotation file: {annotation_file}")

    if problems:
        raise CocoDatasetError(
            "COCO val2017 is unavailable:\n  - "
            + "\n  - ".join(problems)
            + f"\nSet --coco-root or {ENV_VAR} to point at a complete split."
        )

    count = sum(
        1
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    )
    if count == 0:
        raise CocoDatasetError(f"no JPEG images found in {images_dir}")
    if require_full_split and count != EXPECTED_IMAGE_COUNT:
        raise CocoDatasetError(
            f"{images_dir} holds {count} images, expected {EXPECTED_IMAGE_COUNT}; "
            "pass require_full_split=False to accept a subset"
        )

    return CocoValDataset(
        root=resolved,
        images_dir=images_dir,
        annotation_file=annotation_file,
        image_count=count,
    )


def build_ground_truth(annotation_file: str | Path) -> dict[str, int]:
    """Load the instances JSON once and build the ``file_name -> image_id`` map.

    The filename stem is **not** the COCO image id (``000000039769.jpg`` -> ``39769`` happens to
    match, but the mapping is authoritative and costs nothing to build).
    """
    try:
        with open(annotation_file, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise CocoDatasetError(f"cannot read {annotation_file}: {exc}") from exc
    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list) or not images:
        raise CocoDatasetError(f"{annotation_file} contains no images")
    return {
        Path(image["file_name"]).name: int(image["id"]) for image in images
    }


__all__ = [
    "ANNOTATION_RELATIVE",
    "DEFAULT_DATA_ROOT",
    "ENV_VAR",
    "EXPECTED_IMAGE_COUNT",
    "IMAGES_RELATIVE",
    "CocoDatasetError",
    "CocoValDataset",
    "build_ground_truth",
    "ensure_validation_dataset",
    "list_image_paths",
    "resolve_dataset_root",
]

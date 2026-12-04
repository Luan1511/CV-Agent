"""List reference datasets prepared for Lab."""

import json
from pathlib import Path


COCO_REFERENCE_FILE = Path("lab/coco2017/annotations/instances_val2017_motorcycle.json")


def coco_reference(data_dir: Path) -> dict | None:
    reference = data_dir / COCO_REFERENCE_FILE
    try:
        data = json.loads(reference.read_text(encoding="utf-8"))
        images = data["images"]
        annotations = data["annotations"]
        if not images or not annotations:
            return None
        image_dir = reference.parents[1] / "val2017"
        if any(not (image_dir / f"{image['id']:012d}.jpg").is_file() for image in images):
            return None
        positives = len({box["image_id"] for box in annotations})
    except (OSError, ValueError, TypeError, KeyError):
        return None

    return {
        "id": "coco2017-motorcycle",
        "images": len(images),
        "positive_images": positives,
        "negative_images": len(images) - positives,
        "boxes": len(annotations),
    }

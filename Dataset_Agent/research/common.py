"""Shared paths, classes and COCO helpers for the RQ-A / RQ-B experiments.

Every label set (ground truth, injected noise, a labeler, a fusion policy) is a COCO detection
dict over the same training images, so the trainers and the label-quality code never care where
the boxes came from. Boxes are absolute COCO ``[x, y, w, h]``.
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

WORK = Path(os.getenv("RESEARCH_WORK", "/work"))
SHARED = Path(os.getenv("RESEARCH_SHARED", str(WORK)))      # model caches shared by every domain
COCO_DOWNLOADS = Path(os.getenv("RESEARCH_COCO_DOWNLOADS", "/coco-downloads"))
DOMAIN = os.getenv("RESEARCH_DOMAIN", "coco")

# Each domain: classes, a confusable partner per class (wrong-class noise) and the text prompts
# the open-vocabulary labelers get for each class (several phrases may stand for one class).
DOMAINS = {
    "coco": {
        "classes": ["bicycle", "motorcycle", "car", "truck", "cat", "dog"],
        "partner": {"bicycle": "motorcycle", "motorcycle": "bicycle", "car": "truck", "truck": "car",
                    "cat": "dog", "dog": "cat"},
        "prompts": {},
        "synonyms": {"motorbike": "motorcycle", "motor bike": "motorcycle", "scooter": "motorcycle",
                     "moped": "motorcycle", "bike": "bicycle", "pickup truck": "truck", "lorry": "truck",
                     "kitten": "cat", "puppy": "dog"},
    },
    # UVH-26 (Bengaluru CCTV, CC BY 4.0): 14 classes merged into 6; three-wheeler = auto-rickshaw.
    "uvh": {
        "classes": ["two-wheeler", "three-wheeler", "car", "bus", "truck", "bicycle"],
        "partner": {"two-wheeler": "bicycle", "bicycle": "two-wheeler", "three-wheeler": "car",
                    "car": "three-wheeler", "bus": "truck", "truck": "bus"},
        "prompts": {"two-wheeler": ["motorcycle", "scooter"], "three-wheeler": ["auto rickshaw"],
                    "car": ["car"], "bus": ["bus"], "truck": ["truck"], "bicycle": ["bicycle"]},
        "synonyms": {"motorcycle": "two-wheeler", "motorbike": "two-wheeler", "scooter": "two-wheeler",
                     "moped": "two-wheeler", "motor scooter": "two-wheeler", "auto rickshaw": "three-wheeler",
                     "autorickshaw": "three-wheeler", "rickshaw": "three-wheeler", "tuk tuk": "three-wheeler",
                     "tuk-tuk": "three-wheeler", "three wheeler": "three-wheeler", "taxi": "car", "van": "car",
                     "suv": "car", "jeep": "car", "minivan": "car", "minibus": "bus", "lorry": "truck",
                     "pickup truck": "truck", "bike": "bicycle"},
    },
    # VisDrone2019-DET (drone views of Chinese cities, exhaustive boxes + ignored regions);
    # tricycle = tricycle + awning-tricycle, car = car + van.
    "visdrone": {
        "classes": ["motorcycle", "bicycle", "tricycle", "car", "truck", "bus"],
        "partner": {"motorcycle": "bicycle", "bicycle": "motorcycle", "tricycle": "motorcycle",
                    "car": "truck", "truck": "car", "bus": "truck"},
        "prompts": {"motorcycle": ["motorcycle"], "bicycle": ["bicycle"], "tricycle": ["tricycle", "auto rickshaw"],
                    "car": ["car", "van"], "truck": ["truck"], "bus": ["bus"]},
        "synonyms": {"motorbike": "motorcycle", "scooter": "motorcycle", "moped": "motorcycle",
                     "auto rickshaw": "tricycle", "rickshaw": "tricycle", "tuk tuk": "tricycle", "tuk-tuk": "tricycle",
                     "van": "car", "minivan": "car", "taxi": "car", "suv": "car", "jeep": "car", "minibus": "bus",
                     "lorry": "truck", "pickup truck": "truck", "bike": "bicycle"},
    },
}
_SPEC = DOMAINS[DOMAIN]
CLASSES = list(_SPEC["classes"])
PARTNER = dict(_SPEC["partner"])
CATEGORIES = [{"id": index + 1, "name": name} for index, name in enumerate(CLASSES)]
CATEGORY_ID = {item["name"]: item["id"] for item in CATEGORIES}
CATEGORY_NAME = {item["id"]: item["name"] for item in CATEGORIES}
PARTNER_ID = {CATEGORY_ID[a]: CATEGORY_ID[b] for a, b in PARTNER.items()}
SYNONYMS = dict(_SPEC["synonyms"])


def prompts() -> list[tuple[str, int]]:
    """(phrase, category id) pairs given to the labelers; the class name itself by default."""
    return [(phrase, CATEGORY_ID[name]) for name in CLASSES for phrase in _SPEC["prompts"].get(name, [name])]


def limit_vram() -> None:
    """Cap this process's PyTorch allocations (RESEARCH_VRAM_GB, default 10 GB) on a shared GPU."""
    import torch

    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        budget = float(os.getenv("RESEARCH_VRAM_GB", "10"))
        # The CUDA context (~0.5 GB) is outside the allocator, so leave it room.
        torch.cuda.set_per_process_memory_fraction(min(1.0, max(0.1, (budget - 0.6) / total)))


SMALL, MEDIUM = 32 ** 2, 96 ** 2   # COCO size buckets (box area in pixels).


def paths():
    return {
        "data": WORK / "data", "images": WORK / ("coco" if DOMAIN == "coco" else "images"),
        "labels": WORK / "labels", "raw": WORK / "labels" / "raw", "runs": WORK / "runs",
        "reports": WORK / "reports", "hf": SHARED / "hf", "weights": SHARED / "weights",
    }


def gt_train_file() -> Path:
    return paths()["data"] / "gt_train.json"


def gt_test_file() -> Path:
    return paths()["data"] / "gt_test.json"


def image_path(item: dict) -> Path:
    return paths()["images"] / item["file_name"]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as out:
        json.dump(data, out, ensure_ascii=False)
        staged = Path(out.name)
    staged.replace(path)
    return path


def by_image(coco: dict) -> dict[int, list[dict]]:
    grouped = defaultdict(list)
    for ann in coco["annotations"]:
        grouped[ann["image_id"]].append(ann)
    return grouped


def to_xyxy(bbox):
    x, y, w, h = bbox
    return (x, y, x + w, y + h)


def iou_xyxy(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ioa_xyxy(a, region) -> float:
    """Fraction of box ``a`` covered by ``region`` (used for COCO crowd regions)."""
    inter = max(0.0, min(a[2], region[2]) - max(a[0], region[0])) * max(0.0, min(a[3], region[3]) - max(a[1], region[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


def clip_xyxy(box, width, height):
    x1, y1, x2, y2 = box
    x1, y1 = min(max(0.0, x1), width), min(max(0.0, y1), height)
    x2, y2 = min(max(0.0, x2), width), min(max(0.0, y2), height)
    return (x1, y1, x2, y2) if x2 - x1 >= 1 and y2 - y1 >= 1 else None


def size_bucket(area: float) -> str:
    return "small" if area < SMALL else "medium" if area < MEDIUM else "large"


def label_set(images: list[dict], boxes: list[tuple[int, int, tuple, float | None]], **info) -> dict:
    """COCO dict from (image_id, category_id, xyxy, score) rows; extra fields go to ``info``."""
    annotations = []
    for index, (image_id, category, (x1, y1, x2, y2), score) in enumerate(boxes, 1):
        ann = {"id": index, "image_id": image_id, "category_id": category,
               "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
               "area": round((x2 - x1) * (y2 - y1), 2), "iscrowd": 0}
        if score is not None:
            ann["score"] = round(float(score), 4)
        annotations.append(ann)
    return {"info": info, "images": images, "categories": CATEGORIES, "annotations": annotations}


def training_boxes(coco: dict) -> dict[int, list[tuple[tuple, int]]]:
    """image id -> [(xyxy, category id)] without crowd regions, clipped to the image."""
    sizes = {item["id"]: (item["width"], item["height"]) for item in coco["images"]}
    result = {item["id"]: [] for item in coco["images"]}
    for ann in coco["annotations"]:
        if ann.get("iscrowd"):
            continue
        width, height = sizes[ann["image_id"]]
        if (box := clip_xyxy(to_xyxy(ann["bbox"]), width, height)):
            result[ann["image_id"]].append((box, ann["category_id"]))
    return result

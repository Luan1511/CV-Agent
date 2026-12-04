"""Reference datasets with exhaustive boxes: Open Images V7 (validation + test) and COCO train2017.

When a requested class exists in one of these ontologies, the agent can collect correctly
labelled photos directly instead of searching registries. COCO val2017 is deliberately not
used because the Lab evaluates on it.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import io
import json
import logging
import random
import threading
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

import httpx

from src.core.terms import map_labels
from src.models.requirements import ClassTerms
from src.sources.http import USER_AGENT, read_bytes, to_jpeg
from src.sources.models import FetchResult, SourceCandidate, SourceImage
from src.vision.boxes import convert

logger = logging.getLogger(__name__)

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
COCO_ZIP_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMAGE = "https://s3.amazonaws.com/images.cocodataset.org/train2017/{file}"
OI_CLASSES = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
OI_BOXES = {
    "validation": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
OI_IMAGE = "https://s3.amazonaws.com/open-images-dataset/{split}/{id}.jpg"
OI_LICENSE = "CC BY 2.0 (ảnh) · CC BY 4.0 (nhãn)"
COCO_LICENSE = "CC BY 4.0 (nhãn) · ảnh theo giấy phép Flickr gốc"

_build_lock = threading.Lock()


def _download(url: str, destination: Path) -> Path:
    if destination.is_file() and destination.stat().st_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_suffix(destination.suffix + ".part")
    with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=60) as response, staged.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    staged.replace(destination)
    return destination


class ReferenceAdapter:
    platform = "reference"

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.cache = self.data_dir / "cache" / "sources"

    # ── Ontology matching ────────────────────────────────────────────────────
    def _oi_classes(self) -> dict[str, str]:
        path = _download(OI_CLASSES, self.cache / "openimages" / "class-descriptions-boxable.csv")
        with path.open(encoding="utf-8") as handle:
            return {row[1]: row[0] for row in csv.reader(handle) if len(row) >= 2}

    async def match(self, terms: list[ClassTerms], task_type: str) -> list[SourceCandidate]:
        if task_type not in ("object_detection", "classification"):
            return []
        candidates = []
        coco_map = map_labels(COCO_NAMES, terms)
        if coco_map:
            names = sorted(coco_map)
            candidate = SourceCandidate(
                key="coco:train2017:" + ",".join(names), platform="coco", kind="reference",
                dataset_id="coco/train2017", name="COCO train2017 · " + ", ".join(names),
                url="https://cocodataset.org/", license=COCO_LICENSE, has_images=True, label_type="bbox",
                class_names=names, class_map=coco_map, inspected=False,
                access={"names": names})
            candidate.note("ontology", "Lớp yêu cầu có trong COCO: "
                           + ", ".join(f"{s} → {t}" for s, t in coco_map.items()) + ".", ok=True, value=1.0)
            candidates.append(candidate)
        try:
            oi_classes = await asyncio.to_thread(self._oi_classes)
        except OSError as exc:
            logger.warning("Open Images class list unavailable (%s)", type(exc).__name__)
            oi_classes = {}
        oi_map = map_labels(oi_classes, terms)
        if oi_map:
            names = sorted(oi_map)
            candidate = SourceCandidate(
                key="open_images:" + ",".join(names), platform="open_images", kind="reference",
                dataset_id="open-images-v7/validation+test", name="Open Images V7 · " + ", ".join(names),
                url="https://storage.googleapis.com/openimages/web/index.html", license=OI_LICENSE,
                has_images=True, label_type="bbox", class_names=names, class_map=oi_map,
                access={"mids": {name: oi_classes[name] for name in names}})
            candidate.note("ontology", "Lớp yêu cầu có trong Open Images: "
                           + ", ".join(f"{s} → {t}" for s, t in oi_map.items()) + ".", ok=True, value=1.0)
            candidates.append(candidate)
        return candidates

    # ── Index building (one-time, cached on disk) ────────────────────────────
    def _oi_index(self, mids: dict[str, str]) -> Path:
        digest = hashlib.sha1(json.dumps(sorted(mids.values())).encode()).hexdigest()[:12]
        target = self.cache / "openimages" / f"index-{digest}.json"
        if target.is_file():
            return target
        with _build_lock:
            if target.is_file():
                return target
            by_mid = {mid: name for name, mid in mids.items()}
            images: dict[tuple[str, str], list] = defaultdict(list)
            rejected: set[tuple[str, str]] = set()
            for split, url in OI_BOXES.items():
                path = _download(url, self.cache / "openimages" / f"{split}-annotations-bbox.csv")
                with path.open(encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        name = by_mid.get(row["LabelName"])
                        if not name:
                            continue
                        key = (split, row["ImageID"])
                        if row.get("IsGroupOf") == "1" or row.get("IsDepiction") == "1":
                            rejected.add(key)
                            continue
                        images[key].append([name, float(row["XMin"]), float(row["XMax"]),
                                            float(row["YMin"]), float(row["YMax"])])
            entries = [{"split": split, "id": image_id, "boxes": boxes}
                       for (split, image_id), boxes in images.items() if (split, image_id) not in rejected]
            entries.sort(key=lambda item: item["id"])
            random.Random(2017).shuffle(entries)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(entries), encoding="utf-8")
            return target

    def _coco_zip(self) -> Path:
        shared = self.data_dir / "lab" / "coco2017" / "downloads" / "annotations_trainval2017.zip"
        if shared.is_file():
            return shared
        return _download(COCO_ZIP_URL, shared)

    def _coco_index(self, names: list[str]) -> Path:
        digest = hashlib.sha1(json.dumps(sorted(names)).encode()).hexdigest()[:12]
        target = self.cache / "coco" / f"train2017-{digest}.json"
        if target.is_file():
            return target
        with _build_lock:
            if target.is_file():
                return target
            per_category = self.cache / "coco" / "train2017-categories"
            if not (per_category / "done").is_file():
                with zipfile.ZipFile(self._coco_zip()) as archive, \
                        archive.open("annotations/instances_train2017.json") as handle:
                    data = json.load(io.TextIOWrapper(handle, encoding="utf-8"))
                categories = {item["id"]: item["name"] for item in data["categories"]}
                images = {item["id"]: item for item in data["images"]}
                grouped: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
                crowded: dict[str, set] = defaultdict(set)
                for ann in data["annotations"]:
                    name = categories[ann["category_id"]]
                    if ann.get("iscrowd"):
                        crowded[name].add(ann["image_id"])
                    else:
                        grouped[name][ann["image_id"]].append(ann["bbox"])
                del data
                per_category.mkdir(parents=True, exist_ok=True)
                for name, by_image in grouped.items():
                    rows = [[image_id, images[image_id]["file_name"], images[image_id]["width"],
                             images[image_id]["height"], boxes]
                            for image_id, boxes in by_image.items() if image_id not in crowded[name]]
                    (per_category / f"{name.replace(' ', '_')}.json").write_text(json.dumps(rows), encoding="utf-8")
                (per_category / "done").write_text("ok", encoding="utf-8")
            merged: dict[int, dict] = {}
            for name in names:
                path = per_category / f"{name.replace(' ', '_')}.json"
                for image_id, file_name, width, height, boxes in json.loads(path.read_text(encoding="utf-8")):
                    entry = merged.setdefault(image_id, {"id": image_id, "file": file_name, "w": width,
                                                         "h": height, "boxes": []})
                    entry["boxes"] += [[name, *box] for box in boxes]
            entries = sorted(merged.values(), key=lambda item: item["id"])
            random.Random(2017).shuffle(entries)
            target.write_text(json.dumps(entries), encoding="utf-8")
            return target

    async def inspect(self, http, candidate: SourceCandidate, terms: list[ClassTerms], task_type: str) -> SourceCandidate:
        candidate.inspected = True
        try:
            if candidate.platform == "open_images":
                path = await asyncio.to_thread(self._oi_index, candidate.access["mids"])
            else:
                path = await asyncio.to_thread(self._coco_index, candidate.access["names"])
            count = len(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            candidate.status = "failed"
            candidate.reject(f"Không dựng được chỉ mục nhãn ({type(exc).__name__}).")
            return candidate
        candidate.access["index"] = str(path)
        candidate.image_count = count
        candidate.note("index", f"{count} ảnh có box của lớp yêu cầu (đã bỏ box nhóm/tranh vẽ/crowd).", ok=count > 0)
        if not count:
            candidate.reject("Ontology có lớp này nhưng không có ảnh phù hợp trong phần dữ liệu dùng được.")
        return candidate

    async def fetch(self, http: httpx.AsyncClient, candidate: SourceCandidate, terms: list[ClassTerms],
                    cursor: dict | None, limit: int, exclude: set[str] | None = None) -> FetchResult:
        entries = json.loads(Path(candidate.access["index"]).read_text(encoding="utf-8"))
        position = int((cursor or {}).get("index", 0))
        chosen = []
        while position < len(entries) and len(chosen) < limit:
            entry = entries[position]
            ref = f"{entry.get('split', 'train2017')}/{entry['id']}"
            if not exclude or ref not in exclude:
                chosen.append((ref, entry))
            position += 1

        async def one(ref: str, entry: dict) -> SourceImage:
            if candidate.platform == "open_images":
                url = OI_IMAGE.format(split=entry["split"], id=entry["id"])
                raw = await read_bytes(http, url)
                data, width, height = await asyncio.to_thread(to_jpeg, raw)
                boxes = [box for name, x1, x2, y1, y2 in entry["boxes"]
                         if (box := convert(name, [x1, y1, x2, y2], "xyxy", 1, 1, normalized=True))]
            else:
                url = COCO_IMAGE.format(file=entry["file"])
                raw = await read_bytes(http, url)
                data, width, height = await asyncio.to_thread(to_jpeg, raw)
                boxes = [box for name, *values in entry["boxes"]
                         if (box := convert(name, values, "xywh", entry["w"], entry["h"]))]
            return SourceImage(ref=ref, data=data, boxes=boxes, width=width, height=height,
                               license=candidate.license, origin_url=url)

        results = await asyncio.gather(*(one(ref, entry) for ref, entry in chosen), return_exceptions=True)
        images = [item for item in results if isinstance(item, SourceImage)]
        return FetchResult(images=images, cursor=None if position >= len(entries) else {"index": position},
                           message=f"Đọc {len(images)}/{len(chosen)} ảnh từ {candidate.name}.")

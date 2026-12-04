"""Kaggle datasets: full-text search, file-listing inspection and per-file sampling.

A Kaggle result only counts as an image source after its file list shows photos (or ZIP
archives). Class names come from YOLO data.yaml/classes.txt, small COCO JSON files or
class-named folders, and are matched against the requested classes before any download.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from pathlib import PurePosixPath
from time import monotonic
from urllib.parse import quote

import httpx
import yaml

from src.core.terms import map_labels, mentions
from src.models.requirements import ClassTerms
from src.sources.http import get_json, read_bytes, to_jpeg
from src.sources.models import FetchResult, SourceCandidate, SourceImage
from src.tools.source_sample import annotation_file, read_boxes, read_class_names, sample_archives
from src.vision.boxes import convert

logger = logging.getLogger(__name__)

SEARCH = "https://www.kaggle.com/api/v1/datasets/list"
FILES = "https://api.kaggle.com/v1/datasets/list/{ref}"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/{ref}/{name}"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGE_TAGS = {"computer vision", "image", "images", "object detection", "image classification",
              "yolo", "image segmentation", "cnn", "deep learning"}
GENERIC_DIRS = {"images", "image", "img", "imgs", "train", "test", "val", "valid", "validation", "data",
                "dataset", "photos", "jpeg", "jpg", "png", "labels", "all", "raw", "samples"}
MAX_FILE_PAGES = 15      # The API returns at most 200 files per page.
MAX_LISTED = 3000
COCO_JSON_LIMIT = 20 * 1024 * 1024


def _ref_url(ref: str) -> str:
    return quote(ref, safe="/")


def download_url(ref: str, name: str) -> str:
    return DOWNLOAD.format(ref=_ref_url(ref), name=quote(name, safe=""))


class KaggleAdapter:
    platform = "kaggle"

    def __init__(self) -> None:
        self._coco_cache: dict[str, dict] = {}

    async def search(self, http: httpx.AsyncClient, query: str, task_type: str) -> list[SourceCandidate]:
        try:
            records = await get_json(http, SEARCH, params={"search": query, "page": 1, "sortBy": "relevance"})
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Kaggle search failed for %r (%s)", query, type(exc).__name__)
            return []
        found = []
        for record in records if isinstance(records, list) else []:
            ref = record.get("ref") or record.get("refNullable")
            if not isinstance(ref, str) or not ref or record.get("isPrivate"):
                continue
            tags = [str(tag.get("name", "")).lower() for tag in record.get("tags") or [] if isinstance(tag, dict)]
            found.append(SourceCandidate(
                key=f"kaggle:{ref}", platform="kaggle", dataset_id=ref,
                name=record.get("title") or record.get("titleNullable") or ref,
                url="https://www.kaggle.com/datasets/" + _ref_url(ref),
                description=str(record.get("subtitle") or record.get("subtitleNullable") or "")[:1000],
                tags=tags, license=str(record.get("licenseName") or record.get("licenseNameNullable") or "unknown"),
                downloads=int(record.get("downloadCount") or 0), queries=[query],
                access={"bytes": record.get("totalBytes") or record.get("totalBytesNullable")},
            ))
        return found[:20]

    async def _list_files(self, http, ref: str) -> tuple[list[str], bool]:
        names, token = [], None
        for page in range(MAX_FILE_PAGES):
            params = {"pageSize": 200}
            if token:
                params["pageToken"] = token
            data = await get_json(http, FILES.format(ref=_ref_url(ref)), params=params)
            for item in data.get("datasetFiles") or []:
                name = item.get("name") or item.get("nameNullable")
                if name:
                    names.append(name)
            token = data.get("nextPageToken") or data.get("nextPageTokenNullable")
            if not token or len(names) >= MAX_LISTED:
                break
        return names, not token

    async def inspect(self, http: httpx.AsyncClient, candidate: SourceCandidate, terms: list[ClassTerms],
                      task_type: str) -> SourceCandidate:
        candidate.inspected = True
        candidate.mentions = [t.name for t in terms if mentions(f"{candidate.name} {candidate.description}", t)]
        try:
            files, complete = await self._list_files(http, candidate.dataset_id)
        except (httpx.HTTPError, ValueError) as exc:
            candidate.status = "failed"
            candidate.reject(f"Không đọc được danh sách tệp ({type(exc).__name__}).")
            return candidate
        images = [name for name in files if PurePosixPath(name).suffix.lower() in IMAGE_EXT]
        archives = [name for name in files if name.lower().endswith(".zip")]
        file_set = set(files)
        yolo = [name for name in images[:400] if annotation_file(name, file_set)]
        coco_files = [name for name in files if name.lower().endswith(".json")
                      and ("coco" in name.lower() or "annotation" in name.lower() or "instances" in name.lower())]
        candidate.access.update(mode="files" if images else "zip", images=images[:MAX_LISTED],
                                label_files=[name for name in files if name.endswith(".txt")][:MAX_LISTED],
                                archives=archives[:20], complete_listing=complete)
        if not images and not archives:
            kinds = sorted({PurePosixPath(name).suffix.lower() for name in files} - {""})[:8]
            candidate.has_images = False
            candidate.label_type = "none"
            candidate.reject("Không có tệp ảnh (dataset dạng bảng hoặc văn bản). Định dạng: "
                             + (", ".join(kinds) or "không rõ") + ".")
            return candidate
        candidate.has_images = True if images else None
        candidate.image_count = len(images) if images else None
        candidate.note("files", f"{len(images)}{'+' if not complete else ''} ảnh, {len(archives)} ZIP, "
                       f"{len(yolo)} ảnh mẫu có nhãn YOLO, {len(coco_files)} tệp COCO JSON.", ok=True)

        names: list[str] = []
        has_mapping = any(PurePosixPath(name).name in ("data.yaml", "dataset.yaml", "data.yml") for name in files)
        if yolo or archives or has_mapping:
            names = await self._yolo_names(http, candidate.dataset_id, files)
        # A partial listing often shows images/ before labels/; trust data.yaml and derive label paths.
        guessed = not yolo and not complete and has_mapping and bool(names)
        if yolo or guessed:
            candidate.label_type = "bbox"
            candidate.access["label_format"] = "yolo"
            candidate.access["guess_labels"] = guessed
            if guessed:
                candidate.note("labels", "Danh sách tệp chưa đầy đủ; nhãn YOLO được suy ra từ data.yaml và sẽ "
                               "được kiểm tra khi tải ảnh mẫu.", ok=None)
        elif coco_files:
            coco_names = await self._coco_names(http, candidate.dataset_id, coco_files[0])
            if coco_names is not None:
                candidate.label_type = "bbox"
                candidate.access.update(label_format="coco", coco_files=coco_files[:6])
                names = coco_names
        if not names and images:
            folders = self._folder_classes(images)
            if folders and map_labels(folders, terms):
                candidate.label_type = "class_label"
                candidate.access["label_format"] = "folders"
                names = folders
        if candidate.label_type == "unknown":
            candidate.label_type = "none" if images else "unknown"
        candidate.class_names = names[:200]
        if names:
            candidate.class_map = map_labels(names, terms)
            preview = ", ".join(names[:12]) + ("…" if len(names) > 12 else "")
            if candidate.class_map:
                pairs = ", ".join(f"{s} → {t}" for s, t in candidate.class_map.items())
                candidate.note("class_match", f"Nhãn nguồn khớp lớp yêu cầu: {pairs}.", ok=True, value=1.0)
            else:
                candidate.note("class_match", f"Nhãn nguồn ({len(names)} lớp: {preview}) không có lớp yêu cầu.",
                               ok=False, value=0.0)
        elif candidate.label_type == "bbox":
            candidate.note("labels", "Có nhãn bbox nhưng không đọc được tên lớp.", ok=None)
        return candidate

    async def _yolo_names(self, http, ref: str, files: list[str]) -> list[str]:
        mappings = sorted((name for name in files if PurePosixPath(name).name in
                           ("data.yaml", "dataset.yaml", "data.yml", "classes.txt") or name.endswith(".names")),
                          key=lambda name: (name.count("/"), name))
        for name in mappings[:3]:
            try:
                parsed = read_class_names(await read_bytes(http, download_url(ref, name), 65536), name)
            except (httpx.HTTPError, ValueError, yaml.YAMLError, UnicodeDecodeError):
                continue
            if parsed:
                return [parsed[index] for index in sorted(parsed)]
        return []

    async def _coco(self, http, ref: str, name: str) -> dict | None:
        key = f"{ref}/{name}"
        if key not in self._coco_cache:
            try:
                data = json.loads(await read_bytes(http, download_url(ref, name), COCO_JSON_LIMIT))
            except (httpx.HTTPError, ValueError, UnicodeDecodeError):
                return None
            if not isinstance(data, dict) or "images" not in data or "annotations" not in data:
                return None
            categories = {item["id"]: str(item["name"]) for item in data.get("categories") or []
                          if isinstance(item, dict) and "id" in item and "name" in item}
            folder = str(PurePosixPath(name).parent)
            images = {}
            for item in data["images"]:
                path = item.get("file_name", "")
                full = path if folder in (".", "") else f"{folder}/{path}"
                images[item.get("id")] = {"file": full, "w": item.get("width"), "h": item.get("height"), "boxes": []}
            for ann in data["annotations"]:
                entry = images.get(ann.get("image_id"))
                if entry is not None and isinstance(ann.get("bbox"), list) and not ann.get("iscrowd"):
                    entry["boxes"].append((categories.get(ann.get("category_id"), str(ann.get("category_id"))), ann["bbox"]))
            if len(self._coco_cache) > 4:
                self._coco_cache.pop(next(iter(self._coco_cache)))
            self._coco_cache[key] = {"names": list(categories.values()),
                                     "by_file": {entry["file"]: entry for entry in images.values()}}
        return self._coco_cache[key]

    async def _coco_names(self, http, ref: str, name: str) -> list[str] | None:
        data = await self._coco(http, ref, name)
        return data["names"] if data else None

    @staticmethod
    def _folder_classes(images: list[str]) -> list[str]:
        folders = []
        for name in images:
            parent = PurePosixPath(name).parent.name
            if parent and parent.lower() not in GENERIC_DIRS:
                folders.append(parent)
        unique = list(dict.fromkeys(folders))
        return unique if 1 < len(unique) <= 500 else []

    async def fetch(self, http: httpx.AsyncClient, candidate: SourceCandidate, terms: list[ClassTerms],
                    cursor: dict | None, limit: int, exclude: set[str] | None = None) -> FetchResult:
        exclude = exclude or set()
        if candidate.access.get("mode") == "zip":
            return await self._fetch_zip(candidate, limit, exclude)
        images = candidate.access.get("images") or []
        position = int((cursor or {}).get("index", 0))
        chosen = []
        while position < len(images) and len(chosen) < limit:
            if images[position] not in exclude:
                chosen.append(images[position])
            position += 1
        files = set(images) | set(candidate.access.get("label_files") or [])
        label_format = candidate.access.get("label_format")
        names = {index: name for index, name in enumerate(candidate.class_names)}
        coco_by_file = {}
        if label_format == "coco":
            for name in candidate.access.get("coco_files", []):
                data = await self._coco(http, candidate.dataset_id, name)
                if data:
                    coco_by_file.update(data["by_file"])

        async def one(name: str) -> SourceImage:
            raw = await read_bytes(http, download_url(candidate.dataset_id, name))
            data, width, height = await asyncio.to_thread(to_jpeg, raw)
            boxes, class_label = [], None
            if label_format == "yolo":
                label = annotation_file(name, files)
                if not label and candidate.access.get("guess_labels"):
                    direct = str(PurePosixPath(name).with_suffix(".txt"))
                    label = "/".join("labels" if part == "images" else part for part in direct.split("/"))
                if label:
                    try:
                        boxes = read_boxes(await read_bytes(http, download_url(candidate.dataset_id, label), 512000), names)
                    except (httpx.HTTPError, ValueError):
                        boxes = []
            elif label_format == "coco" and name in coco_by_file:
                entry = coco_by_file[name]
                source_w, source_h = entry["w"] or width, entry["h"] or height
                boxes = [box for label, values in entry["boxes"]
                         if (box := convert(label, values, "xywh", source_w, source_h))]
            elif label_format == "folders":
                class_label = PurePosixPath(name).parent.name
            return SourceImage(ref=name, data=data, boxes=boxes, class_label=class_label, width=width,
                               height=height, license=candidate.license, origin_url=candidate.url)

        results = await asyncio.gather(*(one(name) for name in chosen), return_exceptions=True)
        fetched = [item for item in results if isinstance(item, SourceImage)]
        failures = len(chosen) - len(fetched)
        return FetchResult(images=fetched, cursor=None if position >= len(images) else {"index": position},
                           message=f"Đọc {len(fetched)}/{len(chosen)} ảnh từ Kaggle"
                                   + (f", {failures} tệp lỗi." if failures else "."))

    async def _fetch_zip(self, candidate: SourceCandidate, limit: int, exclude: set[str]) -> FetchResult:
        archives = [(name, download_url(candidate.dataset_id, name)) for name in candidate.access.get("archives", [])]
        found, message = await asyncio.to_thread(sample_archives, archives, exclude, limit, monotonic() + 90)
        images = []
        for item in found:
            data, width, height = await asyncio.to_thread(to_jpeg, item["data"])
            images.append(SourceImage(ref=item["file"], data=data, boxes=item["boxes"], width=width, height=height,
                                      license=candidate.license, origin_url=candidate.url))
        return FetchResult(images=images, cursor={"zip": True} if images else None, message=message)


def prior(candidate: SourceCandidate, task_type: str) -> float:
    tags = set(candidate.tags)
    score = 0.0
    if tags & IMAGE_TAGS:
        score += 1.5
    task_tag = {"object_detection": "object detection", "classification": "image classification",
                "segmentation": "image segmentation"}.get(task_type)
    if task_tag and task_tag in tags:
        score += 1.0
    text = f"{candidate.name} {candidate.description}".lower()
    if any(word in text for word in ("yolo", "detection", "image", "photo", "classification", "segmentation")):
        score += 0.5
    if tags & {"tabular", "text", "nlp", "time series", "audio"} and not tags & IMAGE_TAGS:
        score -= 2.0
    score += 0.1 * math.log10(1 + candidate.downloads)
    return score

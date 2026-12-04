"""Hugging Face Hub datasets: tag-filtered search, schema inspection and row-level sampling.

Search uses the Hub API (which only matches repository names), restricted by task or image
modality tags. Inspection reads the dataset-viewer schema to learn whether there is an image
column, which label structure exists and the real class names. Images and boxes are then read
page by page from the viewer's /rows endpoint, so parquet-only datasets work too.
"""
from __future__ import annotations

import asyncio
import logging
import math
from pathlib import PurePosixPath
from urllib.parse import quote

import httpx

from src.core.terms import map_labels, mentions
from src.models.requirements import ClassTerms
from src.sources.http import get_json, read_bytes, to_jpeg
from src.sources.models import FetchResult, SourceCandidate, SourceImage
from src.vision.boxes import convert, guess_format

logger = logging.getLogger(__name__)

HUB = "https://huggingface.co/api/datasets"
VIEWER = "https://datasets-server.huggingface.co"
HF_TASK = {
    "object_detection": "object-detection",
    "classification": "image-classification",
    "segmentation": "image-segmentation",
    "keypoint": "keypoint-detection",
}
BBOX_KEYS = ("bbox", "bboxes", "box", "boxes")
CATEGORY_KEYS = ("category", "categories", "label", "labels", "category_id", "class", "classes", "name")
MASK_NAMES = ("mask", "masks", "segmentation", "annotation", "label", "seg")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PAGE = 100


def _unwrap(spec):
    """Strip list wrappers from a datasets feature spec: returns (is_list, inner spec)."""
    is_list = False
    while True:
        if isinstance(spec, list) and spec:
            spec, is_list = spec[0], True
        elif isinstance(spec, dict) and spec.get("_type") in ("Sequence", "List", "LargeList"):
            spec, is_list = spec.get("feature"), True
        else:
            return is_list, spec


def _class_names(spec) -> tuple[list[str] | None, str]:
    """Names of a category feature, plus its value kind ('names', 'string', 'int', 'other')."""
    _, inner = _unwrap(spec)
    if isinstance(inner, dict) and inner.get("_type") == "ClassLabel":
        return [str(name) for name in inner.get("names") or []], "names"
    if isinstance(inner, dict) and inner.get("_type") == "Value":
        dtype = str(inner.get("dtype", ""))
        return None, "string" if "string" in dtype else "int" if "int" in dtype else "other"
    return None, "other"


def parse_schema(features: dict) -> dict:
    """Describe an image dataset schema: image column, label type, label location, class names."""
    schema = {"image_col": None, "label_type": "none", "names": None, "name_kind": None,
              "objects_col": None, "bbox_key": None, "category_key": None, "label_col": None,
              "width_col": None, "height_col": None}
    images = [name for name, spec in features.items()
              if isinstance(spec, dict) and spec.get("_type") == "Image"]
    if not images:
        return schema
    preferred = [name for name in images if name.lower() in ("image", "img", "images", "photo", "pixel_values")]
    schema["image_col"] = (preferred or images)[0]
    for name in ("width", "height"):
        if name in features:
            schema[f"{name}_col"] = name

    for name, spec in features.items():
        _, inner = _unwrap(spec)
        if isinstance(inner, dict) and "_type" not in inner:
            keys = {key.lower(): key for key in inner}
            bbox_key = next((keys[key] for key in BBOX_KEYS if key in keys), None)
            category_key = next((keys[key] for key in CATEGORY_KEYS if key in keys), None)
            if bbox_key:
                names, kind = _class_names(inner[category_key]) if category_key else (None, "other")
                schema.update(label_type="bbox", objects_col=name, bbox_key=bbox_key,
                              category_key=category_key, names=names, name_kind=kind)
                return schema

    for name, spec in features.items():
        if name == schema["image_col"]:
            continue
        if isinstance(spec, dict) and spec.get("_type") == "ClassLabel":
            schema.update(label_type="class_label", label_col=name, names=[str(n) for n in spec.get("names") or []],
                          name_kind="names")
            return schema
    if any(name.lower() in MASK_NAMES for name in images if name != schema["image_col"]):
        schema["label_type"] = "mask"
        return schema
    for name, spec in features.items():
        if name.lower() in ("label", "labels", "class", "category") and isinstance(spec, dict) \
                and spec.get("_type") == "Value" and "string" in str(spec.get("dtype")):
            schema.update(label_type="class_label", label_col=name, names=None, name_kind="string")
            return schema
    return schema


def _objects(value) -> list[dict]:
    """Rows store objects either as a list of dicts or as a dict of parallel lists."""
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        columns = {key: column for key, column in value.items() if isinstance(column, list)}
        if not columns:
            return []
        length = min(len(column) for column in columns.values())
        return [{key: column[index] for key, column in columns.items()} for index in range(length)]
    return []


def _label_text(value, names: list[str] | None) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if names and 0 <= value < len(names):
            return names[value]
        return str(value)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


class HuggingFaceAdapter:
    platform = "huggingface"

    async def search(self, http: httpx.AsyncClient, query: str, task_type: str) -> list[SourceCandidate]:
        filters = [f"task_categories:{HF_TASK.get(task_type, 'object-detection')}", "modality:image", None]
        found: dict[str, SourceCandidate] = {}
        for flt in filters:
            params = {"search": query, "limit": 30, "full": "true"}
            if flt:
                params["filter"] = flt
            try:
                records = await get_json(http, HUB, params=params)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("HF search failed for %r (%s)", query, type(exc).__name__)
                continue
            for record in records if isinstance(records, list) else []:
                dataset_id = record.get("id")
                if not isinstance(dataset_id, str) or record.get("private") or record.get("disabled"):
                    continue
                candidate = found.get(dataset_id)
                if candidate is None:
                    tags = [str(tag) for tag in record.get("tags") or []]
                    card = record.get("cardData") or {}
                    license_name = card.get("license") or next(
                        (tag[8:] for tag in tags if tag.startswith("license:")), "unknown")
                    candidate = SourceCandidate(
                        key=f"huggingface:{dataset_id}", platform="huggingface", dataset_id=dataset_id,
                        name=dataset_id, url="https://huggingface.co/datasets/" + quote(dataset_id, safe="/"),
                        description=str(record.get("description") or "")[:2000], tags=tags,
                        license=str(license_name if not isinstance(license_name, list) else license_name[0]),
                        downloads=int(record.get("downloads") or 0), queries=[query],
                        access={"gated": bool(record.get("gated")), "filters": []},
                    )
                    found[dataset_id] = candidate
                candidate.access["filters"].append(flt or "none")
        return list(found.values())

    async def inspect(self, http: httpx.AsyncClient, candidate: SourceCandidate, terms: list[ClassTerms],
                      task_type: str) -> SourceCandidate:
        candidate.inspected = True
        candidate.mentions = [t.name for t in terms if mentions(f"{candidate.name} {candidate.description}", t)]
        if candidate.access.get("gated"):
            candidate.note("access", "Dataset yêu cầu đăng nhập hoặc chấp nhận điều khoản trên Hugging Face.", ok=False)
        try:
            info = await get_json(http, f"{VIEWER}/info", params={"dataset": candidate.dataset_id})
        except httpx.HTTPStatusError as exc:
            info = {"error": f"HTTP {exc.response.status_code}"}
        except (httpx.HTTPError, ValueError) as exc:
            info = {"error": type(exc).__name__}
        if "error" in info or not info.get("dataset_info"):
            return await self._inspect_files(http, candidate, terms)

        configs = info["dataset_info"]
        config_name = "default" if "default" in configs else None
        for name, config in configs.items():
            if config_name is None and parse_schema(config.get("features") or {})["image_col"]:
                config_name = name
        config_name = config_name or next(iter(configs))
        config = configs[config_name]
        schema = parse_schema(config.get("features") or {})
        splits = {name: int(split.get("num_examples") or 0) for name, split in (config.get("splits") or {}).items()}
        order = sorted(splits, key=lambda name: ("train" not in name, name))
        candidate.image_count = sum(splits.values()) or None
        candidate.access.update(mode="rows", config=config_name, splits=[[name, splits[name]] for name in order],
                                schema=schema)
        if not schema["image_col"]:
            # YOLO repos uploaded as loose files often get a text-only viewer schema built from the
            # label .txt files; the file list decides whether the repo really has photos.
            candidate.note("schema", "Viewer không thấy cột ảnh; kiểm tra danh sách tệp.", ok=None)
            return await self._inspect_files(http, candidate, terms)
        candidate.has_images = True
        candidate.label_type = schema["label_type"]
        candidate.note("schema", f"Cột ảnh '{schema['image_col']}', kiểu nhãn {schema['label_type']}, "
                       f"{candidate.image_count or '?'} ảnh trong config '{config_name}'.", ok=True)
        if schema["label_type"] in ("bbox", "class_label") and schema["name_kind"] in ("string", "int"):
            await self._names_from_rows(http, candidate)
        elif schema["names"] is not None:
            candidate.class_names = schema["names"][:200]
        self._map_classes(candidate, terms)
        return candidate

    def _map_classes(self, candidate: SourceCandidate, terms: list[ClassTerms]) -> None:
        if not candidate.class_names:
            if candidate.label_type in ("bbox", "class_label"):
                candidate.note("labels", "Không đọc được tên lớp của nhãn nguồn.", ok=None)
            return
        candidate.class_map = map_labels(candidate.class_names, terms)
        preview = ", ".join(candidate.class_names[:12]) + ("…" if len(candidate.class_names) > 12 else "")
        if candidate.class_map:
            pairs = ", ".join(f"{source} → {target}" for source, target in candidate.class_map.items())
            candidate.note("class_match", f"Nhãn nguồn khớp lớp yêu cầu: {pairs}.", ok=True, value=1.0)
        else:
            candidate.note("class_match", f"Nhãn nguồn ({len(candidate.class_names)} lớp: {preview}) "
                           "không có lớp yêu cầu.", ok=False, value=0.0)

    async def _names_from_rows(self, http, candidate: SourceCandidate) -> None:
        try:
            result = await self.fetch(http, candidate, [], {"split": 0, "offset": 0}, limit=0, rows_only=True)
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            candidate.note("labels", f"Không đọc được dòng mẫu để lấy tên lớp ({type(exc).__name__}).", ok=None)
            return
        candidate.class_names = list(dict.fromkeys(result.message.split("\x1f")))[:200] if result.message else []

    async def _inspect_files(self, http, candidate: SourceCandidate, terms: list[ClassTerms]) -> SourceCandidate:
        """Datasets without a viewer schema: look for loose images, ZIP archives and YOLO labels."""
        try:
            metadata = await get_json(http, f"{HUB}/{quote(candidate.dataset_id, safe='/')}")
        except (httpx.HTTPError, ValueError) as exc:
            candidate.status = "failed"
            candidate.reject(f"Không đọc được thông tin dataset ({type(exc).__name__}).")
            return candidate
        files = [item.get("rfilename", "") for item in metadata.get("siblings") or []]
        images = [name for name in files if PurePosixPath(name).suffix.lower() in IMAGE_EXT]
        archives = [name for name in files if name.lower().endswith(".zip")]
        labels = [name for name in files if name.endswith(".txt") and "/labels/" in f"/{name}"]
        candidate.access.update(mode="files", revision=metadata.get("sha") or "main")
        if not images and not archives:
            kinds = sorted({PurePosixPath(name).suffix.lower() for name in files} - {""})[:8]
            candidate.has_images = False
            candidate.reject("Không có tệp ảnh hoặc ZIP. Định dạng: " + (", ".join(kinds) or "không rõ") + ".")
            return candidate
        candidate.has_images = True if images else None
        candidate.image_count = len(images) or None
        candidate.label_type = "bbox" if labels else "none" if images else "unknown"
        candidate.note("files", f"{len(images)} ảnh rời, {len(archives)} tệp ZIP, {len(labels)} tệp nhãn YOLO.", ok=True)
        yaml_files = [name for name in files if PurePosixPath(name).name in ("data.yaml", "dataset.yaml", "classes.txt")]
        if yaml_files:
            from src.tools.source_sample import read_class_names
            revision = quote(candidate.access["revision"], safe="")
            url = f"https://huggingface.co/datasets/{quote(candidate.dataset_id, safe='/')}/resolve/{revision}/" \
                  + quote(yaml_files[0], safe="/")
            try:
                names = read_class_names(await read_bytes(http, url, 65536), yaml_files[0])
                candidate.class_names = [names[index] for index in sorted(names)]
            except (httpx.HTTPError, ValueError, Exception) as exc:  # noqa: BLE001 - YAML errors vary
                candidate.note("labels", f"Không đọc được {yaml_files[0]} ({type(exc).__name__}).", ok=None)
        self._map_classes(candidate, terms)
        return candidate

    async def fetch(self, http: httpx.AsyncClient, candidate: SourceCandidate, terms: list[ClassTerms],
                    cursor: dict | None, limit: int, exclude: set[str] | None = None,
                    rows_only: bool = False) -> FetchResult:
        if candidate.access.get("mode") == "files":
            return await self._fetch_files(candidate, cursor, limit, exclude or set())
        schema = candidate.access["schema"]
        splits = candidate.access.get("splits") or []
        cursor = dict(cursor or {"split": 0, "offset": 0})
        pending: list[dict] = []   # Rows chosen on this call; images are downloaded after paging.
        label_texts: list[str] = []
        pages = 0
        while cursor["split"] < len(splits) and (rows_only or len(pending) < limit) and pages < 6:
            split, total = splits[cursor["split"]]
            offset = cursor["offset"]
            length = PAGE if rows_only else min(PAGE, max(limit - len(pending), 1) * 2)
            if cursor.get("first_rows"):
                # Very large datasets cannot be paged by the viewer; only the first rows are served.
                rows = (await self._first_rows(http, candidate, split))[offset:]
                last_page = True
            else:
                rows = await self._rows(http, candidate, split, offset, length)
                last_page = False
                if rows is None:
                    if offset == 0:
                        cursor["first_rows"] = True
                        continue
                    rows = []
            pages += 1
            if not rows:
                cursor = {"split": cursor["split"] + 1, "offset": 0}
                continue
            if schema["label_type"] == "bbox" and not candidate.access.get("bbox_format"):
                self._decide_format(candidate, rows)
            consumed = 0
            for row_index, row in rows:
                if not rows_only and len(pending) >= limit:
                    break
                consumed += 1
                if rows_only:
                    label_texts.extend(self._labels_in_row(schema, row))
                    continue
                ref = f"{candidate.access.get('config')}/{split}/{row_index}"
                if exclude and ref in exclude:
                    continue
                pending.append(row | {"__ref": ref})
            cursor["offset"] = offset + consumed
            finished_page = consumed == len(rows)
            if finished_page and (last_page or len(rows) < length or (total and cursor["offset"] >= total)):
                cursor = {"split": cursor["split"] + 1, "offset": 0}
            if rows_only:
                break
        if rows_only:
            return FetchResult(message="\x1f".join(label_texts))
        downloaded = await asyncio.gather(*(self._image(http, candidate, row) for row in pending),
                                          return_exceptions=True)
        result = [item for item in downloaded if isinstance(item, SourceImage)]
        done = cursor["split"] >= len(splits)
        return FetchResult(images=result, cursor=None if done else cursor,
                           message=f"Đọc {len(result)}/{len(pending)} ảnh từ {candidate.dataset_id}.")

    async def _rows(self, http, candidate, split: str, offset: int, length: int):
        params = {"dataset": candidate.dataset_id, "config": candidate.access["config"], "split": split,
                  "offset": offset, "length": length}
        try:
            data = await get_json(http, f"{VIEWER}/rows", params=params)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (400, 404, 422, 500, 501):
                return None
            raise
        if "error" in data:
            return None
        return [(item.get("row_idx", offset + i), item.get("row") or {}) for i, item in enumerate(data.get("rows") or [])]

    async def _first_rows(self, http, candidate, split: str):
        params = {"dataset": candidate.dataset_id, "config": candidate.access["config"], "split": split}
        try:
            data = await get_json(http, f"{VIEWER}/first-rows", params=params)
        except httpx.HTTPError:
            return []
        return [(item.get("row_idx", i), item.get("row") or {}) for i, item in enumerate(data.get("rows") or [])]

    def _labels_in_row(self, schema: dict, row: dict) -> list[str]:
        if schema["label_type"] == "bbox":
            objects = _objects(row.get(schema["objects_col"]))
            return [text for item in objects
                    if (text := _label_text(item.get(schema["category_key"]), schema["names"]))]
        if schema["label_type"] == "class_label":
            text = _label_text(row.get(schema["label_col"]), schema["names"])
            return [text] if text else []
        return []

    def _size(self, schema: dict, row: dict) -> tuple[int | None, int | None]:
        image = row.get(schema["image_col"]) or {}
        width = image.get("width") if isinstance(image, dict) else None
        height = image.get("height") if isinstance(image, dict) else None
        width = width or (row.get(schema["width_col"]) if schema["width_col"] else None)
        height = height or (row.get(schema["height_col"]) if schema["height_col"] else None)
        return (int(width) if width else None), (int(height) if height else None)

    def _decide_format(self, candidate: SourceCandidate, rows) -> None:
        schema = candidate.access["schema"]
        samples = []
        for _, row in rows:
            width, height = self._size(schema, row)
            for item in _objects(row.get(schema["objects_col"])):
                box = item.get(schema["bbox_key"])
                if isinstance(box, list) and len(box) == 4 and width and height:
                    samples.append(([float(v) for v in box], float(width), float(height)))
        if not samples:
            return
        fmt, normalized, reason = guess_format(samples)
        candidate.access["bbox_format"] = fmt
        candidate.access["bbox_normalized"] = normalized
        candidate.note("bbox_format", f"Định dạng bbox: {fmt}{' (chuẩn hóa 0..1)' if normalized else ''}. {reason}")

    async def _image(self, http, candidate: SourceCandidate, row: dict) -> SourceImage:
        schema = candidate.access["schema"]
        cell = row.get(schema["image_col"]) or {}
        url = cell.get("src") if isinstance(cell, dict) else None
        if not url:
            raise ValueError("Row has no image URL.")
        raw = await read_bytes(http, url)
        data, stored_w, stored_h = await asyncio.to_thread(to_jpeg, raw)
        width, height = self._size(schema, row)
        width, height = width or stored_w, height or stored_h
        boxes, class_label = [], None
        if schema["label_type"] == "bbox":
            fmt = candidate.access.get("bbox_format", "xywh")
            normalized = candidate.access.get("bbox_normalized", False)
            for item in _objects(row.get(schema["objects_col"])):
                label = _label_text(item.get(schema["category_key"]), schema["names"]) if schema["category_key"] else "object"
                values = item.get(schema["bbox_key"])
                if label and isinstance(values, list) and len(values) == 4:
                    box = convert(label, values, fmt, width, height, normalized)
                    if box:
                        boxes.append(box)
        elif schema["label_type"] == "class_label":
            class_label = _label_text(row.get(schema["label_col"]), schema["names"])
        return SourceImage(ref=row["__ref"], data=data, boxes=boxes, class_label=class_label,
                           width=stored_w, height=stored_h, license=candidate.license,
                           origin_url=candidate.url)

    async def _fetch_files(self, candidate: SourceCandidate, cursor, limit: int, exclude: set[str]) -> FetchResult:
        from src.tools.source_sample import get_sample

        images, message = await get_sample("huggingface", candidate.dataset_id, exclude=exclude, limit=limit)
        result = []
        for item in images:
            data, width, height = await asyncio.to_thread(to_jpeg, item["data"])
            result.append(SourceImage(ref=item["file"], data=data, boxes=item["boxes"], width=width, height=height,
                                      license=candidate.license, origin_url=candidate.url))
        return FetchResult(images=result, cursor=None if not result else {"files": True}, message=message)


def prior(candidate: SourceCandidate, task_type: str) -> float:
    """Cheap pre-inspection ranking from tags and name, so inspection budget goes to likely sources."""
    tags = set(candidate.tags)
    score = 0.0
    if f"task_categories:{HF_TASK.get(task_type, '')}" in tags:
        score += 2.0
    if "modality:image" in tags or "modality:image" in candidate.access.get("filters", []):
        score += 1.0
    if {"modality:tabular", "modality:audio", "modality:video"} & tags and "modality:image" not in tags:
        score -= 2.0
    score += 0.15 * math.log10(1 + candidate.downloads)
    return score

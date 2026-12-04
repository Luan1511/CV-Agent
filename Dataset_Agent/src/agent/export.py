"""Write an immutable, versioned dataset (COCO / YOLO / CSV / ImageFolder) with a manifest.

Splits are 70/15/15 by *group*, not by photo: photos from the same source whose coarse pHash
matches (bursts, video frames, re-uploads) share a group, so near-identical photos never end up
on both sides of train/test.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from src.vision.boxes import to_xywh_abs
from src.vision.hashing import from_signed

SPLITS = (("train", 0.70), ("val", 0.85), ("test", 1.0))


def group_of(item: dict) -> str:
    coarse = (from_signed(item["phash"]) >> 40) if item.get("phash") is not None else item["sha"]
    return f"{item['source_key']}|{coarse}"


def split_of(group: str) -> str:
    value = int(hashlib.sha1(group.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return next(name for name, upper in SPLITS if value <= upper)


def _place(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def export_version(store, run_id: str, spec, fmt: str) -> tuple[int, str, dict]:
    items = store.items(run_id, status="accepted", limit=10**9)
    version = store.next_version(run_id)
    root = store.files / run_id / "versions" / f"v{version}"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    classes = list(spec.classes)
    class_ids = {name: index for index, name in enumerate(classes)}
    by_split: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        item["split"] = split_of(group_of(item))
        item["file"] = f"{item['sha'][:16]}.jpg"
        by_split[item["split"]].append(item)

    def image_source(item):
        return store.files / item["path"]

    if fmt == "COCO":
        categories = [{"id": index + 1, "name": name} for index, name in enumerate(classes)]
        for split, rows in by_split.items():
            images, annotations = [], []
            for number, item in enumerate(rows, start=1):
                _place(image_source(item), root / split / "images" / item["file"])
                images.append({"id": number, "file_name": item["file"], "width": item["width"], "height": item["height"]})
                for box in item["boxes"]:
                    if box["label"] not in class_ids:
                        continue
                    x, y, w, h = to_xywh_abs(box, item["width"], item["height"])
                    annotations.append({"id": len(annotations) + 1, "image_id": number,
                                        "category_id": class_ids[box["label"]] + 1, "bbox": [x, y, w, h],
                                        "area": round(w * h, 2), "iscrowd": 0})
            (root / split / "annotations.json").write_text(json.dumps(
                {"images": images, "annotations": annotations, "categories": categories}), encoding="utf-8")
    elif fmt == "YOLO":
        for split, rows in by_split.items():
            for item in rows:
                _place(image_source(item), root / "images" / split / item["file"])
                lines = [f"{class_ids[b['label']]} {b['x']:.6f} {b['y']:.6f} {b['w']:.6f} {b['h']:.6f}"
                         for b in item["boxes"] if b["label"] in class_ids]
                label = root / "labels" / split / item["file"].replace(".jpg", ".txt")
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        (root / "data.yaml").write_text(
            "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
            + "".join(f"  {index}: {json.dumps(name)}\n" for index, name in enumerate(classes)), encoding="utf-8")
    elif fmt == "CSV":
        with (root / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["file", "label", "split"])
            for split, rows in by_split.items():
                for item in rows:
                    _place(image_source(item), root / "images" / item["file"])
                    writer.writerow([f"images/{item['file']}", item["class_label"] or "", split])
    else:   # ImageFolder
        for split, rows in by_split.items():
            for item in rows:
                _place(image_source(item), root / split / (item["class_label"] or "unknown") / item["file"])

    per_class = Counter(name for item in items for name in item["classes"])
    summary = {
        "images": len(items), "splits": {name: len(by_split.get(name, [])) for name, _ in SPLITS},
        "per_class": dict(per_class), "boxes": sum(len(item["boxes"]) for item in items),
        "label_methods": dict(Counter(item["label_method"] for item in items)),
        "sources": dict(Counter(item["source_key"] for item in items)),
    }
    manifest = {
        "run_id": run_id, "version": version, "format": fmt, "task_type": spec.task_type, "classes": classes,
        "split_rule": "70/15/15 by group = source + coarse pHash (top 24 bits)", "summary": summary,
        "items": [{"file": item["file"], "split": item["split"], "source": item["source_key"], "ref": item["ref"],
                   "license": item["license"], "origin_url": item["origin_url"], "label_method": item["label_method"],
                   "detector_disagreement": item["disagreement"]} for item in items],
    }
    (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    archive = root.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(root))
    relative = str(root.relative_to(store.files))
    store.add_version(run_id, fmt, relative, summary)
    return version, relative, summary

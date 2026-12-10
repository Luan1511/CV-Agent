"""Build the VisDrone2019-DET split for the practical experiment (RESEARCH_DOMAIN=visdrone).

VisDrone2019-DET (Zhu et al., AISKYEYE, academic use): drone images of Chinese cities with
exhaustive human boxes. Vehicle classes are kept and merged into 6 (car+van, tricycle+awning-
tricycle); pedestrians/people are not targets. "Ignored regions" (score 0) and "others" become
crowd regions of every class, so neither COCOeval nor label_quality counts boxes inside them.

* pool: ``--pool`` images sampled from VisDrone2019-DET-train
* test: every VisDrone2019-DET-val image (548), fixed for every run
Archives come from the Ultralytics asset release; downloads go to a fresh folder and are only read.

    RESEARCH_DOMAIN=visdrone research/run.sh research.prepare_visdrone --pool 2000
"""
from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path

from PIL import Image

from research.common import CATEGORIES, CATEGORY_ID, DOMAIN, WORK, gt_test_file, gt_train_file, paths, save_json

ASSETS = "https://github.com/ultralytics/assets/releases/download/v0.0.0"
SOURCE = {1: None, 2: None, 3: "bicycle", 4: "car", 5: "car", 6: "truck", 7: "tricycle", 8: "tricycle",
          9: "bus", 10: "motorcycle"}
IGNORE = {0, 11}
SEED = 2026


def fetch_zip(name: str) -> Path:
    from download_coco_lab import download

    target = WORK / "downloads" / name
    download(f"{ASSETS}/{name}", target)
    return target


def read_split(archive: Path, split: str, chosen: int | None, rng: random.Random) -> dict:
    root = paths()["images"] / split
    with zipfile.ZipFile(archive) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".jpg") and "/images/" in n)
        if chosen:
            names = sorted(rng.sample(names, chosen))
        images, annotations = [], []
        for image_id, name in enumerate(names, 1 if split == "val" else 100001):
            stem = Path(name).stem
            target = root / f"{stem}.jpg"
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(name) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
            with Image.open(target) as image:
                width, height = image.size
            images.append({"id": image_id, "file_name": f"{split}/{stem}.jpg", "width": width, "height": height})
            label = name.replace("/images/", "/annotations/").rsplit(".", 1)[0] + ".txt"
            for line in zf.read(label).decode().splitlines():
                parts = [p for p in line.strip().split(",") if p != ""]
                if len(parts) < 6:
                    continue
                x, y, w, h, score, category = (int(v) for v in parts[:6])
                if w <= 0 or h <= 0:
                    continue
                if category in IGNORE or score == 0:
                    for cat in CATEGORIES:          # an ignored region of every class
                        annotations.append({"image_id": image_id, "category_id": cat["id"], "bbox": [x, y, w, h],
                                            "area": w * h, "iscrowd": 1})
                elif SOURCE.get(category):
                    annotations.append({"image_id": image_id, "category_id": CATEGORY_ID[SOURCE[category]],
                                        "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
    for index, ann in enumerate(annotations, 1):
        ann["id"] = index
    return {"info": {"source": f"VisDrone2019-DET-{split}", "license": "VisDrone (academic use)"},
            "images": images, "categories": CATEGORIES, "annotations": annotations}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=int, default=2000)
    args = parser.parse_args()
    if DOMAIN != "visdrone":
        parser.exit(2, "Set RESEARCH_DOMAIN=visdrone\n")
    rng = random.Random(SEED)
    for split, zip_name, count, target in (("train", "VisDrone2019-DET-train.zip", args.pool, gt_train_file()),
                                           ("val", "VisDrone2019-DET-val.zip", None, gt_test_file())):
        print(f"{split}: downloading {zip_name}", flush=True)
        data = read_split(fetch_zip(zip_name), split, count, rng)
        boxes = sum(1 for a in data["annotations"] if not a["iscrowd"])
        print(f"{split}: {len(data['images'])} images, {boxes} boxes", flush=True)
        save_json(target, data)
    print(f"Saved {gt_train_file()} and {gt_test_file()}")


if __name__ == "__main__":
    main()

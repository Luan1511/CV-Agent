"""Build the fixed experiment split from the official COCO 2017 annotations.

* train: ``--train-images`` train2017 images, sampled round-robin per class so the rarer classes
  are not swamped by cars; every annotation of the six classes is kept as ground truth.
* test: every val2017 image with a non-crowd box of the six classes (crowd boxes are kept so
  COCOeval can ignore them). The test set never changes between runs.

    python -m research.prepare_coco --train-images 2000
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

from research.common import CATEGORIES, CATEGORY_ID, CLASSES, COCO_DOWNLOADS, gt_test_file, gt_train_file, paths, save_json

COCO_HOST = "https://s3.amazonaws.com/images.cocodataset.org"
SEED = 2026


def read_split(archive: ZipFile, split: str) -> dict:
    with archive.open(f"annotations/instances_{split}.json") as source:
        return json.load(source)


def subset(coco: dict, split: str, image_ids: set[int]) -> dict:
    names = {item["id"]: item["name"] for item in coco["categories"]}
    images = sorted((item for item in coco["images"] if item["id"] in image_ids), key=lambda item: item["id"])
    for item in images:
        item["file_name"] = f"{split}/{item['file_name']}"
    annotations = [
        {"id": ann["id"], "image_id": ann["image_id"], "category_id": CATEGORY_ID[names[ann["category_id"]]],
         "bbox": ann["bbox"], "area": ann["area"], "iscrowd": ann.get("iscrowd", 0)}
        for ann in coco["annotations"]
        if ann["image_id"] in image_ids and names[ann["category_id"]] in CATEGORY_ID
    ]
    return {"info": {"source": f"COCO {split}", "classes": CLASSES}, "images": images,
            "categories": CATEGORIES, "annotations": annotations}


def images_per_class(coco: dict) -> dict[str, list[int]]:
    names = {item["id"]: item["name"] for item in coco["categories"]}
    found = defaultdict(set)
    for ann in coco["annotations"]:
        name = names[ann["category_id"]]
        if name in CATEGORY_ID and not ann.get("iscrowd"):
            found[name].add(ann["image_id"])
    return {name: sorted(found[name]) for name in CLASSES}


def sample_train(coco: dict, count: int) -> set[int]:
    rng = random.Random(SEED)
    queues = images_per_class(coco)
    for ids in queues.values():
        rng.shuffle(ids)
    chosen: set[int] = set()
    while len(chosen) < count and any(queues.values()):
        for name in CLASSES:
            while queues[name] and queues[name][-1] in chosen:
                queues[name].pop()
            if queues[name] and len(chosen) < count:
                chosen.add(queues[name].pop())
    return chosen


def download_images(data: dict, workers: int) -> None:
    from download_coco_lab import download

    root = paths()["images"]

    def fetch(item):
        download(f"{COCO_HOST}/{item['file_name']}", root / item["file_name"])

    with ThreadPoolExecutor(workers) as pool:
        for index, _ in enumerate(pool.map(fetch, data["images"]), 1):
            if index % 200 == 0 or index == len(data["images"]):
                print(f"  images {index}/{len(data['images'])}", flush=True)


def describe(name: str, data: dict) -> None:
    counts = Counter(ann["category_id"] for ann in data["annotations"] if not ann["iscrowd"])
    per_class = ", ".join(f"{item['name']} {counts[item['id']]}" for item in CATEGORIES)
    print(f"{name}: {len(data['images'])} images, {sum(counts.values())} boxes ({per_class})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-images", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with ZipFile(COCO_DOWNLOADS / "annotations_trainval2017.zip") as archive:
        train_coco = read_split(archive, "train2017")
        val_coco = read_split(archive, "val2017")
    train = subset(train_coco, "train2017", sample_train(train_coco, args.train_images))
    test_ids = set().union(*images_per_class(val_coco).values())
    test = subset(val_coco, "val2017", test_ids)
    del train_coco, val_coco
    for name, data in (("train", train), ("test", test)):
        describe(name, data)
        download_images(data, args.workers)
    save_json(gt_train_file(), train)
    save_json(gt_test_file(), test)
    print(f"Saved {gt_train_file()} and {gt_test_file()}")


if __name__ == "__main__":
    main()

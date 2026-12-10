"""Build the UVH-26 split for the practical experiment (RESEARCH_DOMAIN=uvh).

UVH-26 (IISc, CC BY 4.0, arXiv:2511.02563): 26,646 Bengaluru CCTV frames, boxes crowd-corrected by
student volunteers and merged by majority vote (the MV annotations used here). Its 14 classes are
merged into 6; "Others" is dropped.

* pool: ``--pool`` images sampled from the official Train split (labels are hidden from the
  strategies except where a strategy "pays" for human labels)
* test: ``--test`` images sampled from the official Val split, fixed for every run
Images are downloaded one by one from the Hugging Face repo and stored as JPEG (quality 92).

    RESEARCH_DOMAIN=uvh research/run.sh research.prepare_uvh --pool 2000 --test 1000
"""
from __future__ import annotations

import argparse
import io
import json
import random
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from research.common import CATEGORIES, CATEGORY_ID, DOMAIN, gt_test_file, gt_train_file, paths, save_json

REPO = "https://huggingface.co/datasets/iisc-aim/UVH-26"
API = "https://huggingface.co/api/datasets/iisc-aim/UVH-26/tree/v1.0"
HEADERS = {"User-Agent": "research-client"}
MERGE = {"Hatchback": "car", "Sedan": "car", "SUV": "car", "MUV": "car", "Van": "car",
         "Bus": "bus", "Mini-bus": "bus", "Tempo-traveller": "bus", "Truck": "truck", "LCV": "truck",
         "Three-wheeler": "three-wheeler", "Two-wheeler": "two-wheeler", "Bicycle": "bicycle"}
SEED = 2026


def fetch(url: str, attempts: int = 4) -> bytes:
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def folder_index(split: str) -> dict[str, str]:
    """file name -> repo path, by paging through the tree API (1000 entries per page)."""
    index = {}
    folders = json.loads(fetch(f"{API}/{split}/data"))
    for folder in folders:
        url = f"{API}/{urllib.parse.quote(folder['path'], safe='')}?limit=1000"
        while url:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=120) as response:
                for item in json.loads(response.read()):
                    if item["type"] == "file":
                        index[item["path"].rsplit("/", 1)[-1]] = item["path"]
                link = response.headers.get("Link", "")
            url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return index


def subset(coco: dict, split: str, count: int, rng: random.Random) -> dict:
    names = {item["id"]: item["name"] for item in coco["categories"]}
    images = rng.sample(sorted(coco["images"], key=lambda item: item["id"]), count)
    chosen = {item["id"] for item in images}
    out_images = [{"id": item["id"], "file_name": f"{split}/{item['file_name'].rsplit('.', 1)[0]}.jpg",
                   "source": item["file_name"], "width": item["width"], "height": item["height"]}
                  for item in sorted(images, key=lambda item: item["id"])]
    annotations = [{"id": ann["id"], "image_id": ann["image_id"], "category_id": CATEGORY_ID[MERGE[names[ann["category_id"]]]],
                    "bbox": ann["bbox"], "area": ann["bbox"][2] * ann["bbox"][3], "iscrowd": 0}
                   for ann in coco["annotations"]
                   if ann["image_id"] in chosen and names[ann["category_id"]] in MERGE]
    return {"info": {"source": f"UVH-26 v1.0 MV {split}", "license": "CC BY 4.0"}, "images": out_images,
            "categories": CATEGORIES, "annotations": annotations}


def download(data: dict, index: dict, split_dir: str, workers: int) -> None:
    root = paths()["images"]

    def one(item):
        target = root / item["file_name"]
        if target.is_file():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = fetch(f"{REPO}/resolve/v1.0/{urllib.parse.quote(index[item['source']])}")
        with Image.open(io.BytesIO(raw)) as image:
            image.convert("RGB").save(target.with_suffix(".tmp"), "JPEG", quality=92)
        target.with_suffix(".tmp").replace(target)

    with ThreadPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(one, data["images"]), 1):
            if done % 200 == 0 or done == len(data["images"]):
                print(f"  {split_dir}: {done}/{len(data['images'])} images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", type=int, default=2000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if DOMAIN != "uvh":
        parser.exit(2, "Set RESEARCH_DOMAIN=uvh\n")
    rng = random.Random(SEED)
    for split, count, target, folder in (("UVH-26-Train", args.pool, gt_train_file(), "train"),
                                         ("UVH-26-Val", args.test, gt_test_file(), "val")):
        tag = "Train" if folder == "train" else "Val"
        print(f"{split}: annotations", flush=True)
        coco = json.loads(fetch(f"{REPO}/resolve/v1.0/{split}/UVH-26-MV-{tag}.json"))
        data = subset(coco, folder, count, rng)
        del coco
        print(f"{split}: {len(data['images'])} images, {len(data['annotations'])} boxes; indexing files", flush=True)
        download(data, folder_index(split), folder, args.workers)
        save_json(target, data)
    print(f"Saved {gt_train_file()} and {gt_test_file()}")


if __name__ == "__main__":
    main()

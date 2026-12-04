"""Download the COCO val2017 motorcycle reference set for Lab."""

import argparse
import json
import random
import shutil
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from src.storage.lab_reference import COCO_REFERENCE_FILE


COCO_HOST = "https://storage.googleapis.com/images.cocodataset.org"
ARCHIVE = "annotations_trainval2017.zip"
ANNOTATIONS = "annotations/instances_val2017.json"
NEGATIVE_CLASSES = {"bicycle", "car", "bus", "truck"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def download(url, destination):
    if destination.is_file() and destination.stat().st_size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                staged = Path(output.name)
                try:
                    with urlopen(url, timeout=45) as response:
                        size = response.headers.get("Content-Length")
                        shutil.copyfileobj(response, output, length=1024 * 1024)
                        if not output.tell() or (size and output.tell() != int(size)):
                            raise OSError("Incomplete download")
                    output.close()
                    staged.replace(destination)
                finally:
                    output.close()
                    staged.unlink(missing_ok=True)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def motorcycle_subset(coco):
    category = next(item for item in coco["categories"] if item["name"] == "motorcycle")
    boxes = [box for box in coco["annotations"] if box["category_id"] == category["id"]]
    positive_ids = {box["image_id"] for box in boxes}
    if not positive_ids:
        raise ValueError("COCO annotations have no motorcycle boxes")
    other_categories = {item["id"] for item in coco["categories"] if item["name"] in NEGATIVE_CLASSES}
    candidates = {box["image_id"] for box in coco["annotations"] if box["category_id"] in other_categories}
    negatives = sorted(candidates - positive_ids)
    negative_ids = random.Random(2017).sample(negatives, min(len(negatives), len(positive_ids)))
    image_ids = positive_ids.union(negative_ids)
    images = sorted((item for item in coco["images"] if item["id"] in image_ids), key=lambda item: item["id"])

    return {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": images,
        "categories": [category],
        "annotations": boxes,
    }


def prepare(data_dir, annotations_zip):
    reference = data_dir / COCO_REFERENCE_FILE
    dataset_dir = reference.parents[1]
    if annotations_zip is None:
        annotations_zip = dataset_dir / "downloads" / ARCHIVE
        print("Getting the official COCO annotation archive (~241 MB)...", flush=True)
        download(f"{COCO_HOST}/annotations/{ARCHIVE}", annotations_zip)

    with ZipFile(annotations_zip) as archive, archive.open(ANNOTATIONS) as source:
        subset = motorcycle_subset(json.load(source))

    for index, image in enumerate(subset["images"], start=1):
        filename = image["file_name"]
        if filename != f"{image['id']:012d}.jpg":
            raise ValueError(f"Unexpected COCO image filename: {filename}")
        download(f"{COCO_HOST}/val2017/{filename}", dataset_dir / "val2017" / filename)
        if index % 20 == 0 or index == len(subset["images"]):
            print(f"COCO images ready: {index}/{len(subset['images'])}", flush=True)

    reference.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=reference.parent, delete=False) as output:
        staged = Path(output.name)
        try:
            json.dump(subset, output, ensure_ascii=False)
            output.close()
            staged.replace(reference)
        finally:
            output.close()
            staged.unlink(missing_ok=True)
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--annotations-zip", type=Path, help="Reuse an existing official COCO annotation ZIP")
    args = parser.parse_args()
    try:
        reference = prepare(args.data_dir.resolve(), args.annotations_zip)
    except (BadZipFile, OSError, ValueError, KeyError, StopIteration) as error:
        parser.exit(1, f"COCO download could not finish: {error}\n")
    print(f"COCO reference ready: {reference}")


if __name__ == "__main__":
    main()


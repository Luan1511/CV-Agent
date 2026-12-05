"""Controlled label noise for RQ-B: one error type at a time on top of the COCO ground truth.

``rate`` is always a fraction of the N non-crowd ground-truth boxes, so the four types are
comparable and match how label_quality.py reports a real label set:

* missing       remove round(rate·N) boxes                         (object left unlabelled)
* spurious      add round(rate·N) boxes on background (IoU < 0.1 with every true box); class and
                relative size are copied from a random true box
* localization  move round(rate·N) boxes so their IoU with the original is in [0.35, 0.65]
* class         give round(rate·N) boxes the class of their confusable partner (car↔truck …)

Every changed annotation carries ``"noise": <type>`` for auditing.
"""
from __future__ import annotations

import random

from research.common import PARTNER_ID, clip_xyxy, iou_xyxy, label_set, training_boxes

NOISE_TYPES = ("missing", "spurious", "localization", "class")
LOCALIZATION_IOU = (0.35, 0.65)


def _jitter(rng: random.Random, box, width, height):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    for _ in range(200):
        moved = clip_xyxy((x1 + rng.uniform(-0.3, 0.3) * w, y1 + rng.uniform(-0.3, 0.3) * h,
                           x2 + rng.uniform(-0.3, 0.3) * w, y2 + rng.uniform(-0.3, 0.3) * h), width, height)
        if moved and LOCALIZATION_IOU[0] <= iou_xyxy(box, moved) <= LOCALIZATION_IOU[1]:
            return moved
    return None


def _spurious(rng: random.Random, template, image, existing):
    tx1, ty1, tx2, ty2 = template["box"]
    rel_w, rel_h = (tx2 - tx1) / template["width"], (ty2 - ty1) / template["height"]
    width, height = image["width"], image["height"]
    w, h = max(2.0, rel_w * width), max(2.0, rel_h * height)
    if w >= width or h >= height:
        return None
    for _ in range(50):
        x1, y1 = rng.uniform(0, width - w), rng.uniform(0, height - h)
        box = (x1, y1, x1 + w, y1 + h)
        if all(iou_xyxy(box, other) < 0.1 for other, _ in existing):
            return box
    return None


def inject(gt: dict, kind: str, rate: float, seed: int) -> dict:
    if kind not in NOISE_TYPES:
        raise ValueError(f"Unknown noise type {kind!r}; expected one of {NOISE_TYPES}")
    rng = random.Random(f"{kind}:{rate}:{seed}")
    boxes = training_boxes(gt)
    images = {item["id"]: item for item in gt["images"]}
    flat = [(image_id, index) for image_id, rows in boxes.items() for index in range(len(rows))]
    count = round(rate * len(flat))
    rows: list[tuple] = []          # (image_id, category, xyxy, score, noise)
    touched = set(rng.sample(flat, count)) if kind != "spurious" else set()
    changed = 0
    for image_id, items in boxes.items():
        image = images[image_id]
        for index, (box, category) in enumerate(items):
            if (image_id, index) not in touched:
                rows.append((image_id, category, box, None))
            elif kind == "missing":
                changed += 1
            elif kind == "class":
                rows.append((image_id, PARTNER_ID[category], box, "class"))
                changed += 1
            elif (moved := _jitter(rng, box, image["width"], image["height"])):
                rows.append((image_id, category, moved, "localization"))
                changed += 1
            else:
                rows.append((image_id, category, box, None))
    if kind == "spurious":
        templates = [{"box": box, "category": category, "width": images[i]["width"], "height": images[i]["height"]}
                     for i, items in boxes.items() for box, category in items]
        image_ids = list(boxes)
        attempts = 0
        while changed < count and attempts < count * 20:
            attempts += 1
            template = rng.choice(templates)
            image_id = rng.choice(image_ids)
            if (box := _spurious(rng, template, images[image_id], boxes[image_id])):
                rows.append((image_id, template["category"], box, "spurious"))
                changed += 1
    data = label_set(gt["images"], [(i, c, b, None) for i, c, b, _ in rows],
                     kind=kind, rate=rate, seed=seed, requested=count, changed=changed, gt_boxes=len(flat))
    for ann, (_, _, _, noise) in zip(data["annotations"], rows):
        if noise:
            ann["noise"] = noise
    return data


def clean(gt: dict) -> dict:
    boxes = training_boxes(gt)
    rows = [(image_id, category, box, None) for image_id, items in boxes.items() for box, category in items]
    return label_set(gt["images"], rows, kind="clean", rate=0.0, gt_boxes=len(rows))


def condition_labels(gt: dict, condition: str, seed: int) -> dict:
    """``clean`` or ``<type><percent>`` such as ``missing20`` / ``localization40``."""
    if condition == "clean":
        return clean(gt)
    for kind in NOISE_TYPES:
        if condition.startswith(kind) and condition[len(kind):].isdigit():
            return inject(gt, kind, int(condition[len(kind):]) / 100, seed)
    raise ValueError(f"Not a noise condition: {condition}")


"""Three detector families trained on a label set and scored on the fixed COCO test split.

* frcnn   two-stage, anchor-based: torchvision Faster R-CNN R50-FPN
* yolo    one-stage, anchor-free, task-aligned assignment + DFL box regression: Ultralytics YOLOv8s
* rtdetr  transformer, one-to-one Hungarian matching + denoising: HF RT-DETR with a timm R50

Every family starts from an ImageNet-1k backbone only. Detection weights pretrained on COCO would
have learned these classes from clean COCO labels, which would hide the effect of label noise.
Each family keeps its usual recipe (YOLO its mosaic/HSV augmentation, the others flips); RQ-B
compares drops *within* a family, so the recipes need not match. No model selection on the test
set: the last epoch is evaluated.
"""
from __future__ import annotations

import math
import random
import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from research.common import CATEGORIES, CLASSES, gt_test_file, image_path, limit_vram, load_json, paths, training_boxes

FAMILIES = ("frcnn", "yolo", "rtdetr")
DEFAULT_EPOCHS = {"frcnn": 24, "yolo": 60, "rtdetr": 36}


# ---------------------------------------------------------------- evaluation

def evaluate(detections: list[dict], gt_file=None) -> dict:
    """COCO metrics of ``detections`` (COCO result rows) on the test split, plus AP per class."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(StringIO()):
        coco = COCO(str(gt_file or gt_test_file()))
    if not detections:
        return {"ap": 0.0, "ap50": 0.0, "ap75": 0.0, "ap_small": 0.0, "ap_medium": 0.0, "ap_large": 0.0,
                "ar100": 0.0, "ap_class": {name: 0.0 for name in CLASSES}}
    with redirect_stdout(StringIO()):
        evaluator = COCOeval(coco, coco.loadRes(detections), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    precision = evaluator.eval["precision"]   # [IoU, recall, class, area, maxDets]
    per_class = {}
    for index, category in enumerate(evaluator.params.catIds):
        values = precision[:, :, index, 0, -1]
        values = values[values > -1]
        per_class[next(c["name"] for c in CATEGORIES if c["id"] == category)] = float(values.mean()) if values.size else 0.0
    names = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")
    return {**{name: float(stats[i]) for i, name in enumerate(names)}, "ar100": float(stats[8]), "ap_class": per_class}


def _seed(seed: int):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _Images:
    """Torch dataset of (PIL image, xyxy boxes, category ids) with optional horizontal flip."""

    def __init__(self, coco: dict, train: bool):
        self.items = coco["images"]
        self.boxes = training_boxes(coco) if train else {item["id"]: [] for item in coco["images"]}
        self.train = train

    def __len__(self):
        return len(self.items)

    def load(self, index):
        from PIL import Image

        item = self.items[index]
        with Image.open(image_path(item)) as source:
            image = source.convert("RGB")
        rows = self.boxes[item["id"]]
        boxes = [list(box) for box, _ in rows]
        labels = [category for _, category in rows]
        if self.train and random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            boxes = [[image.width - x2, y1, image.width - x1, y2] for x1, y1, x2, y2 in boxes]
        return item, image, boxes, labels


def _loader(dataset, batch_size, shuffle, seed, workers=6):
    import torch
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=lambda batch: tuple(zip(*batch)), persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed), worker_init_fn=lambda w: random.seed(seed * 100 + w))


def _lr_factor(step, total, warmup, drops):
    factor = 0.1 ** sum(step >= int(total * d) for d in drops)
    return factor * min(1.0, 0.001 + step / warmup) if step < warmup else factor


# ---------------------------------------------------------------- Faster R-CNN

class _FrcnnData(_Images):
    def __getitem__(self, index):
        import torch
        from torchvision.transforms.functional import pil_to_tensor

        item, image, boxes, labels = self.load(index)
        return pil_to_tensor(image).float().div_(255), {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64), "image_id": item["id"],
            "size": (image.width, image.height)}


def train_frcnn(labels: dict, out: Path, seed: int, epochs: int, log) -> list[dict]:
    import torch
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import fasterrcnn_resnet50_fpn

    torch.hub.set_dir(str(paths()["weights"] / "torch-hub"))
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V1,
                                    num_classes=len(CLASSES) + 1, trainable_backbone_layers=3,
                                    min_size=512, max_size=853, box_score_thresh=0.001,
                                    box_detections_per_img=100, progress=False).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9, weight_decay=1e-4)
    loader = _loader(_FrcnnData(labels, train=True), 8, True, seed)
    total = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: _lr_factor(s, total, 500, (0.75, 0.92)))
    scaler = torch.amp.GradScaler("cuda")
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for images, targets in loader:
            images = [image.cuda(non_blocking=True) for image in images]
            targets = [{"boxes": t["boxes"].cuda(), "labels": t["labels"].cuda()} for t in targets]
            with torch.amp.autocast("cuda"):
                loss = sum(model(images, targets).values())
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
        log(epoch=epoch, loss=running / len(loader))
    torch.save(model.state_dict(), out / "model.pt")

    model.eval()
    detections = []
    with torch.inference_mode():
        for images, targets in _loader(_FrcnnData(load_json(gt_test_file()), train=False), 8, False, 0):
            for target, result in zip(targets, model([image.cuda() for image in images])):
                for (x1, y1, x2, y2), score, label in zip(result["boxes"].tolist(), result["scores"].tolist(),
                                                           result["labels"].tolist()):
                    detections.append({"image_id": target["image_id"], "category_id": int(label),
                                       "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    return detections


# ---------------------------------------------------------------- RT-DETR

RTDETR_SIZE = 640
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _DetrData(_Images):
    def __getitem__(self, index):
        import torch
        from torchvision.transforms.functional import normalize, pil_to_tensor, resize

        item, image, boxes, labels = self.load(index)
        width, height = image.size
        pixels = resize(pil_to_tensor(image), [RTDETR_SIZE, RTDETR_SIZE], antialias=True).float().div_(255)
        pixels = normalize(pixels, IMAGENET_MEAN, IMAGENET_STD)
        rows = [[(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height]
                for x1, y1, x2, y2 in boxes]
        return pixels, {"boxes": torch.tensor(rows, dtype=torch.float32).reshape(-1, 4),
                        "class_labels": torch.tensor([c - 1 for c in labels], dtype=torch.int64),
                        "image_id": item["id"], "size": (width, height)}


def rtdetr_model():
    from transformers import RTDetrConfig, RTDetrForObjectDetection

    config = RTDetrConfig(
        use_timm_backbone=True, backbone="resnet50", use_pretrained_backbone=True,
        backbone_kwargs={"out_indices": (2, 3, 4)}, encoder_in_channels=[512, 1024, 2048],
        feat_strides=[8, 16, 32], num_labels=len(CLASSES),
        id2label=dict(enumerate(CLASSES)), label2id={name: i for i, name in enumerate(CLASSES)})
    return RTDetrForObjectDetection(config)


def train_rtdetr(labels: dict, out: Path, seed: int, epochs: int, log) -> list[dict]:
    import torch

    model = rtdetr_model().cuda()
    backbone = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 1e-5}, {"params": rest, "lr": 1e-4}], weight_decay=1e-4)
    loader = _loader(_DetrData(labels, train=True), 8, True, seed)
    total = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: _lr_factor(s, total, 500, (0.85,)))
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for pixels, targets in loader:
            pixels = torch.stack(pixels).cuda(non_blocking=True)
            targets = [{"boxes": t["boxes"].cuda(), "class_labels": t["class_labels"].cuda()} for t in targets]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(pixel_values=pixels, labels=targets).loss
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"Non-finite loss in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            optimizer.step()
            scheduler.step()
            running += loss.item()
        log(epoch=epoch, loss=running / len(loader))
    torch.save(model.state_dict(), out / "model.pt")

    model.eval()
    detections = []
    with torch.inference_mode():
        for pixels, targets in _loader(_DetrData(load_json(gt_test_file()), train=False), 8, False, 0):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(pixel_values=torch.stack(pixels).cuda())
            probs = outputs.logits.float().sigmoid()
            boxes = outputs.pred_boxes.float()
            classes = probs.shape[-1]
            scores, index = probs.flatten(1).topk(100, dim=1)
            for b, target in enumerate(targets):
                width, height = target["size"]
                for score, flat in zip(scores[b].tolist(), index[b].tolist()):
                    cx, cy, w, h = boxes[b, flat // classes].tolist()
                    detections.append({"image_id": target["image_id"], "category_id": flat % classes + 1,
                                       "bbox": [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height],
                                       "score": float(score)})
    return detections


# ---------------------------------------------------------------- YOLOv8

YOLO_CFG, YOLO_BACKBONE = "yolov8s.yaml", "yolov8s-cls.pt"   # ImageNet classifier → detector backbone


def yolo_dataset(labels: dict, root: Path) -> Path:
    """Ultralytics layout: symlinked images and one label file per image."""
    images, label_dir = root / "images" / "train", root / "labels" / "train"
    images.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    boxes = training_boxes(labels)
    for item in labels["images"]:
        source = image_path(item)
        link = images / source.name
        if not link.exists():
            link.symlink_to(source)
        width, height = item["width"], item["height"]
        lines = [f"{category - 1} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                 f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}" for (x1, y1, x2, y2), category in boxes[item["id"]]]
        (label_dir / (source.stem + ".txt")).write_text("\n".join(lines), encoding="utf-8")
    data = root / "data.yaml"
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    data.write_text(f"path: {root}\ntrain: images/train\nval: images/train\nnames:\n{names}\n", encoding="utf-8")
    return data


def train_yolo(labels: dict, out: Path, seed: int, epochs: int, log) -> list[dict]:
    from ultralytics import YOLO

    weights = paths()["weights"]
    weights.mkdir(parents=True, exist_ok=True)
    data = yolo_dataset(labels, out / "yolo-data")
    model = YOLO(YOLO_CFG).load(str(weights / YOLO_BACKBONE))
    model.train(data=str(data), epochs=epochs, imgsz=640, batch=16, seed=seed, deterministic=True, workers=6,
                project=str(out), name="yolo", exist_ok=True, val=False, plots=False, amp=True, verbose=False)
    trained = YOLO(str(out / "yolo" / "weights" / "last.pt"))
    log(epoch=epochs, loss=None)

    gt = load_json(gt_test_file())
    detections = []
    for start in range(0, len(gt["images"]), 32):
        chunk = gt["images"][start:start + 32]
        results = trained.predict([str(image_path(item)) for item in chunk], conf=0.001, iou=0.7, max_det=100,
                                  imgsz=640, verbose=False)
        for item, result in zip(chunk, results):
            for (x1, y1, x2, y2), c, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                                  result.boxes.conf.tolist()):
                detections.append({"image_id": item["id"], "category_id": int(c) + 1,
                                   "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    return detections


TRAINERS = {"frcnn": train_frcnn, "yolo": train_yolo, "rtdetr": train_rtdetr}


def train(family: str, labels: dict, out: Path, seed: int, epochs: int, log=print) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    out.mkdir(parents=True, exist_ok=True)
    limit_vram()
    _seed(seed)
    torch.set_num_threads(4)
    started = time.monotonic()
    detections = TRAINERS[family](labels, out, seed, epochs, log)
    trained = time.monotonic() - started
    return {"detections": detections, "test": evaluate(detections), "seconds": round(trained, 1),
            "gpu": torch.cuda.get_device_name()}

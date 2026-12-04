"""Train a one-class Faster R-CNN on the Lab COCO reference set."""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
import json
import math
import random
from time import monotonic

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import pil_to_tensor

from src.services.lab_detection import MODELS, load_detector, predict_boxes
from src.storage.lab_reference import COCO_REFERENCE_FILE


def split_images(images, annotations, seed):
    """Split by image, with approximately 70/15/15 of each presence group."""
    rng = random.Random(seed)
    train, validation, test = [], [], []
    for present in (True, False):
        group = sorted((item for item in images if bool(annotations[item["id"]]) == present),
                       key=lambda item: item["id"])
        count = max(1, round(len(group) * 0.15))
        if len(group) <= 2 * count:
            raise ValueError("COCO reference needs more positive and negative images")
        rng.shuffle(group)
        validation.extend(group[:count])
        test.extend(group[count:2 * count])
        train.extend(group[2 * count:])
    return train, validation, test


def read_image(image_dir, item):
    path = item.get("path") or image_dir / f"{item['id']:012d}.jpg"
    with Image.open(path) as source:
        return source.convert("RGB")


AGENT_IMAGE_IDS = 10_000_000   # Agent images get ids far above COCO ids.


def agent_dataset(root, target="motorcycle"):
    """Images and xyxy boxes of one class from an exported agent dataset version (COCO or YOLO).

    Every split of the version is used for training: the Lab validates and tests on its own COCO
    val2017 split, which the agent never collects from (it only uses COCO train2017).
    """
    from pathlib import Path

    import yaml

    from src.core.terms import match_label, resolve_terms

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    terms = resolve_terms({"classes": [target]})
    wanted = {name for name in manifest["classes"] if match_label(name, terms) or name == target}
    if not wanted:
        raise ValueError(f"Dataset version has no '{target}' class: {manifest['classes']}")
    images, boxes = [], {}

    def add(path, width, height, rects):
        image_id = AGENT_IMAGE_IDS + len(images)
        images.append({"id": image_id, "path": str(path), "width": width, "height": height})
        boxes[image_id] = list(clip_boxes(rects, width, height))

    if manifest["format"] == "COCO":
        for split in ("train", "val", "test"):
            file = root / split / "annotations.json"
            if not file.is_file():
                continue
            data = json.loads(file.read_text(encoding="utf-8"))
            keep = {item["id"] for item in data["categories"] if item["name"] in wanted}
            by_image = defaultdict(list)
            for ann in data["annotations"]:
                if ann["category_id"] in keep:
                    x, y, w, h = ann["bbox"]
                    by_image[ann["image_id"]].append((x, y, x + w, y + h))
            for item in data["images"]:
                add(root / split / "images" / item["file_name"], item["width"], item["height"], by_image[item["id"]])
    elif manifest["format"] == "YOLO":
        names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
        names = names if isinstance(names, dict) else dict(enumerate(names))
        keep = {int(index) for index, name in names.items() if name in wanted}
        for path in sorted((root / "images").rglob("*.jpg")):
            label = root / "labels" / path.parent.name / (path.stem + ".txt")
            with Image.open(path) as source:
                width, height = source.size
            rects = []
            for line in label.read_text(encoding="utf-8").splitlines() if label.is_file() else []:
                parts = line.split()
                if len(parts) == 5 and int(parts[0]) in keep:
                    cx, cy, w, h = (float(value) for value in parts[1:])
                    rects.append(((cx - w / 2) * width, (cy - h / 2) * height,
                                  (cx + w / 2) * width, (cy + h / 2) * height))
            add(path, width, height, rects)
    else:
        raise ValueError("Lab trains detection models from COCO or YOLO versions only")
    return images, boxes


class DetectionImages(Dataset):
    def __init__(self, images, image_dir, boxes):
        self.images = images
        self.image_dir = image_dir
        self.boxes = boxes

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        item = self.images[index]
        image = read_image(self.image_dir, item)
        boxes = torch.as_tensor(self.boxes[item["id"]], dtype=torch.float32).reshape(-1, 4)
        return pil_to_tensor(image).float().div_(255), {
            "boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64),
            "image_id": torch.tensor(item["id"]),
        }


def clip_boxes(boxes, width, height):
    for x1, y1, x2, y2 in boxes:
        rect = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
        if rect[2] > rect[0] and rect[3] > rect[1]:
            yield rect


def ground_truth_boxes(images, annotations):
    boxes = {}
    for item in images:
        boxes[item["id"]] = list(clip_boxes(
            ((x, y, x + w, y + h) for entry in annotations[item["id"]] if not entry.get("iscrowd")
             for x, y, w, h in [entry["bbox"]]), item["width"], item["height"]
        ))
    return boxes


def label_images(images, image_dir, cache, threshold, progress):
    progress(stage="labeling", completed=0, total=len(images))
    processor, model = load_detector(MODELS[1][1], cache, "cuda")
    boxes = {}
    for step, item in enumerate(images, 1):
        image = read_image(image_dir, item)
        predictions = predict_boxes(processor, model, image, threshold, "cuda", grounding=True)
        boxes[item["id"]] = list(clip_boxes((box for _, box in predictions), image.width, image.height))
        if step % 5 == 0 or step == len(images):
            progress(stage="labeling", completed=step, total=len(images))
    return boxes


def batches(dataset, batch_size, shuffle=False, seed=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=lambda batch: tuple(zip(*batch)),
                      generator=torch.Generator().manual_seed(seed))


def to_cuda(images, targets):
    return [image.cuda() for image in images], [
        {"boxes": target["boxes"].cuda(), "labels": target["labels"].cuda()} for target in targets
    ]


def evaluation_data(images, data):
    ids = {item["id"] for item in images}
    coco = COCO()
    coco.dataset = {"info": data.get("info", {}), "images": images, "categories": data["categories"],
                    "annotations": [item for item in data["annotations"] if item["image_id"] in ids]}
    with redirect_stdout(StringIO()):
        coco.createIndex()
    return coco


def evaluate(model, loader, coco):
    model.eval()
    outputs = []
    category = coco.dataset["categories"][0]["id"]
    with torch.inference_mode():
        for images, targets in loader:
            predictions = model([image.cuda() for image in images])
            for target, result in zip(targets, predictions):
                for (x1, y1, x2, y2), score in zip(result["boxes"].tolist(), result["scores"].tolist()):
                    outputs.append({"image_id": int(target["image_id"]), "category_id": category,
                                    "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
    if not outputs:
        return {"ap": 0.0, "ap50": 0.0, "ap75": 0.0, "ar100": 0.0}
    with redirect_stdout(StringIO()):
        evaluator = COCOeval(coco, coco.loadRes(outputs), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {name: float(evaluator.stats[index]) for name, index in (("ap", 0), ("ap50", 1), ("ap75", 2), ("ar100", 8))}


def validation_loss(model, loader, seed):
    # torchvision detection losses require train mode. The pretrained backbone
    # uses FrozenBatchNorm, and the seeded sampling does not advance train RNG.
    model.train()
    total = 0.0
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
        torch.manual_seed(seed)
        for images, targets in loader:
            total += sum(model(*to_cuda(images, targets)).values()).item()
    return total / len(loader)


def train_lab_model(data_dir, output_dir, config, progress):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    started = monotonic()
    torch.manual_seed(config["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    label_file = data_dir / COCO_REFERENCE_FILE
    image_dir = label_file.parents[1] / "val2017"
    cache = data_dir / "lab" / "model-cache"
    data = json.loads(label_file.read_text(encoding="utf-8"))
    annotations = defaultdict(list)
    for row in data["annotations"]:
        annotations[row["image_id"]].append(row)
    train, val, test = split_images(data["images"], annotations, config["seed"])
    split = {"train": len(train), "val": len(val), "test": len(test)}
    ground_truth = ground_truth_boxes(data["images"], annotations)

    if config["label_source"] == "agent":
        train, train_boxes = agent_dataset(config["agent_dataset_dir"])
        split["train"] = len(train)
    elif config["label_source"] == "grounding_dino":
        train_boxes = label_images(train, image_dir, cache, config["teacher_threshold"], progress)
        torch.cuda.empty_cache()
    else:
        train_boxes = {item["id"]: ground_truth[item["id"]] for item in train}
    box_count = sum(map(len, train_boxes.values()))
    if not box_count:
        raise ValueError("No training boxes were found at the selected threshold")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset.json").write_text(json.dumps({
        "config": config, "train": [item["id"] for item in train], "validation": [item["id"] for item in val],
        "test": [item["id"] for item in test], "train_boxes_xyxy": train_boxes,
    }), encoding="utf-8")
    progress(stage="loading", gpu=torch.cuda.get_device_name(), split=split, train_boxes=box_count)
    torch.hub.set_dir(str(data_dir / "lab" / "torch-cache"))
    model = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=ResNet50_Weights.IMAGENET1K_V1, num_classes=2,
        trainable_backbone_layers=2, min_size=480, max_size=768, box_score_thresh=0.0,
        progress=False,
    ).cuda()
    optimizer = torch.optim.SGD([param for param in model.parameters() if param.requires_grad],
                                lr=config["learning_rate"], momentum=0.9, weight_decay=0.0005)
    scaler = torch.amp.GradScaler("cuda")
    train_batches = batches(DetectionImages(train, image_dir, train_boxes), config["batch_size"],
                            shuffle=True, seed=config["seed"])
    val_batches = batches(DetectionImages(val, image_dir, ground_truth), 1)
    test_batches = batches(DetectionImages(test, image_dir, ground_truth), 1)
    val_coco = evaluation_data(val, data)
    history = []
    checkpoint = output_dir / "best.pt"
    best = None

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum = 0.0
        progress(stage="training", epoch=epoch, completed=0, total=len(train_batches))
        for step, (images, targets) in enumerate(train_batches, 1):
            if epoch == 1 and step <= 30:
                optimizer.param_groups[0]["lr"] = config["learning_rate"] * (0.1 + 0.9 * step / 30)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = sum(model(*to_cuda(images, targets)).values())
            value = loss.detach().item()
            if not math.isfinite(value):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}, step {step}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += value
            if step % 5 == 0 or step == len(train_batches):
                progress(completed=step, total=len(train_batches))

        progress(stage="validating")
        val_loss = validation_loss(model, val_batches, config["seed"])
        scores = evaluate(model, val_batches, val_coco)
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        row = {"epoch": epoch, "train_loss": loss_sum / len(train_batches), "val_loss": val_loss,
               "val_ap": scores["ap"], "val_ap50": scores["ap50"]}
        history.append(row)
        if best is None or row["val_ap"] > best["val_ap"]:
            best = row
            pending = checkpoint.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config,
                        "class_names": ["background", "motorcycle"], "min_size": 480, "max_size": 768}, pending)
            pending.replace(checkpoint)
        progress(history=history, best_epoch=best["epoch"])

    progress(stage="testing")
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    scores = evaluate(model, test_batches, evaluation_data(test, data))
    return {"test": scores, "best_epoch": best["epoch"], "seconds": monotonic() - started, "split": split}

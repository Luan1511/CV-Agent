"""Run and score a fixed-class, two-model COCO benchmark."""

from collections import defaultdict
import os
import json
from time import perf_counter

from PIL import Image

from src.storage.lab_reference import COCO_REFERENCE_FILE


MODELS = (
    ("OWLv2", "google/owlv2-base-patch16-ensemble"),
    ("Grounding DINO", "IDEA-Research/grounding-dino-tiny"),
)


def overlap(prediction, truth, crowd=False):
    x1, y1, x2, y2 = prediction
    x, y, w, h = truth
    intersection = max(0, min(x2, x + w) - max(x1, x)) * max(0, min(y2, y + h) - max(y1, y))
    prediction_area = (x2 - x1) * (y2 - y1)
    denominator = prediction_area if crowd else prediction_area + w * h - intersection
    return intersection / denominator if denominator > 0 else 0


def score_image(predictions, annotations):
    pending = [item["bbox"] for item in annotations if not item.get("iscrowd")]
    crowds = [item["bbox"] for item in annotations if item.get("iscrowd")]
    tp = fp = 0
    for _, box in sorted(predictions, key=lambda prediction: prediction[0], reverse=True):
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        best = max(range(len(pending)), key=lambda index: overlap(box, pending[index]), default=None)
        if best is not None and overlap(box, pending[best]) >= 0.5:
            pending.pop(best)
            tp += 1
        elif not any(overlap(box, crowd, crowd=True) >= 0.5 for crowd in crowds):
            fp += 1
    return tp, fp, len(pending)


def load_detector(model_id, cache, device):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id, cache_dir=cache, use_safetensors=True
    ).to(device).eval()
    return processor, model


def predict_boxes(processor, model, image, threshold, device, *, grounding):
    import torch

    text = "motorcycle." if grounding else [["motorcycle"]]
    inputs = processor(images=image, text=text, return_tensors="pt").to(device)
    options = {"threshold": threshold, "target_sizes": [(image.height, image.width)]}
    if grounding:
        options.update(input_ids=inputs.input_ids, text_threshold=0.25)
    with torch.inference_mode():
        detection = processor.post_process_grounded_object_detection(model(**inputs), **options)[0]
    return zip(detection["scores"].tolist(), detection["boxes"].tolist())

def benchmark(data_dir, thresholds, progress):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and os.getenv("CV_AGENT_LAB_REQUIRE_CUDA") == "1":
        raise RuntimeError("CUDA was requested but PyTorch cannot access an NVIDIA GPU")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    label_file = data_dir / COCO_REFERENCE_FILE
    data = json.loads(label_file.read_text(encoding="utf-8"))
    images = data["images"]
    annotations = defaultdict(list)
    for annotation in data["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    cache = data_dir / "lab" / "model-cache"
    results = []
    for index, ((name, model_id), threshold) in enumerate(zip(MODELS, thresholds)):
        progress(index * len(images), name, "loading")
        processor, model = load_detector(model_id, cache, device)
        started = perf_counter()
        tp = fp = fn = 0
        for position, item in enumerate(images, start=1):
            path = label_file.parents[1] / "val2017" / f"{item['id']:012d}.jpg"
            with Image.open(path) as source:
                image = source.convert("RGB")
            predictions = predict_boxes(processor, model, image, threshold, device, grounding=index == 1)
            true, false, missing = score_image(predictions, annotations[item["id"]])
            tp += true
            fp += false
            fn += missing
            progress(index * len(images) + position, name, "evaluating")
        results.append({
            "model": name, "checkpoint": model_id, "revision": model.config._commit_hash, "threshold": threshold,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn) if tp + fn else 0,
            "seconds_per_image": (perf_counter() - started) / len(images),
        })
        del model
    return {
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "images": len(images), "iou": 0.5, "models": results,
    }

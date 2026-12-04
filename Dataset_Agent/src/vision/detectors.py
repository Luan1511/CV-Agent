"""Two open-vocabulary detectors (Grounding DINO tiny, OWLv2) used as independent labellers.

Their agreement is the confidence signal for auto-labels: boxes both models find are kept, and
1 − F1 between the two box sets ranks images for human review (RQ1).
"""
from __future__ import annotations

import os
from io import BytesIO

from PIL import Image

from src.models.requirements import ClassTerms
from src.vision.boxes import from_corners
from src.vision.gpu import GPU_LOCK, device, model_cache

GDINO_ID = "IDEA-Research/grounding-dino-tiny"
OWL_ID = "google/owlv2-base-patch16-ensemble"
GDINO_THRESHOLD = float(os.getenv("CV_AGENT_GDINO_THRESHOLD", "0.35"))
OWL_THRESHOLD = float(os.getenv("CV_AGENT_OWL_THRESHOLD", "0.25"))
TEXT_THRESHOLD = 0.25


def phrases(terms: list[ClassTerms]) -> tuple[list[str], list[str]]:
    """Detector prompts and the requested class each prompt stands for."""
    texts, owners = [], []
    for item in terms:
        for name in dict.fromkeys([item.en, *item.synonyms[:1]]):
            texts.append(name.lower())
            owners.append(item.name)
    return texts, owners


class Detectors:
    def __init__(self, cache_dir: str | None = None):
        self.cache_dir = cache_dir or model_cache()
        self._loaded: dict[str, tuple] = {}
        self._device = None

    def _load(self, model_id: str):
        if model_id not in self._loaded:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            self._device = self._device or device()
            processor = AutoProcessor.from_pretrained(model_id, cache_dir=self.cache_dir)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                model_id, cache_dir=self.cache_dir, use_safetensors=True).to(self._device).eval()
            self._loaded[model_id] = (processor, model)
        return self._loaded[model_id]

    def _gdino(self, image: Image.Image, texts: list[str], owners: list[str]) -> list[dict]:
        import torch

        processor, model = self._load(GDINO_ID)
        prompt = " . ".join(texts) + " ."
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(self._device)
        with torch.inference_mode():
            outputs = model(**inputs)
        result = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=GDINO_THRESHOLD, text_threshold=TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)])[0]
        labels = result["text_labels"] if "text_labels" in result else result.get("labels", [])
        boxes = []
        for score, box, label in zip(result["scores"].tolist(), result["boxes"].tolist(), labels):
            owner = self._owner(str(label), texts, owners)
            if owner and (item := from_corners(owner, *box, image.width, image.height)):
                item["score"] = round(score, 4)
                boxes.append(item)
        return boxes

    def _owl(self, image: Image.Image, texts: list[str], owners: list[str]) -> list[dict]:
        import torch

        processor, model = self._load(OWL_ID)
        inputs = processor(text=[[f"a photo of a {text}" for text in texts]], images=image,
                           return_tensors="pt").to(self._device)
        with torch.inference_mode():
            outputs = model(**inputs)
        # OWLv2 pads the photo to a square, so its boxes are relative to the padded side.
        side = max(image.width, image.height)
        result = processor.post_process_grounded_object_detection(
            outputs, threshold=OWL_THRESHOLD, target_sizes=[(side, side)])[0]
        boxes = []
        for score, box, label in zip(result["scores"].tolist(), result["boxes"].tolist(), result["labels"].tolist()):
            if (item := from_corners(owners[int(label)], *box, image.width, image.height)):
                item["score"] = round(score, 4)
                boxes.append(item)
        return boxes

    @staticmethod
    def _owner(label: str, texts: list[str], owners: list[str]) -> str | None:
        label = label.strip().lower()
        for text, owner in zip(texts, owners):
            if label == text:
                return owner
        for text, owner in zip(texts, owners):   # GDINO may return a partial phrase ("motor").
            if label and (label in text or text in label):
                return owner
        return None

    def detect(self, images: list[bytes], terms: list[ClassTerms],
               models: tuple[str, ...] = ("gdino", "owl")) -> list[dict[str, list[dict]]]:
        texts, owners = phrases(terms)
        run = {"gdino": self._gdino, "owl": self._owl}
        results = []
        with GPU_LOCK:
            for data in images:
                with Image.open(BytesIO(data)) as source:
                    image = source.convert("RGB")
                results.append({name: _nms(run[name](image, texts, owners)) for name in models})
        return results


def _nms(boxes: list[dict], threshold: float = 0.6) -> list[dict]:
    from src.vision.boxes import iou

    kept: list[dict] = []
    for box in sorted(boxes, key=lambda item: item.get("score", 0), reverse=True):
        if all(box["label"] != other["label"] or iou(box, other) < threshold for other in kept):
            kept.append(box)
    return kept

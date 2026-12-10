"""Open-vocabulary labelers for RQ-A, run once over the training images with a low threshold.

Raw predictions are cached as JSON lines (``labels/raw/<labeler>.jsonl``: one image per line,
boxes as ``[category_id, x1, y1, x2, y2, score|null]``) so fusion policies and threshold sweeps
never touch the GPU again. Florence-2 and Qwen2.5-VL generate boxes as text and give no score.
Unmapped labels (person, …) are dropped.

    python -m research.labelers --labeler gdino_tiny [--limit 50]

Families: two Grounding DINO sizes (same family, strong vs weak), OWLv2 (CLIP), YOLO-World
(CNN + CLIP text), Florence-2 (seq2seq) and Qwen2.5-VL (LLM-based VLM).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import time

from PIL import Image

from research.common import (CATEGORY_ID, CLASSES, SYNONYMS, clip_xyxy, gt_train_file, image_path, limit_vram, load_json,
                             paths, prompts)

LABELERS = {
    # name: (family, model id, raw threshold, operating threshold used by fusion)
    "gdino_tiny": ("grounding-dino", "IDEA-Research/grounding-dino-tiny", 0.15, 0.35),
    "gdino_base": ("grounding-dino", "IDEA-Research/grounding-dino-base", 0.15, 0.35),
    "owlv2": ("owl", "google/owlv2-base-patch16-ensemble", 0.05, 0.25),
    "yoloworld": ("yolo-world", "yolov8l-worldv2.pt", 0.05, 0.25),
    "florence2": ("florence", os.getenv("RESEARCH_FLORENCE_ID", "florence-community/Florence-2-large"), None, None),
    "qwen25vl": ("qwen-vl", os.getenv("RESEARCH_QWEN_ID", "Qwen/Qwen2.5-VL-3B-Instruct"), None, None),
}

# A labeler that finds nothing in a domain would only act as a missing vote: drop it there.
for _name in filter(None, os.getenv("RESEARCH_SKIP_LABELERS", "").split(",")):
    LABELERS.pop(_name.strip(), None)


def _phrase_table() -> dict[str, int]:
    table = {name: CATEGORY_ID[name] for name in CLASSES}
    table.update({word: CATEGORY_ID[name] for word, name in SYNONYMS.items()})
    table.update(dict(prompts()))
    return table


def class_of(text: str) -> int | None:
    """Category of a free-text label (exact phrase or plural first, then the longest contained phrase)."""
    text = text.strip().lower()
    table = _phrase_table()
    for word, category in table.items():
        if text in (word, word + "s", word + "es") or text.rstrip("s") == word:
            return category
    for word in sorted(table, key=len, reverse=True):   # "a red truck", partial "motor"
        if word in text or (len(text) >= 4 and text in word):
            return table[word]
    return None


def _device():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    return "cuda"


class GroundingDino:
    def __init__(self, model_id, threshold):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch, self.threshold = torch, threshold
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=paths()["hf"])
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, cache_dir=paths()["hf"], use_safetensors=True).to(_device()).eval()
        self.prompt = " . ".join(phrase for phrase, _ in prompts()) + " ."

    def __call__(self, image):
        inputs = self.processor(images=image, text=self.prompt, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=self.threshold, text_threshold=self.threshold,
            target_sizes=[(image.height, image.width)])[0]
        labels = result.get("text_labels") or result.get("labels") or []
        return [(class_of(str(label)), box, score)
                for score, box, label in zip(result["scores"].tolist(), result["boxes"].tolist(), labels)]


class Owl:
    def __init__(self, model_id, threshold):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch, self.threshold = torch, threshold
        self.processor = Owlv2Processor.from_pretrained(model_id, cache_dir=paths()["hf"])
        self.model = Owlv2ForObjectDetection.from_pretrained(
            model_id, cache_dir=paths()["hf"], use_safetensors=True).to(_device()).eval()
        self.phrases = prompts()
        self.texts = [[f"a photo of a {phrase}" for phrase, _ in self.phrases]]

    def __call__(self, image):
        inputs = self.processor(text=self.texts, images=image, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        side = max(image.width, image.height)   # OWLv2 pads to a square
        result = self.processor.post_process_grounded_object_detection(
            outputs, threshold=self.threshold, target_sizes=[(side, side)])[0]
        rows = [(self.phrases[int(label)][1], box, score)
                for score, box, label in zip(result["scores"].tolist(), result["boxes"].tolist(), result["labels"].tolist())]
        return sorted(rows, key=lambda row: -row[2])[:300]


class YoloWorld:
    def __init__(self, weights, threshold):
        from ultralytics import YOLOWorld

        self.threshold = threshold
        target = paths()["weights"] / weights
        target.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLOWorld(str(target))
        self.phrases = prompts()
        self.model.set_classes([phrase for phrase, _ in self.phrases])

    def __call__(self, image):
        result = self.model.predict(image, conf=self.threshold, iou=0.6, max_det=300, verbose=False)[0]
        return [(self.phrases[int(c)][1], box, score)
                for box, c, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())]


class Florence:
    """Florence-2 object detection (``<OD>``). Its open-vocabulary task always grounds the phrase,
    even when the object is absent, so it cannot abstain; ``<OD>`` can, and its labels are mapped
    to the six classes (other objects are dropped)."""
    TASK = "<OD>"

    def __init__(self, model_id, _threshold):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=paths()["hf"])
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            model_id, cache_dir=paths()["hf"], dtype=torch.bfloat16).to(_device()).eval()

    def __call__(self, image):
        inputs = self.processor(text=self.TASK, images=image, return_tensors="pt").to("cuda", self.torch.bfloat16)
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=1024, num_beams=3, do_sample=False)
        text = self.processor.batch_decode(generated, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(text, task=self.TASK, image_size=(image.width, image.height))
        found = parsed.get(self.TASK, {})
        return [(class_of(str(label)), box, None) for box, label in zip(found.get("bboxes", []), found.get("labels", []))]


class QwenVL:
    PROMPT = ("Detect every {names} in the image. Answer only with a JSON list; each item is "
              '{{"bbox_2d": [x1, y1, x2, y2], "label": <one of: {names}>}}. Answer [] if there is none.')

    def __init__(self, model_id, _threshold):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=paths()["hf"],
                                                       min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, cache_dir=paths()["hf"], dtype=torch.bfloat16, attn_implementation="sdpa").to(_device()).eval()
        self.prompt = self.PROMPT.format(names=", ".join(phrase for phrase, _ in prompts()))

    def __call__(self, image):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=768, do_sample=False)
        answer = self.processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0]
        _, grid_h, grid_w = inputs["image_grid_thw"][0].tolist()
        scale_x = image.width / (grid_w * 14)
        scale_y = image.height / (grid_h * 14)
        rows = []
        for item in parse_json_list(answer):
            box = item.get("bbox_2d") if isinstance(item, dict) else None
            if isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                x1, y1, x2, y2 = box
                rows.append((class_of(str(item.get("label", ""))), [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y], None))
        return rows


def parse_json_list(text: str) -> list:
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        # A long answer may be cut off: keep the complete objects.
        value = []
        for match in re.finditer(r"\{[^{}]*\}", text[start:]):
            try:
                value.append(json.loads(match.group(0)))
            except json.JSONDecodeError:
                pass
    return value if isinstance(value, list) else []


BUILDERS = {"grounding-dino": GroundingDino, "owl": Owl, "yolo-world": YoloWorld, "florence": Florence, "qwen-vl": QwenVL}


def raw_file(name: str):
    return paths()["raw"] / f"{name}.jsonl"


def read_raw(name: str) -> dict[int, list]:
    result = {}
    file = raw_file(name)
    if file.is_file():
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                result[row["image_id"]] = row["boxes"]
    return result


def run(name: str, limit: int | None = None) -> None:
    family, model_id, raw_threshold, _ = LABELERS[name]
    gt = load_json(gt_train_file())
    images = gt["images"][:limit] if limit else gt["images"]
    done = read_raw(name)
    todo = [item for item in images if item["id"] not in done]
    print(f"{name}: {len(done)} cached, {len(todo)} to label", flush=True)
    if not todo:
        return
    limit_vram()
    labeler = BUILDERS[family](model_id, raw_threshold)
    file = raw_file(name)
    file.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with file.open("a", encoding="utf-8") as out:
        for step, item in enumerate(todo, 1):
            with Image.open(image_path(item)) as source:
                image = source.convert("RGB")
            boxes = []
            for category, box, score in labeler(image):
                if category and (rect := clip_xyxy(box, image.width, image.height)):
                    boxes.append([category, *(round(v, 2) for v in rect), None if score is None else round(float(score), 4)])
            out.write(json.dumps({"image_id": item["id"], "boxes": boxes}) + "\n")
            if step % 50 == 0 or step == len(todo):
                out.flush()
                rate = step / (time.monotonic() - started)
                print(f"  {step}/{len(todo)} images, {rate:.2f} img/s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labeler", required=True, choices=[*LABELERS, "all"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for name in (LABELERS if args.labeler == "all" else [args.labeler]):
        run(name, args.limit)
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()


if __name__ == "__main__":
    main()

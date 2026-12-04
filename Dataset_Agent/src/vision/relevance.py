"""Fast zero-shot check that a photo shows a requested class (SigLIP), used to probe sources
and to filter unlabelled photos before auto-labelling.

SigLIP scores each (image, text) pair independently with a sigmoid, so a probability is
comparable across classes and the threshold can be calibrated once on labelled reference photos.
The class prompt must also beat every 'avoid' prompt (e.g. a kick scooter for 'motorcycle'), so a
photo of the wrong sense of a word fails even when its own score is high.
"""
from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import asdict, dataclass, field
from io import BytesIO

from PIL import Image

from src.core.terms import normalize
from src.models.requirements import ClassTerms
from src.vision.gpu import GPU_LOCK, device, model_cache

logger = logging.getLogger(__name__)

MODEL_ID = os.getenv("CV_AGENT_RELEVANCE_MODEL", "google/siglip-base-patch16-224")
# Calibrated on COCO train2017 (evals/vision_calibration.py): 0.005 keeps false accepts ≈1/60 while
# whole-image SigLIP still misses small objects, so misses go to the GDINO second stage.
THRESHOLD = float(os.getenv("CV_AGENT_RELEVANCE_THRESHOLD", "0.005"))
GENERIC_NEGATIVES = ("a screenshot of text", "a diagram", "a cartoon drawing", "an empty room",
                     "a landscape with no objects")


@dataclass
class Verdict:
    status: str                     # "relevant" | "irrelevant" | "uncertain"
    best_class: str | None
    score: float
    scores: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def record(self) -> dict:
        return asdict(self)


def prompts(terms: list[ClassTerms]) -> tuple[list[str], list[str | None]]:
    """Text prompts and, for each prompt, the requested class it stands for (None = negative)."""
    texts: list[str] = []
    owners: list[str | None] = []
    wanted = {normalize(name) for item in terms for name in (item.en, *item.synonyms)}
    for item in terms:
        for name in dict.fromkeys([item.en, *item.synonyms[:2]]):
            texts.append(f"a photo of a {name}.")
            owners.append(item.name)
    for item in terms:
        for word in item.avoid[:4]:
            if normalize(word) not in wanted:
                texts.append(f"a photo of a {word}.")
                owners.append(None)
    for text in GENERIC_NEGATIVES:
        texts.append(text + ".")
        owners.append(None)
    return texts, owners


def decide(probs: list[float], logits: list[float], owners: list[str | None], threshold: float) -> Verdict:
    per_class: dict[str, float] = {}
    best_logit: dict[str, float] = {}
    for prob, logit, owner in zip(probs, logits, owners):
        if owner is not None and prob > per_class.get(owner, -1):
            per_class[owner] = prob
            best_logit[owner] = logit
    negative = max((logit for logit, owner in zip(logits, owners) if owner is None), default=float("-inf"))
    best = max(per_class, key=per_class.get)
    score = per_class[best]
    scores = {name: round(value, 4) for name, value in per_class.items()}
    if score >= threshold and best_logit[best] > negative:
        return Verdict("relevant", best, score, scores, f"SigLIP {score:.3f} ≥ ngưỡng {threshold}.")
    if score >= threshold:
        return Verdict("uncertain", best, score, scores, "Ảnh giống nghĩa cần tránh/ảnh nhiễu hơn lớp yêu cầu.")
    if score >= threshold / 4:
        return Verdict("uncertain", best, score, scores, f"SigLIP {score:.3f} gần ngưỡng.")
    return Verdict("irrelevant", best, score, scores, f"SigLIP {score:.3f} thấp hơn ngưỡng {threshold}.")


class RelevanceModel:
    def __init__(self, model_id: str = MODEL_ID, threshold: float = THRESHOLD, cache_dir: str | None = None):
        self.model_id = model_id
        self.threshold = threshold
        self.cache_dir = cache_dir or model_cache()
        self._model = None
        self._processor = None
        self._device = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel, AutoProcessor

            self._device = device()
            dtype = torch.float16 if self._device == "cuda" else torch.float32
            self._processor = AutoProcessor.from_pretrained(self.model_id, cache_dir=self.cache_dir)
            self._model = AutoModel.from_pretrained(self.model_id, cache_dir=self.cache_dir, dtype=dtype,
                                                    use_safetensors=True).to(self._device).eval()
        return self._processor, self._model

    def raw(self, images: list[bytes], texts: list[str]) -> tuple[list[list[float]], list[list[float]]]:
        """Sigmoid probabilities and logits, images × texts."""
        import torch

        pictures = []
        for data in images:
            with Image.open(BytesIO(data)) as source:
                pictures.append(source.convert("RGB"))
        all_probs: list[list[float]] = []
        all_logits: list[list[float]] = []
        with GPU_LOCK:
            processor, model = self._load()
            for start in range(0, len(pictures), 32):
                batch = pictures[start:start + 32]
                inputs = processor(text=texts, images=batch, padding="max_length", return_tensors="pt")
                inputs = inputs.to(self._device)
                if self._device == "cuda":
                    inputs["pixel_values"] = inputs["pixel_values"].half()
                with torch.inference_mode():
                    logits = model(**inputs).logits_per_image.float()
                all_probs += torch.sigmoid(logits).cpu().tolist()
                all_logits += logits.cpu().tolist()
        return all_probs, all_logits

    def score(self, images: list[bytes], terms: list[ClassTerms]) -> list[Verdict]:
        if not images:
            return []
        texts, owners = prompts(terms)
        probs, logits = self.raw(images, texts)
        return [decide(p, l, owners, self.threshold) for p, l in zip(probs, logits)]


class RelevanceChecker:
    """SigLIP first; photos it does not accept get a Grounding DINO look (small objects in scenes),
    and photos still uncertain can optionally go to the NIM vision model."""

    def __init__(self, model: RelevanceModel | None = None, detectors=None, use_nim: bool | None = None):
        self.model = model or RelevanceModel()
        self.detectors = detectors
        self.use_nim = (os.getenv("CV_AGENT_RELEVANCE_NIM", "0") == "1") if use_nim is None else use_nim

    async def check(self, images: list[bytes], terms: list[ClassTerms]) -> list[Verdict]:
        verdicts = await asyncio.to_thread(self.model.score, images, terms)
        if self.detectors is not None:
            verdicts = await self._second_look(images, terms, verdicts)
        if self.use_nim and any(item.status == "uncertain" for item in verdicts):
            verdicts = await self._resolve_with_nim(images, terms, verdicts)
        return verdicts

    async def _second_look(self, images, terms, verdicts: list[Verdict]) -> list[Verdict]:
        pending = [index for index, item in enumerate(verdicts) if item.status != "relevant"]
        if not pending:
            return verdicts
        found = await asyncio.to_thread(self.detectors.detect, [images[i] for i in pending], terms, ("gdino",))
        for index, result in zip(pending, found):
            boxes = result["gdino"]
            old = verdicts[index]
            if boxes:
                best = max(boxes, key=lambda box: box.get("score", 0))
                verdicts[index] = Verdict("relevant", best["label"], old.score, old.scores,
                                          f"GDINO thấy {best['label']} ({best.get('score', 0):.2f}); SigLIP {old.score:.3f}.")
            elif old.status == "uncertain" and "tránh" not in old.reason:
                verdicts[index] = Verdict("irrelevant", old.best_class, old.score, old.scores,
                                          "SigLIP không chắc và GDINO không thấy đối tượng.")
        return verdicts

    async def _resolve_with_nim(self, images: list[bytes], terms: list[ClassTerms], verdicts: list[Verdict]):
        from src.services.image_relevance import RelevanceChecker as NimChecker

        classes = [item.name for item in terms]
        pending = [index for index, item in enumerate(verdicts) if item.status == "uncertain"][:12]
        try:
            answers = await NimChecker().check([{"data": images[i], "boxes": []} for i in pending], classes)
        except Exception as exc:  # NIM is optional; the SigLIP verdict stands.
            logger.warning("NIM tie-break failed (%s)", type(exc).__name__)
            return verdicts
        for index, answer in zip(pending, answers):
            if answer.method != "nim":
                continue
            old = verdicts[index]
            if answer.status == "matched":
                verdicts[index] = Verdict("relevant", answer.matched_classes[0], old.score, old.scores,
                                          "NIM xác nhận có lớp yêu cầu (SigLIP không chắc).")
            elif answer.status == "rejected":
                verdicts[index] = Verdict("irrelevant", old.best_class, old.score, old.scores,
                                          "NIM không thấy lớp yêu cầu (SigLIP không chắc).")
        return verdicts

"""Decide the label of one photo and whether it can enter the dataset without a human.

Detection:
* source boxes whose label maps to a requested class are trusted (method ``source``);
  requested classes the source does not annotate are added by detector consensus;
* photos without usable labels are labelled by Grounding DINO + OWLv2. Boxes both models agree
  on (IoU ≥ 0.5, same class) are kept. 1 − F1 between the two models is the disagreement; above
  the review threshold the photo goes to the human review queue, highest disagreement first.
Classification: the source class (folder / ontology) or the search query's class, confirmed by
the relevance check for unlabelled web photos.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from src.models.requirements import ClassTerms
from src.sources.models import SourceCandidate, SourceImage
from src.vision import boxes as B


@dataclass
class LabelResult:
    status: str                    # accepted | review | rejected
    method: str                    # source | auto | source+auto | web | none
    boxes: list[dict] = field(default_factory=list)
    class_label: str | None = None
    reason: str = ""
    disagreement: float | None = None
    detail: dict = field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        if self.boxes:
            return sorted({box["label"] for box in self.boxes})
        return [self.class_label] if self.class_label else []


def consensus(first: list[dict], second: list[dict], threshold: float = 0.5) -> list[dict]:
    """Average of matched box pairs: an object both detectors found."""
    merged = []
    for i, j, _ in B.match(first, second, threshold):
        a, b = first[i], second[j]
        box = {"label": a["label"], **{k: round((a[k] + b[k]) / 2, 6) for k in ("x", "y", "w", "h")}}
        box["score"] = round((a.get("score", 0) + b.get("score", 0)) / 2, 4)
        merged.append(box)
    return merged


class Labeler:
    def __init__(self, detectors=None, review_threshold: float = 0.34, auto_label: bool = True,
                 qa_every: int = 10):
        self.detectors = detectors
        self.review_threshold = review_threshold
        self.auto_label = auto_label and detectors is not None
        self.qa_every = qa_every
        self._seen = 0

    async def _detect(self, images: list[bytes], terms: list[ClassTerms]) -> list[dict]:
        return await asyncio.to_thread(self.detectors.detect, images, terms)

    def _from_detectors(self, found: dict, base: list[dict] | None = None, method: str = "auto") -> LabelResult:
        gdino, owl = found["gdino"], found["owl"]
        agreed = consensus(gdino, owl)
        gap = round(B.disagreement(gdino, owl), 4)
        boxes = (base or []) + agreed
        detail = {"gdino": len(gdino), "owl": len(owl), "agreed": len(agreed)}
        if not gdino and not owl:
            if base:
                return LabelResult("accepted", "source", base, reason="Nguồn có nhãn; detector không thêm lớp nào.",
                                   disagreement=0.0, detail=detail)
            return LabelResult("rejected", method, reason="Cả GDINO và OWLv2 đều không thấy đối tượng.",
                               disagreement=gap, detail=detail)
        if not boxes:
            # One model saw something the other did not: keep GDINO's guess for a human to confirm.
            return LabelResult("review", method, gdino or owl, reason="Hai detector không thống nhất.",
                               disagreement=gap, detail=detail)
        if gap > self.review_threshold:
            return LabelResult("review", method, boxes, reason=f"Độ bất đồng GDINO–OWLv2 {gap:.2f} cao.",
                               disagreement=gap, detail=detail)
        return LabelResult("accepted", method, boxes, reason=f"GDINO và OWLv2 đồng thuận (bất đồng {gap:.2f}).",
                           disagreement=gap, detail=detail)

    async def label_batch(self, images: list[SourceImage], candidate: SourceCandidate, terms: list[ClassTerms],
                          task_type: str, verdicts: list | None = None) -> list[LabelResult]:
        verdicts = verdicts or [None] * len(images)
        if task_type == "classification":
            return [self._classify(image, candidate, verdict) for image, verdict in zip(images, verdicts)]
        results: list[LabelResult | None] = [None] * len(images)
        to_detect: list[tuple[int, list[ClassTerms], list[dict]]] = []
        covered = set(candidate.class_map.values())
        missing_terms = [item for item in terms if item.name not in covered]
        for index, (image, verdict) in enumerate(zip(images, verdicts)):
            mapped = [{**box, "label": candidate.class_map[box["label"]]}
                      for box in image.boxes if box.get("label") in candidate.class_map]
            exhaustive = candidate.label_type == "bbox" and not candidate.access.get("guess_labels")
            if mapped:
                self._seen += 1
                if missing_terms and self.auto_label:
                    to_detect.append((index, missing_terms, mapped))
                elif self.auto_label and self.qa_every and self._seen % self.qa_every == 0:
                    to_detect.append((index, [t for t in terms if t.name in covered], mapped))   # QA sample
                else:
                    results[index] = LabelResult("accepted", "source", mapped, reason="Nhãn nguồn khớp lớp yêu cầu.")
                continue
            if exhaustive and candidate.class_map:
                # A detection dataset labels every instance of its classes: no box means no object.
                results[index] = LabelResult("rejected", "source", reason="Ảnh không có box lớp yêu cầu.")
                continue
            if verdict is not None and verdict.status == "irrelevant":
                results[index] = LabelResult("rejected", "none", reason=verdict.reason,
                                             detail={"relevance": verdict.record()})
                continue
            if not self.auto_label:
                results[index] = LabelResult("review", "none", reason="Ảnh chưa có nhãn; cần gán nhãn tay.")
                continue
            to_detect.append((index, terms, []))
        if to_detect:
            found = await self._detect([images[index].data for index, _, _ in to_detect], terms)
            for (index, subset, base), detections in zip(to_detect, found):
                wanted = {item.name for item in subset}
                detections = {name: [box for box in boxes if box["label"] in wanted]
                              for name, boxes in detections.items()}
                if base and not missing_terms:
                    # QA sample of a labelled source: compare source boxes with GDINO, keep source labels.
                    gap = round(B.disagreement(base, detections["gdino"]), 4)
                    results[index] = LabelResult("accepted", "source", base, reason="Nhãn nguồn (mẫu QA).",
                                                 disagreement=None, detail={"qa_source_vs_gdino": gap})
                else:
                    results[index] = self._from_detectors(detections, base, "source+auto" if base else "auto")
                if verdicts[index] is not None:
                    results[index].detail["relevance"] = verdicts[index].record()
        return [item for item in results if item is not None]

    def _classify(self, image: SourceImage, candidate: SourceCandidate, verdict) -> LabelResult:
        label = image.class_label
        if label and label in candidate.class_map:
            label = candidate.class_map[label]
        elif image.boxes:
            mapped = {candidate.class_map[box["label"]] for box in image.boxes if box.get("label") in candidate.class_map}
            label = mapped.pop() if len(mapped) == 1 else None
        if not label:
            return LabelResult("rejected", "none", reason="Không xác định được lớp của ảnh.")
        if candidate.kind != "image_search":
            return LabelResult("accepted", "source", class_label=label, reason="Lớp lấy từ nhãn nguồn.")
        if verdict is None:
            return LabelResult("review", "web", class_label=label, reason="Ảnh web chưa được kiểm tra.")
        detail = {"relevance": verdict.record()}
        if verdict.status == "relevant" and verdict.best_class == label:
            return LabelResult("accepted", "web", class_label=label, reason=verdict.reason, detail=detail)
        if verdict.status == "irrelevant":
            return LabelResult("rejected", "web", class_label=label, reason=verdict.reason, detail=detail)
        return LabelResult("review", "web", class_label=label, reason=verdict.reason, detail=detail)

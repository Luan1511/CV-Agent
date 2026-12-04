"""Turn observed evidence about a source into one comparable score.

score = class_match × label_fit × (0.3 + 0.7 × probe) × (0.5 + 0.5 × availability) × license
Every factor is in 0..1 and is stored in ``score_parts`` so the UI can show why a source won.
"""
from __future__ import annotations

import math

from src.sources.models import SourceCandidate

LABEL_FIT = {
    "object_detection": {"bbox": 1.0, "mask": 0.7, "class_label": 0.4, "none": 0.35, "unknown": 0.2},
    "classification": {"class_label": 1.0, "bbox": 0.9, "mask": 0.8, "none": 0.6, "unknown": 0.2},
    "segmentation": {"mask": 1.0, "bbox": 0.4, "class_label": 0.2, "none": 0.15, "unknown": 0.1},
}
NON_COMMERCIAL = ("nc", "noncommercial", "non commercial", "research only", "academic")
MIN_PROBE_RATE = 0.25


def license_factor(name: str) -> float:
    text = (name or "").lower().replace("-", " ")
    if not text or text in ("unknown", "other", "none"):
        return 0.75
    if any(word in text.split() or word in text for word in NON_COMMERCIAL):
        return 0.85
    return 1.0


def availability(count: int | None) -> float:
    if count is None:
        return 0.5
    return min(1.0, math.log10(1 + max(count, 0)) / 3)   # 1000+ usable images → full credit.


def hard_reject(candidate: SourceCandidate, n_classes: int) -> str | None:
    if candidate.status == "rejected":
        return candidate.reject_reason or "Đã loại."
    if candidate.has_images is False:
        return "Không có ảnh."
    if candidate.inspected and not candidate.class_map:
        return "Không có nhãn khớp lớp yêu cầu."
    probe = candidate.probe or {}
    if probe.get("n", 0) >= 4 and probe.get("rate", 1.0) < MIN_PROBE_RATE:
        return f"Ảnh mẫu không đúng lớp ({probe.get('relevant', 0)}/{probe['n']} ảnh liên quan)."
    return None


def score(candidate: SourceCandidate, n_classes: int, task_type: str) -> SourceCandidate:
    reason = hard_reject(candidate, n_classes)
    if reason:
        if candidate.status != "rejected":
            candidate.reject(reason)
        candidate.score = 0.0
        return candidate
    covered = len(set(candidate.class_map.values())) if candidate.inspected else 0
    class_match = covered / max(1, n_classes) if candidate.inspected else 0.25
    fit = LABEL_FIT.get(task_type, LABEL_FIT["object_detection"]).get(candidate.label_type, 0.2)
    probe = (candidate.probe or {}).get("rate")
    probe_factor = 0.3 + 0.7 * (probe if probe is not None else 0.5)
    available = availability(candidate.image_count)
    lic = license_factor(candidate.license)
    parts = {"class_match": round(class_match, 3), "label_fit": fit,
             "probe": round(probe if probe is not None else -1, 3),
             "availability": round(available, 3), "license": lic}
    candidate.score = round(class_match * fit * probe_factor * (0.5 + 0.5 * available) * lic, 4)
    candidate.score_parts = parts
    return candidate

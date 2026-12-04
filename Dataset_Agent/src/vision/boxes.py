"""Box conversions and agreement measures.

Project convention: {"label", "x", "y", "w", "h"} with center x/y and size in 0..1.
"""
from __future__ import annotations

from collections.abc import Sequence

BoxFormat = str   # "xywh" (COCO, top-left + size) or "xyxy" (corners)


def clamp01(value: float) -> float:
    return min(1.0, max(0.0, value))


def from_corners(label: str, x1: float, y1: float, x2: float, y2: float, width: float, height: float,
                 **extra) -> dict | None:
    """Absolute corners -> normalized center box, clipped to the image. None if degenerate."""
    if not width or not height:
        return None
    left, top = clamp01(x1 / width), clamp01(y1 / height)
    right, bottom = clamp01(x2 / width), clamp01(y2 / height)
    if right - left <= 1e-4 or bottom - top <= 1e-4:
        return None
    return {"label": label, "x": (left + right) / 2, "y": (top + bottom) / 2,
            "w": right - left, "h": bottom - top, **extra}


def convert(label: str, values: Sequence[float], fmt: BoxFormat, width: float, height: float,
            normalized: bool = False, **extra) -> dict | None:
    if len(values) != 4:
        return None
    a, b, c, d = (float(v) for v in values)
    if normalized:
        width_scale, height_scale = 1.0, 1.0
    else:
        width_scale, height_scale = float(width), float(height)
    if fmt == "xyxy":
        return from_corners(label, a, b, c, d, width_scale, height_scale, **extra)
    return from_corners(label, a, b, a + c, b + d, width_scale, height_scale, **extra)


def guess_format(rows: Sequence[tuple[Sequence[float], float, float]]) -> tuple[BoxFormat, bool, str]:
    """Decide between COCO xywh and corner xyxy from (box, image width, image height) samples.

    Returns (format, normalized, reason). A box whose corners would be inverted cannot be xyxy;
    a box that overflows the image as xywh but fits as xyxy cannot be xywh. Ties fall back to
    the COCO convention and are reported as ambiguous.
    """
    if not rows:
        return "xywh", False, "Chưa có box để xác định định dạng."
    normalized = all(max(abs(v) for v in box) <= 1.0001 for box, _, _ in rows)
    not_xyxy = not_xywh = 0
    for box, width, height in rows:
        if len(box) != 4:
            continue
        a, b, c, d = box
        w_lim = 1.02 if normalized else width * 1.02
        h_lim = 1.02 if normalized else height * 1.02
        if c <= a or d <= b:
            not_xyxy += 1
        elif c > w_lim or d > h_lim:
            not_xyxy += 1
        if a + c > w_lim or b + d > h_lim:
            not_xywh += 1
    if not_xyxy and not not_xywh:
        return "xywh", normalized, "Có box không hợp lệ nếu đọc theo góc, nên dùng xywh."
    if not_xywh and not not_xyxy:
        return "xyxy", normalized, "Có box tràn ảnh nếu đọc theo xywh, nên dùng xyxy."
    if not_xywh and not_xyxy:
        return "xywh", normalized, "Box không khớp định dạng nào hoàn toàn; tạm dùng xywh."
    return "xywh", normalized, "Cả hai cách đọc đều hợp lệ; tạm dùng xywh theo chuẩn COCO."


def corners(box: dict) -> tuple[float, float, float, float]:
    return (box["x"] - box["w"] / 2, box["y"] - box["h"] / 2, box["x"] + box["w"] / 2, box["y"] + box["h"] / 2)


def iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = corners(a)
    bx1, by1, bx2, by2 = corners(b)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def match(first: list[dict], second: list[dict], threshold: float = 0.5) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching of same-label boxes by IoU, highest overlap first."""
    pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(first) for j, b in enumerate(second)
                    if a["label"] == b["label"]), reverse=True)
    used_a, used_b, result = set(), set(), []
    for score, i, j in pairs:
        if score >= threshold and i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            result.append((i, j, score))
    return result


def disagreement(first: list[dict], second: list[dict], threshold: float = 0.5) -> float:
    """1 - F1 between two box sets: 0 when they agree, 1 when nothing matches.

    Two empty sets agree (0.0). Used to rank images for human review.
    """
    if not first and not second:
        return 0.0
    matched = len(match(first, second, threshold))
    return 1.0 - (2 * matched) / (len(first) + len(second))


def to_xywh_abs(box: dict, width: int, height: int) -> list[float]:
    """Normalized center box -> COCO absolute [x, y, w, h]."""
    x1, y1, x2, y2 = corners(box)
    x1, y1 = clamp01(x1) * width, clamp01(y1) * height
    x2, y2 = clamp01(x2) * width, clamp01(y2) * height
    return [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]

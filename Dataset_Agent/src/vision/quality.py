"""Cheap photo quality gate run before any model: size, blur, exposure."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage

MIN_SIDE = 224
MIN_SHARPNESS = 30.0     # Laplacian variance on a 512px grey copy; below this the photo is a blur.
DARK, BRIGHT = 18.0, 242.0


@dataclass
class Quality:
    ok: bool
    reason: str
    width: int
    height: int
    sharpness: float
    brightness: float

    def record(self) -> dict:
        return asdict(self)


def assess(data: bytes) -> Quality:
    with Image.open(BytesIO(data)) as source:
        width, height = source.size
        grey = source.convert("L")
        grey.thumbnail((512, 512))
        pixels = np.asarray(grey, dtype=np.float32)
    sharpness = float(ndimage.laplace(pixels).var())
    brightness = float(pixels.mean())
    if min(width, height) < MIN_SIDE:
        return Quality(False, f"Ảnh quá nhỏ ({width}×{height}).", width, height, sharpness, brightness)
    if sharpness < MIN_SHARPNESS:
        return Quality(False, f"Ảnh mờ (độ nét {sharpness:.0f}).", width, height, sharpness, brightness)
    if brightness < DARK or brightness > BRIGHT:
        return Quality(False, f"Ảnh quá tối/sáng (độ sáng {brightness:.0f}).", width, height, sharpness, brightness)
    return Quality(True, "", width, height, sharpness, brightness)

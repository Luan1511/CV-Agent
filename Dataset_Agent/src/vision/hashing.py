"""Perceptual hash (DCT pHash) for near-duplicate removal across sources."""
from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
from scipy.fft import dctn

NEAR_DUPLICATE = 6   # Hamming distance on 64 bits; re-encodes and resizes stay well below this.


def phash(data: bytes) -> int:
    with Image.open(BytesIO(data)) as source:
        grey = source.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coefficients = dctn(np.asarray(grey, dtype=np.float64), norm="ortho")[:8, :8].flatten()
    low = coefficients[1:]                     # Skip DC; it only encodes overall brightness.
    bits = np.concatenate([[False], low > np.median(low)])
    return int("".join("1" if bit else "0" for bit in bits), 2)


def distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def to_signed(value: int) -> int:
    """SQLite stores signed 64-bit integers."""
    return value - (1 << 64) if value >= 1 << 63 else value


def from_signed(value: int) -> int:
    return value + (1 << 64) if value < 0 else value


class DuplicateIndex:
    def __init__(self, hashes: list[int] | None = None):
        self.hashes: list[int] = list(hashes or [])

    def find(self, value: int, limit: int = NEAR_DUPLICATE) -> int | None:
        """Index of a stored near-duplicate, or None."""
        if not self.hashes:
            return None
        stored = np.array(self.hashes, dtype=np.uint64)
        diff = np.bitwise_xor(stored, np.uint64(value))
        counts = np.unpackbits(diff.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)
        best = int(counts.argmin())
        return best if counts[best] <= limit else None

    def add(self, value: int) -> None:
        self.hashes.append(value)

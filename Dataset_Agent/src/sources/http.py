"""HTTP helpers shared by source adapters: one client, bounded downloads, image decoding."""
from __future__ import annotations

import asyncio
from io import BytesIO

import httpx
from PIL import Image

USER_AGENT = "Mozilla/5.0 (compatible; cv-agent/0.3; dataset research)"
MAX_IMAGE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000
STORE_SIDE = 1600   # Large photos are downscaled before storage; boxes are normalized anyway.


def client(timeout: float = 25) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT},
                             limits=httpx.Limits(max_connections=16, max_keepalive_connections=8))


async def get_json(http: httpx.AsyncClient, url: str, *, params=None, retries: int = 2):
    delay = 1.0
    for attempt in range(retries + 1):
        response = await http.get(url, params=params)
        if response.status_code in (429, 502, 503, 504) and attempt < retries:
            await asyncio.sleep(delay)
            delay *= 2
            continue
        response.raise_for_status()
        return response.json()
    raise httpx.HTTPError("unreachable")


async def read_bytes(http: httpx.AsyncClient, url: str, limit: int = MAX_IMAGE_BYTES) -> bytes:
    data = bytearray()
    async with http.stream("GET", url) as reply:
        reply.raise_for_status()
        async for chunk in reply.aiter_bytes():
            data.extend(chunk)
            if len(data) > limit:
                raise ValueError("File exceeds the download limit.")
    return bytes(data)


def to_jpeg(data: bytes, max_side: int = STORE_SIDE) -> tuple[bytes, int, int]:
    """Decode any supported photo, drop alpha and EXIF rotation issues, return JPEG and size."""
    try:
        with Image.open(BytesIO(data)) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("Image is too large.")
            source.load()
            image = source.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError("Image is too large.") from exc
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format="JPEG", quality=90)
    return output.getvalue(), image.width, image.height

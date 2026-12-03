"""NVIDIA NIM image relevance classifier with numbered grids and reasoning.

Original images are preserved. Only successful decisions are copied to output.
"""
import asyncio
import base64
import io
import json
import logging
import os
import shutil
import time
from pathlib import Path
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"


class ClassifyResult(BaseModel):
    image_path: str
    class_name: str
    is_correct: bool = False
    confidence: str = "low"
    reason: str = ""
    error: str = ""


class ClassifyStats(BaseModel):
    class_name: str
    total: int = 0
    correct: int = 0
    incorrect: int = 0
    errors: int = 0
    accuracy: float = 0.0
    correct_dir: str = ""
    incorrect_dir: str = ""
    results: list[ClassifyResult] = Field(default_factory=list)


class RateLimiter:
    def __init__(self, rpm: int = 5):
        if rpm <= 0:
            raise ValueError("rpm must be positive")
        self.min_interval = 60.0 / rpm
        self._lock = asyncio.Lock()
        self._last_request = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            gap = self.min_interval - (time.monotonic() - self._last_request)
            if gap > 0:
                await asyncio.sleep(gap)
            self._last_request = time.monotonic()


CLASSIFY_PROMPT = """\
You are filtering a web-crawled image dataset. Many crawled images are completely
irrelevant -- wrong subject, unrelated content, or pure noise from search results.

Target dataset class: "{class_name}"

Task: Is this image RELEVANT to "{class_name}"?

KEEP the image (is_relevant = true) if:
- It visually shows "{class_name}" or anything directly related to it
- It could plausibly be used as a training image for this class, even if imperfect
- It shows related context: habitat, lifecycle stage, container, or environment

REMOVE the image (is_relevant = false) if:
- It has ZERO visual connection to "{class_name}" (e.g., a sports team photo in a larvae dataset)
- It is clearly a logo, advertisement, meme, or screenshot of unrelated content
- The dominant subject is something entirely different with no relation whatsoever

Be LENIENT: keep borderline images. Only remove clearly irrelevant content.

Answer ONLY with valid JSON, no markdown, no extra text:
{{"is_relevant": true, "confidence": "high", "reason": "One brief sentence"}}
"""

# Prompt cho Grid mode: danh gia nhieu anh cung luc
GRID_CLASSIFY_PROMPT = """\
You are filtering a web-crawled image dataset.
This image is a grid of {n} images, each labeled with a number in the top-left corner.

Target dataset class: "{class_name}"

For EACH numbered image (1 to {n}), decide if it is RELEVANT to "{class_name}".

KEEP (true) if:
- The image visually shows "{class_name}" or anything directly related
- Could be used as a training image, even if imperfect
- Shows related context: habitat, lifecycle stage, container, or environment

REMOVE (false) if:
- Zero visual connection to "{class_name}" (e.g., a football club photo in a larvae dataset)
- Logo, advertisement, meme, screenshot of unrelated content
- Clearly a completely different subject

Be LENIENT: only remove images that are clearly irrelevant.

Return ONLY a JSON array of exactly {n} booleans (true/false), one per image:
[true, false, true, true]

No other text, no explanation, just the JSON array.
"""


class NIMImageClassifier:
    def __init__(
        self, api_key: str = "", model_name: str = "", rpm: int = 5,
        max_image_size: int = 1024, grid_size: int = 2,
        validated_dir: str = "data/validated", rejected_dir: str = "data/rejected",
        invoke_url: str = "", max_tokens: int | None = None,
        reasoning_budget: int | None = None, timeout: float | None = None,
    ):
        self.api_key = (api_key or os.getenv("NVIDIA_API_KEY", "")).strip()
        if not self.api_key or self.api_key == "your_nvidia_api_key_here":
            raise ValueError("NVIDIA_API_KEY not set. Add NVIDIA_API_KEY=nvapi-... to Dataset_Agent/.env")
        self.model_name = model_name or os.getenv("NVIDIA_CLASSIFY_MODEL", DEFAULT_MODEL)
        self.invoke_url = invoke_url or os.getenv(
            "NVIDIA_INVOKE_URL", "https://integrate.api.nvidia.com/v1/chat/completions")
        self.max_tokens = int(os.getenv("NVIDIA_MAX_TOKENS", "65536")) if max_tokens is None else max_tokens
        self.reasoning_budget = int(os.getenv("NVIDIA_REASONING_BUDGET", "16384")) if reasoning_budget is None else reasoning_budget
        self.timeout = float(os.getenv("NVIDIA_TIMEOUT", "300")) if timeout is None else timeout
        if not 0 < self.reasoning_budget < self.max_tokens:
            raise ValueError("Require 0 < reasoning_budget < max_tokens")
        if self.timeout <= 0 or max_image_size < 64:
            raise ValueError("timeout must be positive and max_image_size >= 64")
        self.max_image_size = max_image_size
        self.grid_size = max(1, min(grid_size, 4))
        self.batch_size = self.grid_size ** 2
        self.validated_dir = Path(validated_dir)
        self.rejected_dir = Path(rejected_dir)
        self._rate_limiter = RateLimiter(rpm)

    def _prepare_image(self, image_path: Path) -> bytes:
        from PIL import Image, ImageOps
        with Image.open(image_path) as source:
            img = ImageOps.exif_transpose(source).convert("RGB")
            img.thumbnail((self.max_image_size, self.max_image_size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85, optimize=True)
            return buf.getvalue()

    @staticmethod
    def _extract_text(response: dict) -> str:
        choice = response["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("NIM output truncated; increase NVIDIA_MAX_TOKENS")
        # reasoning_content is deliberately ignored. Some servers embed <think> in content.
        text = choice["message"].get("content")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("NIM returned no final answer")
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[1]
        elif "<think>" in text:
            raise ValueError("NIM returned unfinished reasoning")
        text = text.strip()
        if text.startswith("```") and text.endswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return text

    @staticmethod
    def _parse_response(text: str) -> dict:
        result = json.loads(text)
        if not isinstance(result, dict) or type(result.get("is_relevant")) is not bool:
            raise ValueError("Expected JSON object with boolean is_relevant")
        return result

    @staticmethod
    def _parse_grid_response(text: str, expected: int) -> list[bool]:
        result = json.loads(text)
        if (not isinstance(result, list) or len(result) != expected
                or any(type(value) is not bool for value in result)):
            raise ValueError(f"Expected exactly {expected} JSON booleans")
        return result

    def _payload(self, image_bytes: bytes, prompt: str) -> dict:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        return {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
            ]}],
            "model": self.model_name, "max_tokens": self.max_tokens,
            "reasoning_budget": self.reasoning_budget, "stream": False,
            "temperature": 0.6, "top_p": 0.95,
        }

    @staticmethod
    def _retry_delay(value: str | None, attempt: int) -> float:
        if value:
            try:
                return max(0.0, float(value))
            except ValueError:
                try:
                    return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError):
                    pass
        return 15.0 * (2 ** attempt)

    async def _request(self, image_bytes: bytes, prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for attempt in range(3):
                await self._rate_limiter.acquire()
                try:
                    response = await client.post(self.invoke_url, headers=headers, json=self._payload(image_bytes, prompt))
                except httpx.TransportError:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(self._retry_delay(None, attempt))
                    continue
                if response.status_code == 429 or 500 <= response.status_code < 600:
                    if attempt < 2:
                        delay = self._retry_delay(response.headers.get("Retry-After"), attempt)
                        logger.warning("[NIM] HTTP %s; retrying in %.1fs", response.status_code, delay)
                        await asyncio.sleep(delay)
                        continue
                response.raise_for_status()
                return self._extract_text(response.json())
        raise RuntimeError("NIM retries exhausted")

    async def classify_image(self, image_path: Path, class_name: str) -> ClassifyResult:
        try:
            image_bytes = self._prepare_image(image_path)
            text = await self._request(image_bytes, CLASSIFY_PROMPT.format(class_name=class_name))
            parsed = self._parse_response(text)
            return ClassifyResult(image_path=str(image_path), class_name=class_name,
                                  is_correct=parsed["is_relevant"],
                                  confidence=str(parsed.get("confidence", "low")),
                                  reason=str(parsed.get("reason", "")))
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                raise ValueError("NVIDIA API authentication failed; check NVIDIA_API_KEY and model access") from None
            return ClassifyResult(image_path=str(image_path), class_name=class_name, error=str(exc))
        except Exception as exc:
            return ClassifyResult(image_path=str(image_path), class_name=class_name, error=str(exc))

    async def classify_grid(self, batch: list[Path], class_name: str) -> list[bool | None]:
        if not batch:
            return []
        if len(batch) == 1:
            result = await self.classify_image(batch[0], class_name)
            return [None if result.error else result.is_correct]
        image_bytes, actual = self._build_grid(batch)
        if actual != len(batch):
            raise ValueError("Some images could not be loaded into the grid")
        text = await self._request(image_bytes, GRID_CLASSIFY_PROMPT.format(n=len(batch), class_name=class_name))
        return self._parse_grid_response(text, len(batch))

    async def classify_directory(self, source_dir: Path, class_name: str,
                                 move_files: bool = True) -> ClassifyStats:
        """Copy successful classifications; move_files=False previews without output writes."""
        images = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        safe = class_name.replace(" ", "_").replace("/", "__").replace("\\", "__")
        validated = self.validated_dir / f"nim__{safe}"
        rejected = self.rejected_dir / f"nim__{safe}"
        stats = ClassifyStats(class_name=class_name, total=len(images),
                              correct_dir=str(validated), incorrect_dir=str(rejected))
        for start in range(0, len(images), self.batch_size):
            batch = images[start:start + self.batch_size]
            error = ""
            try:
                decisions = await self.classify_grid(batch, class_name)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (401, 403):
                    raise ValueError("NVIDIA API authentication failed; check NVIDIA_API_KEY and model access") from None
                decisions, error = [None] * len(batch), str(exc)
            except ValueError as exc:
                if "authentication failed" in str(exc):
                    raise
                decisions, error = [None] * len(batch), str(exc)
            except Exception as exc:
                decisions, error = [None] * len(batch), str(exc)
            for image_path, keep in zip(batch, decisions):
                result = ClassifyResult(image_path=str(image_path), class_name=class_name,
                                        is_correct=keep is True, confidence="grid")
                if keep is None:
                    result.error = error or "No valid classification returned"
                    stats.errors += 1
                    logger.warning("[NIM] Unclassified %s: %s", image_path.name, result.error)
                else:
                    try:
                        if move_files:
                            self._copy(image_path, validated if keep else rejected)
                        if keep:
                            stats.correct += 1
                        else:
                            stats.incorrect += 1
                        logger.info("[NIM] %s %s", "KEEP" if keep else "REJECT", image_path.name)
                    except OSError as exc:
                        result.error = str(exc)
                        stats.errors += 1
                stats.results.append(result)
        classified = stats.correct + stats.incorrect
        stats.accuracy = stats.correct / classified * 100 if classified else 0.0
        return stats

    @staticmethod
    def _copy(source: Path, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / source.name
        if not dest.exists():
            shutil.copy2(source, dest)

    def _build_grid(self, image_paths: list) -> tuple:
        """
        Ghep N anh (N = grid_size x grid_size) thanh 1 buc anh luoi JPEG.

        Layout vi du voi grid_size=2 (4 anh):
          ┌───┬───┐
          │ 1 │ 2 │
          ├───┼───┤
          │ 3 │ 4 │
          └───┴───┘

        Moi anh duoc danh so vang (1..N) o goc trai-tren de NIM tham chieu.

        Returns:
            (jpeg_bytes, actual_count)  actual_count <= len(image_paths)
        """
        from PIL import Image, ImageDraw

        gs = self.grid_size
        cell = self.max_image_size // gs  # Kich thuoc moi o trong luoi
        grid_w = cell * gs
        grid_h = cell * gs

        # Nen toi de tranh 504 timeout khi grid lon
        grid_img = Image.new("RGB", (grid_w, grid_h), color=(30, 30, 30))
        draw = ImageDraw.Draw(grid_img)

        actual_count = 0
        for i, img_path in enumerate(image_paths[: gs * gs]):
            row, col = divmod(i, gs)
            x, y = col * cell, row * cell

            # Ve anh vao o luoi
            try:
                from PIL import ImageOps
                img = Image.open(str(img_path))
                img.load()

                # 1. Auto-rotate EXIF
                try:
                    img = ImageOps.exif_transpose(img)
                except Exception:
                    pass

                # 2. Alpha channel compositing cho PNG / WebP
                if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                    rgba_img = img.convert("RGBA")
                    bg = Image.new("RGB", rgba_img.size, (255, 255, 255))
                    bg.paste(rgba_img, mask=rgba_img.split()[3])
                    img = bg
                elif img.mode != "RGB":
                    img = img.convert("RGB")

                img.thumbnail((cell, cell), Image.LANCZOS)
                # Can giua trong o
                px = x + (cell - img.width) // 2
                py = y + (cell - img.height) // 2
                grid_img.paste(img, (px, py))
                actual_count += 1
            except Exception as e:
                logger.debug(f"[Grid] Skip {img_path.name}: {e}")

            # Nhan so: font to (24-36px) phu hop voi cell + nen den om vua khit + chu vang
            label = str(i + 1)
            font_size = max(22, cell // 12)
            try:
                from PIL import ImageFont
                font = ImageFont.load_default(size=font_size)
            except Exception:
                font = None

            pad = 6
            text_x = x + pad
            text_y = y + pad
            bbox = draw.textbbox((text_x, text_y), label, font=font)
            rect_box = [bbox[0] - 5, bbox[1] - 4, bbox[2] + 5, bbox[3] + 4]

            draw.rectangle(rect_box, fill=(0, 0, 0))
            draw.text((text_x, text_y), label, fill=(255, 220, 0), font=font)

        # Nen luoi phan cach
        for r in range(1, gs):
            draw.line([(0, r * cell), (grid_w, r * cell)], fill=(80, 80, 80), width=2)
        for c in range(1, gs):
            draw.line([(c * cell, 0), (c * cell, grid_h)], fill=(80, 80, 80), width=2)

        buf = io.BytesIO()
        grid_img.save(buf, format="JPEG", quality=82, optimize=True)
        return buf.getvalue(), actual_count


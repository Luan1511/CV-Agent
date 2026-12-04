"""
Gemini Vision Image Classifier — Post-crawl Verification (v2)
═════════════════════════════════════════════════════════════
Fixes vs v1:
  - Switch sang google.genai (SDK moi, google.generativeai deprecated)
  - Global RateLimiter: dam bao khong qua RPM limit (default 10 RPM safe)
  - Auto-resize anh -> max 1024px truoc khi gui (tranh 504 Timeout)
  - Exponential backoff cho ca 429 (rate limit) va 504 (timeout)
  - max_concurrent=1 by default (sequential, an toan nhat voi free tier)

API Key: GEMINI_API_KEY trong .env
SDK moi: pip install google-genai
"""
import asyncio
import io
import json
import logging
import os
import shutil
import time
import warnings
from pathlib import Path

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# Suppress Gemini thinking model's thought_signature warning (cosmetic noise)
warnings.filterwarnings("ignore", message=".*thought_signature.*")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class DailyQuotaExceededError(Exception):
    """Raised khi daily quota (RPD) het. Khong retry duoc, phai doi den ngay hom sau."""
    pass

# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Global Rate Limiter — dam bao khong bao gio vuot RPM
# ─────────────────────────────────────────────────────────────────────────────

class RateLimiter:
    """
    Token bucket rate limiter cho Gemini API.
    Dam bao khoang cach toi thieu giua cac request de tranh 429.

    Free tier Gemini Flash: 15 RPM -> min_interval = 4.0s
    Su dung rpm=10 (conservative) de dam bao an toan.
    """

    def __init__(self, rpm: int = 5):
        self.min_interval = 60.0 / rpm
        self._lock = asyncio.Lock()
        self._last_request: float = 0.0

    async def acquire(self) -> None:
        """Cho den khi duoc phep gui request tiep theo."""
        async with self._lock:
            now = time.monotonic()
            gap = self.min_interval - (now - self._last_request)
            if gap > 0:
                logger.debug(f"[RateLimit] Waiting {gap:.1f}s...")
                await asyncio.sleep(gap)
            self._last_request = time.monotonic()

    def reset(self) -> None:
        """Reset timing sau khi sleep dai (vi du: sau khi het rate limit).
        Goi sau asyncio.sleep() dai de tranh double-wait lan tiep theo."""
        self._last_request = 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Prompt
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# GeminiImageClassifier
# ─────────────────────────────────────────────────────────────────────────────

class GeminiImageClassifier:
    """
    Phan loai anh crawl dung Gemini Vision API (google.genai SDK moi).

    Workflow:
      Load image -> Resize (max 1024px) -> RateLimiter.acquire()
      -> Gemini Vision -> Parse JSON -> Move to validated/rejected

    Default settings (safe cho free tier 15 RPM):
      max_concurrent = 1  (sequential)
      rpm            = 10 (conservative, tranh burst)
      max_image_size = 1024px (tranh 504 timeout)
    """

    def __init__(
        self,
        api_key: str = "",
        model_name: str = "",
        rpm: int = 5,
        max_image_size: int = 1024,
        grid_size: int = 2,
        validated_dir: str = "data/validated",
        rejected_dir: str = "data/rejected",
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY not set.\n"
                "  1. Lay key mien phi: https://aistudio.google.com/app/apikey\n"
                "  2. Them vao .env: GEMINI_API_KEY=AIzaSy..."
            )
        self.model_name = model_name or os.getenv("GEMINI_CLASSIFY_MODEL", "gemini-2.5-flash")
        self.max_image_size = max_image_size
        # grid_size=2 -> luoi 2x2 (4 anh/request, tiet kiem 75% quota)
        # grid_size=3 -> luoi 3x3 (9 anh/request, tiet kiem 88% quota)
        # grid_size=1 -> che do don (1 anh/request, cu)
        self.grid_size = max(1, min(grid_size, 4))  # Clamp [1..4]
        self.batch_size = self.grid_size * self.grid_size
        self.validated_dir = Path(validated_dir)
        self.rejected_dir = Path(rejected_dir)
        self._rate_limiter = RateLimiter(rpm=rpm)
        self._client = None

    def _get_client(self):
        """Lazy-init google.genai client."""
        if self._client is None:
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
                logger.info(f"[Gemini] Client initialized, model={self.model_name}")
            except ImportError:
                raise ImportError(
                    "google-genai not installed. Run: pip install google-genai"
                )
        return self._client

    def _prepare_image(self, image_path: Path) -> bytes:
        """
        Load va resize anh thanh JPEG bytes.
        Resize ve max_image_size de tranh 504 timeout khi gui file lon.
        """
        from PIL import Image
        img = Image.open(str(image_path))
        img.load()

        # Convert ve RGB (xu ly RGBA, palette, etc.)
        if img.mode not in ("RGB",):
            img = img.convert("RGB")

        # Resize neu qua lon (giam bytes, tranh timeout)
        if img.width > self.max_image_size or img.height > self.max_image_size:
            img.thumbnail((self.max_image_size, self.max_image_size), Image.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
        return buf.getvalue()

    def _parse_response(self, text: str) -> dict:
        """Parse JSON tu Gemini response, voi fallback."""
        text = text.strip()
        # Xoa markdown code block
        if "```" in text:
            text = "\n".join(
                l for l in text.split("\n")
                if not l.strip().startswith("```")
            )
        # Trich xuat JSON object
        if "{" in text and "}" in text:
            text = text[text.index("{"):text.rindex("}") + 1]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            is_relevant = '"is_relevant": true' in text.lower() or '"is_correct": true' in text.lower()
            return {"is_relevant": is_relevant, "confidence": "low", "reason": text[:80]}

    def _extract_text(self, response) -> str:
        """
        Trich xuat text tu Gemini response MA KHONG trigger thought_signature warning.
        Thay vi dung response.text (goi warning khi co thought_signature parts),
        ta doc truc tiep tu parts va chi lay text parts.
        """
        try:
            parts = response.candidates[0].content.parts
            texts = [getattr(p, "text", "") for p in parts if getattr(p, "text", None)]
            return "".join(texts)
        except (IndexError, AttributeError):
            try:
                return response.text  # Fallback
            except Exception:
                return ""

    def _build_grid(self, image_paths: list) -> tuple:
        """
        Ghep N anh (N = grid_size x grid_size) thanh 1 buc anh luoi JPEG.

        Layout vi du voi grid_size=2 (4 anh):
          ┌───┬───┐
          │ 1 │ 2 │
          ├───┼───┤
          │ 3 │ 4 │
          └───┴───┘

        Moi anh duoc danh so vang (1..N) o goc trai-tren de Gemini tham chieu.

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

    def _parse_grid_response(self, text: str, expected: int) -> list:
        """
        Parse JSON array [true, false, ...] tu Gemini response.

        Fallback:
          - Neu Gemini tra ve 1 object JSON (pham loi), tra ve [True] * expected
          - Neu array ngan hon expected, pad voi True (giu anh con lai)

        Returns:
            list of bool, do dai = expected
        """
        text = text.strip()
        # Xoa markdown code block
        if "```" in text:
            text = "\n".join(
                l for l in text.split("\n")
                if not l.strip().startswith("```")
            )

        # Tim JSON array [...]
        if "[" in text and "]" in text:
            array_str = text[text.index("[") : text.rindex("]") + 1]
            try:
                arr = json.loads(array_str)
                if isinstance(arr, list):
                    # Normalize moi phan tu sang bool
                    result = [bool(v) for v in arr]
                    # Dam bao du do dai
                    while len(result) < expected:
                        result.append(True)  # Neu thieu, giu anh (conservative)
                    return result[:expected]
            except json.JSONDecodeError:
                pass

        # Fallback: dem so lan xuat hien true/false trong text
        logger.warning(f"[Grid] Could not parse array response, keeping all {expected} images")
        return [True] * expected

    def _parse_retry_after(self, err: str) -> int:
        """Doc so giay retry-after tu error message cua Gemini API.
        VD: 'Please retry in 19.553s' -> 20
        Fallback: 30s neu khong parse duoc.
        """
        import re
        m = re.search(r'retry in ([\d.]+)s', err)
        if m:
            return int(float(m.group(1))) + 1
        return 30  # Safe fallback

    def _parse_quota_value(self, err: str) -> str:
        """Trich xuat gia tri quota tu error message. VD: 'quotaValue': '20' -> '20'."""
        import re
        m = re.search(r"'quotaValue':\s*'(\d+)'", err)
        return m.group(1) if m else "unknown"

    async def classify_image(
        self,
        image_path: Path,
        class_name: str,
    ) -> ClassifyResult:
        """
        Phan loai mot anh qua Gemini Vision.
        NOTE: Rate limiting la TRACH NHIEM CUA CALLER (classify_directory).
              Method nay chi xu ly retry khi gap loi.

        429 strategy: Sleep 65s (dam bao vuot qua cua so 60s cua API) + reset timer.
        504 strategy: Sleep 15/30s va retry.
        """
        try:
            img_bytes = self._prepare_image(image_path)
        except Exception as e:
            return ClassifyResult(
                image_path=str(image_path), class_name=class_name,
                error=f"Image load error: {e}",
            )

        prompt = CLASSIFY_PROMPT.format(class_name=class_name)

        # Retry loop — KHONG goi _rate_limiter.acquire() o day
        # Rate limiting duoc xu ly o classify_directory truoc khi goi ham nay
        for attempt in range(3):
            try:
                from google import genai
                from google.genai import types

                client = self._get_client()
                image_part = types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")

                response = await client.aio.models.generate_content(
                    model=self.model_name,
                    contents=[prompt, image_part],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=256,
                    ),
                )

                # Doc text thu cong, khong dung response.text de tranh thought_signature warning
                raw_text = self._extract_text(response)
                parsed = self._parse_response(raw_text)
                is_ok = parsed.get("is_relevant", parsed.get("is_correct", False))
                return ClassifyResult(
                    image_path=str(image_path),
                    class_name=class_name,
                    is_correct=bool(is_ok),
                    confidence=str(parsed.get("confidence", "low")),
                    reason=str(parsed.get("reason", "")),
                )

            except Exception as e:
                err = str(e)
                is_rate_limit = any(x in err for x in ("429", "RESOURCE_EXHAUSTED", "quota"))
                is_timeout = any(x in err for x in ("504", "Deadline", "timeout", "DEADLINE"))

                if is_rate_limit:
                    # Phan biet 2 loai rate limit:
                    # 1. Daily quota het (FreeTier RPD) -> KHONG the retry, fail fast
                    # 2. Per-minute limit -> co the retry sau khi cho
                    is_daily = any(x in err for x in (
                        "PerDay", "per_day", "FreeTier", "free_tier",
                        "GenerateRequestsPerDay"
                    ))

                    if is_daily:
                        # Daily quota het → dung lai, khong retry vo ich
                        raise DailyQuotaExceededError(
                            f"Daily quota exhausted for model '{self.model_name}'.\n"
                            f"Free tier limit: {self._parse_quota_value(err)} requests/day.\n"
                            f"Please wait until tomorrow (UTC midnight) or upgrade your plan.\n"
                            f"Monitor usage: https://ai.dev/rate-limit"
                        )

                    # Per-minute rate limit → doc retry-after tu error va cho
                    retry_after = self._parse_retry_after(err)
                    logger.warning(
                        f"[Gemini] 429 per-minute limit ({image_path.name}) "
                        f"attempt {attempt+1}/3 — waiting {retry_after}s (from API)..."
                    )
                    await asyncio.sleep(retry_after + 2)  # +2s buffer
                    self._rate_limiter.reset()

                elif is_timeout:
                    wait = 15 * (attempt + 1)
                    logger.warning(f"[Gemini] 504 timeout ({image_path.name}), retry {attempt+1}/3 after {wait}s...")
                    await asyncio.sleep(wait)
                else:
                    logger.error(f"[Gemini] Error {image_path.name}: {err[:100]}")
                    return ClassifyResult(
                        image_path=str(image_path), class_name=class_name,
                        error=err[:200],
                    )

        return ClassifyResult(
            image_path=str(image_path), class_name=class_name,
            error="Max retries (3) exceeded",
        )

    async def classify_grid(
        self,
        batch: list,
        class_name: str,
    ) -> list:
        """
        Phan loai mot BATCH anh bang cach ghe thanh 1 luoi va gui 1 request Gemini duy nhat.

        Args:
            batch: list[Path] — toi da grid_size x grid_size anh
            class_name: nhan can loc

        Returns:
            list[bool] — do dai = len(batch), True = KEEP, False = SKIP

        NOTE: Rate limiting la TRACH NHIEM CUA CALLER. Method nay chi xu ly retry.
        """
        if not batch:
            return []

        n = len(batch)

        # Neu chi 1 anh trong batch, dung classify_image thong thuong
        if n == 1:
            result = await self.classify_image(batch[0], class_name)
            return [result.is_correct]

        # Build grid image
        try:
            grid_bytes, actual = self._build_grid(batch)
        except Exception as e:
            logger.error(f"[Grid] Failed to build grid: {e}. Falling back to single-image mode.")
            results = []
            for img_path in batch:
                r = await self.classify_image(img_path, class_name)
                results.append(r.is_correct)
            return results

        prompt = GRID_CLASSIFY_PROMPT.format(n=n, class_name=class_name)
        names = ", ".join(p.name for p in batch[:4])
        if len(batch) > 4:
            names += f" (+{len(batch)-4} more)"

        for attempt in range(3):
            try:
                from google import genai
                from google.genai import types

                client = self._get_client()
                grid_part = types.Part.from_bytes(data=grid_bytes, mime_type="image/jpeg")

                response = await client.aio.models.generate_content(
                    model=self.model_name,
                    contents=[prompt, grid_part],
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=128,
                    ),
                )

                raw_text = self._extract_text(response)
                decisions = self._parse_grid_response(raw_text, n)
                kept = sum(decisions)
                logger.info(f"  [Grid {n}-pack] {names} → KEEP {kept}/{n}")
                return decisions

            except Exception as e:
                err = str(e)
                is_rate_limit = any(x in err for x in ("429", "RESOURCE_EXHAUSTED", "quota"))
                is_timeout = any(x in err for x in ("504", "Deadline", "timeout", "DEADLINE"))

                if is_rate_limit:
                    is_daily = any(x in err for x in (
                        "PerDay", "per_day", "FreeTier", "free_tier", "GenerateRequestsPerDay"
                    ))
                    if is_daily:
                        raise DailyQuotaExceededError(
                            f"Daily quota exhausted for model '{self.model_name}'.\n"
                            f"Free tier limit: {self._parse_quota_value(err)} requests/day.\n"
                            f"Please wait until tomorrow (UTC midnight) or upgrade your plan.\n"
                            f"Monitor usage: https://ai.dev/rate-limit"
                        )
                    retry_after = self._parse_retry_after(err)
                    logger.warning(
                        f"[Gemini] 429 per-minute (grid batch) attempt {attempt+1}/3 "
                        f"— waiting {retry_after}s..."
                    )
                    await asyncio.sleep(retry_after + 2)
                    self._rate_limiter.reset()
                elif is_timeout:
                    wait = 15 * (attempt + 1)
                    logger.warning(f"[Gemini] 504 timeout (grid batch), retry {attempt+1}/3 after {wait}s...")
                    await asyncio.sleep(wait)
                else:
                    logger.error(f"[Gemini] Grid error: {err[:120]}")
                    # Fallback: keep all (conservative)
                    return [True] * n

        logger.warning("[Gemini] Grid max retries exceeded, keeping all images in batch")
        return [True] * n

    async def classify_directory(
        self,
        source_dir: Path,
        class_name: str,
        move_files: bool = True,
    ) -> ClassifyStats:
        """
        Phan loai toan bo anh trong source_dir bang Grid Collaging.

        Grid mode (grid_size >= 2):
          - Nhom anh thanh batch kich thuoc grid_size^2
          - Ghep moi batch thanh 1 luoi anh (1 API call)
          - Tiet kiem 75-88% quota so voi single-image mode

        Single mode (grid_size == 1):
          - 1 anh / 1 API call (cu)
        """
        images = sorted([
            p for p in source_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ])

        if not images:
            logger.warning(f"[Gemini] No images in {source_dir}")
            return ClassifyStats(class_name=class_name)

        validated_dir, rejected_dir = self._output_dirs(class_name)
        stats = ClassifyStats(
            class_name=class_name,
            total=len(images),
            correct_dir=str(validated_dir),
            incorrect_dir=str(rejected_dir),
        )

        rpm = int(60 / self._rate_limiter.min_interval)
        n_batches = (len(images) + self.batch_size - 1) // self.batch_size
        eta_min = n_batches / rpm
        mode_str = (f"Grid {self.grid_size}x{self.grid_size} ({self.batch_size} imgs/call)"
                    if self.batch_size > 1 else "Single (1 img/call)")
        logger.info(
            f"[Gemini] {len(images)} images | {mode_str} | "
            f"{n_batches} API calls | {rpm} RPM | ETA ~{eta_min:.1f} min"
        )

        # Phan anh thanh cac batch
        batches = [images[i: i + self.batch_size] for i in range(0, len(images), self.batch_size)]
        processed = 0

        for batch_idx, batch in enumerate(batches):
            # Rate limit: 1 khe/1 API call (khong phai 1 khe/1 anh)
            await self._rate_limiter.acquire()

            try:
                decisions = await self.classify_grid(batch, class_name)
            except DailyQuotaExceededError as quota_err:
                logger.error(f"\n[Gemini] ⛔ DAILY QUOTA EXHAUSTED — stopping.\n{quota_err}")
                remaining = len(images) - processed
                stats.errors += remaining
                break

            # Ap dung ket qua cho tung anh trong batch
            for img_path, keep in zip(batch, decisions):
                processed += 1
                result = ClassifyResult(
                    image_path=str(img_path),
                    class_name=class_name,
                    is_correct=keep,
                    confidence="grid",
                    reason=f"Grid batch {batch_idx+1}/{len(batches)}",
                )
                stats.results.append(result)

                if keep:
                    stats.correct += 1
                    if move_files:
                        self._move(img_path, validated_dir)
                    status = "[KEEP]"
                else:
                    stats.incorrect += 1
                    if move_files:
                        self._move(img_path, rejected_dir)
                    status = "[SKIP]"

                pct = processed / len(images) * 100
                logger.info(f"  {status} [{processed}/{len(images)} {pct:.0f}%] {img_path.name}")

        classified = stats.correct + stats.incorrect
        stats.accuracy = (stats.correct / classified * 100) if classified > 0 else 0.0
        return stats

    def _output_dirs(self, class_name: str) -> tuple:
        safe = class_name.replace(" ", "_").replace("/", "__")
        v = self.validated_dir / f"gemini__{safe}"
        r = self.rejected_dir / f"gemini__{safe}"
        v.mkdir(parents=True, exist_ok=True)
        r.mkdir(parents=True, exist_ok=True)
        return v, r

    def _move(self, src: Path, dest_dir: Path) -> None:
        dest = dest_dir / src.name
        if not dest.exists():
            shutil.copy2(str(src), str(dest))

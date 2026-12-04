"""
Image Validator Tool — Phase 5: Data Validation
═══════════════════════════════════════════════════
2-layer validation pipeline:

  [1] ImageQualityChecker  → kiểm tra thuần túy (PIL): resolution, blur, brightness, corruption
  [2] SemanticValidator    → SigLIP/CLIP zero-shot: ảnh có đúng chủ đề không?

Không cần GPU — chạy trên CPU được (chậm hơn nhưng vẫn dùng được).
"""
import asyncio
import logging
import shutil
from pathlib import Path
from typing import Optional

from src.models.validation import (
    DatasetValidationSummary,
    ImageQualityResult,
    ImageValidationResult,
    RejectionReason,
    SemanticScore,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Thresholds (configurable)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_MIN_WIDTH      = 64       # pixels
DEFAULT_MIN_HEIGHT     = 64       # pixels
DEFAULT_MIN_BLUR       = 20.0     # Laplacian variance (below = blurry)
DEFAULT_MIN_BRIGHTNESS = 15.0     # pixel mean (below = too dark)
DEFAULT_MAX_BRIGHTNESS = 245.0    # pixel mean (above = overexposed)
DEFAULT_SEMANTIC_THRESHOLD = 0.20 # SigLIP cosine similarity (below = not relevant)


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1: Quality Checker
# ─────────────────────────────────────────────────────────────────────────────

class ImageQualityChecker:
    """
    Kiểm tra chất lượng ảnh thuần túy dùng PIL + numpy.
    Không cần GPU, không cần model ML.

    Checks:
      - File không bị corrupt (PIL có thể mở)
      - Resolution đủ lớn (width × height >= min)
      - Mode = RGB (không phải grayscale hay RGBA thuần)
      - Không quá mờ (Laplacian variance > threshold)
      - Độ sáng hợp lý (brightness in [min, max])
    """

    def __init__(
        self,
        min_width: int = DEFAULT_MIN_WIDTH,
        min_height: int = DEFAULT_MIN_HEIGHT,
        min_blur_score: float = DEFAULT_MIN_BLUR,
        min_brightness: float = DEFAULT_MIN_BRIGHTNESS,
        max_brightness: float = DEFAULT_MAX_BRIGHTNESS,
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.min_blur_score = min_blur_score
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness

    def check(self, image_path: str) -> ImageQualityResult:
        """Sync check — chạy trong executor từ async context."""
        from PIL import Image
        import numpy as np

        result = ImageQualityResult(image_path=image_path)

        # ── Corruption check ──────────────────────────────────────────────────
        try:
            img = Image.open(image_path)
            img.verify()            # detect corruption
            img = Image.open(image_path)  # reopen sau verify
        except Exception as e:
            result.is_corrupted = True
            result.passed = False
            result.rejection_reason = RejectionReason.CORRUPTED
            logger.debug(f"[Quality] CORRUPTED: {image_path} — {e}")
            return result

        result.width, result.height = img.size
        result.mode = img.mode

        # ── Convert sang RGB để tính toán ────────────────────────────────────
        try:
            img_rgb = img.convert("RGB")
            arr = np.array(img_rgb, dtype=np.float32)
        except Exception as e:
            result.is_corrupted = True
            result.passed = False
            result.rejection_reason = RejectionReason.CORRUPTED
            return result

        # ── Resolution check ──────────────────────────────────────────────────
        if result.width < self.min_width or result.height < self.min_height:
            result.passed = False
            result.rejection_reason = RejectionReason.TOO_SMALL
            return result

        # ── Brightness check ──────────────────────────────────────────────────
        result.brightness = float(arr.mean())
        if result.brightness < self.min_brightness:
            result.passed = False
            result.rejection_reason = RejectionReason.TOO_DARK
            return result
        if result.brightness > self.max_brightness:
            result.passed = False
            result.rejection_reason = RejectionReason.TOO_BRIGHT
            return result

        # ── Blur check (Laplacian variance — numpy vectorized) ────────────────
        gray = np.array(img.convert("L"), dtype=np.float32)
        # Laplacian 3×3 bằng numpy slice — không cần cv2, không cần loop
        # lap[r,c] = |4*center - top - bottom - left - right|
        lap = (
            4 * gray[1:-1, 1:-1]
            - gray[:-2, 1:-1]   # top
            - gray[2:,  1:-1]   # bottom
            - gray[1:-1, :-2]   # left
            - gray[1:-1, 2:]    # right
        )
        result.blur_score = float(np.var(lap))

        if result.blur_score < self.min_blur_score:
            result.passed = False
            result.rejection_reason = RejectionReason.BLURRY
            return result

        return result

    async def check_async(self, image_path: str) -> ImageQualityResult:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.check(image_path))


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2: Semantic Validator — SigLIP / CLIP zero-shot
# ─────────────────────────────────────────────────────────────────────────────

class SemanticValidator:
    """
    Dùng SigLIP (ưu tiên) hoặc CLIP để đánh giá độ liên quan của ảnh với class.

    Zero-shot: không cần train, chỉ cần text description của class.
    Ảnh có cosine similarity < threshold → NOT_RELEVANT → reject.

    Lazy loading: model chỉ được load khi gọi validate lần đầu.
    """

    def __init__(
        self,
        model_name: str = "google/siglip-base-patch16-224",
        threshold: float = DEFAULT_SEMANTIC_THRESHOLD,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.threshold = threshold
        self.device = device
        self._model = None
        self._processor = None
        self._loaded = False

    def _load_model(self):
        """Load model lần đầu (lazy)."""
        if self._loaded:
            return
        logger.info(f"[Semantic] Loading model: {self.model_name}")
        try:
            from transformers import AutoProcessor, AutoModel
            import torch
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
            self._model.eval()
            self._loaded = True
            logger.info(f"[Semantic] Model loaded on {self.device}")
        except Exception as e:
            logger.error(f"[Semantic] Failed to load {self.model_name}: {e}")
            raise

    def _build_text_prompts(self, classes: list[str]) -> list[str]:
        """Chuyển class names thành text prompts có ngữ nghĩa."""
        return [f"a photo of {cls.replace('_', ' ')}" for cls in classes]

    def score(self, image_path: str, classes: list[str]) -> SemanticScore:
        """Tính similarity score của ảnh với từng class. Sync."""
        self._load_model()

        from PIL import Image
        import torch

        result = SemanticScore(image_path=image_path)

        try:
            image = Image.open(image_path).convert("RGB")
            text_prompts = self._build_text_prompts(classes)

            inputs = self._processor(
                text=text_prompts,
                images=image,
                return_tensors="pt",
                padding=True,
            )

            with torch.no_grad():
                outputs = self._model(**inputs)

            # SigLIP / CLIP: image_embeds × text_embeds → logits
            if hasattr(outputs, "logits_per_image"):
                # SigLIP style
                logits = outputs.logits_per_image[0]
                scores = torch.sigmoid(logits)
            else:
                # CLIP style
                logits = outputs.logits_per_image[0]
                scores = logits.softmax(dim=-1)

            scores_np = scores.cpu().numpy().tolist()
            result.class_scores = {cls: float(s) for cls, s in zip(classes, scores_np)}
            result.best_class = max(result.class_scores, key=result.class_scores.get)
            result.best_score = result.class_scores[result.best_class]

            if result.best_score < self.threshold:
                result.passed = False
                result.rejection_reason = RejectionReason.NOT_RELEVANT

        except Exception as e:
            logger.error(f"[Semantic] Score error for {image_path}: {e}")
            # Graceful degradation: nếu model lỗi, không reject ảnh
            result.passed = True
            result.best_score = 0.0
            result.class_scores = {c: 0.0 for c in classes}

        return result

    async def score_async(self, image_path: str, classes: list[str]) -> SemanticScore:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.score(image_path, classes))


# ─────────────────────────────────────────────────────────────────────────────
# Combined Validator — orchestrate Quality → Semantic
# ─────────────────────────────────────────────────────────────────────────────

class ImageValidator:
    """
    Orchestrate: Quality Check → (nếu pass) Semantic Check.
    Move ảnh sang validated/ hoặc rejected/ sau khi kiểm tra.
    """

    def __init__(
        self,
        classes: list[str],
        validated_dir: str = "data/validated",
        rejected_dir: str = "data/rejected",
        quality_checker: Optional[ImageQualityChecker] = None,
        semantic_validator: Optional[SemanticValidator] = None,
        skip_semantic: bool = False,
    ):
        self.classes = classes
        self.validated_dir = Path(validated_dir)
        self.rejected_dir = Path(rejected_dir)
        self.validated_dir.mkdir(parents=True, exist_ok=True)
        self.rejected_dir.mkdir(parents=True, exist_ok=True)
        self.quality = quality_checker or ImageQualityChecker()
        self.semantic = semantic_validator or SemanticValidator()
        self.skip_semantic = skip_semantic

    def _get_dest_dir(self, dataset_id: str, valid: bool) -> Path:
        safe_name = dataset_id.replace("/", "__")
        base = self.validated_dir if valid else self.rejected_dir
        path = base / safe_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _move_image(self, src: Path, dest_dir: Path) -> str:
        dest = dest_dir / src.name
        # Nếu trùng tên, thêm suffix
        if dest.exists():
            dest = dest_dir / f"{src.stem}_{src.stat().st_size}{src.suffix}"
        shutil.copy2(str(src), str(dest))
        return str(dest)

    async def validate_image(
        self,
        image_path: str,
        dataset_id: str,
    ) -> ImageValidationResult:
        """Validate một ảnh qua 2 lớp kiểm tra, rồi move vào thư mục đúng."""
        result = ImageValidationResult(image_path=image_path)

        # ── Layer 1: Quality ──────────────────────────────────────────────────
        quality = await self.quality.check_async(image_path)
        result.quality = quality

        if not quality.passed:
            result.valid = False
            result.rejection_reason = quality.rejection_reason
            dest_dir = self._get_dest_dir(dataset_id, valid=False)
            result.dest_path = self._move_image(Path(image_path), dest_dir)
            return result

        # ── Layer 2: Semantic (optional) ──────────────────────────────────────
        if not self.skip_semantic:
            semantic = await self.semantic.score_async(image_path, self.classes)
            result.semantic = semantic

            if not semantic.passed:
                result.valid = False
                result.rejection_reason = semantic.rejection_reason
                dest_dir = self._get_dest_dir(dataset_id, valid=False)
                result.dest_path = self._move_image(Path(image_path), dest_dir)
                return result

        # ── Passed both ───────────────────────────────────────────────────────
        dest_dir = self._get_dest_dir(dataset_id, valid=True)
        result.dest_path = self._move_image(Path(image_path), dest_dir)
        return result

    async def validate_dataset_dir(
        self,
        dataset_id: str,
        source_dir: str,
        max_concurrent: int = 4,
    ) -> DatasetValidationSummary:
        """
        Validate tất cả ảnh trong một thư mục dataset.
        Xử lý song song với semaphore (max_concurrent = 4 để không overload CPU).
        """
        source_path = Path(source_dir)
        image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
        image_files = [
            f for f in source_path.rglob("*")
            if f.suffix.lower() in image_extensions
        ]

        logger.info(
            f"[Validator] Dataset {dataset_id}: {len(image_files)} images to validate"
        )

        summary = DatasetValidationSummary(
            dataset_id=dataset_id,
            source_dir=source_dir,
            total_checked=len(image_files),
        )

        if not image_files:
            return summary

        semaphore = asyncio.Semaphore(max_concurrent)

        async def validate_with_limit(f):
            async with semaphore:
                return await self.validate_image(str(f), dataset_id)

        results = await asyncio.gather(
            *[validate_with_limit(f) for f in image_files],
            return_exceptions=True,
        )

        blur_scores, brightness_scores, semantic_scores = [], [], []

        for r in results:
            if isinstance(r, Exception):
                summary.total_rejected += 1
                summary.rejection_breakdown["error"] = \
                    summary.rejection_breakdown.get("error", 0) + 1
                continue

            if r.valid:
                summary.total_valid += 1
            else:
                summary.total_rejected += 1
                reason = r.rejection_reason or "unknown"
                summary.rejection_breakdown[reason] = \
                    summary.rejection_breakdown.get(reason, 0) + 1

            if r.quality:
                blur_scores.append(r.quality.blur_score)
                brightness_scores.append(r.quality.brightness)
            if r.semantic and r.semantic.best_score > 0:
                semantic_scores.append(r.semantic.best_score)

        if blur_scores:
            summary.avg_blur_score = sum(blur_scores) / len(blur_scores)
        if brightness_scores:
            summary.avg_brightness = sum(brightness_scores) / len(brightness_scores)
        if semantic_scores:
            summary.avg_semantic_score = sum(semantic_scores) / len(semantic_scores)

        logger.info(
            f"[Validator] {dataset_id}: {summary.total_valid} valid, "
            f"{summary.total_rejected} rejected"
        )
        return summary

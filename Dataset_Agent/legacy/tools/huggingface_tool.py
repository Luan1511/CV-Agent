"""
HuggingFace Dataset Tool — Phase 3: Source Discovery
═══════════════════════════════════════════════════════
3-step pipeline cho HuggingFace Hub:

  [1] HuggingFaceSearcher  → gọi HF Hub API, tìm datasets theo query
  [2] HuggingFaceAnalyzer  → LLM đọc metadata, quyết định lấy/bỏ
  [3] HuggingFaceDownloader → tải ảnh từ dataset được chọn → lưu local (raw/)

Sau này sẽ upload lên MinIO khi infra sẵn sàng.
"""
import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Optional

from src.models.discovery import (
    DatasetAnalysis,
    DatasetSearchResult,
    DiscoveredDataset,
    DownloadDecision,
)
from src.models.requirements import DatasetRequirement
from src.services.llm import get_llm_provider

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1: Searcher — Gọi HuggingFace Hub API
# ─────────────────────────────────────────────────────────────────────────────

class HuggingFaceSearcher:
    """
    Tìm datasets trên HuggingFace Hub theo search query.
    Sử dụng huggingface_hub.HfApi — không cần API key cho search cơ bản.
    """

    TASK_TAG_MAP = {
        "object_detection": ["object-detection"],
        "classification": ["image-classification"],
        "segmentation": ["image-segmentation"],
        "keypoint": ["keypoint-detection"],
    }

    def __init__(self, max_results_per_query: int = 10):
        from huggingface_hub import HfApi
        self._api = HfApi()
        self.max_results = max_results_per_query

    def search(
        self,
        query: str,
        task_type: str = "object_detection",
        max_results: Optional[int] = None,
    ) -> list[DatasetSearchResult]:
        """
        Tìm kiếm đồng bộ (sync) — dùng trong async qua run_in_executor.
        Trả về raw API results.
        """
        limit = max_results or self.max_results
        task_tags = self.TASK_TAG_MAP.get(task_type, [])

        try:
            logger.info(f"[HF Search] query={query!r}, limit={limit}")

            results = list(self._api.list_datasets(
                search=query,
                limit=limit,
                sort="downloads",
                direction=-1,
            ))

            # Fallback: nếu multi-word query trả về 0, thử từ đầu tiên
            if not results and " " in query:
                first_word = query.split()[0]
                logger.info(f"[HF Search] Retrying with first keyword: {first_word!r}")
                results = list(self._api.list_datasets(
                    search=first_word,
                    limit=limit,
                    sort="downloads",
                    direction=-1,
                ))

            parsed: list[DatasetSearchResult] = []
            for ds in results:
                try:
                    parsed.append(DatasetSearchResult(
                        dataset_id=ds.id,
                        platform="huggingface",
                        name=ds.id,
                        description=getattr(ds, "description", "") or "",
                        tags=list(getattr(ds, "tags", []) or []),
                        downloads=int(getattr(ds, "downloads", 0) or 0),
                        likes=int(getattr(ds, "likes", 0) or 0),
                        size_bytes=getattr(ds, "size_in_bytes", None),
                        num_rows=None,  # sẽ lấy trong analyzer nếu cần
                        license=str(getattr(ds, "license", "unknown") or "unknown"),
                        url=f"https://huggingface.co/datasets/{ds.id}",
                        search_query=query,
                    ))
                except Exception as e:
                    logger.warning(f"[HF Search] Failed to parse dataset {getattr(ds, 'id', '?')}: {e}")

            logger.info(f"[HF Search] Found {len(parsed)} datasets for query={query!r}")
            return parsed

        except Exception as e:
            logger.error(f"[HF Search] API error for query={query!r}: {e}")
            return []

    async def search_async(
        self,
        query: str,
        task_type: str = "object_detection",
        max_results: Optional[int] = None,
    ) -> list[DatasetSearchResult]:
        """Async wrapper — chạy sync search trong thread pool."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.search(query, task_type, max_results),
        )

    async def search_multi_query(
        self,
        queries: list[str],
        task_type: str = "object_detection",
        max_per_query: int = 5,
    ) -> list[DatasetSearchResult]:
        """
        Tìm kiếm song song nhiều queries, deduplicate theo dataset_id.
        """
        tasks = [
            self.search_async(q, task_type, max_per_query)
            for q in queries
        ]
        results_per_query = await asyncio.gather(*tasks, return_exceptions=True)

        seen_ids: set[str] = set()
        all_results: list[DatasetSearchResult] = []

        for r in results_per_query:
            if isinstance(r, Exception):
                logger.warning(f"[HF Search] Query failed: {r}")
                continue
            for dataset in r:
                if dataset.dataset_id not in seen_ids:
                    seen_ids.add(dataset.dataset_id)
                    all_results.append(dataset)

        logger.info(f"[HF Search] Total unique datasets: {len(all_results)} from {len(queries)} queries")
        return all_results


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2: Analyzer — LLM đọc metadata, quyết định lấy/bỏ
# ─────────────────────────────────────────────────────────────────────────────

ANALYZE_SYSTEM_PROMPT = """You are an expert ML dataset curator.
You will receive metadata about a HuggingFace dataset and the target requirement.
Analyze if this dataset is suitable for download.

Decision criteria:
- DOWNLOAD: Dataset clearly contains images relevant to the target classes. Has reasonable size and accessible license.
- PARTIAL: Dataset is relevant but very large — recommend downloading a subset.
- SKIP: Dataset is irrelevant, too small, corrupted, text-only, non-image, private, or has restrictive license.

For image datasets, try to identify:
- image_column: the column name that contains the images (e.g., "image", "img", "photo", "pixel_values")
- label_column: the column name for labels (e.g., "label", "category", "objects", "annotations")

Respond ONLY with valid JSON:
{
  "decision": "download",
  "relevance_score": 0.87,
  "reason": "Dataset contains labeled images of domestic cats including Persian breed. Good download count indicates quality.",
  "image_column": "image",
  "label_column": "label",
  "max_images_to_download": null
}"""

ANALYZE_USER_TEMPLATE = """Target Requirement:
- Task: {task_type}
- Classes: {classes}
- Annotation: {annotation_type}

HuggingFace Dataset Metadata:
- ID: {dataset_id}
- URL: {url}
- Description: {description}
- Tags: {tags}
- Downloads: {downloads}
- Likes: {likes}
- License: {license}
- Size: {size_bytes}

Should we download this dataset?"""

# ── Batch prompts ─────────────────────────────────────────────────────────────

BATCH_ANALYZE_SYSTEM_PROMPT = """You are an expert ML dataset curator.
You will receive a list of HuggingFace dataset metadata entries and a target ML task requirement.
Analyze ALL datasets at once and decide for each: download, partial, or skip.

Decision criteria:
- download  : Dataset clearly contains IMAGES relevant to target classes. Accessible license.
- partial   : Relevant image dataset but very large — only download a subset.
- skip      : Irrelevant, text-only, audio-only, code, private, or corrupted.

For each image dataset identify:
- image_column : column holding images (e.g. "image", "img", "photo", "pixel_values")
- label_column : column holding labels (e.g. "label", "category", "objects", "annotations")

IMPORTANT: Be GENEROUS — if a dataset MIGHT contain relevant images, prefer "partial" over "skip".
Only hard-skip datasets that are clearly non-image (audio, text, code).

You MUST return a JSON array with EXACTLY one object per dataset, in the same order:
[
  {
    "index": 0,
    "dataset_id": "...",
    "decision": "download",
    "relevance_score": 0.90,
    "reason": "Contains cat and dog images with bounding box labels.",
    "image_column": "image",
    "label_column": "label",
    "max_images_to_download": null
  },
  {
    "index": 1,
    "dataset_id": "...",
    "decision": "skip",
    "relevance_score": 0.0,
    "reason": "Audio-only dataset, no images.",
    "image_column": null,
    "label_column": null,
    "max_images_to_download": null
  }
]"""

BATCH_ANALYZE_USER_TEMPLATE = """Target Requirement:
- Task       : {task_type}
- Classes    : {classes}
- Annotation : {annotation_type}

Analyze these {n} datasets and return a JSON array with {n} decisions:

{dataset_list}

Return a JSON array with exactly {n} items."""


class HuggingFaceAnalyzer:
    """
    Sử dụng LLM để phân tích metadata của các datasets tìm được.

    BATCH MODE (mặc định): Gộp tất cả N datasets vào 1 LLM call duy nhất.
      - Trước: N calls × ~1,300 tokens ≈ 19,500 tokens (với 15 datasets)
      - Sau  : 1 call  × ~2,000 tokens ≈ 2,000 tokens  (tiết kiệm ~90%)
      - Không bị rate-limit do quá nhiều concurrent requests

    FALLBACK: Nếu batch thất bại, chuyển sang sequential với retry.
    """

    def __init__(self, relevance_threshold: float = 0.3):
        self.threshold = relevance_threshold
        self._llm = get_llm_provider()

    # ── Retry helper ───────────────────────────────────────────────────────────

    async def _call_with_retry(
        self,
        system_prompt: str,
        user_prompt: str,
        max_retries: int = 4,
    ) -> "dict | list":
        """Gọi LLM với exponential backoff khi gặp 429. Delays: 5→15→30→60s."""
        delays = [5, 15, 30, 60]
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return await self._llm.complete_json(system_prompt, user_prompt)
            except Exception as e:
                is_rate_limit = "429" in str(e) or "rate_limit" in str(e).lower()
                if is_rate_limit and attempt < max_retries:
                    wait = delays[min(attempt, len(delays) - 1)]
                    logger.warning(
                        f"[HF Analyze] 429 rate limit (attempt {attempt+1}/{max_retries+1}). "
                        f"Waiting {wait}s..."
                    )
                    await asyncio.sleep(wait)
                    last_exc = e
                else:
                    raise
        raise last_exc  # type: ignore

    # ── Batch helpers ──────────────────────────────────────────────────────────

    def _build_batch_prompt(
        self,
        datasets: list[DatasetSearchResult],
        requirement: DatasetRequirement,
    ) -> str:
        lines: list[str] = []
        for i, ds in enumerate(datasets):
            desc = (ds.description or "N/A")[:300]
            tags = ", ".join(ds.tags[:15])
            size = f"{ds.size_bytes:,}" if ds.size_bytes else "unknown"
            lines.append(
                f"[{i}] dataset_id={ds.dataset_id}\n"
                f"    tags={tags}\n"
                f"    description={desc}\n"
                f"    downloads={ds.downloads}, likes={ds.likes}, "
                f"license={ds.license}, size={size}"
            )
        dataset_list = "\n\n".join(lines)
        return BATCH_ANALYZE_USER_TEMPLATE.format(
            task_type=requirement.task_type,
            classes=", ".join(requirement.classes),
            annotation_type=requirement.annotation_type,
            n=len(datasets),
            dataset_list=dataset_list,
        )

    def _parse_batch_response(
        self,
        raw: "dict | list",
        datasets: list[DatasetSearchResult],
    ) -> list[DatasetAnalysis]:
        # Unwrap nếu LLM trả về dict thay vì array
        if isinstance(raw, dict):
            for key in ("results", "datasets", "decisions", "items"):
                if key in raw and isinstance(raw[key], list):
                    raw = raw[key]
                    break
            else:
                raw = list(raw.values())[0] if raw else []

        id_to_ds = {ds.dataset_id: ds for ds in datasets}
        analyses: list[DatasetAnalysis] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            ds_id = item.get("dataset_id", "")
            if ds_id not in id_to_ds:
                idx = item.get("index", -1)
                if isinstance(idx, int) and 0 <= idx < len(datasets):
                    ds_id = datasets[idx].dataset_id
                else:
                    continue
            analyses.append(DatasetAnalysis(
                dataset_id=ds_id,
                decision=str(item.get("decision", DownloadDecision.SKIP)).lower(),
                relevance_score=float(item.get("relevance_score", 0.0)),
                reason=item.get("reason", ""),
                image_column=item.get("image_column"),
                label_column=item.get("label_column"),
                max_images_to_download=item.get("max_images_to_download"),
            ))
        logger.info(f"[HF Analyze] Batch parsed {len(analyses)}/{len(datasets)} results")
        return analyses

    # ── Single with retry (fallback) ───────────────────────────────────────────

    async def analyze(
        self,
        dataset: DatasetSearchResult,
        requirement: DatasetRequirement,
    ) -> DatasetAnalysis:
        """Phân tích MỘT dataset với retry — dùng trong fallback path."""
        logger.info(f"[HF Analyze] Single: {dataset.dataset_id}")
        user_prompt = ANALYZE_USER_TEMPLATE.format(
            task_type=requirement.task_type,
            classes=", ".join(requirement.classes),
            annotation_type=requirement.annotation_type,
            dataset_id=dataset.dataset_id,
            url=dataset.url,
            description=(dataset.description or "N/A")[:400],
            tags=", ".join(dataset.tags[:15]),
            downloads=dataset.downloads,
            likes=dataset.likes,
            license=dataset.license,
            size_bytes=f"{dataset.size_bytes:,}" if dataset.size_bytes else "unknown",
        )
        try:
            raw = await self._call_with_retry(ANALYZE_SYSTEM_PROMPT, user_prompt)
            return DatasetAnalysis(
                dataset_id=dataset.dataset_id,
                decision=str(raw.get("decision", DownloadDecision.SKIP)).lower(),
                relevance_score=float(raw.get("relevance_score", 0.0)),
                reason=raw.get("reason", ""),
                image_column=raw.get("image_column"),
                label_column=raw.get("label_column"),
                max_images_to_download=raw.get("max_images_to_download"),
            )
        except Exception as e:
            logger.error(f"[HF Analyze] Single error for {dataset.dataset_id}: {e}")
            return DatasetAnalysis(
                dataset_id=dataset.dataset_id,
                decision=DownloadDecision.SKIP,
                relevance_score=0.0,
                reason=f"Analysis failed: {e}",
            )

    # ── Public entry point ────────────────────────────────────────────────────

    async def _analyze_batch_llm(
        self,
        datasets: list[DatasetSearchResult],
        requirement: DatasetRequirement,
        chunk_size: int = 10,
    ) -> list[DatasetAnalysis]:
        """Gộp N datasets vào ít LLM calls nhất có thể (chunked nếu > chunk_size)."""
        all_analyses: list[DatasetAnalysis] = []
        total_chunks = (len(datasets) + chunk_size - 1) // chunk_size

        for i in range(0, len(datasets), chunk_size):
            chunk = datasets[i: i + chunk_size]
            logger.info(
                f"[HF Analyze] Batch chunk {i // chunk_size + 1}/{total_chunks}: "
                f"{len(chunk)} datasets → 1 LLM call"
            )
            user_prompt = self._build_batch_prompt(chunk, requirement)
            try:
                raw = await self._call_with_retry(BATCH_ANALYZE_SYSTEM_PROMPT, user_prompt)
                all_analyses.extend(self._parse_batch_response(raw, chunk))
            except Exception as e:
                logger.error(
                    f"[HF Analyze] Batch chunk failed: {e}. "
                    f"Sequential fallback for {len(chunk)} datasets."
                )
                for ds in chunk:
                    await asyncio.sleep(3)
                    all_analyses.append(await self.analyze(ds, requirement))

        return all_analyses

    async def analyze_batch(
        self,
        datasets: list[DatasetSearchResult],
        requirement: DatasetRequirement,
        max_concurrent: int = 3,   # kept for API compat, unused in batch mode
        chunk_size: int = 10,
    ) -> list[DatasetAnalysis]:
        """
        Phân tích danh sách datasets bằng BATCH mode (1 LLM call cho tất cả):
          - Tiết kiệm ~90% token so với gọi riêng lẻ từng dataset
          - Retry tự động với exponential backoff khi gặp 429
          - Fallback sang sequential nếu batch chunk thất bại
        """
        if not datasets:
            return []
        n_calls = (len(datasets) + chunk_size - 1) // chunk_size
        logger.info(
            f"[HF Analyze] BATCH mode: {len(datasets)} datasets → {n_calls} LLM call(s)"
        )
        return await self._analyze_batch_llm(datasets, requirement, chunk_size=chunk_size)


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 3: Downloader — Tải ảnh từ dataset đã chọn
# ─────────────────────────────────────────────────────────────────────────────

class HuggingFaceDownloader:
    """
    Tải ảnh từ HuggingFace datasets đã được Analyzer chấp thuận.
    Lưu vào thư mục local raw/ (sau này upload MinIO).
    """

    def __init__(self, raw_dir: str = "data/raw"):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def _get_dataset_dir(self, dataset_id: str) -> Path:
        safe_name = dataset_id.replace("/", "__")
        path = self.raw_dir / safe_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _save_image(self, image: Any, save_path: Path) -> bool:
        """Lưu ảnh PIL vào file."""
        try:
            if hasattr(image, "save"):  # PIL Image
                image.save(str(save_path))
                return True
            elif isinstance(image, bytes):
                save_path.write_bytes(image)
                return True
            elif isinstance(image, str) and os.path.exists(image):
                import shutil
                shutil.copy(image, save_path)
                return True
        except Exception as e:
            logger.debug(f"[HF Download] Failed to save image: {e}")
        return False

    def _try_get_image(self, row: dict, image_col: Optional[str]) -> Any:
        """Thử lấy ảnh từ row với nhiều tên cột khác nhau."""
        candidates = [image_col] if image_col else []
        candidates += ["image", "img", "photo", "pixel_values", "image_path", "file"]

        for col in candidates:
            if col and col in row:
                return row[col]
        return None

    def download(
        self,
        analysis: DatasetAnalysis,
        dataset_result: DatasetSearchResult,
        max_images: int = 500,
    ) -> DiscoveredDataset:
        """
        Tải ảnh từ một HuggingFace dataset.
        Sync — gọi qua run_in_executor từ async context.
        """
        dataset_id = analysis.dataset_id
        save_dir = self._get_dataset_dir(dataset_id)
        limit = analysis.max_images_to_download or max_images
        downloaded = 0

        logger.info(f"[HF Download] Starting: {dataset_id}, max={limit}")

        try:
            from datasets import load_dataset, get_dataset_split_names

            # Auto-detect available split (some datasets have only 'test', not 'train')
            try:
                available_splits = get_dataset_split_names(dataset_id)
                split = "train" if "train" in available_splits else available_splits[0]
                logger.info(f"[HF Download] {dataset_id}: using split={split!r} (available: {available_splits})")
            except Exception:
                split = "train"

            # Streaming mode để tránh tải toàn bộ dataset nếu quá lớn
            ds = load_dataset(
                dataset_id,
                split=split,
                streaming=True,
                trust_remote_code=False,
            )

            for i, row in enumerate(ds):
                if downloaded >= limit:
                    break

                image = self._try_get_image(row, analysis.image_column)
                if image is None:
                    continue

                # Xác định extension
                ext = ".jpg"
                if hasattr(image, "format") and image.format:
                    ext = f".{image.format.lower()}"

                filename = f"{i:06d}{ext}"
                save_path = save_dir / filename

                if self._save_image(image, save_path):
                    downloaded += 1

                if downloaded % 100 == 0 and downloaded > 0:
                    logger.info(f"[HF Download] {dataset_id}: {downloaded}/{limit} images downloaded")

        except Exception as e:
            logger.error(f"[HF Download] Failed for {dataset_id}: {e}")
            return DiscoveredDataset(
                dataset_id=dataset_id,
                platform="huggingface",
                images_downloaded=downloaded,
                storage_path=str(save_dir),
                relevance_score=analysis.relevance_score,
                image_column=analysis.image_column,
                label_column=analysis.label_column,
                metadata={"error": str(e)},
            )

        logger.info(f"[HF Download] Done: {dataset_id} → {downloaded} images at {save_dir}")
        return DiscoveredDataset(
            dataset_id=dataset_id,
            platform="huggingface",
            images_downloaded=downloaded,
            storage_path=str(save_dir),
            relevance_score=analysis.relevance_score,
            image_column=analysis.image_column,
            label_column=analysis.label_column,
            metadata={"dataset_url": dataset_result.url, "tags": dataset_result.tags},
        )

    async def download_async(
        self,
        analysis: DatasetAnalysis,
        dataset_result: DatasetSearchResult,
        max_images: int = 500,
    ) -> DiscoveredDataset:
        """Async wrapper cho download."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self.download(analysis, dataset_result, max_images),
        )

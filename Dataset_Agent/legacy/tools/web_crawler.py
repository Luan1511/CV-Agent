"""
Web Image Crawler — Phase 4: Data Collector (Internet)
═══════════════════════════════════════════════════════
Pipeline:
  [1] Search  → DuckDuckGo Images (miễn phí, không cần API key)
  [2] Filter  → extension, kích thước tối thiểu, dedup URL
  [3] Download→ aiohttp async + concurrent semaphore
  [4] Validate→ PIL verify (loại bỏ ảnh hỏng / không phải ảnh)
  [5] Store   → data/raw/webcrawl__<class_name>/

Requirements: pip install duckduckgo-search aiohttp Pillow
"""
import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────────────────────────────────────

class ImageSearchResult(BaseModel):
    """Metadata của một URL ảnh tìm được."""
    url: str
    thumbnail_url: str = ""
    title: str = ""
    source_domain: str = ""
    width: int = 0
    height: int = 0
    query: str = ""

    @field_validator("width", "height", mode="before")
    @classmethod
    def _parse_int(cls, v):
        if isinstance(v, str):
            v = v.strip()
            return int(v) if v.isdigit() else 0
        return v or 0


class CrawlResult(BaseModel):
    """Kết quả crawl cho một class."""
    class_name: str
    queries_used: list[str] = Field(default_factory=list)
    total_searched: int = 0
    total_downloaded: int = 0
    total_failed: int = 0
    total_skipped: int = 0
    dest_dir: str = ""
    errors: list[str] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 1: DuckDuckGo Image Searcher
# ─────────────────────────────────────────────────────────────────────────────

class DuckDuckGoSearcher:
    """
    Tìm kiếm ảnh qua DuckDuckGo (free, không cần API key).
    Package mới: ddgs  (pip install ddgs)
    """

    def __init__(self, sleep_between_queries: float = 2.0):
        self.sleep = sleep_between_queries

    def search(self, query: str, max_results: int = 100) -> list[ImageSearchResult]:
        """Sync search — gọi trong executor."""
        try:
            from ddgs import DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS
            except ImportError:
                raise ImportError("Run: pip install ddgs")

        results: list[ImageSearchResult] = []
        for attempt in range(3):
            try:
                with DDGS() as ddgs:
                    for r in ddgs.images(query, max_results=max_results):
                        url = r.get("image", "")
                        if url:
                            results.append(ImageSearchResult(
                                url=url,
                                thumbnail_url=r.get("thumbnail", ""),
                                title=r.get("title", ""),
                                source_domain=r.get("source", ""),
                                width=r.get("width", 0),
                                height=r.get("height", 0),
                                query=query,
                            ))
                break
            except Exception as e:
                err = str(e)
                if "Ratelimit" in err or "403" in err:
                    wait = 5 * (attempt + 1)
                    logger.warning(f"[Search] DDG rate limit, waiting {wait}s...")
                    import time; time.sleep(wait)
                else:
                    logger.error(f"[Search] DDG error '{query}': {e}")
                    break

        logger.info(f"[Search] '{query}' → {len(results)} URLs")
        return results

    async def search_async(self, query: str, max_results: int = 100) -> list[ImageSearchResult]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, lambda: self.search(query, max_results))

    async def search_multi(
        self,
        queries: list[str],
        max_results_each: int = 100,
    ) -> list[ImageSearchResult]:
        """Tìm nhiều query tuần tự, dedup theo URL."""
        all_results: list[ImageSearchResult] = []
        seen: set[str] = set()

        for i, query in enumerate(queries):
            if i > 0:
                await asyncio.sleep(self.sleep)
            for r in await self.search_async(query, max_results_each):
                if r.url not in seen:
                    seen.add(r.url)
                    all_results.append(r)

        logger.info(f"[Search] Multi: {len(all_results)} unique URLs từ {len(queries)} queries")
        return all_results


class GoogleImageSearcher:
    """
    Tìm kiếm ảnh qua Google Images dùng Playwright (bypass JS protection).
    Cần: pip install playwright && playwright install chromium

    Dùng khi DuckDuckGo bị rate limit.
    """

    def __init__(self, headless: bool = True, sleep_between: float = 2.0):
        self.headless = headless
        self.sleep = sleep_between

    async def search_async(
        self,
        query: str,
        max_results: int = 100,
    ) -> list[ImageSearchResult]:
        """Dùng Playwright để scroll qua Google Images và lấy URL ảnh."""
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            logger.error("[Search] Playwright not installed. Run: pip install playwright && playwright install chromium")
            return []

        results: list[ImageSearchResult] = []
        encoded_query = query.replace(" ", "+")
        url = f"https://www.google.com/search?q={encoded_query}&tbm=isch&tbs=isz:m"

        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=self.headless)
                ctx = await browser.new_context(
                    user_agent=(
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36"
                    )
                )
                page = await ctx.new_page()
                await page.goto(url, timeout=30000)
                await page.wait_for_timeout(2000)

                # Scroll để load thêm ảnh
                for _ in range(3):
                    await page.keyboard.press("End")
                    await page.wait_for_timeout(1500)

                # Lấy tất cả img tags trong kết quả Google Images
                imgs = await page.query_selector_all("img[src^='http']")
                seen: set[str] = set()
                for img in imgs:
                    src = await img.get_attribute("src") or ""
                    data_src = await img.get_attribute("data-src") or ""
                    img_url = data_src or src
                    if img_url and img_url not in seen and img_url.startswith("http"):
                        # Skip Google's UI thumbnails (nhỏ, <100 chars)
                        if len(img_url) > 100 or "gstatic" not in img_url:
                            seen.add(img_url)
                            results.append(ImageSearchResult(
                                url=img_url,
                                query=query,
                                source_domain="google.com",
                            ))
                    if len(results) >= max_results:
                        break

                await browser.close()
        except Exception as e:
            logger.error(f"[Search] Playwright error: {e}")

        logger.info(f"[Search] Google '{query}' → {len(results)} URLs")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# LAYER 2: Async Image Downloader
# ─────────────────────────────────────────────────────────────────────────────

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
}

_ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class AsyncImageDownloader:
    """
    Tải ảnh từ URLs dùng aiohttp (async concurrent).

    Features:
      - Semaphore giới hạn concurrent connections
      - Retry 2 lần khi timeout
      - Validate ảnh bằng PIL sau khi tải
      - Skip file < min_size bytes (icon/thumbnail)
      - Filename = MD5(URL) để tránh trùng lặp
    """

    def __init__(
        self,
        timeout: float = 15.0,
        max_concurrent: int = 8,
        retry_count: int = 2,
        min_size_bytes: int = 3072,  # 3KB
    ):
        self.timeout = timeout
        self.max_concurrent = max_concurrent
        self.retry_count = retry_count
        self.min_size = min_size_bytes

    def _ext_from(self, url: str, content_type: str = "") -> str:
        path = urlparse(url).path.lower()
        for ext in _ALLOWED_EXT:
            if path.endswith(ext):
                return ext
        if "jpeg" in content_type or "jpg" in content_type:
            return ".jpg"
        if "png" in content_type:
            return ".png"
        if "webp" in content_type:
            return ".webp"
        return ".jpg"

    def _valid_image(self, path: Path) -> bool:
        try:
            from PIL import Image
            img = Image.open(str(path))
            img.verify()
            return True
        except Exception:
            return False

    async def _download_one(self, session, url: str, dest_dir: Path) -> Optional[str]:
        import aiohttp
        for attempt in range(self.retry_count + 1):
            try:
                headers = {
                    **_BROWSER_HEADERS,
                    "Referer": f"https://{urlparse(url).netloc}/",
                }
                timeout = aiohttp.ClientTimeout(total=self.timeout)
                async with session.get(url, headers=headers, timeout=timeout,
                                       allow_redirects=True, ssl=False) as resp:
                    if resp.status != 200:
                        return None
                    ct = resp.headers.get("Content-Type", "")
                    if ct and "image" not in ct and "octet-stream" not in ct:
                        return None
                    data = await resp.read()
                    if len(data) < self.min_size:
                        return None

                    ext = self._ext_from(url, ct)
                    fname = hashlib.md5(url.encode()).hexdigest()[:12] + ext
                    dest = dest_dir / fname
                    if dest.exists():
                        return str(dest)
                    dest.write_bytes(data)
                    if not self._valid_image(dest):
                        dest.unlink(missing_ok=True)
                        return None
                    return str(dest)

            except asyncio.TimeoutError:
                if attempt < self.retry_count:
                    await asyncio.sleep(1.5 ** (attempt + 1))
            except Exception as e:
                logger.debug(f"[Download] error {url}: {e}")
                break
        return None

    async def download_batch(
        self,
        results: list[ImageSearchResult],
        dest_dir: Path,
    ) -> tuple[int, int]:
        """Returns (downloaded, failed)."""
        import aiohttp

        dest_dir.mkdir(parents=True, exist_ok=True)
        sem = asyncio.Semaphore(self.max_concurrent)
        downloaded = 0
        failed = 0

        connector = aiohttp.TCPConnector(ssl=False, limit=self.max_concurrent)
        async with aiohttp.ClientSession(connector=connector) as session:

            async def _dl(r: ImageSearchResult):
                nonlocal downloaded, failed
                async with sem:
                    path = await self._download_one(session, r.url, dest_dir)
                    if path:
                        downloaded += 1
                        logger.debug(f"[Download] ✓ {Path(path).name}")
                    else:
                        failed += 1

            await asyncio.gather(*[_dl(r) for r in results], return_exceptions=True)

        return downloaded, failed


# ─────────────────────────────────────────────────────────────────────────────
# Combined: WebImageCrawler
# ─────────────────────────────────────────────────────────────────────────────

class WebImageCrawler:
    """
    Crawler chính: Search → Filter → Download.
    Không cần API key, không cần browser headless.

    Dùng:
        crawler = WebImageCrawler()
        result = await crawler.crawl_class(
            class_name="persian_cat",
            queries=["persian cat", "persian cat photo", "white persian cat"],
            max_images=300,
        )
        print(result.total_downloaded)  # e.g. 247
    """

    def __init__(
        self,
        raw_dir: str = "data/raw",
        max_results_per_query: int = 100,
        min_width: int = 100,
        min_height: int = 100,
        max_concurrent_downloads: int = 8,
        sleep_between_queries: float = 2.0,
    ):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.max_results_per_query = max_results_per_query
        self.min_width = min_width
        self.min_height = min_height
        self.searcher = DuckDuckGoSearcher(sleep_between_queries=sleep_between_queries)
        self.downloader = AsyncImageDownloader(max_concurrent=max_concurrent_downloads)

    def _dest_dir(self, class_name: str) -> Path:
        safe = f"webcrawl__{class_name.replace(' ', '_').replace('/', '__')}"
        p = self.raw_dir / safe
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _filter(self, results: list[ImageSearchResult]) -> list[ImageSearchResult]:
        """Lọc theo kích thước tối thiểu (metadata DuckDuckGo cung cấp)."""
        filtered = []
        for r in results:
            if r.width and r.width < self.min_width:
                continue
            if r.height and r.height < self.min_height:
                continue
            filtered.append(r)
        return filtered

    async def crawl_class(
        self,
        class_name: str,
        queries: list[str],
        max_images: int = 300,
    ) -> CrawlResult:
        """
        Crawl ảnh cho một class:
          1. Search nhiều query → gộp + dedup URL
          2. Filter theo kích thước
          3. Download (giới hạn tối đa max_images)
        """
        result = CrawlResult(class_name=class_name, queries_used=queries)
        dest = self._dest_dir(class_name)
        result.dest_dir = str(dest)

        # Đếm ảnh đã có sẵn để không tải lại
        existing = len(list(dest.glob("*.*")))
        need = max(0, max_images - existing)
        if need == 0:
            logger.info(f"[Crawler] {class_name}: already has {existing} images, skip")
            result.total_downloaded = existing
            return result

        logger.info(f"[Crawler] {class_name}: searching {len(queries)} queries...")
        raw = await self.searcher.search_multi(
            queries,
            max_results_each=self.max_results_per_query,
        )
        result.total_searched = len(raw)

        filtered = self._filter(raw)
        result.total_skipped = len(raw) - len(filtered)

        # Giới hạn số lượng cần tải
        to_download = filtered[:need]

        logger.info(
            f"[Crawler] {class_name}: {result.total_searched} found, "
            f"{result.total_skipped} filtered, {len(to_download)} to download"
        )

        dl, fail = await self.downloader.download_batch(to_download, dest)
        result.total_downloaded = dl + existing
        result.total_failed = fail

        logger.info(
            f"[Crawler] {class_name}: done. "
            f"downloaded={dl}, failed={fail}, total={result.total_downloaded}"
        )
        return result

    async def crawl(
        self,
        classes: list[str],
        queries_map: dict[str, list[str]],
        max_images_per_class: int = 300,
    ) -> list[CrawlResult]:
        """
        Crawl nhiều class tuần tự.
        queries_map: {class_name: [query1, query2, ...]}
        """
        results = []
        for cls in classes:
            queries = queries_map.get(cls, [cls])
            r = await self.crawl_class(cls, queries, max_images_per_class)
            results.append(r)
        return results

    @staticmethod
    def build_queries(class_name: str, extra_keywords: list[str] = None) -> list[str]:
        """
        Tự động sinh danh sách query đa dạng cho một class.
        VD: "persian cat" → ["persian cat", "persian cat photo", ...]
        """
        name = class_name.replace("_", " ")
        base = [
            name,
            f"{name} photo",
            f"{name} image",
            f"{name} high quality",
            f"real {name}",
        ]
        if extra_keywords:
            for kw in extra_keywords[:3]:
                base.append(f"{name} {kw}")
        return base


# ─────────────────────────────────────────────────────────────────────────────
# Multi-language Query Translator
# ─────────────────────────────────────────────────────────────────────────────

# Từ điển dịch thuật cho các class phổ biến trong ML dataset
# Mỗi ngôn ngữ mở thêm một pool ảnh khác biệt hoàn toàn
_TRANSLATIONS: dict[str, dict[str, str]] = {
    # Animals
    "cat":          {"zh": "猫", "ru": "кот", "es": "gato", "fr": "chat", "de": "Katze", "ja": "猫", "ar": "قطة", "ko": "고양이"},
    "dog":          {"zh": "狗", "ru": "собака", "es": "perro", "fr": "chien", "de": "Hund", "ja": "犬", "ar": "كلب", "ko": "개"},
    "bird":         {"zh": "鸟", "ru": "птица", "es": "pájaro", "fr": "oiseau", "de": "Vogel", "ja": "鳥"},
    "fish":         {"zh": "鱼", "ru": "рыба", "es": "pez", "fr": "poisson", "de": "Fisch"},
    "horse":        {"zh": "马", "ru": "лошадь", "es": "caballo", "fr": "cheval", "de": "Pferd"},
    "cow":          {"zh": "牛", "ru": "корова", "es": "vaca", "fr": "vache", "de": "Kuh"},
    "elephant":     {"zh": "大象", "ru": "слон", "es": "elefante", "fr": "éléphant"},
    "tiger":        {"zh": "老虎", "ru": "тигр", "es": "tigre", "fr": "tigre", "de": "Tiger"},
    "lion":         {"zh": "狮子", "ru": "лев", "es": "león", "fr": "lion", "de": "Löwe"},
    "panda":        {"zh": "熊猫", "ru": "панда", "es": "panda", "ja": "パンダ"},
    # Objects
    "car":          {"zh": "汽车", "ru": "автомобиль", "es": "coche", "fr": "voiture", "de": "Auto", "ja": "車"},
    "airplane":     {"zh": "飞机", "ru": "самолёт", "es": "avión", "fr": "avion", "de": "Flugzeug"},
    "flower":       {"zh": "花", "ru": "цветок", "es": "flor", "fr": "fleur", "de": "Blume", "ja": "花"},
    "tree":         {"zh": "树", "ru": "дерево", "es": "árbol", "fr": "arbre", "de": "Baum"},
    "house":        {"zh": "房子", "ru": "дом", "es": "casa", "fr": "maison", "de": "Haus"},
    "food":         {"zh": "食物", "ru": "еда", "es": "comida", "fr": "nourriture", "de": "Essen"},
    "person":       {"zh": "人", "ru": "человек", "es": "persona", "fr": "personne", "de": "Person"},
    "face":         {"zh": "脸", "ru": "лицо", "es": "cara", "fr": "visage", "de": "Gesicht"},
    "hand":         {"zh": "手", "ru": "рука", "es": "mano", "fr": "main", "de": "Hand"},
    "eye":          {"zh": "眼睛", "ru": "глаз", "es": "ojo", "fr": "œil", "de": "Auge"},
}


class QueryTranslator:
    """
    Mở rộng queries sang nhiều ngôn ngữ để tăng độ đa dạng ảnh crawl.

    Chiến lược:
      - Mỗi ngôn ngữ có pool ảnh riêng biệt trên search engine
      - Ví dụ: "cat" tiếng Anh vs "猫" tiếng Trung vs "кот" tiếng Nga
        → hoàn toàn khác nhau, tổng hợp lại gấp 3-4 lần ảnh

    Hỗ trợ 2 mode:
      1. dict_lookup: Dùng _TRANSLATIONS (nhanh, offline)
      2. llm: Gọi LLM để dịch class name chưa có trong dict (chính xác hơn)
    """

    SUPPORTED_LANGS = ["zh", "ru", "es", "fr", "de", "ja", "ko", "ar"]

    def expand(
        self,
        class_name: str,
        langs: list[str] = None,
    ) -> dict[str, str]:
        """
        Trả về {lang_code: translated_term} cho class_name.
        Ví dụ: expand("cat", ["zh","ru"]) → {"en": "cat", "zh": "猫", "ru": "кот"}
        """
        langs = langs or ["zh", "ru", "es"]
        key = class_name.lower().strip().replace("_", " ")
        result = {"en": key}

        # Tìm trong dict (hoàn chỉnh hoặc partial match)
        translations = _TRANSLATIONS.get(key, {})
        if not translations:
            # Thử tìm từ khóa chính trong tên class phức hợp
            for word in key.split():
                if word in _TRANSLATIONS:
                    translations = _TRANSLATIONS[word]
                    break

        for lang in langs:
            if lang in translations:
                result[lang] = translations[lang]

        return result

    def build_multilang_queries(
        self,
        class_name: str,
        base_queries: list[str],
        langs: list[str] = None,
    ) -> list[str]:
        """
        Sinh danh sách queries đa ngôn ngữ từ base_queries.
        VD: ["persian cat"] + langs=[zh,ru] →
            ["persian cat", "persian cat photo", "波斯猫", "персидская кошка"]
        """
        langs = langs or ["zh", "ru", "es"]
        translations = self.expand(class_name, langs)
        all_queries = list(base_queries)  # Keep English queries

        for lang, term in translations.items():
            if lang == "en":
                continue
            all_queries.append(term)
            all_queries.append(f"{term} photo")

        return all_queries


# ─────────────────────────────────────────────────────────────────────────────
# MultiSourceCrawler — Tận dụng TẤT CẢ nguồn song song
# ─────────────────────────────────────────────────────────────────────────────

class MultiSourceCrawler:
    """
    Orchestrator crawl đa nguồn song song:
      DDG        → free, no key (default)
      Wikimedia  → free REST API, CC licensed
      Bing       → Playwright (optional)
      Yandex     → Playwright, pool ảnh Đông Âu/Châu Á
      Pixabay    → API key (free tier 100/min)
      Flickr     → API key (free, CC licensed)

    + Multi-language query expansion để tăng pool ảnh lên 3-5x

    Usage:
        crawler = MultiSourceCrawler(sources=["ddg", "wikimedia", "pixabay"])
        result = await crawler.crawl_class(
            class_name="persian_cat",
            max_images=500,
            langs=["zh", "ru", "es"],
        )
    """

    ALL_SOURCES = ["ddg", "openverse", "bing", "yandex", "pixabay", "flickr"]

    def __init__(
        self,
        raw_dir: str = "data/raw",
        sources: list[str] = None,
        max_concurrent_downloads: int = 10,
        min_width: int = 100,
        min_height: int = 100,
        pixabay_key: str = "",
        flickr_key: str = "",
    ):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.sources = sources or ["ddg", "openverse"]
        self.min_width = min_width
        self.min_height = min_height
        self.translator = QueryTranslator()
        self.downloader = AsyncImageDownloader(max_concurrent=max_concurrent_downloads)

        # Lazy-import searchers từ crawler_sources
        self._pixabay_key = pixabay_key
        self._flickr_key = flickr_key

    def _get_searcher(self, source: str):
        """Khởi tạo searcher theo tên nguồn."""
        if source == "ddg":
            return DuckDuckGoSearcher()
        from src.tools.crawler_sources import (
            OpenverseSearcher, BingSearcher, YandexSearcher,
            PixabaySearcher, FlickrSearcher,
        )
        if source == "openverse":
            return OpenverseSearcher()
        if source == "bing":
            return BingSearcher()
        if source == "yandex":
            return YandexSearcher()
        if source == "pixabay":
            return PixabaySearcher(api_key=self._pixabay_key)
        if source == "flickr":
            return FlickrSearcher(api_key=self._flickr_key)
        raise ValueError(f"Unknown source: {source}")

    def _dest_dir(self, class_name: str) -> Path:
        safe = f"webcrawl__{class_name.replace(' ', '_').replace('/', '__')}"
        p = self.raw_dir / safe
        p.mkdir(parents=True, exist_ok=True)
        return p

    def _filter(self, results: list[ImageSearchResult]) -> list[ImageSearchResult]:
        seen: set[str] = set()
        out = []
        for r in results:
            if r.url in seen:
                continue
            seen.add(r.url)
            if r.width and r.width < self.min_width:
                continue
            if r.height and r.height < self.min_height:
                continue
            out.append(r)
        return out

    async def _search_source(
        self,
        source: str,
        queries: list[str],
        max_per_query: int = 100,
    ) -> list[ImageSearchResult]:
        """Tìm kiếm từ một nguồn, xử lý lỗi gracefully."""
        try:
            searcher = self._get_searcher(source)
            results: list[ImageSearchResult] = []
            seen: set[str] = set()
            for query in queries[:5]:  # giới hạn query mỗi nguồn
                if hasattr(searcher, "search_async"):
                    raw = await searcher.search_async(query, max_per_query)
                elif hasattr(searcher, "search_multi"):
                    raw = await searcher.search_multi([query], max_per_query)
                else:
                    raw = []
                for r in raw:
                    if r.url not in seen:
                        seen.add(r.url)
                        results.append(r)
                await asyncio.sleep(1.0)
            logger.info(f"[MultiSource] {source}: {len(results)} URLs")
            return results
        except Exception as e:
            logger.error(f"[MultiSource] {source} failed: {e}")
            return []

    async def crawl_class(
        self,
        class_name: str,
        max_images: int = 500,
        langs: list[str] = None,
        max_per_source: int = 100,
    ) -> CrawlResult:
        """
        Crawl từ TẤT CẢ nguồn đã cấu hình song song.
        Kết hợp multi-language queries để tối đa hoá pool ảnh.
        """
        result = CrawlResult(class_name=class_name)
        dest = self._dest_dir(class_name)
        result.dest_dir = str(dest)

        existing = len(list(dest.glob("*.*")))
        need = max(0, max_images - existing)
        if need == 0:
            result.total_downloaded = existing
            return result

        # Sinh queries đa ngôn ngữ
        base_queries = WebImageCrawler.build_queries(class_name)
        all_queries = self.translator.build_multilang_queries(
            class_name, base_queries, langs=langs or ["zh", "ru", "es"]
        )
        result.queries_used = all_queries
        logger.info(
            f"[MultiSource] '{class_name}': {len(self.sources)} sources, "
            f"{len(all_queries)} queries (multi-lang)"
        )

        # Tìm kiếm song song từ tất cả nguồn
        tasks = [
            self._search_source(src, all_queries, max_per_source)
            for src in self.sources
        ]
        source_results = await asyncio.gather(*tasks, return_exceptions=True)

        # Gộp và dedup
        all_results: list[ImageSearchResult] = []
        for r in source_results:
            if isinstance(r, list):
                all_results.extend(r)

        filtered = self._filter(all_results)
        result.total_searched = len(all_results)
        result.total_skipped = len(all_results) - len(filtered)

        to_download = filtered[:need]
        logger.info(
            f"[MultiSource] '{class_name}': total={len(all_results)}, "
            f"unique={len(filtered)}, downloading={len(to_download)}"
        )

        dl, fail = await self.downloader.download_batch(to_download, dest)
        result.total_downloaded = dl + existing
        result.total_failed = fail
        return result

    async def crawl(
        self,
        classes: list[str],
        max_images_per_class: int = 500,
        langs: list[str] = None,
    ) -> list[CrawlResult]:
        results = []
        for cls in classes:
            r = await self.crawl_class(cls, max_images_per_class, langs)
            results.append(r)
        return results


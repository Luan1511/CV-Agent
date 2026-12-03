"""
Additional Image Search Backends — Phase 4
═══════════════════════════════════════════
  OpenverseSearcher : Free REST API, CC licensed (WordPress Foundation)
  BingSearcher      : Playwright, pool ảnh khác DDG
  YandexSearcher    : Playwright, index ảnh Nga/Đông Âu rất đa dạng
  PixabaySearcher   : Free API key (pixabay.com/api/docs), chất lượng cao
  FlickrSearcher    : Free API key (flickr.com/services/api), thư viện khổng lồ
"""
import logging
import os

logger = logging.getLogger(__name__)

# Import model từ web_crawler (tránh circular import)
from src.tools.web_crawler import ImageSearchResult


# ─────────────────────────────────────────────────────────────────────────────
# Openverse (Free REST API — không cần API key, không cần bot registration)
# ─────────────────────────────────────────────────────────────────────────────

class OpenverseSearcher:
    """
    Tìm ảnh CC-licensed trên Openverse (by WordPress Foundation).
    API miễn phí, không cần key, không cần đăng ký bot.
    Nguồn ảnh: Wikimedia Commons, Flickr, Europeana, Museum Collections...

    Tăng giới hạn request: https://api.openverse.org/v1/auth_tokens/register/
    Đặt OPENVERSE_API_KEY trong .env để dùng key.
    """
    API = "https://api.openverse.org/v1/images/"

    def __init__(self, api_key: str = ""):
        self.api_key = api_key or os.getenv("OPENVERSE_API_KEY", "")

    async def search_async(self, query: str, max_results: int = 50) -> list[ImageSearchResult]:
        import aiohttp
        results: list[ImageSearchResult] = []
        headers = {"User-Agent": "DatasetBuilderBot/1.0"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            async with aiohttp.ClientSession() as sess:
                page = 1
                while len(results) < max_results:
                    resp = await sess.get(self.API, headers=headers, params={
                        "q": query,
                        "page_size": min(max_results - len(results), 20),
                        "page": page,
                        "license_type": "commercial,modification",
                        "media_type": "image",
                    })
                    if resp.status != 200:
                        break
                    data = await resp.json()
                    items = data.get("results", [])
                    if not items:
                        break
                    for item in items:
                        url = item.get("url", "")
                        if url:
                            results.append(ImageSearchResult(
                                url=url,
                                title=item.get("title", ""),
                                width=int(item.get("width") or 0),
                                height=int(item.get("height") or 0),
                                query=query,
                                source_domain="openverse.org",
                            ))
                    if not data.get("next"):
                        break
                    page += 1
        except Exception as e:
            logger.error(f"[Openverse] '{query}': {e}")
        logger.info(f"[Openverse] '{query}' → {len(results)} results")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Bing Image Search (Playwright — không cần key)
# ─────────────────────────────────────────────────────────────────────────────

class BingSearcher:
    """
    Crawl Bing Images dùng Playwright.
    Bing có index ảnh khác DDG, kết quả bổ sung tốt.
    Cần: pip install playwright && playwright install chromium
    """

    def __init__(self, headless: bool = True):
        self.headless = headless

    async def search_async(self, query: str, max_results: int = 100) -> list[ImageSearchResult]:
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            logger.warning("[Bing] Playwright not installed, skipping")
            return []

        import json
        results: list[ImageSearchResult] = []
        url = f"https://www.bing.com/images/search?q={query.replace(' ', '+')}&form=HDRSC2"
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=self.headless)
                page = await (await browser.new_context(
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                )).new_page()
                await page.goto(url, timeout=30000)
                await page.wait_for_timeout(2000)
                for _ in range(4):
                    await page.keyboard.press("End")
                    await page.wait_for_timeout(800)

                # Bing lưu URL gốc trong attribute "m" dạng JSON
                for el in await page.query_selector_all(".iusc"):
                    m_attr = await el.get_attribute("m") or ""
                    if not m_attr:
                        continue
                    try:
                        m = json.loads(m_attr)
                        img_url = m.get("murl", "")
                        if img_url:
                            results.append(ImageSearchResult(
                                url=img_url, query=query, source_domain="bing.com"
                            ))
                    except Exception:
                        pass
                    if len(results) >= max_results:
                        break
                await browser.close()
        except Exception as e:
            logger.error(f"[Bing] '{query}': {e}")
        logger.info(f"[Bing] '{query}' → {len(results)} results")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Yandex Image Search (Playwright — không cần key)
# ─────────────────────────────────────────────────────────────────────────────

class YandexSearcher:
    """
    Crawl Yandex Images dùng Playwright.
    Yandex có kho ảnh riêng biệt, đặc biệt phong phú với ảnh Đông Âu/Châu Á.
    Kết hợp với multi-language queries tiếng Nga → mở thêm hàng nghìn ảnh mới.
    Cần: pip install playwright && playwright install chromium
    """

    def __init__(self, headless: bool = True):
        self.headless = headless

    async def search_async(self, query: str, max_results: int = 100) -> list[ImageSearchResult]:
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            logger.warning("[Yandex] Playwright not installed, skipping")
            return []

        results: list[ImageSearchResult] = []
        search_url = f"https://yandex.com/images/search?text={query.replace(' ', '+')}"
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=self.headless)
                page = await (await browser.new_context(
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
                )).new_page()
                await page.goto(search_url, timeout=30000)
                await page.wait_for_timeout(2500)
                for _ in range(4):
                    await page.keyboard.press("End")
                    await page.wait_for_timeout(900)

                # Yandex lưu data trong data-bem attribute
                for el in await page.query_selector_all(".serp-item[data-bem]"):
                    try:
                        import json
                        bem = json.loads(await el.get_attribute("data-bem") or "{}")
                        thumb_url = bem.get("serp-item", {}).get("thumb", {}).get("url", "")
                        if thumb_url:
                            if thumb_url.startswith("//"):
                                thumb_url = "https:" + thumb_url
                            results.append(ImageSearchResult(
                                url=thumb_url, query=query, source_domain="yandex.com"
                            ))
                    except Exception:
                        pass
                    if len(results) >= max_results:
                        break
                await browser.close()
        except Exception as e:
            logger.error(f"[Yandex] '{query}': {e}")
        logger.info(f"[Yandex] '{query}' → {len(results)} results")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Pixabay (Free API — cần key miễn phí từ pixabay.com/api/docs)
# ─────────────────────────────────────────────────────────────────────────────

class PixabaySearcher:
    """
    Tìm ảnh qua Pixabay API (miễn phí, 100 req/phút).
    Đăng ký key miễn phí tại: https://pixabay.com/api/docs/
    Đặt PIXABAY_API_KEY trong .env
    """
    API = "https://pixabay.com/api/"

    def __init__(self, api_key: str = ""):
        self.api_key = api_key or os.getenv("PIXABAY_API_KEY", "")

    async def search_async(self, query: str, max_results: int = 100) -> list[ImageSearchResult]:
        if not self.api_key:
            logger.warning("[Pixabay] PIXABAY_API_KEY not set, skipping")
            return []
        import aiohttp
        results: list[ImageSearchResult] = []
        try:
            async with aiohttp.ClientSession() as sess:
                resp = await sess.get(self.API, params={
                    "key": self.api_key,
                    "q": query,
                    "image_type": "photo",
                    "per_page": min(max_results, 200),
                    "safesearch": "true",
                    "order": "popular",
                })
                data = await resp.json()
                for hit in data.get("hits", []):
                    url = hit.get("largeImageURL") or hit.get("webformatURL", "")
                    if url:
                        results.append(ImageSearchResult(
                            url=url,
                            title=hit.get("tags", ""),
                            width=hit.get("imageWidth", 0),
                            height=hit.get("imageHeight", 0),
                            query=query,
                            source_domain="pixabay.com",
                        ))
        except Exception as e:
            logger.error(f"[Pixabay] '{query}': {e}")
        logger.info(f"[Pixabay] '{query}' → {len(results)} results")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Flickr (Free API — cần key miễn phí từ flickr.com/services/apps/create)
# ─────────────────────────────────────────────────────────────────────────────

class FlickrSearcher:
    """
    Tìm ảnh CC-licensed trên Flickr qua API (miễn phí).
    Đăng ký key tại: https://www.flickr.com/services/apps/create/apply/
    Đặt FLICKR_API_KEY trong .env
    """
    API = "https://api.flickr.com/services/rest/"

    def __init__(self, api_key: str = ""):
        self.api_key = api_key or os.getenv("FLICKR_API_KEY", "")

    async def search_async(self, query: str, max_results: int = 100) -> list[ImageSearchResult]:
        if not self.api_key:
            logger.warning("[Flickr] FLICKR_API_KEY not set, skipping")
            return []
        import aiohttp
        results: list[ImageSearchResult] = []
        try:
            async with aiohttp.ClientSession() as sess:
                resp = await sess.get(self.API, params={
                    "method": "flickr.photos.search",
                    "api_key": self.api_key,
                    "text": query,
                    "format": "json",
                    "nojsoncallback": 1,
                    "per_page": min(max_results, 250),
                    "content_type": 1,
                    "media": "photos",
                    "sort": "relevance",
                    "license": "1,2,3,4,5,6,9,10",   # CC licenses only
                    "extras": "url_l,url_o,o_dims",
                })
                data = await resp.json()
                for p in data.get("photos", {}).get("photo", []):
                    url = p.get("url_o") or p.get("url_l", "")
                    if url:
                        results.append(ImageSearchResult(
                            url=url,
                            title=p.get("title", ""),
                            width=int(p.get("width_o", 0) or 0),
                            height=int(p.get("height_o", 0) or 0),
                            query=query,
                            source_domain="flickr.com",
                        ))
        except Exception as e:
            logger.error(f"[Flickr] '{query}': {e}")
        logger.info(f"[Flickr] '{query}' → {len(results)} results")
        return results

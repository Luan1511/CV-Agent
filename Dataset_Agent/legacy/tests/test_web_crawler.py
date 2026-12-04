"""
Phase 4 Tests — Web Image Crawler
Run: pytest tests/test_web_crawler.py -v -s

Tách thành 3 nhóm:
  Unit  : Models, filter logic, query builder
  Layer1: DuckDuckGoSearcher (real HTTP call, cần mạng)
  Layer2: AsyncImageDownloader (download ảnh thật)
  Integ : WebImageCrawler full pipeline
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio
import pytest
from pathlib import Path

from src.tools.web_crawler import (
    CrawlResult, DuckDuckGoSearcher, ImageSearchResult,
    WebImageCrawler,
)


# ─────────────────────────────────────────────────────────────────────────────
# Unit Tests — Models & Helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestWebCrawlerModels:

    def test_image_search_result(self):
        r = ImageSearchResult(url="https://example.com/cat.jpg", query="cat")
        assert r.url.startswith("https://")
        assert r.query == "cat"
        print("[OK] ImageSearchResult model valid")

    def test_crawl_result_model(self):
        r = CrawlResult(class_name="cat")
        assert r.total_downloaded == 0
        assert r.errors == []
        print("[OK] CrawlResult model valid")

    def test_build_queries_auto(self):
        queries = WebImageCrawler.build_queries("persian_cat")
        assert "persian cat" in queries
        assert any("photo" in q for q in queries)
        assert len(queries) >= 4
        print(f"[OK] build_queries: {queries}")

    def test_build_queries_with_keywords(self):
        queries = WebImageCrawler.build_queries("dog", ["outdoor", "running"])
        assert any("outdoor" in q for q in queries)
        print(f"[OK] build_queries with keywords: {len(queries)} queries")

    def test_filter_by_min_size(self):
        crawler = WebImageCrawler(min_width=200, min_height=200)
        results = [
            ImageSearchResult(url="https://a.com/big.jpg", width=1000, height=800, query="cat"),
            ImageSearchResult(url="https://b.com/tiny.jpg", width=50, height=50, query="cat"),
            ImageSearchResult(url="https://c.com/unknown.jpg", width=0, height=0, query="cat"),
        ]
        filtered = crawler._filter(results)
        urls = [r.url for r in filtered]
        assert "https://a.com/big.jpg" in urls      # pass
        assert "https://b.com/tiny.jpg" not in urls  # rejected (too small)
        assert "https://c.com/unknown.jpg" in urls   # pass (no metadata = allow)
        print(f"[OK] filter: {len(results)} → {len(filtered)}")


# ─────────────────────────────────────────────────────────────────────────────
# Layer 1: DuckDuckGo Searcher (requires internet)
# ─────────────────────────────────────────────────────────────────────────────

class TestDuckDuckGoSearcher:

    @pytest.mark.asyncio
    async def test_search_returns_results(self):
        searcher = DuckDuckGoSearcher()
        results = await searcher.search_async("cat photo", max_results=10)
        print(f"\n[Search] 'cat photo' → {len(results)} results")
        for r in results[:3]:
            print(f"  {r.url[:80]}")
        assert len(results) > 0, "DuckDuckGo returned 0 results"
        assert all(r.url.startswith("http") for r in results)
        print("[OK] DuckDuckGo search works")

    @pytest.mark.asyncio
    async def test_search_dedup_multi(self):
        searcher = DuckDuckGoSearcher(sleep_between_queries=1.0)
        results = await searcher.search_multi(
            ["cat", "cat photo"],
            max_results_each=20,
        )
        urls = [r.url for r in results]
        assert len(urls) == len(set(urls)), "Duplicate URLs found!"
        print(f"[OK] search_multi: {len(results)} unique URLs, no duplicates")

    @pytest.mark.asyncio
    async def test_search_empty_graceful(self):
        """Không crash khi không có kết quả."""
        searcher = DuckDuckGoSearcher()
        # Sử dụng query không hợp lệ
        try:
            results = await searcher.search_async("xyzxyz123abc_notarealquery", max_results=5)
            print(f"[OK] Graceful handling: {len(results)} results")
        except Exception as e:
            pytest.fail(f"Should not raise: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2: Downloader
# ─────────────────────────────────────────────────────────────────────────────

class TestAsyncImageDownloader:

    @pytest.mark.asyncio
    async def test_download_real_image(self, tmp_path):
        from src.tools.web_crawler import AsyncImageDownloader
        import aiohttp

        downloader = AsyncImageDownloader(max_concurrent=2)
        # Dùng URL từ search results thật (CDN Pixabay/Pexels không chặn)
        searcher = DuckDuckGoSearcher()
        found = await searcher.search_async("cat photo", max_results=5)
        if not found:
            pytest.skip("No search results available")
        results = found[:3]
        dl, fail = await downloader.download_batch(results, tmp_path)
        print(f"\n[Download] downloaded={dl}, failed={fail}")
        files = list(tmp_path.glob("*.*"))
        print(f"  Files: {[f.name for f in files]}")
        assert dl > 0, "No images downloaded"
        print("[OK] AsyncImageDownloader works")

    @pytest.mark.asyncio
    async def test_skip_invalid_url(self, tmp_path):
        from src.tools.web_crawler import AsyncImageDownloader
        downloader = AsyncImageDownloader(timeout=3.0, retry_count=0)
        results = [ImageSearchResult(url="https://invalid.domain.xyz/notreal.jpg", query="test")]
        dl, fail = await downloader.download_batch(results, tmp_path)
        assert dl == 0
        print(f"[OK] Invalid URL gracefully skipped (fail={fail})")


# ─────────────────────────────────────────────────────────────────────────────
# Integration: Full WebImageCrawler
# ─────────────────────────────────────────────────────────────────────────────

class TestWebImageCrawlerIntegration:

    @pytest.mark.asyncio
    async def test_crawl_single_class_small(self, tmp_path):
        """Crawl thật 10 ảnh 'cat' — test end-to-end."""
        crawler = WebImageCrawler(
            raw_dir=str(tmp_path),
            max_results_per_query=15,
            max_concurrent_downloads=4,
            sleep_between_queries=1.0,
        )
        result = await crawler.crawl_class(
            class_name="cat",
            queries=["cat", "cat photo"],
            max_images=10,
        )
        print(f"\n[Integration] crawl_class 'cat':")
        print(f"  searched  : {result.total_searched}")
        print(f"  downloaded: {result.total_downloaded}")
        print(f"  failed    : {result.total_failed}")
        print(f"  dir       : {result.dest_dir}")

        assert result.total_downloaded > 0, "Should download at least 1 image"
        assert Path(result.dest_dir).exists()
        files = list(Path(result.dest_dir).glob("*.*"))
        print(f"  files     : {len(files)} images saved")
        print("[OK] WebImageCrawler crawl_class works end-to-end")

    @pytest.mark.asyncio
    async def test_crawl_multi_class(self, tmp_path):
        """Crawl 2 class nhỏ."""
        crawler = WebImageCrawler(
            raw_dir=str(tmp_path),
            max_results_per_query=10,
            max_concurrent_downloads=4,
            sleep_between_queries=1.0,
        )
        results = await crawler.crawl(
            classes=["cat", "dog"],
            queries_map={
                "cat": ["cat photo"],
                "dog": ["dog photo"],
            },
            max_images_per_class=5,
        )
        print(f"\n[Integration] crawl multi-class:")
        total = 0
        for r in results:
            print(f"  [{r.class_name}] downloaded={r.total_downloaded}")
            total += r.total_downloaded
        print(f"  Total: {total}")
        assert len(results) == 2
        print("[OK] WebImageCrawler multi-class works")


if __name__ == "__main__":
    async def main():
        print("=== Web Crawler Quick Test ===\n")
        t = TestWebCrawlerModels()
        t.test_image_search_result()
        t.test_crawl_result_model()
        t.test_build_queries_auto()
        t.test_build_queries_with_keywords()
        t.test_filter_by_min_size()

        print("\n=== Search Test ===")
        ts = TestDuckDuckGoSearcher()
        await ts.test_search_returns_results()
        print("\n[DONE]")

    asyncio.run(main())

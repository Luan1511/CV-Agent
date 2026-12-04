"""Openly licensed photo search (Openverse, Wikimedia Commons).

These sources have no labels; they exist to fill classes that no labelled dataset covers
(local objects such as 'nón lá'). Every (platform, query) pair is its own candidate so the agent
can measure and drop a query that returns the wrong sense of a word.
"""
from __future__ import annotations

import asyncio
import logging
import re

import httpx

from src.core.terms import has_avoided_sense, normalize
from src.models.requirements import ClassTerms
from src.sources.http import get_json, read_bytes, to_jpeg
from src.sources.models import FetchResult, SourceCandidate, SourceImage

logger = logging.getLogger(__name__)

OPENVERSE = "https://api.openverse.org/v1/images/"
COMMONS = "https://commons.wikimedia.org/w/api.php"
PAGE = 20
MAX_PAGES = 25          # Openverse anonymous access stops well before this anyway.
MIN_SIDE = 256


def queries_for(terms: ClassTerms, limit: int = 3) -> list[str]:
    queries = [terms.en]
    for words in terms.local.values():
        queries.extend(words[:2])
    seen, result = set(), []
    for query in queries:
        if normalize(query) and normalize(query) not in seen:
            seen.add(normalize(query))
            result.append(query)
    return result[:limit]


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


class WebImageAdapter:
    """One adapter for both engines; ``candidate.platform`` selects the API."""

    def candidates(self, terms: list[ClassTerms], platforms=("openverse", "wikimedia")) -> list[SourceCandidate]:
        result = []
        for item in terms:
            for query in queries_for(item):
                for platform in platforms:
                    site = ("https://openverse.org/search/image?q=" if platform == "openverse"
                            else "https://commons.wikimedia.org/w/index.php?search=")
                    result.append(SourceCandidate(
                        key=f"{platform}:{item.name}:{normalize(query)}", platform=platform, kind="image_search",
                        dataset_id=query, name=f"{'Openverse' if platform == 'openverse' else 'Wikimedia Commons'}"
                                               f" · “{query}”",
                        url=site + httpx.QueryParams({"q": query})["q"], queries=[query], has_images=True,
                        label_type="none", class_names=[item.name], class_map={item.name: item.name},
                        access={"query": query, "target": item.name}))
        return result

    async def _page(self, http: httpx.AsyncClient, candidate: SourceCandidate, cursor: dict) -> tuple[list[dict], dict | None, int | None]:
        query = candidate.access["query"]
        if candidate.platform == "openverse":
            page = int(cursor.get("page", 1))
            data = await get_json(http, OPENVERSE, params={"q": query, "page": page, "page_size": PAGE,
                                                          "mature": "false"})
            items = [{
                "ref": f"openverse/{row['id']}", "url": row.get("url"), "title": row.get("title") or "",
                "tags": " ".join(tag.get("name", "") for tag in row.get("tags") or [] if isinstance(tag, dict)),
                "license": f"CC {str(row.get('license', '')).upper()} {row.get('license_version') or ''}".strip(),
                "landing": row.get("foreign_landing_url") or row.get("url"),
                "width": row.get("width"), "height": row.get("height"),
            } for row in data.get("results") or [] if row.get("url")]
            more = page < min(int(data.get("page_count") or 0), MAX_PAGES)
            return items, ({"page": page + 1} if more else None), data.get("result_count")
        params = {"action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
                  "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": PAGE,
                  "gsroffset": int(cursor.get("offset", 0)), "prop": "imageinfo",
                  "iiprop": "url|size|extmetadata|mime", "iiurlwidth": 1280}
        data = await get_json(http, COMMONS, params=params)
        items = []
        for page in (data.get("query") or {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            if info.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
                continue
            meta = info.get("extmetadata") or {}
            items.append({
                "ref": f"wikimedia/{page.get('pageid')}", "url": info.get("thumburl") or info.get("url"),
                "title": page.get("title", ""),
                "tags": _strip_html((meta.get("ImageDescription") or {}).get("value", ""))[:400]
                        + " " + _strip_html((meta.get("Categories") or {}).get("value", "")),
                "license": _strip_html((meta.get("LicenseShortName") or {}).get("value", "")) or "unknown",
                "landing": info.get("descriptionurl") or "", "width": info.get("width"), "height": info.get("height"),
            })
        follow = (data.get("continue") or {}).get("gsroffset")
        return items, ({"offset": int(follow)} if follow is not None else None), None

    def _usable(self, item: dict, terms: list[ClassTerms]) -> str | None:
        if has_avoided_sense(f"{item['title']} {item['tags']}", terms):
            return "Tiêu đề/thẻ mang nghĩa cần tránh."
        if item.get("width") and item.get("height") and min(item["width"], item["height"]) < MIN_SIDE:
            return "Ảnh quá nhỏ."
        return None

    async def inspect(self, http: httpx.AsyncClient, candidate: SourceCandidate, terms: list[ClassTerms],
                      task_type: str) -> SourceCandidate:
        candidate.inspected = True
        try:
            items, _, total = await self._page(http, candidate, {})
        except (httpx.HTTPError, ValueError) as exc:
            candidate.status = "failed"
            candidate.reject(f"Không gọi được API tìm ảnh ({type(exc).__name__}).")
            return candidate
        avoided = sum(1 for item in items if self._usable(item, terms))
        candidate.image_count = total if total is not None else (len(items) * 10 if len(items) == PAGE else len(items))
        candidate.access["first_page"] = len(items)
        candidate.note("search", f"{len(items)} kết quả trang đầu"
                       + (f", tổng ≈{total}" if total is not None else "")
                       + (f"; {avoided} bị loại vì sai nghĩa/kích thước." if avoided else "."), ok=len(items) > avoided)
        if not items or avoided == len(items):
            candidate.reject("Truy vấn ảnh không trả kết quả dùng được.")
        candidate.license = "CC/PD theo từng ảnh"
        return candidate

    async def fetch(self, http: httpx.AsyncClient, candidate: SourceCandidate, terms: list[ClassTerms],
                    cursor: dict | None, limit: int, exclude: set[str] | None = None) -> FetchResult:
        cursor = dict(cursor or {})
        chosen: list[dict] = []
        skipped = 0
        pages = 0
        while cursor is not None and len(chosen) < limit and pages < 4:
            try:
                items, following, _ = await self._page(http, candidate, cursor)
            except (httpx.HTTPError, ValueError) as exc:
                return FetchResult(images=[], cursor=None, message=f"API ảnh lỗi ({type(exc).__name__}).")
            pages += 1
            for item in items:
                if exclude and item["ref"] in exclude:
                    continue
                if self._usable(item, terms):
                    skipped += 1
                    continue
                chosen.append(item)
            cursor = following
        chosen = chosen[:limit]   # Leftovers of the last page are dropped; search engines have plenty more.

        async def one(item: dict) -> SourceImage:
            raw = await read_bytes(http, item["url"])
            data, width, height = await asyncio.to_thread(to_jpeg, raw)
            return SourceImage(ref=item["ref"], data=data, class_label=candidate.access["target"], width=width,
                               height=height, license=item["license"], origin_url=item["landing"],
                               title=item["title"][:200])

        results = await asyncio.gather(*(one(item) for item in chosen), return_exceptions=True)
        images = [item for item in results if isinstance(item, SourceImage)]
        return FetchResult(images=images, cursor=cursor,
                           message=f"Tải {len(images)}/{len(chosen)} ảnh cho “{candidate.access['query']}”"
                                   + (f", bỏ {skipped} ảnh sai nghĩa/nhỏ." if skipped else "."))

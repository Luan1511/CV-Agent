"""Public dataset search for the web workflow, using existing discovery models."""
from urllib.parse import quote, urlencode  # noqa: F401

import httpx

from src.models.discovery import DatasetSearchResult

AUTOMATIC_SOURCES = {"huggingface", "kaggle"}


def search_link(source: str, query: str) -> str:
    term = quote(query, safe="")
    return {
        "huggingface": "https://huggingface.co/datasets?" + urlencode({"search": query}),
        "kaggle": "https://www.kaggle.com/datasets?" + urlencode({"search": query}),
        "roboflow": "https://universe.roboflow.com/search?q=" + term,
        "open_images": "https://storage.googleapis.com/openimages/web/visualizer/index.html",
        "flickr": "https://www.flickr.com/search/?" + urlencode({"text": query}),
        "wikimedia": "https://commons.wikimedia.org/w/index.php?" + urlencode({
            "title": "Special:MediaSearch", "type": "image", "search": query,
        }),
        "laion": "https://laion.ai/",
        "web_crawl": "https://www.google.com/search?" + urlencode({"tbm": "isch", "q": query}),
    }[source]


def source_entries(plan: dict) -> list[dict]:
    return [{
        "source": item["source"],
        "reason": item["reason"],
        "mode": "automatic" if item["source"] in AUTOMATIC_SOURCES else "manual",
        "status": "pending" if item["source"] in AUTOMATIC_SOURCES else "manual",
        "queries": item["search_queries"],
        "links": [{"query": query, "url": search_link(item["source"], query)} for query in item["search_queries"]],
        "completed_queries": 0,
        "errors": [],
        "results": [],
    } for item in plan["source_plans"]]


async def search_datasets(client: httpx.AsyncClient, source: str, query: str,
                          task_type: str = "object_detection") -> list[DatasetSearchResult]:
    """Top 5 datasets for one query, ranked by image/task metadata instead of raw downloads.

    The adapters search several Hub filters and drop text/tabular datasets, which fixes the old
    behaviour of returning the most downloaded dataset whose name merely contained the word.
    """
    if source not in AUTOMATIC_SOURCES:
        raise ValueError("Source does not support automatic search.")
    from src.sources import huggingface, kaggle

    module = huggingface if source == "huggingface" else kaggle
    adapter = huggingface.HuggingFaceAdapter() if source == "huggingface" else kaggle.KaggleAdapter()
    candidates = await adapter.search(client, query, task_type)
    ranked = sorted(candidates, key=lambda item: module.prior(item, task_type), reverse=True)
    return [DatasetSearchResult(
        dataset_id=item.dataset_id, platform=source, name=item.name, description=item.description[:1200],
        tags=item.tags, downloads=item.downloads, license=item.license, url=item.url, search_query=query,
    ) for item in ranked[:5] if module.prior(item, task_type) > -1]

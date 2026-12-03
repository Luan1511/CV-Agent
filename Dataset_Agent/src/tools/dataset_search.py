"""Public dataset search for the web workflow, using existing discovery models."""
from urllib.parse import quote, urlencode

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


async def search_datasets(client: httpx.AsyncClient, source: str, query: str) -> list[DatasetSearchResult]:
    if source == "huggingface":
        response = await client.get("https://huggingface.co/api/datasets", params={
            "search": query, "limit": 5, "full": "true", "sort": "downloads", "direction": -1,
        })
    elif source == "kaggle":
        response = await client.get("https://www.kaggle.com/api/v1/datasets/list", params={
            "search": query, "page": 1, "sortBy": "relevance",
        })
    else:
        raise ValueError("Source does not support automatic search.")
    response.raise_for_status()
    records = response.json()
    if not isinstance(records, list):
        raise ValueError("Source returned an invalid dataset list.")

    found = []
    for record in records[:5]:
        dataset_id = record.get("id") if source == "huggingface" else record.get("ref")
        if not isinstance(dataset_id, str) or not dataset_id:
            continue
        if source == "huggingface":
            if record.get("private") or record.get("disabled"):
                continue
            tags = record.get("tags") or []
            card = record.get("cardData") or {}
            license_name = card.get("license") or next((tag[8:] for tag in tags if tag.startswith("license:")), "unknown")
            url = "https://huggingface.co/datasets/" + quote(dataset_id, safe="/")
            name = dataset_id
            description = record.get("description") or ""
            downloads = record.get("downloads") or 0
        else:
            tags = [tag.get("name", "") for tag in record.get("tags", []) if isinstance(tag, dict)]
            license_name = record.get("licenseName") or "unknown"
            url = "https://www.kaggle.com/datasets/" + quote(dataset_id, safe="/")
            name = record.get("title") or dataset_id
            description = record.get("subtitle") or ""
            downloads = record.get("downloadCount") or 0
        found.append(DatasetSearchResult(
            dataset_id=dataset_id, platform=source, name=name,
            description=description[:1200], tags=tags, downloads=downloads,
            license=str(license_name), url=url, search_query=query,
        ))
    return found


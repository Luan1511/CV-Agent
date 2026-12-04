"""Frozen copy of the original web source search, used as the RQ2 baseline.

Behaviour kept from src/tools/dataset_search.py before the rewrite: every planned query goes to
Hugging Face (sorted by downloads, top 5) and Kaggle (relevance, top 5), with no check that a
result has images, labels or the requested class. The only change is an explicit User-Agent,
without which Kaggle answers 404 from the deployment server, so both systems see the same API.
"""
from urllib.parse import quote

import httpx

USER_AGENT = "Mozilla/5.0 (compatible; cv-agent-eval/1.0)"


async def baseline_search(client: httpx.AsyncClient, source: str, query: str) -> list[dict]:
    if source == "huggingface":
        response = await client.get("https://huggingface.co/api/datasets", params={
            "search": query, "limit": 5, "full": "true", "sort": "downloads", "direction": -1,
        })
    elif source == "kaggle":
        response = await client.get("https://www.kaggle.com/api/v1/datasets/list", params={
            "search": query, "page": 1, "sortBy": "relevance",
        }, headers={"User-Agent": USER_AGENT})
    else:
        raise ValueError(source)
    response.raise_for_status()
    records = response.json()
    found = []
    for record in records[:5]:
        dataset_id = record.get("id") if source == "huggingface" else record.get("ref")
        if not isinstance(dataset_id, str) or not dataset_id:
            continue
        if source == "huggingface":
            if record.get("private") or record.get("disabled"):
                continue
            url = "https://huggingface.co/datasets/" + quote(dataset_id, safe="/")
            name, description = dataset_id, record.get("description") or ""
            tags = record.get("tags") or []
        else:
            url = "https://www.kaggle.com/datasets/" + quote(dataset_id, safe="/")
            name, description = record.get("title") or dataset_id, record.get("subtitle") or ""
            tags = [tag.get("name", "") for tag in record.get("tags", []) if isinstance(tag, dict)]
        found.append({"key": f"{source}:{dataset_id}", "platform": source, "dataset_id": dataset_id,
                      "name": name, "description": description[:300], "tags": tags[:12], "url": url,
                      "query": query})
    return found


async def run_baseline(request: dict) -> list[dict]:
    """Return candidates in the order the old UI listed them: source, then query, then rank."""
    ranked, seen = [], set()
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        for source in ("huggingface", "kaggle"):
            for query in request["old_queries"]:
                try:
                    results = await baseline_search(client, source, query)
                except (httpx.HTTPError, ValueError) as exc:
                    ranked.append({"error": f"{source}:{query}: {type(exc).__name__}"})
                    continue
                for result in results:
                    if result["key"] not in seen:
                        seen.add(result["key"])
                        ranked.append(result)
    return ranked

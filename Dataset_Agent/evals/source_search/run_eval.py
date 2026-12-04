"""RQ2: does verified discovery return more usable sources than the old search?

For each fixed request this records the top-10 of five rankings, then inspects every pooled
source so it can be judged:
  baseline        – old web search (HF by downloads + Kaggle, planned queries, no checks)
  search_prior    – new queries, ranked by metadata prior only (no inspection)
  no_probe        – new queries + inspection + scoring
  full            – + probe (download photos, relevance check)
  full_no_ref     – full without the COCO/Open Images reference sources

python -m evals.source_search.run_eval [--ids r01,r10] [--out evals/source_search/runs/NAME]
Snapshots are written per request so a long run can be resumed with the same --out.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import time
from datetime import datetime
from pathlib import Path

from evals.source_search.baseline import run_baseline
from src.core.terms import resolve_terms
from src.sources.discovery import Discovery, DiscoveryConfig, DiscoveryResult
from src.sources.http import client
from src.sources.models import SourceCandidate

HERE = Path(__file__).resolve().parent
TOP = 10


def requirement_of(request: dict) -> dict:
    return {"task_type": request["task_type"], "classes": request["classes"],
            "class_terms": request.get("class_terms") or [], "target_images": request["target_images"],
            "search_keywords_by_language": {}}


def baseline_candidate(record: dict) -> SourceCandidate:
    return SourceCandidate(key=record["key"], platform=record["platform"], dataset_id=record["dataset_id"],
                           name=record["name"], url=record["url"], description=record.get("description", ""),
                           tags=[str(tag) for tag in record.get("tags", [])], queries=[record["query"]])


async def evaluate(request: dict, discovery: Discovery, http) -> dict:
    requirement = requirement_of(request)
    task = request["task_type"]
    started = time.time()
    baseline = [item for item in await run_baseline(request) if "key" in item]
    base = await discovery.run(requirement, DiscoveryConfig(probe=False), http)
    terms = base.terms
    search_prior = sorted((item for item in base.candidates if item.platform in ("huggingface", "kaggle")),
                          key=lambda item: item.prior, reverse=True)
    no_probe = base.ranked()
    pool = copy.deepcopy(base.candidates)
    full_result = DiscoveryResult(terms=terms, candidates=pool)
    await discovery.probe_stage(http, pool, terms, DiscoveryConfig(), full_result, task)
    full = full_result.ranked()
    rankings = {
        "baseline": [item["key"] for item in baseline][:TOP],
        "search_prior": [item.key for item in search_prior][:TOP],
        "no_probe": [item.key for item in no_probe][:TOP],
        "full": [item.key for item in full][:TOP],
        "full_no_ref": [item.key for item in full if item.kind != "reference"][:TOP],
    }
    # Evidence for every pooled source: the probed card if we have it, otherwise inspect now.
    known = {item.key: item for item in pool}
    evidence: dict[str, dict] = {}
    pending: list[SourceCandidate] = []
    records = {item["key"]: item for item in baseline}
    for key in dict.fromkeys(k for ranking in rankings.values() for k in ranking[:5]):
        item = known.get(key)
        if item is None:
            item = baseline_candidate(records[key])
        if not item.inspected:
            pending.append(item)
        evidence[key] = item
    gate = asyncio.Semaphore(4)

    async def inspect(item):
        async with gate:
            try:
                await asyncio.wait_for(discovery.adapter(item).inspect(http, item, terms, task), 240)
            except Exception as exc:
                item.inspected = True
                item.reject(f"Không kiểm tra được ({type(exc).__name__}).")

    await asyncio.gather(*(inspect(item) for item in pending))
    return {
        "id": request["id"], "group": request.get("group"), "task_type": task, "classes": request["classes"],
        "terms": [t.model_dump() for t in terms], "rankings": rankings,
        "evidence": {key: item.card() for key, item in evidence.items()},
        "seconds": round(time.time() - started, 1),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids")
    parser.add_argument("--out")
    parser.add_argument("--no-models", action="store_true", help="probe without SigLIP/GDINO (download check only)")
    args = parser.parse_args()
    requests = json.loads((HERE / "requests.json").read_text(encoding="utf-8"))["requests"]
    if args.ids:
        wanted = set(args.ids.split(","))
        requests = [item for item in requests if item["id"] in wanted]
    out = Path(args.out) if args.out else HERE / "runs" / datetime.now().strftime("%Y%m%d-%H%M")
    out.mkdir(parents=True, exist_ok=True)
    relevance = None
    if not args.no_models:
        from src.vision.detectors import Detectors
        from src.vision.relevance import RelevanceChecker, RelevanceModel
        relevance = RelevanceChecker(RelevanceModel(), detectors=Detectors(), use_nim=False)
    discovery = Discovery(relevance=relevance)
    async with client() as http:
        for request in requests:
            target = out / f"{request['id']}.json"
            if target.is_file():
                print(f"{request['id']}: đã có, bỏ qua", flush=True)
                continue
            result = await evaluate(request, discovery, http)
            target.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{request['id']}: {result['seconds']}s; full top-5 = "
                  + " | ".join(result["evidence"][k]["name"][:40] for k in result["rankings"]["full"][:5]), flush=True)
    print(f"Snapshots in {out}")


if __name__ == "__main__":
    asyncio.run(main())

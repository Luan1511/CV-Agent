"""Run discovery for one ad-hoc class list and print the ranked sources (manual smoke test).

python -m evals.source_search.discover_once motorcycle --task object_detection [--no-probe] [--no-reference]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from src.sources.discovery import Discovery, DiscoveryConfig


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("classes", nargs="+")
    parser.add_argument("--task", default="object_detection")
    parser.add_argument("--no-probe", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--no-web", action="store_true")
    parser.add_argument("--json", help="write candidate cards here")
    args = parser.parse_args()
    relevance = None
    if not args.no_probe:
        from src.vision.relevance import RelevanceChecker
        relevance = RelevanceChecker(use_nim=False)
    started = time.time()

    def emit(kind, message, data):
        print(f"[{time.time() - started:6.1f}s] {kind}: {message}", flush=True)

    discovery = Discovery(relevance=relevance, emit=emit)
    config = DiscoveryConfig(probe=not args.no_probe, use_reference=not args.no_reference, use_web=not args.no_web)
    requirement = {"task_type": args.task, "classes": args.classes, "search_keywords_by_language": {}}
    result = await discovery.run(requirement, config)
    print("\nTOP SOURCES")
    for item in result.ranked()[:15]:
        print(f"{item.score:.3f}  {item.platform:12s} {item.name[:60]:60s} {item.label_type:11s} "
              f"{item.class_map} n={item.image_count} probe={item.probe and {k: item.probe.get(k) for k in ('n', 'relevant', 'labelled')}}")
    rejected = [item for item in result.candidates if item.status == "rejected"]
    print(f"\nREJECTED {len(rejected)}")
    for item in rejected[:25]:
        print(f"  {item.platform:12s} {item.name[:60]:60s} {item.reject_reason}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump([item.card() for item in result.candidates], handle, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    asyncio.run(main())

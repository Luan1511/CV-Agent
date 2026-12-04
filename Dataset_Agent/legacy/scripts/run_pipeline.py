"""
run_pipeline.py — End-to-end Dataset Builder Agent (Phase 1 → 2 → 3)

Usage:
  python run_pipeline.py
  python run_pipeline.py --request "Detect cats and dogs in urban environments" --max-images 10
  python run_pipeline.py --request "Classify bird species" --max-images 5

Pipeline:
  [Input]   User natural language request
  [Phase 1] Requirement Analyzer  → DatasetRequirement (LLM)
  [Phase 2] Dataset Planner       → DatasetPlan / strategy (LLM)
  [Phase 3] HuggingFace Discovery → Search → Analyze (LLM) → Download (REAL)
"""
import asyncio
import argparse
import logging
import sys
import os

# ── Ensure project root is on path ─────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── UTF-8 on Windows ────────────────────────────────────────────────────────
os.environ.setdefault("PYTHONUTF8", "1")

logging.basicConfig(
    level=logging.WARNING,  # Ẩn verbose logs, chỉ show print()
    format="%(levelname)s | %(name)s | %(message)s",
)

# ─────────────────────────────────────────────────────────────────────────────

DIVIDER = "─" * 60


async def run(user_request: str, max_images: int = 10):
    from src.agents.requirement_analyzer import analyze_requirements
    from src.agents.dataset_planner import plan_dataset
    from src.agents.source_discovery_hf import discover_huggingface
    from src.models.state import AgentState

    print(f"\n{'═'*60}")
    print(f"  Dataset Builder Agent — End-to-End Pipeline")
    print(f"{'═'*60}")
    print(f"  Request    : {user_request}")
    print(f"  Max images : {max_images} per dataset")
    print(f"{'═'*60}\n")

    state: AgentState = {"user_request": user_request}

    # ── Phase 1: Requirement Analyzer ────────────────────────────────────────
    print(f"[Phase 1] Analyzing requirement...")
    print(DIVIDER)
    state = await analyze_requirements(state)
    req = state["requirement"]
    print(f"  Task type  : {req.task_type}")
    print(f"  Classes    : {req.classes}")
    print(f"  Annotation : {req.annotation_type}")
    print(f"  Target     : {req.target_images} images")
    print(f"  Keywords   : {req.search_keywords}")
    print(f"  Confidence : {req.confidence:.0%}")
    print()

    # ── Phase 2: Dataset Planner ──────────────────────────────────────────────
    print(f"[Phase 2] Building acquisition strategy...")
    print(DIVIDER)
    state = await plan_dataset(state)
    plan = state["plan"]
    print(f"  Labeling   : {plan.labeling_strategy}")
    print(f"  Validation : {plan.validation_strategy}")
    print(f"  Crawl fallback: {plan.crawl_as_fallback}")
    print(f"  Sources planned ({len(plan.source_plans)}):")
    for sp in plan.public_source_plans:
        queries_preview = ", ".join(f'"{q}"' for q in sp.search_queries[:2])
        print(f"    [{sp.priority}] {sp.source:<15} queries: {queries_preview} ...")
    print(f"  Notes: {plan.planner_notes[:100]}...")
    print()

    # ── Phase 3: Source Discovery — HuggingFace ───────────────────────────────
    print(f"[Phase 3] Searching HuggingFace Hub (real API)...")
    print(DIVIDER)

    # Override max_images from CLI arg
    from src.tools.huggingface_tool import HuggingFaceSearcher, HuggingFaceAnalyzer, HuggingFaceDownloader
    from src.models.discovery import DownloadDecision

    hf_plan = next((s for s in plan.source_plans if s.source == "huggingface"), None)
    if not hf_plan:
        print("  HuggingFace not in plan — skipping")
    else:
        # SEARCH
        searcher = HuggingFaceSearcher(max_results_per_query=5)
        raw_results = await searcher.search_multi_query(
            queries=hf_plan.search_queries,
            task_type=req.task_type,
            max_per_query=5,
        )
        print(f"  Found {len(raw_results)} datasets on HuggingFace:")
        for r in raw_results:
            print(f"    - {r.dataset_id:<50} (downloads={r.downloads:,})")

        if not raw_results:
            print("  No results found. Try a different request.")
            return

        print()
        print(f"[Phase 3] Analyzing datasets with LLM (download / skip / partial)...")
        print(DIVIDER)

        # ANALYZE
        analyzer = HuggingFaceAnalyzer(relevance_threshold=0.5)
        analyses = await analyzer.analyze_batch(raw_results, req, max_concurrent=3)

        to_download = [a for a in analyses if a.decision != DownloadDecision.SKIP]
        skipped = [a for a in analyses if a.decision == DownloadDecision.SKIP]

        print(f"  LLM decisions:")
        for a in analyses:
            icon = "DOWNLOAD" if a.decision == "download" else ("PARTIAL" if a.decision == "partial" else "SKIP   ")
            print(f"    [{icon}] {a.dataset_id:<48} score={a.relevance_score:.2f}")
            print(f"             {a.reason[:90]}")
        print()

        if not to_download:
            print("  No datasets selected for download. Try a broader request.")
            return

        print(f"[Phase 3] Downloading {len(to_download)} dataset(s) to data/raw/ ...")
        print(DIVIDER)

        # DOWNLOAD
        downloader = HuggingFaceDownloader(raw_dir="data/raw")
        result_map = {r.dataset_id: r for r in raw_results}
        total_images = 0

        for analysis in to_download:
            ds_result = result_map.get(analysis.dataset_id)
            if not ds_result:
                continue
            print(f"  Downloading: {analysis.dataset_id} (max {max_images} images)...")
            discovered = await downloader.download_async(
                analysis=analysis,
                dataset_result=ds_result,
                max_images=max_images,
            )
            total_images += discovered.images_downloaded
            status = "OK" if discovered.images_downloaded > 0 else "WARN (0 images)"
            print(f"    [{status}] {discovered.images_downloaded} images saved to:")
            print(f"             {discovered.storage_path}")

        # ── Phase 5: Data Validation ──────────────────────────────────────────
        print()
        print(f"[Phase 5] Validating images (Quality + Semantic)...")
        print(DIVIDER)

        from src.agents.data_validator import validate_data
        state["hf_discovery"] = type("obj", (object,), {
            "discovered_datasets": [
                type("ds", (object,), {
                    "dataset_id": a.dataset_id,
                    "storage_path": f"data/raw/{a.dataset_id.replace('/', '__')}",
                    "images_downloaded": 1,
                })() for a in to_download
            ]
        })()

        state = await validate_data(state)
        vreport = state.get("validation_report")

        if vreport:
            print(f"  Checked   : {vreport.total_images_checked}")
            print(f"  Valid     : {vreport.total_valid}  → data/validated/")
            print(f"  Rejected  : {vreport.total_rejected}  → data/rejected/")
            print(f"  Valid rate: {vreport.valid_rate:.1%}")
            for ds_sum in vreport.dataset_summaries:
                print(f"\n  [{ds_sum.dataset_id}]")
                print(f"    Valid={ds_sum.total_valid}, Rejected={ds_sum.total_rejected}")
                if ds_sum.rejection_breakdown:
                    for reason, count in ds_sum.rejection_breakdown.items():
                        print(f"    Rejected({reason}): {count}")
                print(f"    Avg blur={ds_sum.avg_blur_score:.1f}, "
                      f"brightness={ds_sum.avg_brightness:.1f}, "
                      f"semantic={ds_sum.avg_semantic_score:.3f}")

        # ── Summary ───────────────────────────────────────────────────────────
        print()
        print(f"{'═'*60}")
        print(f"  PIPELINE COMPLETE")
        print(f"{'═'*60}")
        print(f"  Task          : {req.task_type}")
        print(f"  Classes       : {req.classes}")
        print(f"  HF datasets found    : {len(raw_results)}")
        print(f"  LLM selected         : {len(to_download)} (skipped {len(skipped)})")
        print(f"  Images downloaded    : {total_images}  (data/raw/)")
        print(f"  Images validated     : {state.get('validated_images', 0)}  (data/validated/)")
        print(f"  Images rejected      : {vreport.total_rejected if vreport else 0}  (data/rejected/)")
        print(f"{'═'*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Dataset Builder Agent — End-to-End Pipeline"
    )
    parser.add_argument(
        "--request", "-r",
        type=str,
        default=None,
        help='User request, e.g. "Detect cats and dogs in urban environments"',
    )
    parser.add_argument(
        "--max-images", "-n",
        type=int,
        default=10000,
        help="Max images to download per dataset (default: 10)",
    )
    args = parser.parse_args()

    if args.request:
        user_request = args.request
    else:
        print("Dataset Builder Agent — Interactive Mode")
        print("Example: 'Detect cats and dogs in photos'")
        user_request = input("Enter your dataset request: ").strip()
        if not user_request:
            print("No request provided. Exiting.")
            sys.exit(1)

    asyncio.run(run(user_request, max_images=args.max_images))


if __name__ == "__main__":
    main()

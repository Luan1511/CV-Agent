"""
Agent 4: Image Crawler Agent (Web) — Phase 4: Data Collector
═════════════════════════════════════════════════════════════
Thu thập ảnh từ internet cho từng class trong requirement.

Input  (AgentState): requirement, plan
Output (AgentState): crawl_results, collected_images, current_node

Tự động sinh queries đa dạng cho từng class:
  "persian_cat" → ["persian cat", "persian cat photo", "real persian cat", ...]
"""
import logging
from src.models.requirements import DatasetRequirement
from src.models.state import AgentState
from src.tools.web_crawler import CrawlResult, WebImageCrawler

logger = logging.getLogger(__name__)


async def crawl_images(state: AgentState) -> AgentState:
    """
    LangGraph node — Image Crawler Agent.

    Reads:  state["requirement"], state["plan"]
    Writes: state["crawl_results"], state["collected_images"], state["current_node"]
    """
    requirement: DatasetRequirement | None = state.get("requirement")
    if not requirement:
        raise ValueError("requirement missing — run Requirement Analyzer first.")

    classes = requirement.classes
    search_keywords = requirement.search_keywords or []
    target_images = requirement.target_images or 300

    # Tính số ảnh cần tải mỗi class
    per_class = max(100, target_images // max(len(classes), 1))

    logger.info(
        f"[ImageCrawler] Starting crawl: {len(classes)} classes, "
        f"{per_class} images/class"
    )

    # Sinh queries cho mỗi class
    crawler = WebImageCrawler(
        raw_dir="data/raw",
        max_results_per_query=100,
        max_concurrent_downloads=8,
        sleep_between_queries=2.0,
    )

    queries_map: dict[str, list[str]] = {}
    for cls in classes:
        queries_map[cls] = WebImageCrawler.build_queries(cls, search_keywords)

    # Crawl tất cả classes
    results: list[CrawlResult] = await crawler.crawl(
        classes=classes,
        queries_map=queries_map,
        max_images_per_class=per_class,
    )

    total_downloaded = sum(r.total_downloaded for r in results)

    # Log summary
    logger.info(f"[ImageCrawler] Complete: {total_downloaded} images total")
    for r in results:
        logger.info(
            f"  [{r.class_name}] downloaded={r.total_downloaded}, "
            f"failed={r.total_failed}, dir={r.dest_dir}"
        )

    return {
        **state,
        "crawl_results": [r.model_dump() for r in results],
        "collected_images": (state.get("collected_images") or 0) + total_downloaded,
        "current_node": "image_crawler",
    }

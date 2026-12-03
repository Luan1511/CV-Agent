"""
Agent 3: Source Discovery Agent — HuggingFace
═══════════════════════════════════════════════
Orchestrate 3-step pipeline cho HuggingFace:
  Search → Analyze (LLM: lấy/bỏ) → Download (thật)

Input  (AgentState): plan: DatasetPlan, requirement: DatasetRequirement
Output (AgentState): hf_discovery: SourceDiscoveryResult, current_node
"""
import logging

from src.models.discovery import DiscoveredDataset, DownloadDecision, SourceDiscoveryResult
from src.models.plan import DatasetPlan, DataSource
from src.models.requirements import DatasetRequirement
from src.models.state import AgentState
from src.tools.huggingface_tool import (
    HuggingFaceAnalyzer,
    HuggingFaceDownloader,
    HuggingFaceSearcher,
)

logger = logging.getLogger(__name__)


async def discover_huggingface(state: AgentState) -> AgentState:
    """
    LangGraph node — Source Discovery (HuggingFace).

    Pipeline:
      1. Lấy HuggingFace search queries từ DatasetPlan
      2. Search HF Hub → raw results
      3. LLM phân tích từng dataset → DOWNLOAD / PARTIAL / SKIP
      4. Download datasets được chọn → data/raw/
      5. Ghi lại số liệu thực tế

    Reads:  state["plan"], state["requirement"]
    Writes: state["hf_discovery"], state["current_node"]
    """
    plan: DatasetPlan | None = state.get("plan")
    requirement: DatasetRequirement | None = state.get("requirement")

    if not plan:
        raise ValueError("plan missing from state — run Dataset Planner first.")
    if not requirement:
        raise ValueError("requirement missing from state.")

    # ── Lấy HuggingFace search queries từ plan ───────────────────────────────
    hf_source_plan = next(
        (s for s in plan.source_plans if s.source == DataSource.HUGGINGFACE),
        None,
    )

    if not hf_source_plan:
        logger.info("[HF Discovery] HuggingFace not in plan — skipping")
        return {**state, "hf_discovery": None, "current_node": "source_discovery_hf"}

    queries = hf_source_plan.search_queries
    logger.info(f"[HF Discovery] Starting with {len(queries)} queries: {queries}")

    errors: list[str] = []

    # ── STEP 1: SEARCH ────────────────────────────────────────────────────────
    searcher = HuggingFaceSearcher(max_results_per_query=5)
    raw_results = await searcher.search_multi_query(
        queries=queries,
        task_type=requirement.task_type,
        max_per_query=5,
    )

    logger.info(f"[HF Discovery] Search done: {len(raw_results)} unique datasets found")

    if not raw_results:
        logger.warning("[HF Discovery] No datasets found on HuggingFace")
        return {
            **state,
            "hf_discovery": SourceDiscoveryResult(
                platform="huggingface",
                queries_used=queries,
                total_found=0,
                total_analyzed=0,
                total_downloaded=0,
                total_images=0,
                errors=["No datasets found for given queries"],
            ),
            "current_node": "source_discovery_hf",
        }

    # ── STEP 2: ANALYZE (LLM) ─────────────────────────────────────────────────
    analyzer = HuggingFaceAnalyzer(relevance_threshold=0.5)
    analyses = await analyzer.analyze_batch(
        datasets=raw_results,
        requirement=requirement,
        max_concurrent=3,
    )

    to_download = [a for a in analyses if a.decision != DownloadDecision.SKIP]
    skipped = [a.dataset_id for a in analyses if a.decision == DownloadDecision.SKIP]

    logger.info(
        f"[HF Discovery] Analysis: {len(to_download)} to download, "
        f"{len(skipped)} skipped"
    )

    # ── STEP 3: DOWNLOAD ──────────────────────────────────────────────────────
    downloader = HuggingFaceDownloader(raw_dir="data/raw")
    discovered: list[DiscoveredDataset] = []

    # Build lookup: dataset_id → search result
    result_map = {r.dataset_id: r for r in raw_results}

    for analysis in to_download:
        ds_result = result_map.get(analysis.dataset_id)
        if not ds_result:
            continue
        try:
            discovered_dataset = await downloader.download_async(
                analysis=analysis,
                dataset_result=ds_result,
                max_images=300,  # Giới hạn mỗi dataset khi test
            )
            discovered.append(discovered_dataset)
        except Exception as e:
            err = f"Download failed for {analysis.dataset_id}: {e}"
            logger.error(f"[HF Discovery] {err}")
            errors.append(err)

    total_images = sum(d.images_downloaded for d in discovered)

    result = SourceDiscoveryResult(
        platform="huggingface",
        queries_used=queries,
        total_found=len(raw_results),
        total_analyzed=len(analyses),
        total_downloaded=len(discovered),
        total_images=total_images,
        discovered_datasets=discovered,
        skipped_datasets=skipped,
        errors=errors,
    )

    logger.info(
        f"[HF Discovery] Complete: found={result.total_found}, "
        f"downloaded={result.total_downloaded}, images={result.total_images}"
    )

    return {
        **state,
        "hf_discovery": result,
        "current_node": "source_discovery_hf",
    }

"""
Agent 2: Dataset Planner (Refactored)
──────────────────────────────────────
LLM chỉ quyết định STRATEGY:
  - Nên tìm kiếm ở những nguồn nào?
  - Dùng query gì?
  - Validation/labeling strategy nào?

KHÔNG ước tính số lượng ảnh — đó là việc của Source Discovery Agent (Phase 3).
Source Discovery sẽ gọi API thật (HuggingFace, Roboflow, Kaggle...) để lấy số liệu thực.

Input  (AgentState): requirement: DatasetRequirement
Output (AgentState): plan: DatasetPlan
"""
import json
import logging
from typing import Any

from src.models.plan import (
    DatasetPlan,
    DataSource,
    LabelingStrategy,
    SourceSearchPlan,
    ValidationStrategy,
)
from src.models.requirements import DatasetRequirement, TaskType
from src.models.state import AgentState
from src.services.llm.nvidia_provider import NVIDIAProvider, NVIDIAResponseFormatError

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Prompt — Planner chỉ quyết định chiến lược, không đoán số
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert ML dataset strategist.
Given a dataset requirement, decide the BEST acquisition strategy.

Your job is ONLY to decide:
1. Which public data sources to search (and in what priority order)
2. What search queries to use for each source
3. Which validation strategy to apply
4. Which labeling strategy to use

You do NOT estimate image counts — a separate agent will query the real APIs.

Available sources (use exact snake_case values):
- open_images    : Google Open Images — best for common objects & animals
- huggingface    : HuggingFace Hub — searchable dataset registry, many domains
- roboflow       : Roboflow Universe — community CV datasets, many classes
- kaggle         : Kaggle Datasets — domain-specific competition data
- flickr         : Flickr API — real-world natural photos
- wikimedia      : Wikimedia Commons — free-license diverse images
- laion          : LAION — an image-text index for broad exploratory search
- web_crawl      : Web crawl — LAST RESORT only when all above are insufficient

Rules:
1. ALWAYS prioritize public sources (open_images, huggingface, roboflow, kaggle, flickr, wikimedia, laion) before web_crawl
2. Use 2-3 relevant public sources for focused search and 4-6 for expanded search.
3. Provide 2-5 specific queries per source. For expanded search, use suitable
   multilingual variants and scientific or local names, matching the source.
   Search every target class and preserve important qualifiers. Use each source once.
   Include a web_crawl entry with its own queries if recommending web fallback.
   Explain reasons and planner_notes in Vietnamese. Avoid claims about actual availability.
4. validation_strategy:
   - Use "siglip" for semantic relevance filtering (recommended for most cases)
   - Use "clip" for simpler tasks
5. labeling_strategy:
   - object_detection → "grounding_dino"
   - segmentation     → "sam2"
   - classification   → "classification_only"
   - keypoint         → "manual_keypoints"
6. crawl_as_fallback: set true if the subject is niche/rare and may not have enough public data

Respond ONLY with valid JSON:
{
  "source_plans": [
    {
      "source": "open_images",
      "priority": 1,
      "search_queries": ["persian cat", "longhair cat", "cat breed"],
      "reason": "Open Images has strong coverage of domestic cat breeds"
    }
  ],
  "crawl_as_fallback": false,
  "validation_strategy": "siglip",
  "labeling_strategy": "grounding_dino",
  "planner_notes": "Persian cats are well-represented in public datasets..."
}"""

USER_PROMPT_TEMPLATE = """Dataset Requirement:
- Task type    : {task_type}
- Classes      : {classes}
- Annotation   : {annotation_type}
- Target images: {target_images}
- Keywords     : {search_keywords}
- Description  : {description}
- Search scope : {search_scope}
- Queries grouped by language: {keyword_groups}
- Suggested sources in priority order: {suggested_sources}

Use language groups selectively for each source. For expanded scope, consider
additional suitable sources and local-language queries. Preserve the provided
terms as search candidates and adapt them to each source.

Decide the optimal data acquisition strategy. Do NOT guess image counts."""

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _default_labeling(task_type: str) -> str:
    mapping = {
        TaskType.OBJECT_DETECTION: LabelingStrategy.GROUNDING_DINO,
        TaskType.SEGMENTATION: LabelingStrategy.SAM2,
        TaskType.CLASSIFICATION: LabelingStrategy.CLASSIFICATION_ONLY,
        TaskType.KEYPOINT: LabelingStrategy.MANUAL_KEYPOINTS,
    }
    return mapping.get(task_type, LabelingStrategy.GROUNDING_DINO)


def _parse_plan(raw: dict[str, Any], requirement: DatasetRequirement) -> DatasetPlan:
    """Convert raw LLM JSON into a validated DatasetPlan (strategy only)."""
    source_plans: list[SourceSearchPlan] = []
    seen = set()
    fallback_queries = requirement.search_keywords or requirement.classes

    for s in raw.get("source_plans", []):
        try:
            sp = SourceSearchPlan(
                source=s["source"],
                priority=int(s.get("priority", 5)),
                search_queries=s.get("search_queries") or fallback_queries,
                reason=s.get("reason", ""),
            )
            if sp.source not in seen:
                sp.search_queries = list(dict.fromkeys(sp.search_queries))
                source_plans.append(sp)
                seen.add(sp.source)
        except (KeyError, TypeError, ValueError):
            logger.warning("[DatasetPlanner] Skipped an invalid source entry")

    # Fallback nếu LLM không trả về sources
    if not any(p.source != DataSource.WEB_CRAWL for p in source_plans):
        logger.warning("[DatasetPlanner] LLM returned no source plans — using defaults")
        default_sources = [s for s in requirement.suggested_sources if s != DataSource.WEB_CRAWL]
        default_sources = list(dict.fromkeys(default_sources)) or [DataSource.OPEN_IMAGES, DataSource.HUGGINGFACE, DataSource.ROBOFLOW]
        for i, src in enumerate(default_sources, start=1):
            source_plans.append(SourceSearchPlan(
                source=src,
                priority=i,
                search_queries=fallback_queries,
                reason="Nguồn ưu tiên cho yêu cầu này.",
            ))

    use_crawl = raw.get("crawl_as_fallback") is True or DataSource.WEB_CRAWL in seen
    if use_crawl and DataSource.WEB_CRAWL not in seen:
        source_plans.append(SourceSearchPlan(
            source=DataSource.WEB_CRAWL, priority=8, search_queries=fallback_queries,
            reason="Tìm ảnh trên web nếu các nguồn ưu tiên chưa đủ.",
        ))
    source_plans.sort(key=lambda p: (p.source == DataSource.WEB_CRAWL, p.priority))
    for priority, source in enumerate(source_plans, 1):
        source.priority = priority
    plan = DatasetPlan(
        source_plans=source_plans,
        crawl_as_fallback=use_crawl,
        target_images=requirement.target_images,
        validation_strategy=raw.get("validation_strategy", ValidationStrategy.SIGLIP),
        labeling_strategy=_default_labeling(requirement.task_type),
        planner_notes=raw.get("planner_notes", ""),
    )
    validate_plan(plan, requirement)
    return plan


def validate_plan(plan: DatasetPlan, requirement: DatasetRequirement) -> None:
    if plan.target_images != requirement.target_images:
        raise ValueError("Mục tiêu ảnh phải khớp với yêu cầu đã xác nhận.")
    if plan.labeling_strategy != _default_labeling(requirement.task_type):
        raise ValueError("Chiến lược gán nhãn phải phù hợp với bài toán.")
    sources = [item.source for item in plan.source_plans]
    if len(sources) != len(set(sources)):
        raise ValueError("Mỗi nguồn chỉ được xuất hiện một lần.")
    if all(source == DataSource.WEB_CRAWL for source in sources):
        raise ValueError("Kế hoạch cần ít nhất một nguồn ưu tiên trước khi crawl.")
    if plan.crawl_as_fallback != (DataSource.WEB_CRAWL in sources) or (
        plan.crawl_as_fallback and sources[-1] != DataSource.WEB_CRAWL
    ):
        raise ValueError("Crawl web phải là nguồn dự phòng cuối cùng.")
    if [item.priority for item in plan.source_plans] != list(range(1, len(sources) + 1)):
        raise ValueError("Thứ tự ưu tiên của nguồn không hợp lệ.")


# ─────────────────────────────────────────────────────────────────────────────
# Node function
# ─────────────────────────────────────────────────────────────────────────────

async def plan_dataset(state: AgentState) -> AgentState:
    """
    LangGraph node — Dataset Planner.
    Quyết định strategy, KHÔNG ước tính số lượng ảnh.

    Reads:  state["requirement"]
    Writes: state["plan"], state["current_node"]
    """
    requirement: DatasetRequirement | None = state.get("requirement")
    if not requirement:
        raise ValueError("requirement is missing from state — run Requirement Analyzer first.")

    logger.info(
        f"[DatasetPlanner] Planning strategy for task={requirement.task_type}, "
        f"classes={requirement.classes}, target={requirement.target_images}"
    )

    llm = NVIDIAProvider(reasoning_budget=512, timeout=85)
    user_prompt = USER_PROMPT_TEMPLATE.format(
        task_type=requirement.task_type,
        classes=", ".join(requirement.classes),
        annotation_type=requirement.annotation_type,
        target_images=requirement.target_images,
        search_keywords=", ".join(requirement.search_keywords),
        description=requirement.description,
        search_scope=requirement.search_scope,
        keyword_groups=json.dumps(requirement.search_keywords_by_language, ensure_ascii=False),
        suggested_sources=", ".join(requirement.suggested_sources),
    )

    try:
        raw = await llm.complete_json(SYSTEM_PROMPT, user_prompt)
    except NVIDIAResponseFormatError:
        logger.warning("NVIDIA NIM returned an unusable plan. Using confirmed search terms.")
        raw = {
            "crawl_as_fallback": DataSource.WEB_CRAWL in requirement.suggested_sources,
            "planner_notes": (
                "NVIDIA NIM trả phản hồi sai định dạng. Kế hoạch dự phòng dùng các từ khóa "
                "và nguồn ưu tiên từ yêu cầu đã xác nhận. Bạn có thể tạo lại kế hoạch bằng NIM."
            ),
        }
    plan = _parse_plan(raw, requirement)

    logger.info(
        f"[DatasetPlanner] Strategy: sources={plan.ordered_sources}, "
        f"crawl_fallback={plan.crawl_as_fallback}, "
        f"labeling={plan.labeling_strategy}, validation={plan.validation_strategy}"
    )

    return {
        **state,
        "plan": plan,
        "current_node": "dataset_planner",
    }

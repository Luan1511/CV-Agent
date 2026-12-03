"""
LangGraph shared state that flows through all agent nodes.
Every node reads from and writes to this TypedDict.
"""
from typing import Any, Optional
from typing_extensions import TypedDict

from src.models.requirements import DatasetRequirement
from src.models.plan import DatasetPlan
from src.models.discovery import SourceDiscoveryResult
from src.models.validation import ValidationReport


class AgentState(TypedDict, total=False):
    """
    Shared state passed between all LangGraph nodes.
    Fields are added incrementally as the pipeline progresses.
    """
    # ── Input ────────────────────────────────────────────────────────────────
    user_request: str                    # Raw text from the user

    # ── Phase 1: Requirement Analyzer ────────────────────────────────────────
    requirement: Optional[DatasetRequirement]
    clarification_questions: list[str]

    # ── Phase 2: Dataset Planner ──────────────────────────────────────────────
    plan: Optional[DatasetPlan]

    # ── Phase 3: Source Discovery ─────────────────────────────────────────────
    hf_discovery: Optional[SourceDiscoveryResult]   # HuggingFace results
    sources: Optional[list[dict[str, Any]]]          # Aggregated all platforms
    enough_data: Optional[bool]

    # ── Phase 4: Data Collector ───────────────────────────────────────────────
    crawl_results: Optional[list[dict]]   # list of CrawlResult.model_dump()
    collected_images: Optional[int]

    # ── Phase 5: Validation ────────────────────────────────────────────────────
    validation_report: Optional[ValidationReport]
    validated_images: Optional[int]

    # ── Phase 6: Deduplication (added later) ─────────────────────────────────
    deduplicated_images: Optional[int]

    # ── Phase 7: Labeling (added later) ──────────────────────────────────────
    labeled_images: Optional[int]

    # ── Phase 8: Quality (added later) ───────────────────────────────────────
    quality_report: Optional[dict[str, Any]]

    # ── Phase 9: Coverage (added later) ──────────────────────────────────────
    coverage_ok: Optional[bool]
    coverage_gaps: Optional[list[str]]

    # ── Phase 10: Export (added later) ───────────────────────────────────────
    export_path: Optional[str]

    # ── Metadata ─────────────────────────────────────────────────────────────
    errors: Optional[list[str]]
    current_node: Optional[str]

"""
Pydantic models for Dataset Planner Agent (Phase 2).
Planner chỉ quyết định STRATEGY — không ước tính số lượng.
Số lượng thật sẽ do Source Discovery Agent (Phase 3) lấy từ API.
"""
from enum import Enum
from typing import Annotated
from pydantic import BaseModel, Field, StringConstraints


class ValidationStrategy(str, Enum):
    SIGLIP = "siglip"
    CLIP = "clip"
    MANUAL = "manual"
    NONE = "none"


class LabelingStrategy(str, Enum):
    GROUNDING_DINO = "grounding_dino"
    FLORENCE2 = "florence2"
    YOLO_WORLD = "yolo_world"
    SAM2 = "sam2"
    CLASSIFICATION_ONLY = "classification_only"
    MANUAL_KEYPOINTS = "manual_keypoints"


class DataSource(str, Enum):
    OPEN_IMAGES = "open_images"
    ROBOFLOW = "roboflow"
    HUGGINGFACE = "huggingface"
    FLICKR = "flickr"
    KAGGLE = "kaggle"
    WIKIMEDIA = "wikimedia"
    LAION = "laion"
    WEB_CRAWL = "web_crawl"


class SourceSearchPlan(BaseModel):
    """
    Kế hoạch tìm kiếm cho MỘT nguồn dữ liệu.
    Không chứa số liệu ước tính — chỉ chứa queries và priority.
    Số liệu thật sẽ được điền vào bởi Source Discovery Agent.
    """
    source: DataSource
    priority: int = Field(ge=1, le=10, description="Priority rank (1 = highest)")
    search_queries: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)]] = Field(
        min_length=1, max_length=30,
        description="Search queries to use when querying this source's API"
    )
    reason: str = Field(
        default="",
        description="Why this source was chosen by the planner"
    )

    model_config = {"use_enum_values": True}


class DatasetPlan(BaseModel):
    """
    Output của Dataset Planner Agent.
    Chỉ chứa STRATEGY — không có số liệu ảo.
    """
    source_plans: list[SourceSearchPlan] = Field(
        min_length=1, max_length=8,
        description="Ordered list of sources to search (public sources first)"
    )
    crawl_as_fallback: bool = Field(
        default=True,
        description="Whether to use web crawling if public sources are insufficient"
    )
    target_images: int = Field(
        ge=100,
        description="Total target number of images"
    )
    validation_strategy: ValidationStrategy = Field(
        default=ValidationStrategy.SIGLIP,
        description="Strategy for validating image relevance"
    )
    labeling_strategy: LabelingStrategy = Field(
        default=LabelingStrategy.GROUNDING_DINO,
        description="Strategy for auto-labeling images"
    )
    planner_notes: str = Field(
        default="",
        description="Human-readable notes about why this plan was chosen"
    )

    model_config = {"use_enum_values": True}

    @property
    def public_source_plans(self) -> list[SourceSearchPlan]:
        """Return only non-crawl sources, sorted by priority."""
        return sorted(
            [s for s in self.source_plans if s.source != DataSource.WEB_CRAWL],
            key=lambda x: x.priority,
        )

    @property
    def ordered_sources(self) -> list[str]:
        """Return source names in priority order (excluding crawl)."""
        return [s.source for s in self.public_source_plans]

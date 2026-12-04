"""
Pydantic models for Dataset Builder Agent.
All models use Pydantic v2.
"""
from enum import Enum
from typing import Annotated, Literal
from pydantic import BaseModel, Field, StringConstraints, model_validator

from src.models.plan import DataSource

SearchLanguage = Literal["en", "vi", "zh", "ja", "ko", "es", "fr", "de", "ru", "ar", "und"]
SearchScope = Literal["focused", "expanded"]
SearchMode = Literal["auto", "focused", "expanded"]
SearchTerm = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)]


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class TaskType(str, Enum):
    OBJECT_DETECTION = "object_detection"
    CLASSIFICATION = "classification"
    SEGMENTATION = "segmentation"
    KEYPOINT = "keypoint"


class AnnotationType(str, Enum):
    BBOX = "bbox"
    POLYGON = "polygon"
    CLASS_LABEL = "class_label"
    KEYPOINT = "keypoint"


ShortTerm = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class ClassTerms(BaseModel):
    """How one requested class is named in sources, kept separate from display keywords.

    ``en`` is the canonical English name used to match source labels and ontologies.
    ``context`` holds broader words for registries that only match dataset names.
    ``avoid`` lists senses that look similar in text but are a different object.
    """
    name: ShortTerm
    en: ShortTerm
    synonyms: list[ShortTerm] = Field(default_factory=list, max_length=8)
    local: dict[SearchLanguage, list[ShortTerm]] = Field(default_factory=dict)
    context: list[ShortTerm] = Field(default_factory=list, max_length=6)
    avoid: list[ShortTerm] = Field(default_factory=list, max_length=8)


# ─────────────────────────────────────────────────────────────────────────────
# Agent 1 Output: DatasetRequirement
# ─────────────────────────────────────────────────────────────────────────────

class DatasetRequirement(BaseModel):
    """Structured output from Requirement Analyzer Agent."""

    task_type: TaskType = Field(
        description="ML task type inferred from user request"
    )
    classes: list[str] = Field(
        description="List of object classes to detect/classify"
    )
    annotation_type: AnnotationType = Field(
        description="Type of annotation required"
    )
    target_images: int = Field(
        default=5000,
        ge=100,
        description="Estimated number of images needed"
    )
    description: str = Field(
        default="",
        description="Cleaned, normalized description of the user's request"
    )
    search_keywords: list[str] = Field(
        default_factory=list,
        description="Search keywords derived from classes for data collection"
    )
    search_scope: SearchScope = "focused"
    search_keywords_by_language: dict[SearchLanguage, list[SearchTerm]] = Field(default_factory=dict)
    suggested_sources: list[DataSource] = Field(default_factory=list, max_length=8)
    class_terms: list[ClassTerms] = Field(default_factory=list, max_length=100)
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score of the requirement extraction"
    )

    model_config = {"use_enum_values": True}

    @model_validator(mode="after")
    def sync_search_keywords(self):
        if not self.search_keywords_by_language:
            return self
        seen: set[str] = set()
        groups = {}
        for language, terms in self.search_keywords_by_language.items():
            unique_terms = []
            for term in terms:
                key = term.casefold()
                if key not in seen:
                    seen.add(key)
                    unique_terms.append(term)
            if unique_terms:
                groups[language] = unique_terms
        if len(seen) > 30:
            raise ValueError("Tối đa 30 từ khóa tìm ảnh.")
        if not groups:
            raise ValueError("Cần ít nhất một từ khóa tìm ảnh.")
        self.search_keywords_by_language = groups
        self.search_keywords = [term for terms in groups.values() for term in terms]
        return self

"""Records shared by source adapters, discovery and the collection loop."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

Platform = Literal["huggingface", "kaggle", "open_images", "coco", "openverse", "wikimedia"]
LabelType = Literal["bbox", "class_label", "mask", "none", "unknown"]
CandidateStatus = Literal["candidate", "rejected", "selected", "exhausted", "failed"]


class Evidence(BaseModel):
    """One observed fact behind a source decision, shown on the source card."""
    kind: str
    ok: bool | None = None
    detail: str
    value: float | None = None


class SourceCandidate(BaseModel):
    key: str
    platform: Platform
    kind: Literal["dataset", "reference", "image_search"] = "dataset"
    dataset_id: str
    name: str = ""
    url: str = ""
    description: str = ""
    license: str = "unknown"
    tags: list[str] = Field(default_factory=list)
    downloads: int = 0
    queries: list[str] = Field(default_factory=list)
    prior: float = 0.0

    has_images: bool | None = None
    label_type: LabelType = "unknown"
    class_names: list[str] = Field(default_factory=list)
    class_map: dict[str, str] = Field(default_factory=dict)
    mentions: list[str] = Field(default_factory=list)
    image_count: int | None = None
    access: dict[str, Any] = Field(default_factory=dict)
    inspected: bool = False

    probe: dict[str, Any] | None = None
    score: float = 0.0
    score_parts: dict[str, float] = Field(default_factory=dict)
    status: CandidateStatus = "candidate"
    reject_reason: str = ""
    evidence: list[Evidence] = Field(default_factory=list)

    def note(self, kind: str, detail: str, ok: bool | None = None, value: float | None = None) -> None:
        self.evidence.append(Evidence(kind=kind, ok=ok, detail=detail, value=value))

    def reject(self, reason: str) -> None:
        self.status = "rejected"
        self.reject_reason = reason
        self.note("reject", reason, ok=False)

    def card(self) -> dict:
        """Compact view for the UI and event log."""
        return self.model_dump(mode="json", exclude={"access", "description"}) | {
            "description": self.description[:300]}


@dataclass
class SourceImage:
    """One photo fetched from a source, with labels already converted to normalized boxes.

    Boxes use the project convention: center x, center y, width, height in 0..1, and keep the
    source label text in ``label`` so the mapping to requested classes stays auditable.
    """
    ref: str
    data: bytes
    boxes: list[dict] = field(default_factory=list)
    class_label: str | None = None
    width: int | None = None
    height: int | None = None
    license: str = "unknown"
    origin_url: str = ""
    title: str = ""


class FetchResult(BaseModel):
    images: list[Any] = Field(default_factory=list)
    cursor: dict[str, Any] | None = None   # None means the source has nothing more to give
    message: str = ""

    model_config = {"arbitrary_types_allowed": True}

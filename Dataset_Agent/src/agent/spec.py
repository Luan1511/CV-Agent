"""What a collection run must produce and how much freedom the agent has."""
from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field


class Budget(BaseModel):
    max_minutes: int = Field(default=90, ge=1, le=24 * 60)
    max_downloads: int = Field(default=6000, ge=10, le=200_000)
    max_share_per_source: float = Field(default=0.6, gt=0, le=1)   # Diversity: no source above this share.


class RunConfig(BaseModel):
    autonomy: Literal["auto", "ask"] = "auto"
    use_reference: bool = True
    use_registries: bool = True
    use_web: bool = True
    probe: bool = True
    auto_label: bool = True                  # Label unlabelled photos with GDINO + OWLv2 consensus.
    review_threshold: float = Field(default=0.34, ge=0, le=1)   # Detector disagreement above this → review.
    output_format: Literal["COCO", "YOLO", "CSV", "ImageFolder"] = "COCO"
    target_images: int | None = Field(default=None, ge=10, le=100_000)
    budget: Budget = Field(default_factory=Budget)


class DatasetSpec(BaseModel):
    requirement_id: str | None = None
    name: str
    task_type: Literal["object_detection", "classification", "segmentation", "keypoint"]
    classes: list[str]
    target_images: int
    requirement: dict

    @property
    def per_class(self) -> int:
        return max(1, math.ceil(self.target_images / max(1, len(self.classes))))

    @classmethod
    def from_requirement(cls, record: dict, config: RunConfig) -> "DatasetSpec":
        requirement = record.get("requirement", record)
        target = config.target_images or int(requirement.get("target_images") or 100)
        return cls(requirement_id=record.get("id"), name=record.get("name") or ", ".join(requirement["classes"]),
                   task_type=requirement["task_type"], classes=list(requirement["classes"]),
                   target_images=target, requirement=requirement)

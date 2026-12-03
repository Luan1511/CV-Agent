"""
Models for Data Validation Agent (Phase 5).
Dữ liệu thật từ sau khi kiểm tra từng ảnh.
"""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class RejectionReason(str, Enum):
    CORRUPTED       = "corrupted"        # Không mở được file
    TOO_SMALL       = "too_small"        # Resolution quá nhỏ
    BLURRY          = "blurry"           # Ảnh bị mờ (Laplacian thấp)
    TOO_DARK        = "too_dark"         # Ảnh quá tối
    TOO_BRIGHT      = "too_bright"       # Ảnh quá sáng (overexposed)
    NOT_RELEVANT    = "not_relevant"     # SigLIP/CLIP score thấp, không liên quan
    WRONG_MODE      = "wrong_mode"       # Không phải RGB (grayscale, RGBA, etc.)


class ImageQualityResult(BaseModel):
    """Kết quả kiểm tra chất lượng thuần túy (không dùng ML model)."""
    image_path: str
    width: int = 0
    height: int = 0
    mode: str = ""                          # RGB, L, RGBA, ...
    blur_score: float = 0.0                 # Laplacian variance (cao = sắc nét)
    brightness: float = 0.0                 # Mean pixel value [0-255]
    is_corrupted: bool = False
    passed: bool = True
    rejection_reason: Optional[RejectionReason] = None


class SemanticScore(BaseModel):
    """Kết quả đánh giá ngữ nghĩa của ảnh với các class target."""
    image_path: str
    class_scores: dict[str, float] = Field(
        default_factory=dict,
        description="Class name → similarity score (0–1)"
    )
    best_class: str = ""
    best_score: float = 0.0
    passed: bool = True
    rejection_reason: Optional[RejectionReason] = None


class ImageValidationResult(BaseModel):
    """Kết quả validate tổng hợp cho một ảnh (Quality + Semantic)."""
    image_path: str
    dest_path: str = ""         # Đường dẫn sau khi move sang validated/ hay rejected/
    quality: Optional[ImageQualityResult] = None
    semantic: Optional[SemanticScore] = None
    valid: bool = True
    rejection_reason: Optional[RejectionReason] = None


class DatasetValidationSummary(BaseModel):
    """Tổng kết validate cho một dataset (một thư mục trong data/raw/)."""
    dataset_id: str
    source_dir: str
    total_checked: int = 0
    total_valid: int = 0
    total_rejected: int = 0
    rejection_breakdown: dict[str, int] = Field(
        default_factory=dict,
        description="RejectionReason → count"
    )
    avg_blur_score: float = 0.0
    avg_brightness: float = 0.0
    avg_semantic_score: float = 0.0


class ValidationReport(BaseModel):
    """
    Báo cáo tổng thể Phase 5 — Data Validation.
    Ghi vào AgentState, sau này lưu vào PostgreSQL/MinIO reports/.
    """
    total_images_checked: int = 0
    total_valid: int = 0
    total_rejected: int = 0
    valid_rate: float = 0.0                 # total_valid / total_checked
    dataset_summaries: list[DatasetValidationSummary] = Field(default_factory=list)
    validated_dir: str = "data/validated"
    rejected_dir: str = "data/rejected"
    errors: list[str] = Field(default_factory=list)

    def compute_valid_rate(self) -> None:
        if self.total_images_checked > 0:
            self.valid_rate = self.total_valid / self.total_images_checked

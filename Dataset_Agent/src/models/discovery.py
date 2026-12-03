"""
Models for Phase 3 — Source Discovery.
Chứa kết quả THẬT từ API (không phải ước tính).
"""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class DownloadDecision(str, Enum):
    DOWNLOAD = "download"    # Lấy dataset này
    SKIP = "skip"            # Bỏ qua
    PARTIAL = "partial"      # Chỉ lấy một phần (limit max_images)


class DatasetSearchResult(BaseModel):
    """
    Kết quả tìm kiếm thô từ nền tảng (HuggingFace, Roboflow...).
    Dữ liệu thật từ API — chưa qua phân tích.
    """
    dataset_id: str = Field(description="Dataset ID trên nền tảng (vd: 'microsoft/cats-dataset')")
    platform: str = Field(description="Nền tảng: huggingface / roboflow / kaggle")
    name: str = Field(description="Tên hiển thị")
    description: str = Field(default="", description="Mô tả dataset")
    tags: list[str] = Field(default_factory=list, description="Tags từ nền tảng")
    downloads: int = Field(default=0, ge=0, description="Số lần download (popularity)")
    likes: int = Field(default=0, ge=0, description="Số likes")
    size_bytes: Optional[int] = Field(default=None, description="Kích thước dataset (bytes)")
    num_rows: Optional[int] = Field(default=None, description="Số rows (records)")
    license: str = Field(default="unknown", description="License")
    url: str = Field(default="", description="URL trực tiếp")
    search_query: str = Field(default="", description="Query đã dùng để tìm ra dataset này")


class DatasetAnalysis(BaseModel):
    """
    Kết quả phân tích của LLM cho một DatasetSearchResult.
    LLM đọc metadata và quyết định có nên tải về không.
    """
    dataset_id: str
    decision: DownloadDecision
    relevance_score: float = Field(ge=0.0, le=1.0, description="Độ liên quan 0-1")
    reason: str = Field(description="Lý do LLM quyết định lấy/bỏ")
    image_column: Optional[str] = Field(default=None, description="Tên cột chứa ảnh trong dataset")
    label_column: Optional[str] = Field(default=None, description="Tên cột chứa nhãn")
    max_images_to_download: Optional[int] = Field(
        default=None,
        description="Số ảnh tối đa nên tải (None = tất cả)"
    )

    model_config = {"use_enum_values": True}


class DiscoveredDataset(BaseModel):
    """
    Dataset đã được phân tích VÀ tải về thành công.
    Chứa số liệu THỰC TẾ sau khi download.
    """
    dataset_id: str
    platform: str
    images_downloaded: int = Field(ge=0, description="Số ảnh thực tế đã tải về")
    storage_path: str = Field(description="Path trên MinIO (datasets/raw/...)")
    relevance_score: float
    image_column: Optional[str] = None
    label_column: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


class SourceDiscoveryResult(BaseModel):
    """
    Tổng kết kết quả Phase 3 cho một nền tảng.
    """
    platform: str
    queries_used: list[str]
    total_found: int = Field(description="Số dataset tìm được")
    total_analyzed: int = Field(description="Số dataset đã phân tích")
    total_downloaded: int = Field(description="Số dataset đã tải về")
    total_images: int = Field(description="Tổng số ảnh thực tế đã tải về")
    discovered_datasets: list[DiscoveredDataset] = Field(default_factory=list)
    skipped_datasets: list[str] = Field(default_factory=list, description="IDs bị bỏ qua")
    errors: list[str] = Field(default_factory=list)

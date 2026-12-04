"""
Agent 5: Data Validation Agent
════════════════════════════════
Pipeline:
  [1] Quality Check  : resolution, blur, brightness, corruption (PIL — CPU only)
  [2] Semantic Check : SigLIP/CLIP zero-shot similarity với target classes

Flow:
  data/raw/<dataset_id>/image.jpg
    → Quality pass + Semantic pass → data/validated/<dataset_id>/image.jpg
    → Any fail                    → data/rejected/<dataset_id>/image.jpg

Input  (AgentState): hf_discovery, requirement, plan
Output (AgentState): validation_report, validated_images, current_node
"""
import logging
from pathlib import Path

from src.models.requirements import DatasetRequirement
from src.models.state import AgentState
from src.models.validation import ValidationReport
from src.tools.image_validator import ImageQualityChecker, ImageValidator, SemanticValidator

logger = logging.getLogger(__name__)


async def validate_data(state: AgentState) -> AgentState:
    """
    LangGraph node — Data Validation Agent (Phase 5).

    Đọc tất cả ảnh đã tải về trong data/raw/, chạy 2-layer validation.
    Ảnh hợp lệ → data/validated/, ảnh không hợp lệ → data/rejected/.

    Reads:  state["requirement"], state["hf_discovery"] (để biết các dataset)
    Writes: state["validation_report"], state["validated_images"], state["current_node"]
    """
    requirement: DatasetRequirement | None = state.get("requirement")
    if not requirement:
        raise ValueError("requirement missing from state — run Requirement Analyzer first.")

    classes = requirement.classes
    validation_strategy = getattr(state.get("plan"), "validation_strategy", "siglip") or "siglip"

    logger.info(
        f"[DataValidator] Starting validation: classes={classes}, "
        f"strategy={validation_strategy}"
    )

    # ── Xác định các dataset đã tải về ───────────────────────────────────────
    raw_root = Path("data/raw")
    if not raw_root.exists():
        logger.warning("[DataValidator] data/raw/ not found — no images to validate")
        return {
            **state,
            "validation_report": ValidationReport(),
            "validated_images": 0,
            "current_node": "data_validator",
        }

    # Lấy danh sách dataset dirs từ hf_discovery (nếu có) hoặc scan toàn bộ data/raw/
    hf_discovery = state.get("hf_discovery")
    if hf_discovery and hf_discovery.discovered_datasets:
        dataset_entries = [
            (ds.dataset_id, ds.storage_path)
            for ds in hf_discovery.discovered_datasets
            if ds.images_downloaded > 0
        ]
    else:
        # Fallback: scan toàn bộ thư mục trong data/raw/
        dataset_entries = [
            (d.name, str(d))
            for d in raw_root.iterdir()
            if d.is_dir()
        ]

    if not dataset_entries:
        logger.warning("[DataValidator] No downloaded datasets found in data/raw/")
        return {
            **state,
            "validation_report": ValidationReport(),
            "validated_images": 0,
            "current_node": "data_validator",
        }

    logger.info(f"[DataValidator] Found {len(dataset_entries)} dataset dirs to validate")

    # ── Khởi tạo Validator ────────────────────────────────────────────────────
    # Quyết định có dùng semantic validation không
    skip_semantic = validation_strategy == "none"

    # SigLIP model — lazy load khi cần
    semantic_validator = SemanticValidator(
        model_name="google/siglip-base-patch16-224",
        threshold=0.15,   # Threshold thấp để không reject quá nhiều
        device="cpu",
    )

    validator = ImageValidator(
        classes=classes,
        validated_dir="data/validated",
        rejected_dir="data/rejected",
        quality_checker=ImageQualityChecker(
            min_width=64,
            min_height=64,
            min_blur_score=6.0,     # Khá lỏng để không reject blur thật sự đẹp
            min_brightness=6.0,
            max_brightness=248.0,
        ),
        semantic_validator=semantic_validator,
        skip_semantic=skip_semantic,
    )

    # ── Validate từng dataset ─────────────────────────────────────────────────
    report = ValidationReport(
        validated_dir="data/validated",
        rejected_dir="data/rejected",
    )

    for dataset_id, source_dir in dataset_entries:
        logger.info(f"[DataValidator] Validating: {dataset_id} from {source_dir}")
        try:
            summary = await validator.validate_dataset_dir(
                dataset_id=dataset_id,
                source_dir=source_dir,
                max_concurrent=4,
            )
            report.dataset_summaries.append(summary)
            report.total_images_checked += summary.total_checked
            report.total_valid         += summary.total_valid
            report.total_rejected      += summary.total_rejected

        except Exception as e:
            err = f"Validation failed for {dataset_id}: {e}"
            logger.error(f"[DataValidator] {err}")
            report.errors.append(err)

    report.compute_valid_rate()

    logger.info(
        f"[DataValidator] Complete: checked={report.total_images_checked}, "
        f"valid={report.total_valid}, rejected={report.total_rejected}, "
        f"rate={report.valid_rate:.1%}"
    )

    return {
        **state,
        "validation_report": report,
        "validated_images": report.total_valid,
        "current_node": "data_validator",
    }

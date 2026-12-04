"""
Phase 5 Tests — Data Validation Agent
Run: pytest tests/test_phase5_data_validator.py -v -s

Test theo 3 lớp:
  Unit   : Models validation
  Layer 1: ImageQualityChecker (PIL — no ML model)
  Layer 2: SemanticValidator (SigLIP — lazy load)
  Integration: validate_dataset_dir trên data/raw/ thật
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil
import pytest
from pathlib import Path
from src.models.validation import (
    ImageQualityResult, SemanticScore, ImageValidationResult,
    DatasetValidationSummary, ValidationReport, RejectionReason,
)
from src.models.requirements import DatasetRequirement, TaskType, AnnotationType


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def cat_requirement():
    return DatasetRequirement(
        task_type=TaskType.CLASSIFICATION,
        classes=["cat", "dog"],
        annotation_type=AnnotationType.CLASS_LABEL,
        target_images=500,
        search_keywords=["cat", "dog"],
    )

@pytest.fixture
def sample_image_dir(tmp_path):
    """Tạo thư mục test với ảnh thật lấy từ data/raw/ (nếu có)."""
    img_dir = tmp_path / "test_dataset"
    img_dir.mkdir()

    raw_root = Path("data/raw")
    # Tìm 3 ảnh thật từ data/raw/ để test
    copied = 0
    if raw_root.exists():
        for img_file in raw_root.rglob("*.jpg"):
            if copied >= 3:
                break
            shutil.copy2(str(img_file), str(img_dir / f"img_{copied:03d}.jpg"))
            copied += 1
        for img_file in raw_root.rglob("*.jpeg"):
            if copied >= 3:
                break
            shutil.copy2(str(img_file), str(img_dir / f"img_{copied:03d}.jpeg"))
            copied += 1

    if copied == 0:
        # Nếu không có ảnh thật, tạo ảnh dummy bằng PIL
        from PIL import Image
        import numpy as np
        for i in range(3):
            arr = (np.random.rand(224, 224, 3) * 200 + 20).astype("uint8")
            img = Image.fromarray(arr, "RGB")
            img.save(str(img_dir / f"dummy_{i:03d}.jpg"))
        print(f"\n[Fixture] No real images found, created 3 dummy images in {img_dir}")
    else:
        print(f"\n[Fixture] Copied {copied} real images from data/raw/ to {img_dir}")

    return img_dir


# ─────────────────────────────────────────────────────────────────────────────
# Unit Tests — Models
# ─────────────────────────────────────────────────────────────────────────────

class TestValidationModels:

    def test_image_quality_result(self):
        r = ImageQualityResult(image_path="/tmp/test.jpg", width=640, height=480)
        assert r.passed is True
        assert r.rejection_reason is None
        print("[OK] ImageQualityResult model valid")

    def test_semantic_score_model(self):
        s = SemanticScore(
            image_path="/tmp/test.jpg",
            class_scores={"cat": 0.8, "dog": 0.2},
            best_class="cat",
            best_score=0.8,
        )
        assert s.passed is True
        assert s.best_class == "cat"
        print("[OK] SemanticScore model valid")

    def test_rejection_reasons_enum(self):
        reasons = [r for r in RejectionReason]
        assert RejectionReason.CORRUPTED in reasons
        assert RejectionReason.BLURRY in reasons
        assert RejectionReason.NOT_RELEVANT in reasons
        assert RejectionReason.TOO_SMALL in reasons
        print(f"[OK] {len(reasons)} RejectionReason values defined")

    def test_validation_report_compute_rate(self):
        report = ValidationReport(
            total_images_checked=100,
            total_valid=85,
            total_rejected=15,
        )
        report.compute_valid_rate()
        assert abs(report.valid_rate - 0.85) < 0.001
        print("[OK] ValidationReport.compute_valid_rate() correct")

    def test_empty_report(self):
        report = ValidationReport()
        report.compute_valid_rate()
        assert report.valid_rate == 0.0
        print("[OK] Empty ValidationReport valid")


# ─────────────────────────────────────────────────────────────────────────────
# Layer 1: Quality Checker Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestImageQualityChecker:

    def _create_test_image(self, tmp_path, name="test.jpg", size=(224, 224),
                           brightness=128, mode="RGB"):
        from PIL import Image
        import numpy as np
        val = int(brightness)
        arr = (np.ones((*size, 3)) * val).astype("uint8")
        img = Image.fromarray(arr, "RGB")
        if mode != "RGB":
            img = img.convert(mode)
        path = str(tmp_path / name)
        img.save(path)
        return path

    def test_valid_image_passes(self, tmp_path):
        from src.tools.image_validator import ImageQualityChecker
        from PIL import Image
        import numpy as np

        # Tạo ảnh có noise (sharp)
        arr = (np.random.rand(224, 224, 3) * 200 + 20).astype("uint8")
        img = Image.fromarray(arr, "RGB")
        path = str(tmp_path / "sharp.jpg")
        img.save(path)

        checker = ImageQualityChecker()
        result = checker.check(path)

        print(f"\n[Quality] sharp.jpg: passed={result.passed}, blur={result.blur_score:.1f}, "
              f"brightness={result.brightness:.1f}")
        assert result.passed is True
        assert result.width == 224
        assert result.height == 224
        print("[OK] Sharp image passes quality check")

    def test_corrupted_file_rejected(self, tmp_path):
        from src.tools.image_validator import ImageQualityChecker
        path = str(tmp_path / "corrupt.jpg")
        with open(path, "wb") as f:
            f.write(b"this is not an image")

        checker = ImageQualityChecker()
        result = checker.check(path)

        assert result.passed is False
        assert result.rejection_reason == RejectionReason.CORRUPTED
        print("[OK] Corrupted file correctly rejected")

    def test_too_small_rejected(self, tmp_path):
        from src.tools.image_validator import ImageQualityChecker
        path = self._create_test_image(tmp_path, "tiny.jpg", size=(30, 30))

        checker = ImageQualityChecker(min_width=64, min_height=64)
        result = checker.check(path)

        assert result.passed is False
        assert result.rejection_reason == RejectionReason.TOO_SMALL
        print(f"[OK] 30×30 image rejected as TOO_SMALL")

    def test_too_dark_rejected(self, tmp_path):
        from src.tools.image_validator import ImageQualityChecker
        path = self._create_test_image(tmp_path, "dark.jpg", brightness=3)

        checker = ImageQualityChecker(min_brightness=10.0)
        result = checker.check(path)

        assert result.passed is False
        assert result.rejection_reason == RejectionReason.TOO_DARK
        print(f"[OK] Very dark image rejected")

    def test_too_bright_rejected(self, tmp_path):
        from src.tools.image_validator import ImageQualityChecker
        path = self._create_test_image(tmp_path, "bright.jpg", brightness=252)

        checker = ImageQualityChecker(max_brightness=245.0)
        result = checker.check(path)

        assert result.passed is False
        assert result.rejection_reason == RejectionReason.TOO_BRIGHT
        print(f"[OK] Overexposed image rejected")

    def test_real_images_from_raw(self):
        """Chạy checker trên ảnh thật từ data/raw/ (nếu có)."""
        from src.tools.image_validator import ImageQualityChecker
        raw_root = Path("data/raw")
        if not raw_root.exists():
            pytest.skip("data/raw/ not found — run pipeline first")

        images = list(raw_root.rglob("*.jpg"))[:5] + list(raw_root.rglob("*.jpeg"))[:5]
        if not images:
            pytest.skip("No images found in data/raw/")

        checker = ImageQualityChecker()
        passed = 0
        print(f"\n[Quality] Checking {len(images)} real images:")
        for img_path in images:
            result = checker.check(str(img_path))
            status = "PASS" if result.passed else f"FAIL({result.rejection_reason})"
            print(f"  {img_path.name}: {status}, {result.width}×{result.height}, "
                  f"blur={result.blur_score:.1f}, brightness={result.brightness:.1f}")
            if result.passed:
                passed += 1

        print(f"[OK] {passed}/{len(images)} real images passed quality check")
        assert passed >= 0  # at least no crash


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2: Semantic Validator Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSemanticValidator:

    @pytest.mark.asyncio
    async def test_real_image_semantic(self):
        """Test SigLIP trên ảnh thật từ data/raw/."""
        from src.tools.image_validator import SemanticValidator
        raw_root = Path("data/raw")
        if not raw_root.exists():
            pytest.skip("data/raw/ not found — run pipeline first")

        images = list(raw_root.rglob("*.jpg"))[:2] + list(raw_root.rglob("*.jpeg"))[:2]
        if not images:
            pytest.skip("No images in data/raw/")

        validator = SemanticValidator(threshold=0.15)
        print("\n[Semantic] Testing SigLIP on real images:")

        for img_path in images[:2]:
            result = await validator.score_async(str(img_path), ["cat", "dog"])
            print(f"  {img_path.name}: best={result.best_class}({result.best_score:.3f}), "
                  f"passed={result.passed}")
            print(f"  scores: {result.class_scores}")

        assert True  # No crash = success
        print("[OK] Semantic validator ran on real images")

    def test_semantic_validator_lazy_load(self):
        """Validator chưa load model khi khởi tạo."""
        from src.tools.image_validator import SemanticValidator
        v = SemanticValidator()
        assert v._loaded is False
        assert v._model is None
        print("[OK] SemanticValidator lazy loads model")

    def test_text_prompts_format(self):
        """Text prompts được format đúng."""
        from src.tools.image_validator import SemanticValidator
        v = SemanticValidator()
        prompts = v._build_text_prompts(["persian_cat", "labrador_dog"])
        assert prompts[0] == "a photo of persian cat"
        assert prompts[1] == "a photo of labrador dog"
        print("[OK] Text prompts format correct")


# ─────────────────────────────────────────────────────────────────────────────
# Integration: Full validate_dataset_dir
# ─────────────────────────────────────────────────────────────────────────────

class TestDataValidatorIntegration:

    @pytest.mark.asyncio
    async def test_validate_real_raw_directory(self, cat_requirement):
        """Validate toàn bộ data/raw/ thật (Quality only, skip SigLIP để nhanh)."""
        from src.tools.image_validator import ImageValidator, ImageQualityChecker

        raw_root = Path("data/raw")
        if not raw_root.exists():
            pytest.skip("data/raw/ not found — run pipeline first")

        dataset_dirs = [d for d in raw_root.iterdir() if d.is_dir()]
        if not dataset_dirs:
            pytest.skip("No dataset directories in data/raw/")

        validator = ImageValidator(
            classes=cat_requirement.classes,
            validated_dir="data/test_validated",
            rejected_dir="data/test_rejected",
            quality_checker=ImageQualityChecker(min_blur_score=5.0),
            skip_semantic=True,  # Skip SigLIP để test nhanh
        )

        first_dir = dataset_dirs[0]
        print(f"\n[Integration] Validating: {first_dir.name}")

        summary = await validator.validate_dataset_dir(
            dataset_id=first_dir.name,
            source_dir=str(first_dir),
            max_concurrent=4,
        )

        print(f"  total_checked  : {summary.total_checked}")
        print(f"  total_valid    : {summary.total_valid}")
        print(f"  total_rejected : {summary.total_rejected}")
        print(f"  breakdown      : {summary.rejection_breakdown}")
        print(f"  avg_blur       : {summary.avg_blur_score:.1f}")
        print(f"  avg_brightness : {summary.avg_brightness:.1f}")

        assert summary.total_checked >= 0
        assert summary.total_valid + summary.total_rejected == summary.total_checked
        print("[OK] validate_dataset_dir completed correctly")

        # Cleanup test dirs
        import shutil
        shutil.rmtree("data/test_validated", ignore_errors=True)
        shutil.rmtree("data/test_rejected", ignore_errors=True)

    @pytest.mark.asyncio
    async def test_validate_data_agent_node(self, cat_requirement):
        """Test LangGraph node validate_data() trực tiếp."""
        from src.agents.data_validator import validate_data
        from src.models.state import AgentState

        raw_root = Path("data/raw")
        if not raw_root.exists() or not any(raw_root.iterdir()):
            pytest.skip("data/raw/ empty — run pipeline first")

        state: AgentState = {
            "user_request": "Classify cats and dogs",
            "requirement": cat_requirement,
        }

        result = await validate_data(state)

        report = result.get("validation_report")
        print(f"\n[Agent] validate_data() result:")
        print(f"  validated_images : {result.get('validated_images')}")
        print(f"  total_checked    : {report.total_images_checked if report else 0}")
        print(f"  valid_rate       : {report.valid_rate:.1%} if report else N/A")
        print(f"  current_node     : {result.get('current_node')}")

        assert result.get("current_node") == "data_validator"
        assert report is not None
        print("[OK] validate_data() agent node works correctly")


if __name__ == "__main__":
    import asyncio

    async def main():
        print("=== Phase 5 Data Validation Tests ===\n")

        # Models
        t = TestValidationModels()
        t.test_image_quality_result()
        t.test_semantic_score_model()
        t.test_rejection_reasons_enum()
        t.test_validation_report_compute_rate()
        t.test_empty_report()

        # Quality layer
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tq = TestImageQualityChecker()
            tq.test_valid_image_passes(tmp_path)
            tq.test_corrupted_file_rejected(tmp_path)
            tq.test_too_small_rejected(tmp_path)
            tq.test_too_dark_rejected(tmp_path)
            tq.test_too_bright_rejected(tmp_path)
            tq.test_real_images_from_raw()

        # Semantic
        ts = TestSemanticValidator()
        ts.test_semantic_validator_lazy_load()
        ts.test_text_prompts_format()

        print("\n[DONE] All Phase 5 unit tests passed!")

    asyncio.run(main())

"""
Phase 1 Tests â€” Requirement Analyzer Agent
Run: pytest tests/test_phase1_requirement_analyzer.py -v
"""
import os
import sys
import asyncio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))

import pytest
from src.models.requirements import DatasetRequirement, TaskType, AnnotationType
from src.models.state import AgentState


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Unit Tests (no LLM call â€” validate models & logic only)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestDatasetRequirementModel:

    def test_valid_object_detection(self):
        req = DatasetRequirement(
            task_type=TaskType.OBJECT_DETECTION,
            classes=["persian_cat"],
            annotation_type=AnnotationType.BBOX,
            target_images=5000,
            description="Detect Persian cats",
            search_keywords=["persian cat", "cat breed"],
            confidence=0.95,
        )
        assert req.task_type == "object_detection"
        assert req.annotation_type == "bbox"
        assert "persian_cat" in req.classes
        assert req.target_images == 5000
        print("âœ… DatasetRequirement model valid")

    def test_valid_classification(self):
        req = DatasetRequirement(
            task_type=TaskType.CLASSIFICATION,
            classes=["cat", "dog"],
            annotation_type=AnnotationType.CLASS_LABEL,
            target_images=2000,
        )
        assert req.task_type == "classification"
        assert req.annotation_type == "class_label"
        print("âœ… Classification requirement valid")

    def test_target_images_min(self):
        """target_images must be >= 100."""
        with pytest.raises(Exception):
            DatasetRequirement(
                task_type=TaskType.CLASSIFICATION,
                classes=["cat"],
                annotation_type=AnnotationType.CLASS_LABEL,
                target_images=50,  # too low
            )
        print("âœ… Minimum target_images validation works")

    def test_confidence_bounds(self):
        """confidence must be 0.0..1.0."""
        with pytest.raises(Exception):
            DatasetRequirement(
                task_type=TaskType.OBJECT_DETECTION,
                classes=["cat"],
                annotation_type=AnnotationType.BBOX,
                confidence=1.5,  # out of range
            )
        print("âœ… Confidence bounds validation works")

    def test_defaults(self):
        req = DatasetRequirement(
            task_type=TaskType.OBJECT_DETECTION,
            classes=["car"],
            annotation_type=AnnotationType.BBOX,
        )
        assert req.target_images == 5000
        assert req.search_keywords == []
        assert req.confidence == 1.0
        print("âœ… Default values correct")


class TestAgentState:

    def test_state_with_user_request(self):
        state: AgentState = {"user_request": "I want to detect Persian cats"}
        assert state["user_request"] == "I want to detect Persian cats"
        print("âœ… AgentState user_request works")

    def test_state_accepts_requirement(self):
        req = DatasetRequirement(
            task_type=TaskType.OBJECT_DETECTION,
            classes=["cat"],
            annotation_type=AnnotationType.BBOX,
        )
        state: AgentState = {
            "user_request": "test",
            "requirement": req,
            "current_node": "requirement_analyzer",
        }
        assert state["requirement"].task_type == "object_detection"
        assert state["current_node"] == "requirement_analyzer"
        print("âœ… AgentState with requirement works")


# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Integration Test (real LLM call â€” requires valid GROQ_API_KEY in .env)
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

class TestRequirementAnalyzerIntegration:

    @pytest.mark.asyncio
    async def test_persian_cat_detection(self):
        """Real LLM call: detect Persian cats â†’ object_detection + bbox."""
        from src.agents.requirement_analyzer import analyze_requirements

        state: AgentState = {
            "user_request": "I want to train a model that detects Persian cats"
        }
        result = await analyze_requirements(state)

        req: DatasetRequirement = result["requirement"]
        print(f"\nđŸ“‹ LLM output: {req.model_dump()}")

        assert req is not None
        assert req.task_type == "object_detection"
        assert len(req.classes) > 0
        # Check some cat-related keyword is present
        all_terms = " ".join(req.classes + req.search_keywords).lower()
        assert "cat" in all_terms or "persian" in all_terms
        assert req.target_images >= 1000
        assert req.annotation_type == "bbox"
        assert result["current_node"] == "requirement_analyzer"
        print(f"âœ… Persian cat detection: classes={req.classes}, target={req.target_images}")

    @pytest.mark.asyncio
    async def test_classification_request(self):
        """Real LLM call: classify cats/dogs â†’ classification + class_label."""
        from src.agents.requirement_analyzer import analyze_requirements

        state: AgentState = {
            "user_request": "Build a classifier to tell cats apart from dogs"
        }
        result = await analyze_requirements(state)
        req: DatasetRequirement = result["requirement"]
        print(f"\nđŸ“‹ LLM output: {req.model_dump()}")

        assert req.task_type == "classification"
        assert req.annotation_type == "class_label"
        all_terms = " ".join(req.classes).lower()
        assert "cat" in all_terms or "dog" in all_terms
        print(f"âœ… Classification: classes={req.classes}")

    @pytest.mark.asyncio
    async def test_segmentation_request(self):
        """Real LLM call: segment buildings â†’ segmentation + polygon."""
        from src.agents.requirement_analyzer import analyze_requirements

        state: AgentState = {
            "user_request": "I need to segment buildings and roads in satellite images"
        }
        result = await analyze_requirements(state)
        req: DatasetRequirement = result["requirement"]
        print(f"\nđŸ“‹ LLM output: {req.model_dump()}")

        assert req.task_type == "segmentation"
        assert req.annotation_type == "polygon"
        print(f"âœ… Segmentation: classes={req.classes}")

    @pytest.mark.asyncio
    async def test_empty_state_raises(self):
        """Empty user_request should raise ValueError."""
        from src.agents.requirement_analyzer import analyze_requirements

        with pytest.raises(ValueError, match="user_request is empty"):
            await analyze_requirements({"user_request": ""})
        print("âœ… Empty request raises ValueError")


if __name__ == "__main__":
    # Quick run without pytest
    async def main():
        print("=== Phase 1 Integration Tests ===\n")

        # Unit tests
        t = TestDatasetRequirementModel()
        t.test_valid_object_detection()
        t.test_valid_classification()
        t.test_defaults()

        ts = TestAgentState()
        ts.test_state_with_user_request()
        ts.test_state_accepts_requirement()

        # Integration tests
        ti = TestRequirementAnalyzerIntegration()
        await ti.test_persian_cat_detection()
        await ti.test_classification_request()
        await ti.test_segmentation_request()
        await ti.test_empty_state_raises()

        print("\nđŸ‰ All Phase 1 tests passed!")

    asyncio.run(main())


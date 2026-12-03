"""
Phase 2 Tests — Dataset Planner Agent (Refactored)
Run: pytest tests/test_phase2_dataset_planner.py -v
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.models.requirements import DatasetRequirement, TaskType, AnnotationType
from src.models.plan import (
    DatasetPlan, DataSource, SourceSearchPlan,
    ValidationStrategy, LabelingStrategy,
)
from src.models.state import AgentState


# ─────────────────────────────────────────────────────────────────────────────
# Unit Tests — Model validation
# ─────────────────────────────────────────────────────────────────────────────

class TestDatasetPlanModel:

    def test_valid_plan(self):
        plan = DatasetPlan(
            source_plans=[
                SourceSearchPlan(source=DataSource.OPEN_IMAGES, priority=1,
                                 search_queries=["persian cat", "longhair cat"]),
                SourceSearchPlan(source=DataSource.HUGGINGFACE, priority=2,
                                 search_queries=["cat breed dataset"]),
            ],
            crawl_as_fallback=True,
            target_images=5000,
            validation_strategy=ValidationStrategy.SIGLIP,
            labeling_strategy=LabelingStrategy.GROUNDING_DINO,
        )
        assert plan.target_images == 5000
        assert len(plan.source_plans) == 2
        assert plan.crawl_as_fallback is True
        # No estimated_images field
        assert not hasattr(plan, "estimated_images")
        print("[OK] DatasetPlan valid — no fake image counts")

    def test_public_sources_excludes_crawl(self):
        plan = DatasetPlan(
            source_plans=[
                SourceSearchPlan(source=DataSource.OPEN_IMAGES, priority=1, search_queries=["cat"]),
                SourceSearchPlan(source=DataSource.WEB_CRAWL, priority=5, search_queries=["persian cat photo"]),
            ],
            crawl_as_fallback=True,
            target_images=5000,
            validation_strategy=ValidationStrategy.SIGLIP,
            labeling_strategy=LabelingStrategy.GROUNDING_DINO,
        )
        public = plan.public_source_plans
        assert len(public) == 1
        assert public[0].source == "open_images"
        assert DataSource.WEB_CRAWL not in [s.source for s in public]
        print("[OK] public_source_plans excludes WEB_CRAWL")

    def test_ordered_sources(self):
        plan = DatasetPlan(
            source_plans=[
                SourceSearchPlan(source=DataSource.FLICKR, priority=3, search_queries=["cat"]),
                SourceSearchPlan(source=DataSource.OPEN_IMAGES, priority=1, search_queries=["cat"]),
                SourceSearchPlan(source=DataSource.KAGGLE, priority=2, search_queries=["cat"]),
            ],
            crawl_as_fallback=False,
            target_images=3000,
            validation_strategy=ValidationStrategy.SIGLIP,
            labeling_strategy=LabelingStrategy.GROUNDING_DINO,
        )
        ordered = plan.ordered_sources
        assert ordered == ["open_images", "kaggle", "flickr"]
        print("[OK] ordered_sources sorted by priority")

    def test_priority_bounds(self):
        with pytest.raises(Exception):
            SourceSearchPlan(source=DataSource.OPEN_IMAGES, priority=11, search_queries=["x"])
        with pytest.raises(Exception):
            SourceSearchPlan(source=DataSource.OPEN_IMAGES, priority=0, search_queries=["x"])
        print("[OK] Priority bounds (1-10) enforced")

    def test_no_estimated_images_field(self):
        """Plan model must NOT have estimated_images — that's Source Discovery's job."""
        plan = DatasetPlan(
            source_plans=[SourceSearchPlan(source=DataSource.OPEN_IMAGES, priority=1, search_queries=["cat"])],
            crawl_as_fallback=False,
            target_images=5000,
            validation_strategy=ValidationStrategy.SIGLIP,
            labeling_strategy=LabelingStrategy.GROUNDING_DINO,
        )
        plan_dict = plan.model_dump()
        assert "estimated_images" not in plan_dict
        assert "estimated_public_images" not in plan_dict
        print("[OK] DatasetPlan has NO estimated_images (correct design)")

    def test_search_queries_per_source(self):
        sp = SourceSearchPlan(
            source=DataSource.FLICKR,
            priority=2,
            search_queries=["persian cat", "longhair cat", "cat breed"],
            reason="Flickr has many real-world cat photos",
        )
        assert len(sp.search_queries) == 3
        assert sp.reason != ""
        print("[OK] SourceSearchPlan has queries and reason")


class TestPlanParsing:

    def test_parse_valid_raw(self):
        from src.agents.dataset_planner import _parse_plan

        req = DatasetRequirement(
            task_type=TaskType.OBJECT_DETECTION,
            classes=["persian_cat"],
            annotation_type=AnnotationType.BBOX,
            target_images=5000,
            search_keywords=["persian cat"],
        )
        raw = {
            "source_plans": [
                {"source": "open_images", "priority": 1, "search_queries": ["persian cat"], "reason": "good coverage"},
                {"source": "flickr", "priority": 2, "search_queries": ["longhair cat"], "reason": "real-world photos"},
            ],
            "crawl_as_fallback": True,
            "validation_strategy": "siglip",
            "labeling_strategy": "grounding_dino",
            "planner_notes": "Persian cat is common in Open Images.",
        }
        plan = _parse_plan(raw, req)
        assert len(plan.source_plans) == 3
        assert plan.source_plans[-1].source == DataSource.WEB_CRAWL
        assert plan.labeling_strategy == "grounding_dino"
        assert plan.planner_notes != ""
        print("[OK] _parse_plan valid raw")

    def test_parse_empty_sources_uses_defaults(self):
        from src.agents.dataset_planner import _parse_plan

        req = DatasetRequirement(
            task_type=TaskType.OBJECT_DETECTION,
            classes=["car"],
            annotation_type=AnnotationType.BBOX,
            target_images=3000,
        )
        plan = _parse_plan({"source_plans": []}, req)
        assert len(plan.source_plans) >= 1
        print("[OK] Empty sources falls back to defaults")

    def test_default_labeling_mapping(self):
        from src.agents.dataset_planner import _default_labeling
        assert _default_labeling("object_detection") == "grounding_dino"
        assert _default_labeling("segmentation") == "sam2"
        assert _default_labeling("classification") == "classification_only"
        print("[OK] Default labeling mapping correct")


# ─────────────────────────────────────────────────────────────────────────────
# Integration Tests (real LLM call)
# ─────────────────────────────────────────────────────────────────────────────

class TestDatasetPlannerIntegration:

    def _make_state(self, task_type, classes, annotation, target, keywords=None) -> AgentState:
        req = DatasetRequirement(
            task_type=task_type,
            classes=classes,
            annotation_type=annotation,
            target_images=target,
            search_keywords=keywords or classes,
            description=f"Detect {', '.join(classes)}",
        )
        return {"user_request": "test", "requirement": req}

    @pytest.mark.asyncio
    async def test_persian_cat_plan(self):
        from src.agents.dataset_planner import plan_dataset
        state = self._make_state(
            TaskType.OBJECT_DETECTION, ["persian_cat"], AnnotationType.BBOX, 5000,
            keywords=["persian cat", "cat breed", "feline"]
        )
        result = await plan_dataset(state)
        plan: DatasetPlan = result["plan"]

        print(f"\n[LLM] Sources: {plan.ordered_sources}")
        print(f"[LLM] Queries: {[(s.source, s.search_queries) for s in plan.public_source_plans]}")
        print(f"[LLM] crawl_fallback={plan.crawl_as_fallback}, labeling={plan.labeling_strategy}")
        print(f"[LLM] Notes: {plan.planner_notes}")

        assert len(plan.source_plans) >= 1
        assert plan.target_images == 5000
        assert plan.validation_strategy == "siglip"
        assert plan.labeling_strategy == "grounding_dino"
        # Không được có số liệu ảo
        for sp in plan.source_plans:
            assert not hasattr(sp, "estimated_images"), "SourceSearchPlan must NOT have estimated_images"
        # web_crawl không được là ưu tiên #1
        assert plan.source_plans[0].source != "web_crawl"
        assert result["current_node"] == "dataset_planner"
        print("[OK] Plan contains queries, NOT hallucinated counts")

    @pytest.mark.asyncio
    async def test_classification_plan(self):
        from src.agents.dataset_planner import plan_dataset
        state = self._make_state(
            TaskType.CLASSIFICATION, ["cat", "dog"], AnnotationType.CLASS_LABEL, 2000,
        )
        result = await plan_dataset(state)
        plan: DatasetPlan = result["plan"]

        print(f"\n[LLM] Classification sources: {plan.ordered_sources}")
        assert plan.labeling_strategy == "classification_only"
        assert plan.target_images == 2000
        print("[OK] Classification uses classification_only labeling")

    @pytest.mark.asyncio
    async def test_rare_subject_crawl_fallback(self):
        from src.agents.dataset_planner import plan_dataset
        state = self._make_state(
            TaskType.OBJECT_DETECTION, ["albino_axolotl"], AnnotationType.BBOX, 5000,
            keywords=["albino axolotl", "axolotl salamander"]
        )
        result = await plan_dataset(state)
        plan: DatasetPlan = result["plan"]

        print(f"\n[LLM] Rare subject sources: {plan.ordered_sources}")
        print(f"[LLM] crawl_as_fallback={plan.crawl_as_fallback}")
        print(f"[LLM] Notes: {plan.planner_notes}")
        # Chủ đề hiếm => LLM nên bật crawl_as_fallback
        assert plan.crawl_as_fallback is True
        print("[OK] Rare subject: LLM correctly sets crawl_as_fallback=True")

    @pytest.mark.asyncio
    async def test_missing_requirement_raises(self):
        from src.agents.dataset_planner import plan_dataset
        with pytest.raises(ValueError, match="requirement is missing"):
            await plan_dataset({"user_request": "test"})
        print("[OK] Missing requirement raises ValueError")

    @pytest.mark.asyncio
    async def test_full_pipeline_phase1_to_phase2(self):
        """Phase 1 -> Phase 2: Requirement -> Strategy Plan (no fake numbers)."""
        from src.agents.requirement_analyzer import analyze_requirements
        from src.agents.dataset_planner import plan_dataset

        state: AgentState = {"user_request": "Detect traffic lights and stop signs on roads"}
        state = await analyze_requirements(state)
        state = await plan_dataset(state)

        req = state["requirement"]
        plan: DatasetPlan = state["plan"]

        print(f"\n[Phase1] task={req.task_type}, classes={req.classes}")
        print(f"[Phase2] sources={plan.ordered_sources}")
        print(f"[Phase2] queries={[(s.source, s.search_queries[:2]) for s in plan.public_source_plans]}")

        assert req is not None
        assert plan is not None
        assert len(plan.source_plans) >= 1
        # Verify no fake counts anywhere
        plan_dict = plan.model_dump()
        assert "estimated_images" not in str(plan_dict)
        print("[OK] Phase1->Phase2 pipeline: strategy only, no fake counts")


if __name__ == "__main__":
    import asyncio

    async def main():
        print("=== Phase 2 Refactored Tests ===\n")
        t = TestDatasetPlanModel()
        t.test_valid_plan()
        t.test_public_sources_excludes_crawl()
        t.test_ordered_sources()
        t.test_priority_bounds()
        t.test_no_estimated_images_field()
        t.test_search_queries_per_source()

        tp = TestPlanParsing()
        tp.test_parse_valid_raw()
        tp.test_parse_empty_sources_uses_defaults()
        tp.test_default_labeling_mapping()

        ti = TestDatasetPlannerIntegration()
        await ti.test_persian_cat_plan()
        await ti.test_classification_plan()
        await ti.test_rare_subject_crawl_fallback()
        await ti.test_missing_requirement_raises()
        await ti.test_full_pipeline_phase1_to_phase2()
        print("\n[DONE] All Phase 2 refactored tests passed!")

    asyncio.run(main())

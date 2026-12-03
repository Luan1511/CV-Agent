"""
Phase 3 Tests — Source Discovery: HuggingFace Tool
Run: pytest tests/test_phase3_source_discovery_hf.py -v -s

Test theo 3 lớp:
  Layer 1: Searcher (HF Hub API — real call)
  Layer 2: Analyzer (LLM decision — real call)
  Layer 3: Downloader (real download — uses small dataset)
  Integration: Full Search→Analyze→Download pipeline
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from src.models.discovery import (
    DatasetSearchResult, DatasetAnalysis, DiscoveredDataset,
    DownloadDecision, SourceDiscoveryResult,
)
from src.models.requirements import DatasetRequirement, TaskType, AnnotationType


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def cat_requirement():
    return DatasetRequirement(
        task_type=TaskType.OBJECT_DETECTION,
        classes=["persian_cat", "cat"],
        annotation_type=AnnotationType.BBOX,
        target_images=500,
        search_keywords=["persian cat", "cat breed", "feline"],
        description="Detect Persian cats",
    )

@pytest.fixture
def fake_search_result():
    return DatasetSearchResult(
        dataset_id="hf-internal-testing/image-dataset-horse-or-human",
        platform="huggingface",
        name="horse-or-human",
        description="A dataset of horse and human images for classification.",
        tags=["image-classification", "animals"],
        downloads=5000,
        likes=120,
        license="apache-2.0",
        url="https://huggingface.co/datasets/hf-internal-testing/image-dataset-horse-or-human",
        search_query="animal image classification",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Unit Tests — Models
# ─────────────────────────────────────────────────────────────────────────────

class TestDiscoveryModels:

    def test_search_result_model(self):
        r = DatasetSearchResult(
            dataset_id="test/dataset",
            platform="huggingface",
            name="Test Dataset",
            downloads=1000,
            likes=50,
            tags=["image-classification"],
            search_query="cat",
        )
        assert r.dataset_id == "test/dataset"
        assert r.downloads == 1000
        print("[OK] DatasetSearchResult model valid")

    def test_analysis_model(self):
        a = DatasetAnalysis(
            dataset_id="test/dataset",
            decision=DownloadDecision.DOWNLOAD,
            relevance_score=0.85,
            reason="Contains cat images",
            image_column="image",
            label_column="label",
        )
        assert a.decision == "download"
        assert a.relevance_score == 0.85
        print("[OK] DatasetAnalysis model valid")

    def test_download_decision_enum(self):
        assert DownloadDecision.DOWNLOAD == "download"
        assert DownloadDecision.SKIP == "skip"
        assert DownloadDecision.PARTIAL == "partial"
        print("[OK] DownloadDecision enum correct")

    def test_source_discovery_result(self):
        r = SourceDiscoveryResult(
            platform="huggingface",
            queries_used=["cat", "persian cat"],
            total_found=10,
            total_analyzed=8,
            total_downloaded=3,
            total_images=450,
        )
        assert r.total_images == 450
        assert r.platform == "huggingface"
        print("[OK] SourceDiscoveryResult model valid")

    def test_discovered_dataset_model(self):
        d = DiscoveredDataset(
            dataset_id="cats/dataset",
            platform="huggingface",
            images_downloaded=250,
            storage_path="data/raw/cats__dataset",
            relevance_score=0.9,
            image_column="image",
        )
        assert d.images_downloaded == 250
        print("[OK] DiscoveredDataset model valid")


# ─────────────────────────────────────────────────────────────────────────────
# Layer 1: Searcher Tests (Real HF Hub API — không cần API key)
# ─────────────────────────────────────────────────────────────────────────────

class TestHuggingFaceSearcher:

    def test_search_returns_results(self):
        """Search HF Hub API thật — kết quả phải là list thực."""
        from src.tools.huggingface_tool import HuggingFaceSearcher
        searcher = HuggingFaceSearcher(max_results_per_query=5)
        results = searcher.search(query="cats", max_results=5)

        print(f"\n[HF Search] Found {len(results)} datasets:")
        for r in results:
            print(f"  - {r.dataset_id} | downloads={r.downloads} | tags={r.tags[:3]}")

        assert isinstance(results, list)
        assert len(results) > 0
        assert all(isinstance(r, DatasetSearchResult) for r in results)
        assert all(r.platform == "huggingface" for r in results)
        print(f"[OK] Search returned {len(results)} real results from HF Hub")

    def test_search_returns_real_metadata(self):
        """Mỗi result phải có dataset_id và URL thật."""
        from src.tools.huggingface_tool import HuggingFaceSearcher
        searcher = HuggingFaceSearcher()
        results = searcher.search("image dataset cats", max_results=3)

        for r in results:
            assert "/" in r.dataset_id or len(r.dataset_id) > 0
            assert r.url.startswith("https://huggingface.co")
            assert r.downloads >= 0
        print(f"[OK] All {len(results)} results have valid metadata")

    @pytest.mark.asyncio
    async def test_search_multi_query_dedup(self):
        """Multi-query search phải deduplicate dataset_id."""
        from src.tools.huggingface_tool import HuggingFaceSearcher
        searcher = HuggingFaceSearcher()
        results = await searcher.search_multi_query(
            queries=["cat", "cat breed", "feline"],
            task_type="image_classification",
            max_per_query=5,
        )

        ids = [r.dataset_id for r in results]
        print(f"\n[HF Search] Multi-query: {len(results)} unique datasets")
        for r in results[:5]:
            print(f"  - {r.dataset_id} (query: {r.search_query!r})")

        assert len(ids) == len(set(ids)), "Duplicate dataset IDs found!"
        print("[OK] Multi-query search deduplicates correctly")

    def test_unknown_query_returns_empty_or_list(self):
        """Query không tìm được gì → trả về list rỗng (không crash)."""
        from src.tools.huggingface_tool import HuggingFaceSearcher
        searcher = HuggingFaceSearcher()
        results = searcher.search("xyzabc_nonexistent_dataset_12345", max_results=5)
        assert isinstance(results, list)
        print(f"[OK] Unknown query returns list (len={len(results)}), no crash")


# ─────────────────────────────────────────────────────────────────────────────
# Layer 2: Analyzer Tests (Real LLM call)
# ─────────────────────────────────────────────────────────────────────────────

class TestHuggingFaceAnalyzer:

    @pytest.mark.asyncio
    async def test_analyze_relevant_dataset(self, cat_requirement, fake_search_result):
        """LLM phân tích dataset có ảnh (horse/human) cho task detect cat → nên SKIP."""
        from src.tools.huggingface_tool import HuggingFaceAnalyzer
        analyzer = HuggingFaceAnalyzer()

        result = await analyzer.analyze(fake_search_result, cat_requirement)

        print(f"\n[HF Analyze] {result.dataset_id}")
        print(f"  decision={result.decision}, score={result.relevance_score:.2f}")
        print(f"  reason: {result.reason}")

        assert isinstance(result, DatasetAnalysis)
        assert result.dataset_id == fake_search_result.dataset_id
        assert result.decision in ["download", "skip", "partial"]
        assert 0.0 <= result.relevance_score <= 1.0
        # horse/human dataset không liên quan đến cat → nên skip
        assert result.decision == "skip" or result.relevance_score < 0.5
        print(f"[OK] LLM correctly analyzed irrelevant dataset: {result.decision}")

    @pytest.mark.asyncio
    async def test_analyze_cat_dataset(self, cat_requirement):
        """LLM phân tích dataset thực sự liên quan đến cat."""
        from src.tools.huggingface_tool import HuggingFaceAnalyzer

        cat_dataset = DatasetSearchResult(
            dataset_id="cats_vs_dogs",
            platform="huggingface",
            name="Cats vs Dogs",
            description="A large dataset of cat and dog images for binary classification. "
                        "Contains 25,000 images labeled as 'cat' or 'dog'.",
            tags=["image-classification", "animals", "cats", "dogs"],
            downloads=45000,
            likes=890,
            license="apache-2.0",
            url="https://huggingface.co/datasets/cats_vs_dogs",
            search_query="cat classification",
        )

        analyzer = HuggingFaceAnalyzer()
        result = await analyzer.analyze(cat_dataset, cat_requirement)

        print(f"\n[HF Analyze] Cats vs Dogs dataset:")
        print(f"  decision={result.decision}, score={result.relevance_score:.2f}")
        print(f"  image_column={result.image_column}, label_column={result.label_column}")
        print(f"  reason: {result.reason}")

        assert result.relevance_score > 0.5
        assert result.decision in ["download", "partial"]
        print(f"[OK] LLM correctly identifies cat dataset as relevant: {result.decision}")

    @pytest.mark.asyncio
    async def test_analyze_batch(self, cat_requirement, fake_search_result):
        """Batch analysis xử lý nhiều dataset."""
        from src.tools.huggingface_tool import HuggingFaceAnalyzer

        datasets = [
            fake_search_result,
            DatasetSearchResult(
                dataset_id="imagenet-1k",
                platform="huggingface",
                name="ImageNet 1K",
                description="ImageNet large-scale visual recognition dataset with 1000 classes.",
                tags=["image-classification"],
                downloads=200000,
                likes=5000,
                license="other",
                url="https://huggingface.co/datasets/imagenet-1k",
                search_query="image classification",
            ),
        ]

        analyzer = HuggingFaceAnalyzer()
        results = await analyzer.analyze_batch(datasets, cat_requirement, max_concurrent=2)

        print(f"\n[HF Analyze Batch] {len(results)} datasets analyzed:")
        for r in results:
            print(f"  - {r.dataset_id}: {r.decision} (score={r.relevance_score:.2f})")

        assert len(results) == 2
        assert all(isinstance(r, DatasetAnalysis) for r in results)
        print("[OK] Batch analysis works correctly")


# ─────────────────────────────────────────────────────────────────────────────
# Layer 3: Downloader Tests (Real download — dùng small dataset)
# ─────────────────────────────────────────────────────────────────────────────

class TestHuggingFaceDownloader:

    @pytest.mark.asyncio
    async def test_download_small_dataset(self, tmp_path):
        """Download thực từ HuggingFace — dùng dataset nhỏ để test."""
        from src.tools.huggingface_tool import HuggingFaceDownloader

        downloader = HuggingFaceDownloader(raw_dir=str(tmp_path / "raw"))

        analysis = DatasetAnalysis(
            dataset_id="huggingface/cats-image",
            decision=DownloadDecision.DOWNLOAD,
            relevance_score=0.9,
            reason="Test download",
            image_column="image",
            label_column=None,
            max_images_to_download=5,
        )
        ds_result = DatasetSearchResult(
            dataset_id="huggingface/cats-image",
            platform="huggingface",
            name="Cats Image",
            url="https://huggingface.co/datasets/huggingface/cats-image",
            search_query="cats",
        )

        result = await downloader.download_async(
            analysis=analysis,
            dataset_result=ds_result,
            max_images=5,
        )

        print(f"\n[HF Download] Result:")
        print(f"  dataset_id: {result.dataset_id}")
        print(f"  images_downloaded: {result.images_downloaded}")
        print(f"  storage_path: {result.storage_path}")

        assert isinstance(result, DiscoveredDataset)
        assert result.images_downloaded > 0, f"Expected >0 images, got {result.images_downloaded}"
        assert result.storage_path != ""
        print(f"[OK] Downloaded {result.images_downloaded} real images from HuggingFace")

    def test_downloader_creates_directory(self, tmp_path):
        """Downloader tự tạo thư mục nếu chưa có."""
        from src.tools.huggingface_tool import HuggingFaceDownloader
        raw_dir = str(tmp_path / "new" / "raw" / "dir")
        downloader = HuggingFaceDownloader(raw_dir=raw_dir)
        import os
        assert os.path.exists(raw_dir)
        print("[OK] Downloader creates directory on init")

    def test_dataset_dir_naming(self, tmp_path):
        """Dataset ID với '/' được convert thành '__' cho safe path."""
        from src.tools.huggingface_tool import HuggingFaceDownloader
        downloader = HuggingFaceDownloader(raw_dir=str(tmp_path))
        path = downloader._get_dataset_dir("microsoft/cats-v-dogs")
        assert "microsoft__cats-v-dogs" in str(path)
        print(f"[OK] Safe path: {path.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Integration: Full Pipeline Phase1→2→3
# ─────────────────────────────────────────────────────────────────────────────

class TestFullPipelineHF:

    @pytest.mark.asyncio
    async def test_search_then_analyze(self, cat_requirement):
        """Search thật → Analyze thật (không download để tiết kiệm time)."""
        from src.tools.huggingface_tool import HuggingFaceSearcher, HuggingFaceAnalyzer

        searcher = HuggingFaceSearcher(max_results_per_query=3)
        results = await searcher.search_multi_query(
            queries=["cat breed image classification", "persian cat"],
            task_type="object_detection",
            max_per_query=3,
        )

        print(f"\n[Pipeline] Found {len(results)} datasets")
        assert len(results) > 0

        # Analyze top 3 only
        top = results[:3]
        analyzer = HuggingFaceAnalyzer()
        analyses = await analyzer.analyze_batch(top, cat_requirement)

        print(f"[Pipeline] Analyzed {len(analyses)} datasets:")
        for a in analyses:
            print(f"  {a.dataset_id}: {a.decision} (score={a.relevance_score:.2f})")
            print(f"    reason: {a.reason[:80]}...")

        assert len(analyses) > 0
        # Ít nhất phải có quyết định rõ ràng
        assert all(a.decision in ["download", "skip", "partial"] for a in analyses)
        print("[OK] Full Search→Analyze pipeline works")


if __name__ == "__main__":
    import asyncio

    async def main():
        print("=== Phase 3 HuggingFace Tests ===\n")
        req = DatasetRequirement(
            task_type=TaskType.OBJECT_DETECTION,
            classes=["persian_cat"],
            annotation_type=AnnotationType.BBOX,
            target_images=500,
            search_keywords=["persian cat"],
        )

        # Layer 1
        t1 = TestHuggingFaceSearcher()
        t1.test_search_returns_results()
        await t1.test_search_multi_query_dedup()

        # Layer 2
        fake = DatasetSearchResult(
            dataset_id="hf-internal-testing/image-dataset-horse-or-human",
            platform="huggingface", name="Horse or Human",
            description="Horse and human images", tags=["image-classification"],
            downloads=5000, likes=100, license="apache-2.0",
            url="https://huggingface.co/datasets/hf-internal-testing/image-dataset-horse-or-human",
            search_query="test",
        )
        t2 = TestHuggingFaceAnalyzer()
        await t2.test_analyze_relevant_dataset(req, fake)

        print("\n[DONE] Phase 3 tests complete!")

    asyncio.run(main())

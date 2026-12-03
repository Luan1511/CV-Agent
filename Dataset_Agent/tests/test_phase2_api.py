"""Regression coverage for drafting and confirming an acquisition plan."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient

from src.api.phase1 import create_app


class Phase2ApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "test.sqlite3"
        self.client = TestClient(create_app(self.db))
        self.addCleanup(self.client.close)
        response = self.client.post("/api/phase1/requirements", json={
            "name": "Rare animals",
            "user_request": "Find 100 images of red-shanked doucs.",
            "output_format": "COCO",
            "requirement": {
                "task_type": "object_detection", "annotation_type": "bbox",
                "classes": ["red-shanked douc"], "target_images": 100, "search_scope": "expanded",
                "search_keywords_by_language": {"en": ["red-shanked douc"], "vi": ["vo\u1ecd ch\u00e0 v\u00e1"]},
                "suggested_sources": ["wikimedia", "flickr", "web_crawl"],
            },
        })
        self.assertEqual(response.status_code, 201)
        self.path = f"/api/phase2/requirements/{response.json()['id']}/plan"

    def test_draft_preserves_scope_and_requires_confirmation(self):
        provider = AsyncMock()
        provider.complete_json.return_value = {
            "source_plans": [
                {"source": "web_crawl", "priority": 1, "search_queries": ["Pygathrix nemaeus"]},
                {"source": "wikimedia", "priority": 3, "search_queries": ["vo\u1ecd ch\u00e0 v\u00e1", "vo\u1ecd ch\u00e0 v\u00e1"]},
                {"source": "wikimedia", "priority": 4, "search_queries": ["duplicate source"]},
            ],
            "crawl_as_fallback": True,
            "target_images": 999,
        }
        with patch("src.agents.dataset_planner.NVIDIAProvider", return_value=provider):
            drafted = self.client.post(self.path + "/draft")
        self.assertEqual(drafted.status_code, 200)
        plan = drafted.json()["plan"]
        prompt = provider.complete_json.await_args.args[1]
        self.assertIn("vo\u1ecd ch\u00e0 v\u00e1", prompt)
        self.assertIn("Search scope : expanded", prompt)
        self.assertEqual(plan["target_images"], 100)
        self.assertEqual(plan["labeling_strategy"], "grounding_dino")
        self.assertEqual([(s["source"], s["priority"]) for s in plan["source_plans"]], [
            ("wikimedia", 1), ("web_crawl", 2),
        ])
        self.assertEqual(plan["source_plans"][0]["search_queries"], ["vo\u1ecd ch\u00e0 v\u00e1"])
        self.assertIsNone(self.client.get(self.path).json()["saved"])
        self.assertEqual(self.client.put(self.path, json={**plan, "target_images": 101}).status_code, 422)
        self.assertEqual(self.client.put(self.path, json={**plan, "crawl_as_fallback": False}).status_code, 422)
        saved = self.client.put(self.path, json=plan)
        self.assertEqual(saved.status_code, 200)
        with TestClient(create_app(self.db)) as restarted:
            self.assertEqual(restarted.get(self.path).json(), saved.json())

    def test_nim_json_wrapped_in_prose_is_used(self):
        answer = 'Kế hoạch đề xuất:\n```json\n{"source_plans":[{"source":"kaggle","search_queries":["rare primate"]}]}\n```'
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "fixture"}), patch(
            "src.services.llm.nvidia_provider.NVIDIAProvider.complete", new=AsyncMock(return_value=answer)
        ):
            response = self.client.post(self.path + "/draft")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["plan"]["source_plans"][0]["source"], "kaggle")

    def test_malformed_nim_json_uses_confirmed_sources_and_terms(self):
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "fixture"}), patch(
            "src.services.llm.nvidia_provider.NVIDIAProvider.complete",
            new=AsyncMock(return_value='{"source_plans": ['),
        ):
            response = self.client.post(self.path + "/draft")
        self.assertEqual(response.status_code, 200)
        plan = response.json()["plan"]
        self.assertEqual(plan["target_images"], 100)
        self.assertEqual([source["source"] for source in plan["source_plans"]], ["wikimedia", "flickr", "web_crawl"])
        self.assertIn("voọ chà vá", plan["source_plans"][0]["search_queries"])
        self.assertIn("dự phòng", plan["planner_notes"])
        self.assertIsNone(self.client.get(self.path).json()["saved"])
        self.assertEqual(self.client.put(self.path, json=plan).status_code, 200)

    def test_missing_requirement_rejected_before_provider_call(self):
        path = f"/api/phase2/requirements/{uuid4()}/plan"
        with patch("src.agents.dataset_planner.NVIDIAProvider") as provider:
            self.assertEqual(self.client.get(path).status_code, 404)
            self.assertEqual(self.client.post(path + "/draft").status_code, 404)
            provider.assert_not_called()


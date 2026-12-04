"""Run with `python -m unittest tests.test_phase1_api -v`."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

local_dependencies = Path(__file__).resolve().parents[1] / ".phase1-deps"
if local_dependencies.is_dir():
    sys.path.insert(0, str(local_dependencies))

from src.api.phase1 import create_app


SAMPLE = {
    "task_type": "object_detection",
    "annotation_type": "bbox",
    "classes": ["car", "bus"],
    "target_images": 1500,
    "description": "Detect cars and buses.",
    "search_keywords": ["urban traffic", "city bus", "xe buýt đô thị"],
    "search_scope": "expanded",
    "search_keywords_by_language": {"en": ["urban traffic", "city bus"], "vi": ["xe buýt đô thị"]},
    "suggested_sources": ["huggingface", "wikimedia", "web_crawl"],
    "class_terms": [],
    "confidence": 0.95,
}


class Phase1ApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "phase1.sqlite3"
        self.client = TestClient(create_app(self.db))
        self.addCleanup(self.client.close)

    def test_clarify_then_review_using_real_analyzer(self):
        provider = AsyncMock()
        provider.complete_json.side_effect = [
            {"clarification_questions": ["Which vehicles?"]},
            SAMPLE,
        ]
        with patch("src.agents.requirement_analyzer.NVIDIAProvider", return_value=provider):
            first = self.client.post("/api/phase1/analyze", json={"user_request": "Detect vehicles"})
            final = self.client.post("/api/phase1/analyze", json={"user_request": "Detect cars and buses", "search_mode": "expanded"})
        self.assertEqual(first.json(), {"status": "clarification_needed", "questions": ["Which vehicles?"]})
        self.assertEqual(final.status_code, 200)
        self.assertEqual(final.json()["requirement"], SAMPLE)
        self.assertEqual(final.json()["output_format"], "COCO")
        self.assertFalse(self.db.exists())
        self.assertIn("Search mode is expanded", provider.complete_json.await_args.args[0])

    def test_confirmation_persists_edited_requirement(self):
        payload = {"name": "Traffic", "user_request": "Detect road vehicles", "output_format": "YOLO",
                   "requirement": {**SAMPLE, "classes": ["car", "bus", "motorcycle"], "target_images": 1600}}
        result = self.client.post("/api/phase1/requirements", json=payload)
        self.assertEqual(result.status_code, 201)
        body = result.json()
        self.assertEqual(body["status"], "confirmed")
        with TestClient(create_app(self.db)) as restarted:
            fetched = restarted.get(f'/api/phase1/requirements/{body["id"]}')
        self.assertEqual(fetched.json(), body)
        self.assertEqual(body["requirement"], payload["requirement"])

    def test_confirmation_normalizes_edited_multilingual_keywords(self):
        payload = {"name": "Traffic", "user_request": "Detect buses", "output_format": "YOLO",
                   "requirement": {**SAMPLE, "search_keywords": ["stale"],
                       "search_keywords_by_language": {"en": ["Bus", " bus "], "vi": ["xe buýt"], "ja": ["路線バス"]}}}
        response = self.client.post("/api/phase1/requirements", json=payload)
        self.assertEqual(response.status_code, 201)
        req = response.json()["requirement"]
        self.assertEqual(req["search_keywords"], ["Bus", "xe buýt", "路線バス"])
        self.assertEqual(req["search_keywords_by_language"]["en"], ["Bus"])

    def test_legacy_keyword_list_can_still_be_saved(self):
        requirement = {key: value for key, value in SAMPLE.items()
                       if key not in {"search_keywords_by_language", "search_scope", "suggested_sources"}}
        payload = {"name": "Traffic", "user_request": "Detect buses", "output_format": "COCO",
                   "requirement": requirement}
        response = self.client.post("/api/phase1/requirements", json=payload)
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["requirement"]["search_keywords"], requirement["search_keywords"])

    def test_rejects_blank_request_and_conflicting_annotation(self):
        self.assertEqual(self.client.post("/api/phase1/analyze", json={"user_request": "   "}).status_code, 422)
        payload = {"name": "Traffic", "user_request": "Detect road vehicles", "output_format": "COCO",
                   "requirement": {**SAMPLE, "annotation_type": "polygon"}}
        self.assertEqual(self.client.post("/api/phase1/requirements", json=payload).status_code, 422)
        self.assertFalse(self.db.exists())

    def test_upstream_failure_surfaces_without_provider_details(self):
        provider = AsyncMock()
        provider.complete_json.side_effect = RuntimeError("private upstream detail")
        with patch("src.agents.requirement_analyzer.NVIDIAProvider", return_value=provider):
            result = self.client.post("/api/phase1/analyze", json={"user_request": "Detect cars"})
        self.assertEqual(result.status_code, 502)
        self.assertNotIn("private upstream detail", result.text)


if __name__ == "__main__":
    unittest.main()

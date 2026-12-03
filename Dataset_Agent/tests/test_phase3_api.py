"""End-to-end API coverage of source-search lifecycle and persistence."""
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".phase1-deps"))
from fastapi.testclient import TestClient

from src.api.phase1 import create_app
from src.models.discovery import DatasetSearchResult
from src.tools.dataset_search import search_datasets


REQUIREMENT = {
    "name": "Motorbike", "user_request": "Find 100 motorbike images.", "output_format": "COCO",
    "requirement": {
        "task_type": "object_detection", "annotation_type": "bbox", "classes": ["motorbike"],
        "target_images": 100, "search_keywords": ["motorbike", "scooter"],
    },
}
PLAN = {
    "source_plans": [
        {"source": "huggingface", "priority": 1, "search_queries": ["motorbike", "scooter"]},
        {"source": "roboflow", "priority": 2, "search_queries": ["motorbike"]},
    ],
    "target_images": 100, "crawl_as_fallback": False,
    "validation_strategy": "siglip", "labeling_strategy": "grounding_dino",
}


async def found(client, source, query):
    await asyncio.sleep(0.04)
    return [DatasetSearchResult(
        dataset_id="test/motorbikes", platform=source, name="Motorbike dataset",
        url="https://huggingface.co/datasets/test/motorbikes", search_query=query,
    )]


class Phase3ApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.db = Path(self.directory.name) / "test.sqlite3"
        self.context = TestClient(create_app(self.db))
        self.client = self.context.__enter__()
        self.addCleanup(self.context.__exit__, None, None, None)
        response = self.client.post("/api/phase1/requirements", json=REQUIREMENT)
        self.assertEqual(response.status_code, 201)
        self.id = response.json()["id"]
        self.path = f"/api/phase3/requirements/{self.id}/discovery"
        self.plan_path = f"/api/phase2/requirements/{self.id}/plan"

    def save_plan(self, plan=None):
        response = self.client.put(self.plan_path, json=plan or PLAN)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def wait_done(self):
        for _ in range(200):
            response = self.client.get(self.path)
            self.assertEqual(response.status_code, 200)
            job = response.json()["discovery"]
            if job["status"] != "running":
                return job
            time.sleep(0.01)
        self.fail("Job remained running")

    def test_start_requires_saved_plan_and_known_requirement(self):
        self.assertEqual(self.client.post(self.path).status_code, 409)
        missing = f"/api/phase3/requirements/{uuid4()}/discovery"
        self.assertEqual(self.client.get(missing).status_code, 404)
        self.assertEqual(self.client.post(missing).status_code, 404)

    def test_progress_dedup_and_results_survive_new_app(self):
        self.save_plan()
        with patch("src.services.source_search.search_datasets", side_effect=found) as search:
            start = self.client.post(self.path)
            self.assertEqual(start.status_code, 202)
            duplicate = self.client.post(self.path)
            self.assertEqual(duplicate.json()["discovery"]["id"], start.json()["discovery"]["id"])
            done = self.wait_done()
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["completed_queries"], 2)
        self.assertEqual(done["total_queries"], 2)
        self.assertEqual(len(done["sources"][0]["results"]), 1)
        self.assertEqual(done["sources"][1]["status"], "manual")
        self.assertIn("motorbike", done["sources"][1]["links"][0]["url"])
        self.assertEqual(search.call_count, 2)
        with TestClient(create_app(self.db)) as restarted:
            self.assertEqual(restarted.get(self.path).json()["discovery"], done)

    def test_partial_and_empty_are_different_from_failure(self):
        self.save_plan()
        async def partial(client, source, query):
            if query == "motorbike":
                raise httpx.ConnectError("fixture")
            return []
        with patch("src.services.source_search.search_datasets", side_effect=partial):
            self.client.post(self.path)
            done = self.wait_done()
        self.assertEqual(done["status"], "partial")
        self.assertEqual(len(done["sources"][0]["errors"]), 1)
        with patch("src.services.source_search.search_datasets", return_value=[]):
            self.client.post(self.path)
            empty = self.wait_done()
        self.assertEqual(empty["status"], "completed")
        self.assertEqual(empty["sources"][0]["results"], [])
        with patch("src.services.source_search.search_datasets", side_effect=httpx.ConnectError("fixture")):
            self.client.post(self.path)
            failed = self.wait_done()
        self.assertEqual(failed["status"], "failed")

    def test_plan_change_marks_existing_results_stale(self):
        self.save_plan()
        with patch("src.services.source_search.search_datasets", side_effect=found):
            self.client.post(self.path)
            self.wait_done()
        new_plan = {**PLAN, "source_plans": [
            {"source": "kaggle", "priority": 1, "search_queries": ["motorbike"]},
        ]}
        self.save_plan(new_plan)
        self.assertTrue(self.client.get(self.path).json()["discovery"]["stale"])

    def test_restart_marks_unfinished_job_interrupted_and_allows_retry(self):
        self.save_plan()
        with patch("src.services.source_search.search_datasets", side_effect=found):
            self.client.post(self.path)
            done = self.wait_done()
        done["status"] = "running"
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("UPDATE source_searches SET payload=? WHERE requirement_id=?", (json.dumps(done), self.id))
        with TestClient(create_app(self.db)) as restarted:
            job = restarted.get(self.path).json()["discovery"]
        self.assertEqual(job["status"], "interrupted")

    def test_manual_sources_have_real_links_and_no_fake_search_job(self):
        self.save_plan({**PLAN, "source_plans": [
            {"source": "flickr", "priority": 1, "search_queries": ["xe m\u00e1y"]},
        ]})
        self.assertEqual(self.client.post(self.path).status_code, 409)
        data = self.client.get(self.path).json()
        self.assertIsNone(data["discovery"])
        self.assertEqual(data["sources"][0]["mode"], "manual")
        self.assertIn("text=xe", data["sources"][0]["links"][0]["url"])


class DatasetSearchTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_api_shapes_use_metadata_and_fixed_dataset_urls(self):
        def transport(request):
            if request.url.host == "huggingface.co":
                return httpx.Response(200, json=[{
                    "id": "a/motorbike", "tags": ["license:cc-by-4.0", "modality:image"],
                    "downloads": 42, "cardData": None,
                }])
            return httpx.Response(200, json=[{
                "ref": "owner/motorbike", "id": 12, "title": "Motorbike images",
                "downloadCount": 17, "licenseName": "CC0",
                "url": "javascript:ignored", "tags": [],
            }])
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            hf = (await search_datasets(client, "huggingface", "motorbike"))[0]
            kaggle = (await search_datasets(client, "kaggle", "motorbike"))[0]
        self.assertEqual(hf.license, "cc-by-4.0")
        self.assertEqual(kaggle.url, "https://www.kaggle.com/datasets/owner/motorbike")
        self.assertIsNone(kaggle.num_rows)


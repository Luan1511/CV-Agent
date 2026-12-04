"""Agent loop, labelling, dedupe, scoring and export with fake sources and fake vision models."""
from __future__ import annotations

import asyncio
import contextlib
import json
import random
import tempfile
import time
import unittest
import zipfile
from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from src.agent.labeling import Labeler, consensus
from src.agent.runner import RunManager
from src.agent.spec import RunConfig
from src.agent.store import RunStore
from src.core.terms import match_label, registry_queries, resolve_terms
from src.sources import scoring
from src.sources.discovery import DiscoveryResult
from src.sources.models import FetchResult, SourceCandidate, SourceImage
from src.vision.hashing import DuplicateIndex, distance, phash
from src.vision.quality import assess
from src.vision.relevance import Verdict


def photo(seed: int, size=(320, 240)) -> bytes:
    rng = random.Random(seed)
    image = Image.new("RGB", size, tuple(rng.randrange(60, 200) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    for _ in range(25):
        x, y = rng.randrange(size[0]), rng.randrange(size[1])
        draw.rectangle([x, y, x + rng.randrange(10, 90), y + rng.randrange(10, 90)],
                       fill=tuple(rng.randrange(256) for _ in range(3)))
    out = BytesIO()
    image.save(out, format="JPEG", quality=92)
    return out.getvalue()


def box(label, x=0.5, y=0.5, w=0.3, h=0.3, score=0.9):
    return {"label": label, "x": x, "y": y, "w": w, "h": h, "score": score}


class FakeAdapter:
    """A labelled dataset (100 photos, half contain the class) or an unlabelled photo search."""

    def __init__(self, labelled: bool, total: int = 100, offset: int = 0):
        self.labelled, self.total, self.offset = labelled, total, offset

    async def fetch(self, http, candidate, terms, cursor, limit, exclude=None):
        start = (cursor or {}).get("index", 0)
        end = min(self.total, start + limit)
        images = []
        for index in range(start, end):
            boxes = [box("Motorbike")] if self.labelled and index % 2 == 0 else ([box("car")] if self.labelled else [])
            images.append(SourceImage(ref=f"{candidate.key}/{index}", data=photo(self.offset + index), boxes=boxes,
                                      width=320, height=240, license="CC0"))
        return FetchResult(images=images, cursor=None if end >= self.total else {"index": end}, message="ok")


class FakeDiscovery:
    def __init__(self, adapters, **_):
        self.adapters = adapters

    def adapter(self, candidate):
        return self.adapters[candidate.key]

    async def run(self, requirement, config=None, http=None, terms=None, exclude=None):
        terms = terms or resolve_terms(requirement)
        labelled = SourceCandidate(key="kaggle:a/moto", platform="kaggle", dataset_id="a/moto", name="Moto YOLO",
                                   label_type="bbox", class_map={"Motorbike": "motorcycle"}, class_names=["Motorbike", "car"],
                                   has_images=True, image_count=100, inspected=True, license="CC0")
        web = SourceCandidate(key="openverse:motorcycle:xe may", platform="openverse", kind="image_search",
                              dataset_id="xe máy", name="Openverse xe máy", label_type="none",
                              class_map={"motorcycle": "motorcycle"}, has_images=True, image_count=400,
                              inspected=True, access={"query": "xe máy", "target": "motorcycle"})
        for item in (labelled, web):
            scoring.score(item, len(terms), "object_detection")
        return DiscoveryResult(terms=terms, candidates=[labelled, web])


class FakeRelevance:
    async def check(self, images, terms):
        return [Verdict("relevant", "motorcycle", 0.5) for _ in images]


class FakeDetectors:
    """Agree on most photos; disagree on every third so some go to review."""

    def __init__(self):
        self.calls = 0

    def detect(self, images, terms, models=("gdino", "owl")):
        result = []
        for _ in images:
            self.calls += 1
            if self.calls % 3 == 0:
                result.append({"gdino": [box("motorcycle")], "owl": [box("motorcycle", x=0.2, w=0.1)]})
            else:
                result.append({"gdino": [box("motorcycle")], "owl": [box("motorcycle", x=0.51)]})
        return result


@contextlib.asynccontextmanager
async def no_http():
    yield None


class TermsAndScoring(unittest.TestCase):
    def test_exact_label_match_rejects_accessories_and_ambiguous_words(self):
        terms = resolve_terms({"classes": ["motorcycle"]})
        self.assertEqual(match_label("Motorbikes", terms), "motorcycle")
        self.assertEqual(match_label("motor", terms), "motorcycle")
        self.assertIsNone(match_label("motorcycle helmet", terms))
        self.assertIsNone(match_label("scooter", terms))
        self.assertIsNone(match_label("12", terms))
        self.assertNotIn("scooter", terms[0].synonyms)

    def test_kaggle_queries_carry_task_word(self):
        terms = resolve_terms({"classes": ["motorcycle"]})
        self.assertIn("motorcycle detection", registry_queries(terms, "object_detection", "kaggle"))
        self.assertIn("motorcycle", registry_queries(terms, "object_detection", "huggingface"))

    def test_scoring_rejects_sources_without_matching_classes_or_failed_probe(self):
        empty = SourceCandidate(key="k", platform="kaggle", dataset_id="x", inspected=True, label_type="bbox",
                                has_images=True)
        self.assertEqual(scoring.score(empty, 1, "object_detection").status, "rejected")
        bad = SourceCandidate(key="k2", platform="kaggle", dataset_id="y", inspected=True, label_type="bbox",
                              has_images=True, class_map={"a": "a"}, probe={"n": 8, "relevant": 1, "rate": 0.125})
        self.assertEqual(scoring.score(bad, 1, "object_detection").status, "rejected")
        good = SourceCandidate(key="k3", platform="kaggle", dataset_id="z", inspected=True, label_type="bbox",
                               has_images=True, class_map={"a": "a"}, image_count=2000, license="CC0",
                               probe={"n": 8, "relevant": 8, "rate": 1.0})
        self.assertGreater(scoring.score(good, 1, "object_detection").score, 0.9)


class VisionUtilities(unittest.TestCase):
    def test_phash_finds_reencoded_copy_but_not_other_photo(self):
        original = photo(1)
        image = Image.open(BytesIO(original)).resize((200, 150))
        out = BytesIO()
        image.save(out, format="JPEG", quality=60)
        self.assertLessEqual(distance(phash(original), phash(out.getvalue())), 6)
        index = DuplicateIndex([phash(original)])
        self.assertIsNotNone(index.find(phash(out.getvalue())))
        self.assertIsNone(index.find(phash(photo(2))))

    def test_quality_rejects_small_and_flat_photos(self):
        self.assertTrue(assess(photo(3)).ok)
        self.assertFalse(assess(photo(3, size=(100, 80))).ok)
        flat = BytesIO()
        Image.new("RGB", (400, 300), (128, 128, 128)).save(flat, format="JPEG")
        self.assertFalse(assess(flat.getvalue()).ok)

    def test_consensus_keeps_only_boxes_both_detectors_found(self):
        merged = consensus([box("a"), box("a", x=0.1, w=0.05)], [box("a", x=0.52)])
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["x"], 0.51)


class LabelerTests(unittest.IsolatedAsyncioTestCase):
    async def test_source_boxes_are_mapped_and_unlabelled_photos_use_consensus(self):
        terms = resolve_terms({"classes": ["motorcycle"]})
        labeler = Labeler(FakeDetectors(), review_threshold=0.34, qa_every=0)
        source = SourceCandidate(key="s", platform="kaggle", dataset_id="s", label_type="bbox",
                                 class_map={"Motorbike": "motorcycle"}, inspected=True)
        images = [SourceImage(ref="1", data=photo(1), boxes=[box("Motorbike"), box("car")]),
                  SourceImage(ref="2", data=photo(2), boxes=[box("car")])]
        first, second = await labeler.label_batch(images, source, terms, "object_detection")
        self.assertEqual((first.status, first.method, [b["label"] for b in first.boxes]), ("accepted", "source", ["motorcycle"]))
        self.assertEqual(second.status, "rejected")
        web = SourceCandidate(key="w", platform="openverse", kind="image_search", dataset_id="q", label_type="none",
                              class_map={"motorcycle": "motorcycle"}, inspected=True)
        results = await labeler.label_batch([SourceImage(ref=str(i), data=photo(i)) for i in range(3)], web, terms,
                                            "object_detection", [Verdict("relevant", "motorcycle", 0.4)] * 3)
        self.assertEqual([r.status for r in results], ["accepted", "accepted", "review"])
        self.assertEqual(results[0].method, "auto")
        self.assertGreater(results[2].disagreement, 0.34)


class RunLoopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.store = RunStore(root / "runs.sqlite3", root / "datasets")
        adapters = {"kaggle:a/moto": FakeAdapter(True), "openverse:motorcycle:xe may": FakeAdapter(False, offset=1000)}
        self.manager = RunManager(self.store, root, models=(FakeRelevance(), FakeDetectors()),
                                  discovery_factory=lambda **kw: FakeDiscovery(adapters, **kw), http_factory=no_http)
        self.record = {"id": "req-1", "name": "Xe máy", "requirement": {
            "task_type": "object_detection", "classes": ["motorcycle"], "annotation_type": "bbox",
            "target_images": 30, "search_keywords_by_language": {"vi": ["xe máy"]}}}

    async def asyncTearDown(self):
        await self.manager.close()
        self.store.close()
        self.tmp.cleanup()

    async def wait(self, run_id, statuses=("completed", "failed", "stopped", "paused"), timeout=60):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            run = self.store.run(run_id)
            if run["status"] in statuses:
                return run
            await asyncio.sleep(0.05)
        self.fail(f"run stuck in {self.store.run(run_id)['status']}")

    async def test_run_collects_to_target_and_exports_version(self):
        run_id = self.manager.create(self.record, RunConfig(output_format="YOLO"))
        run = await self.wait(run_id)
        self.assertEqual(run["status"], "completed", run["error"])
        counts = self.store.counts(run_id)
        self.assertGreaterEqual(counts["per_class"]["motorcycle"]["accepted"], 30)
        kinds = [event["kind"] for event in self.store.events(run_id)]
        for kind in ("run.started", "plan", "source.selected", "batch", "coverage.done", "version.created", "run.finished"):
            self.assertIn(kind, kinds)
        version = self.store.versions(run_id)[0]
        root = self.store.files / version["path"]
        self.assertTrue((root / "data.yaml").is_file())
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["summary"]["images"], counts["status"]["accepted"])
        self.assertEqual(sum(manifest["summary"]["splits"].values()), manifest["summary"]["images"])
        with zipfile.ZipFile(root.with_suffix(".zip")) as bundle:
            labels = [name for name in bundle.namelist() if name.startswith("labels/") and name.endswith(".txt")]
            self.assertTrue(labels)
            first = bundle.read(labels[0]).decode().split()
            self.assertEqual(first[0], "0")

    async def test_unlabelled_source_fills_gap_with_review_queue(self):
        self.record["requirement"]["target_images"] = 80   # More than the labelled source can give (50).
        run_id = self.manager.create(self.record, RunConfig(output_format="COCO", review_threshold=0.34))
        run = await self.wait(run_id)
        self.assertEqual(run["status"], "completed", run["error"])
        sources = {row["key"]: row for row in self.store.sources(run_id)}
        self.assertGreater(sources["openverse:motorcycle:xe may"]["accepted"], 0)
        review = self.store.items(run_id, status="review", order="disagreement")
        self.assertTrue(review)
        self.assertTrue(all(item["label_method"] == "auto" for item in review))

    async def test_pause_and_resume_keeps_collected_items(self):
        self.record["requirement"]["target_images"] = 60
        run_id = self.manager.create(self.record, RunConfig())
        while not self.store.items(run_id, status="accepted"):
            await asyncio.sleep(0.02)
        self.manager.pause(run_id)
        run = await self.wait(run_id, ("paused", "completed"))
        before = self.store.counts(run_id)["status"].get("accepted", 0)
        if run["status"] == "paused":
            self.manager.start(run_id)
            run = await self.wait(run_id, ("completed", "failed"))
        self.assertEqual(run["status"], "completed", run["error"])
        self.assertGreaterEqual(self.store.counts(run_id)["status"]["accepted"], before)
        self.assertIn("run.resumed", [event["kind"] for event in self.store.events(run_id)])

    async def test_ask_mode_waits_for_source_approval(self):
        run_id = self.manager.create(self.record, RunConfig(autonomy="ask"))
        await self.wait(run_id, ("waiting",))
        decision = self.store.decisions(run_id, open_only=True)[0]
        self.assertEqual(decision["kind"], "approve_sources")
        self.store.answer(run_id, decision["id"], "go")
        run = await self.wait(run_id, ("completed", "failed"))
        self.assertEqual(run["status"], "completed", run["error"])


class RunApiTests(unittest.TestCase):
    def test_start_review_and_download_through_http(self):
        from src.api.phase1 import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = RunStore(root / "agent.sqlite3", root / "datasets")
            adapters = {"kaggle:a/moto": FakeAdapter(True), "openverse:motorcycle:xe may": FakeAdapter(False, offset=500)}
            manager = RunManager(store, root, models=(FakeRelevance(), FakeDetectors()),
                                 discovery_factory=lambda **kw: FakeDiscovery(adapters, **kw), http_factory=no_http)
            app = create_app(root / "requirements.sqlite3", run_manager=manager)
            with TestClient(app) as client:
                requirement = {"task_type": "object_detection", "classes": ["motorcycle"], "annotation_type": "bbox",
                               "target_images": 100, "description": "xe máy", "search_keywords": ["xe máy"],
                               "confidence": 0.9}
                saved = client.post("/api/phase1/requirements", json={
                    "user_request": "xe máy", "name": "Xe máy", "output_format": "COCO", "requirement": requirement})
                self.assertEqual(saved.status_code, 201, saved.text)
                started = client.post("/api/runs", json={"requirement_id": saved.json()["id"],
                                                         "config": {"target_images": 70}})
                self.assertEqual(started.status_code, 201, started.text)
                run_id = started.json()["id"]
                for _ in range(600):
                    data = client.get(f"/api/runs/{run_id}").json()
                    if data["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(data["status"], "completed", data["error"])
                self.assertTrue(data["sources"] and data["versions"])
                review = client.get(f"/api/runs/{run_id}/items", params={"status": "review", "order": "disagreement"}).json()
                self.assertTrue(review)
                item = review[0]
                self.assertEqual(client.get(f"/api/runs/{run_id}/items/{item['id']}/image").status_code, 200)
                bad = client.post(f"/api/runs/{run_id}/items/{item['id']}", json={
                    "action": "accept", "boxes": [box("car")]})
                self.assertEqual(bad.status_code, 422)
                accepted = client.post(f"/api/runs/{run_id}/items/{item['id']}", json={"action": "accept"})
                self.assertEqual(accepted.json()["status"], "accepted")
                version = client.post(f"/api/runs/{run_id}/versions")
                self.assertEqual(version.status_code, 201, version.text)
                self.assertEqual(version.json()["version"], 2)
                download = client.get(f"/api/runs/{run_id}/versions/2/download")
                self.assertEqual(download.status_code, 200)
                events = client.get(f"/api/runs/{run_id}/events").json()
                self.assertEqual(events[-1]["kind"], "version.created")
                listed = client.get("/api/runs", params={"requirement_id": saved.json()["id"]}).json()
                self.assertEqual([row["id"] for row in listed], [run_id])
                self.assertEqual(client.get("/api/runs", params={"requirement_id": "other"}).json(), [])
                versions = client.get("/api/runs/versions").json()
                self.assertEqual([(row["run_id"], row["version"]) for row in versions][0], (run_id, 2))
                self.assertEqual(len(versions), 2)
                self.assertEqual(versions[0]["classes"], ["motorcycle"])
                # The Lab validates the chosen agent version before touching COCO or the GPU.
                missing = client.post("/api/lab/training-runs", json={"label_source": "agent"})
                self.assertEqual(missing.status_code, 422)
                unknown = client.post("/api/lab/training-runs", json={
                    "label_source": "agent", "agent_run_id": run_id, "agent_version": 9})
                self.assertEqual(unknown.status_code, 404)
                # The exported COCO version is readable as Lab training data (all splits, motorcycle boxes).
                from src.services.lab_training import agent_dataset

                row = next(item for item in store.versions(run_id) if item["version"] == 2)
                images, boxes = agent_dataset(store.files / row["path"])
                self.assertEqual(len(images), row["counts"]["images"])
                self.assertTrue(all(Path(item["path"]).is_file() for item in images))
                self.assertEqual(sum(len(value) for value in boxes.values()), row["counts"]["boxes"])
            store.close()
